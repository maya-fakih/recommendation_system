"""Persist experiment histories and selected parameters."""

from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from shutil import copy2
import sys
from uuid import uuid4

import numpy as np


def data_hashes(directory: Path) -> dict[str, str]:
    """Fingerprint training/validation input files without loading test files."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file() and "test" not in path.name.lower()
    }


class _Tee:
    def __init__(self, terminal, output):
        self.terminal = terminal
        self.output = output

    def write(self, text):
        self.terminal.write(text)
        self.output.write(text)

    def flush(self):
        self.terminal.flush()
        self.output.flush()


@contextmanager
def save_text_report(directory: Path, prefix: str, *, label: str = "Recommendations"):
    """Write printed output to the terminal and a unique UTF-8 report."""
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = directory / f"{prefix}_{timestamp}_{uuid4().hex}.txt"
    with output_path.open("x", encoding="utf-8") as output:
        with redirect_stdout(_Tee(sys.stdout, output)):
            yield
    print(f"\n{label} saved to: {output_path}")


def long_path(path: Path) -> Path:
    """Resolve Windows paths using the extended-length namespace."""
    if os.name == "nt":
        absolute = str(path.resolve())
        if not absolute.startswith("\\\\?\\"):
            absolute = ("\\\\?\\UNC\\" + absolute[2:]) if absolute.startswith("\\\\") else "\\\\?\\" + absolute
        return Path(absolute)
    return path


def create_execution(directory: Path, command: str, arguments: dict) -> Path:
    """Create a unique directory for one command invocation."""
    directory = long_path(directory)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    execution = directory / "executions" / command / f"{timestamp}-{uuid4().hex}"
    execution.mkdir(parents=True)
    (execution / "execution.json").write_text(
        json.dumps({"command": command, "arguments": arguments}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return execution


def copy_outputs(source: Path, destination: Path, names: list[str | Path]) -> None:
    """Copy named output files, preserving relative paths."""
    for name in names:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(f"Expected output file not found: {path}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(path, target)


def _json_default(value):
    if callable(value):
        target = value if hasattr(value, "__qualname__") else type(value)
        return f"{target.__module__}:{target.__qualname__}"
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def checkpoint_record(checkpoint, diagnostics, *, include_second_order=False, actual_data_passes=False):
    """Export checkpoint metrics without conflating gradient work with data passes."""
    record = asdict(checkpoint)
    for key in ("function_evaluations", "gradient_evaluations",
                "total_function_evaluations", "data_passes"):
        record.pop(key, None)
    if not include_second_order:
        for key in ("hessian_evaluations", "hessian_vector_products",
                    "hessian_triplet_work", "hvp_triplet_work"):
            record.pop(key, None)
    record["actual_training_data_passes"] = next(
        (values["training_data_passes"] for work, updates, values in diagnostics
         if work == checkpoint.gradient_work and updates == checkpoint.updates
         and "training_data_passes" in values),
        checkpoint.data_passes if actual_data_passes else
        (0.0 if checkpoint.updates == 0 and diagnostics else None),
    )
    return record


def salr_diagnostics(diagnostics):
    """Keep the per-update information needed for the adaptive-rate plot."""
    keys = ("learning_rate", "probe_performed", "probe_status",
            "probe_gradient_work", "sgd_gradient_work")
    output = []
    for work, updates, values in diagnostics:
        entry = {"gradient_work": work, "updates": updates}
        entry.update({key: values[key] for key in keys if key in values})
        if values.get("probe_performed"):
            entry["sharpness"] = values.get("sharpness")
            entry["median_sharpness"] = values.get("median_sharpness")
        output.append(entry)
    return output


def save_run(directory, method, seed, optimizer, result, settings):
    """Write one run's history and, when selected, parameter checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{method}-{seed}"
    second_order = (
        result.hessian_evaluations > 0 or result.hessian_vector_products > 0
        or any(getattr(getattr(optimizer, block, None), "__name__", None) == "newton"
               for block in ("p_optimizer", "qwb_optimizer"))
    )
    history = {
        "method": method,
        "seed": seed,
        "optimizer": f"{type(optimizer).__module__}:{type(optimizer).__qualname__}",
        "optimizer_settings": asdict(optimizer) if is_dataclass(optimizer) else None,
        "settings": settings,
        "checkpoints": [checkpoint_record(checkpoint, result.diagnostics, include_second_order=second_order,
                                          actual_data_passes=method.lower() in ("sgd", "sam"))
                        for checkpoint in result.checkpoints],
        "selected": checkpoint_record(result.selected, result.diagnostics, include_second_order=second_order,
                                       actual_data_passes=method.lower() in ("sgd", "sam"))
                    if result.selected is not None else None,
        "selected_checkpoint_index": result.checkpoints.index(result.selected)
                                     if result.selected is not None else None,
        "elapsed_seconds": result.elapsed_seconds,
        "training_seconds": result.training_seconds,
        "gradient_work": result.gradient_work,
        "stopping_reason": result.stopping_reason,
        "failure": result.failure or (
            "No valid checkpoint was selected"
            if result.selected is None or result.selected_params is None else None
        ),
        "success": result.failure is None and result.selected is not None
                   and result.selected_params is not None,
    }
    if result.block_history:
        history["block_history"] = result.block_history
    if result.completed_sweeps is not None:
        history["completed_sweeps"] = result.completed_sweeps
        history["accepted_block_updates"] = result.accepted_block_updates
    if method.lower() == "salr":
        history["diagnostics"] = salr_diagnostics(result.diagnostics)
        history["invalid_probes"] = sum(
            values.get("probe_performed", False)
            and values.get("probe_status") != "valid"
            for _, _, values in result.diagnostics
        )
    elif method.lower() == "sgd":
        history["diagnostics"] = [
            {"gradient_work": work, "updates": updates, **{
                key: values[key] for key in ("learning_rate", "full_gradient_norm",
                                             "rejected_steps", "loss_work")
                if key in values
            }}
            for work, updates, values in result.diagnostics
        ]
    if second_order:
        history.update({
            "hessian_evaluations": result.hessian_evaluations,
            "hessian_vector_products": result.hessian_vector_products,
            "hessian_triplet_work": result.hessian_triplet_work,
            "hvp_triplet_work": result.hvp_triplet_work,
        })
    if history["selected"] is not None:
        history["selected"]["generalization_gap"] = (
            result.selected.validation_loss - result.selected.train_loss
        )
    checkpoint_path = directory / f"{stem}.npz"
    if result.selected_params is None:
        checkpoint_path.unlink(missing_ok=True)
    else:
        np.savez_compressed(checkpoint_path, **vars(result.selected_params))
    (directory / f"{stem}.json").write_text(
        json.dumps(history, indent=2, allow_nan=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
