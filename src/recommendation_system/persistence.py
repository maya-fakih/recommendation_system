"""Persist experiment histories and selected parameters."""

from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from shutil import copy2
import sys
from uuid import uuid4

import numpy as np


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


def create_execution(directory: Path, command: str, arguments: dict) -> Path:
    """Create a unique directory for one command invocation."""
    if os.name == "nt":
        absolute = str(directory.resolve())
        if not absolute.startswith("\\\\?\\"):
            absolute = ("\\\\?\\UNC\\" + absolute[2:]) if absolute.startswith("\\\\") else "\\\\?\\" + absolute
        directory = Path(absolute)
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


def save_run(directory, method, seed, optimizer, result, settings):
    """Write one run's history and, when selected, parameter checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{method}-{seed}"
    history = {
        "method": method,
        "seed": seed,
        "optimizer": f"{type(optimizer).__module__}:{type(optimizer).__qualname__}",
        "optimizer_settings": asdict(optimizer) if is_dataclass(optimizer) else None,
        "settings": settings,
        "checkpoints": [asdict(checkpoint) for checkpoint in result.checkpoints],
        "selected": asdict(result.selected) if result.selected is not None else None,
        "elapsed_seconds": result.elapsed_seconds,
        "training_seconds": result.training_seconds,
        "gradient_work": result.gradient_work,
        "gradient_evaluations": result.gradient_evaluations,
        "total_function_evaluations": result.total_function_evaluations,
        "block_history": result.block_history,
        "stopping_reason": result.stopping_reason,
        "data_passes": result.data_passes,
        "completed_sweeps": result.completed_sweeps,
        "accepted_block_updates": result.accepted_block_updates,
        "function_evaluations": result.function_evaluations,
        "hessian_evaluations": result.hessian_evaluations,
        "hessian_vector_products": result.hessian_vector_products,
        "hessian_triplet_work": result.hessian_triplet_work,
        "hvp_triplet_work": result.hvp_triplet_work,
        "diagnostics": [
            {"gradient_work": work, "updates": updates, "values": values}
            for work, updates, values in result.diagnostics
        ],
        "failure": result.failure,
    }
    checkpoint_path = directory / f"{stem}.npz"
    if result.selected_params is None:
        checkpoint_path.unlink(missing_ok=True)
    else:
        np.savez_compressed(checkpoint_path, **vars(result.selected_params))
    (directory / f"{stem}.json").write_text(
        json.dumps(history, indent=2, allow_nan=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
