"""Inventory or clean redundant fields in a user-confirmed completed result directory."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from .persistence import long_path


REMOVED_FIELDS = frozenset({
    "selected_gradient_evaluations", "gradient_evaluations",
    "selected_function_evaluations", "function_evaluations",
    "total_function_evaluations", "number_of_checkpoints", "objective",
    "gradient_equivalent_passes", "minimum_learning_rate",
    "maximum_learning_rate", "mean_learning_rate", "learning_rate_ratio",
    "invalid_probe_percentage", "sharpness_history_size", "batch_loss", "batch_size",
    "total_gradient_evaluations",
})
CSV_NAMES = {"all_runs.csv", "configuration_summary.csv", "checkpoints.csv"}
JSON_NAMES = {"all_runs.json", "result.json", "summary.json", "diagnostics.json"}
SALR_REDUNDANT_PLOTS = {
    "validation_recall.png", "train_loss.png", "validation_loss.png",
    "selected_gradient_work.png", "selected_elapsed_seconds.png",
}
REGULARIZATION_REDUNDANT_PLOTS = {
    "recall_heatmap.png", "validation_loss_heatmap.png", "objective_vs_work.png",
    "train_loss_vs_work.png", "validation_loss_vs_work.png",
    "validation_ndcg_vs_work.png", "validation_recall_vs_work.png",
    "penalty_vs_work.png", "ndcg_vs_time.png", "generalization_gap.png",
    "ndcg_vs_selected_work.png", "ndcg_vs_selected_time.png", "parameter_norms.png",
}


def _removed_field(key):
    return key in REMOVED_FIELDS or any(
        key == prefix + field for prefix in ("mean_", "std_") for field in REMOVED_FIELDS
    )


def _strip_json(value, location, removed):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            path = f"{location}.{key}"
            if _removed_field(key):
                removed.add(path)
            else:
                result[key] = _strip_json(child, path, removed)
        return result
    if isinstance(value, list):
        return [_strip_json(item, f"{location}[{i}]", removed) for i, item in enumerate(value)]
    return value


def _duplicate_stage_files(root):
    global_file = root / "all_runs.json"
    if not global_file.is_file() or not (root / "stages").is_dir():
        return set()
    global_rows = json.loads(global_file.read_text(encoding="utf-8"))
    indexed = {(row["configuration_id"], row["seed"]): row for row in global_rows}
    if len(indexed) != len(global_rows):
        return set()
    duplicates = set()
    for plan in (root / "stages").glob("*.json"):
        directory = root / plan.stem
        rows_file = directory / "all_runs.json"
        if not rows_file.is_file():
            continue
        rows = json.loads(rows_file.read_text(encoding="utf-8"))
        if not all(
            (row["configuration_id"], row["seed"]) in indexed and
            all(indexed[row["configuration_id"], row["seed"]].get(key) == value
                for key, value in row.items())
            for row in rows
        ):
            continue
        duplicates.add(rows_file)
        config_file = directory / "configurations.json"
        if config_file.is_file() and json.loads(config_file.read_text(encoding="utf-8")) == json.loads(
            plan.read_text(encoding="utf-8")
        ):
            duplicates.add(config_file)
        csv_file = directory / "all_runs.csv"
        if csv_file.is_file():
            with csv_file.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                csv_rows = list(reader)
                fields = reader.fieldnames or []
            if len(csv_rows) == len(rows) and all(
                csv_row == {key: "" if row.get(key) is None else str(row.get(key, ""))
                            for key in fields}
                for row, csv_row in zip(rows, csv_rows)
            ):
                duplicates.add(csv_file)
    return duplicates


def _duplicate_selected_models(root):
    best_file = root / "best_configuration.json"
    if not best_file.is_file():
        return set()
    best = json.loads(best_file.read_text(encoding="utf-8"))
    identifier = best.get("summary", {}).get("id")
    if not isinstance(identifier, str) or re.fullmatch(r"[0-9a-f]{20}", identifier) is None:
        return set()
    duplicates = set()
    for seed in (616, 617, 618):
        source = root / "histories" / identifier / str(seed) / "selected_parameters.npz"
        copy = root / "selected_models" / f"seed_{seed}.npz"
        if source.is_file() and copy.is_file() and not any(
            path.is_symlink() for path in (source, copy, *source.parents, *copy.parents)
        ):
            if hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(copy.read_bytes()).digest():
                duplicates.add(copy)
    return duplicates


def plan_cleanup(root: Path):
    """List exact changes, including every JSON path and CSV column."""
    root = long_path(root.resolve(strict=True))
    if not root.is_dir():
        raise ValueError(f"Expected a directory: {root}")
    if not any((root / name).is_file() for name in (
        "all_runs.json", "all_runs.csv", "search_configuration.json", "execution.json",
        "result.json", "selected_pair.json", "provisional_best_pair.json", "pair_summary.csv"
    )):
        raise ValueError("Choose one completed experiment directory, not a results root")
    regularization_analysis = any((root / name).is_file() for name in (
        "selected_pair.json", "provisional_best_pair.json", "pair_summary.csv"
    ))
    duplicate_files = _duplicate_stage_files(root) | _duplicate_selected_models(root)
    changes = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink() or any(
            parent.is_symlink() for parent in path.parents if parent != root.parent
        ):
            continue
        relative = path.relative_to(root)
        if path in duplicate_files:
            original = path.read_bytes()
            changes.append((relative, hashlib.sha256(original).hexdigest(), ["<file>"], None))
            continue
        is_report = path.name.startswith("training_report_") and path.suffix == ".txt"
        parts = relative.parts
        is_plot = (
            len(parts) == 3 and parts[0] in {
                "01_learning_rate", "02_probe_step_size", "03_probe_count", "04_probe_frequency"
            } and parts[1] == "plots" and path.name in SALR_REDUNDANT_PLOTS
        ) or (
            len(parts) == 2 and parts[0] == "plots"
            and path.name in {"mean_selected_work.png", "mean_selected_training_seconds.png"}
        ) or (
            regularization_analysis and len(parts) == 3 and parts[0] == "plots"
            and path.name in REGULARIZATION_REDUNDANT_PLOTS
        )
        is_json = path.name in JSON_NAMES or (
            path.name.startswith("salr-") and path.suffix == ".json"
        )
        if not (is_report or is_plot or is_json or path.name in CSV_NAMES):
            continue
        original = path.read_bytes()
        fields = []
        replacement = None
        if is_report:
            if any(path.parent.glob("salr-*.json")):
                changes.append((relative, hashlib.sha256(original).hexdigest(), ["<file>"], None))
            continue
        if is_plot:
            changes.append((relative, hashlib.sha256(original).hexdigest(), ["<file>"], None))
            continue
        if path.name in CSV_NAMES:
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                columns = reader.fieldnames or []
                fields = [name for name in columns if _removed_field(name)]
                if fields:
                    rows = list(reader)
                    kept = [name for name in columns if not _removed_field(name)]
                    buffer = io.StringIO(newline="")
                    writer = csv.DictWriter(buffer, fieldnames=kept, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
                    replacement = buffer.getvalue().encode("utf-8")
        elif is_json:
            document = json.loads(original.decode("utf-8"))
            removed = set()
            cleaned = _strip_json(document, "$", removed)
            fields = sorted(removed)
            if fields:
                replacement = (json.dumps(cleaned, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if fields:
            changes.append((relative, hashlib.sha256(original).hexdigest(), fields, replacement))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A single completed experiment directory.")
    parser.add_argument("--dry-run", action="store_true", help="List changes without writing (default).")
    parser.add_argument("--apply", action="store_true", help="Apply a previously reviewed cleanup.")
    parser.add_argument("--confirm-completed", action="store_true",
                        help="Confirm that no process is using this experiment directory.")
    parser.add_argument("--approve", help="Plan SHA-256 printed by a previous dry run.")
    args = parser.parse_args()
    if args.dry_run and args.apply:
        parser.error("--dry-run and --apply cannot be combined")
    if args.apply and (not args.confirm_completed or not args.approve):
        parser.error("--apply requires --confirm-completed and --approve PLAN_SHA256")
    root = long_path(args.directory.resolve(strict=True))
    changes = plan_cleanup(root)
    for relative, digest, fields, _ in changes:
        print(f"{relative} [{digest}]")
        for field in fields:
            print(f"  remove {field}")
    fingerprint = hashlib.sha256(json.dumps(
        [(str(path), digest, fields) for path, digest, fields, _ in changes],
        separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()
    print(f"Plan SHA-256: {fingerprint}")
    print(f"{len(changes)} file(s) would change." if not args.apply else f"Applying {len(changes)} change(s).")
    if args.apply:
        if args.approve != fingerprint:
            raise ValueError("The cleanup plan differs from the approved dry run")
        for relative, digest, _, _ in changes:
            path = root / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"File changed after planning: {path}")
        for relative, digest, _, replacement in changes:
            path = root / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"File changed after planning: {path}")
            if replacement is None:
                path.unlink()
            else:
                temporary = path.with_name(path.name + ".cleanup.tmp")
                with temporary.open("xb") as file:
                    file.write(replacement)
                temporary.replace(path)


if __name__ == "__main__":
    main()
