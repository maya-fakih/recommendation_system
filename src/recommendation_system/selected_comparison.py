"""Plot explicitly selected run histories using common comparison axes."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from .persistence import long_path


def load_selected_history(path: Path):
    """Read both current and historical SALR JSON or BCD checkpoint CSV."""
    path = long_path(path)
    if path.suffix.lower() == ".json":
        history = json.loads(path.read_text(encoding="utf-8"))
        checkpoints = history["checkpoints"]
        selected = history["selected"]
        diagnostics = [
            {**entry.get("values", {}), **{k: v for k, v in entry.items() if k != "values"}}
            for entry in history.get("diagnostics", [])
        ]
    else:
        with path.open(newline="", encoding="utf-8") as file:
            checkpoints = list(csv.DictReader(file))
        result = json.loads((path.parent / "result.json").read_text(encoding="utf-8"))
        if not result["success"]:
            raise ValueError(f"Run is not successful: {path}")
        work = int(result["selected_work"])
        selected = next(row for row in checkpoints if int(row["gradient_work"]) == work)
        diagnostics = []
    if selected is None or not checkpoints:
        raise ValueError(f"Run has no selected checkpoint: {path}")

    def convert(checkpoint):
        validation = checkpoint.get("validation", {})
        return {
            "gradient_work": int(checkpoint["gradient_work"]),
            "elapsed_seconds": float(checkpoint["elapsed_seconds"]),
            "train_loss": float(checkpoint["train_loss"]),
            "validation_loss": float(checkpoint["validation_loss"]),
            "ndcg": float(validation.get(
                "ndcg_at_10", checkpoint.get("validation_ndcg", checkpoint.get("ndcg_at_10"))
            )),
        }

    return [convert(cp) for cp in checkpoints], convert(selected), diagnostics


def generate_plots(histories, output_directory: Path):
    """Plot all selected runs together; never write into an occupied directory."""
    if not histories:
        raise ValueError("At least one selected history is required")
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    for metric, x, name, ylabel, xlabel in (
        ("train_loss", "gradient_work", "training_loss_vs_work.png", "Training loss", "Triplet-gradient work"),
        ("validation_loss", "gradient_work", "validation_loss_vs_work.png", "Validation loss", "Triplet-gradient work"),
        ("ndcg", "gradient_work", "ndcg_vs_work.png", "Validation NDCG@10", "Triplet-gradient work"),
        ("ndcg", "elapsed_seconds", "ndcg_vs_elapsed.png", "Validation NDCG@10", "Elapsed wall-clock seconds"),
    ):
        fig, ax = plt.subplots()
        for label, (checkpoints, selected, _) in histories:
            line, = ax.plot([cp[x] for cp in checkpoints], [cp[metric] for cp in checkpoints], label=label)
            ax.scatter(selected[x], selected[metric], color=line.get_color(), marker="o", zorder=3)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_directory / name, dpi=180)
        plt.close(fig)

    salr_runs = [(label, diagnostics) for label, (_, _, diagnostics) in histories if diagnostics]
    if salr_runs:
        fig, ax = plt.subplots()
        for label, diagnostics in salr_runs:
            line, = ax.plot([d["gradient_work"] for d in diagnostics],
                            [d["learning_rate"] for d in diagnostics], label=label)
            for valid, marker in ((True, "o"), (False, "x")):
                probes = [d for d in diagnostics if d["probe_performed"]
                          and (d["probe_status"] == "valid") == valid]
                if probes:
                    ax.scatter([d["gradient_work"] for d in probes],
                               [d["learning_rate"] for d in probes],
                               color=line.get_color(), marker=marker,
                               label=f"{label}: {'valid' if valid else 'invalid'} probe")
        ax.set(xlabel="Triplet-gradient work", ylabel="Applied learning rate")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_directory / "salr_learning_rate.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", nargs=2, action="append", metavar=("LABEL", "PATH"),
                        required=True, help="Selected SALR JSON or BCD checkpoints.csv; repeat per seed.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    histories = [(label, load_selected_history(Path(path))) for label, path in args.history]
    generate_plots(histories, args.output)


if __name__ == "__main__":
    main()
