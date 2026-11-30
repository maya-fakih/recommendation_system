"""Plot recorded BCD tuning results without accessing test data."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import pandas as pd

from ..persistence import copy_outputs, create_execution


def _save(figure, axis, directory: Path, filename: str, title: str, xlabel: str, ylabel: str) -> None:
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(alpha=0.25)
    if axis.has_data():
        handles, _ = axis.get_legend_handles_labels()
        if handles and len(handles) <= 12:
            axis.legend(fontsize="small")
        figure.tight_layout()
        figure.savefig(directory / filename, dpi=150)
    else:
        print(f"Skipping {filename}: no observations")
    plt.close(figure)


def _sensitivity_rows(complete: pd.DataFrame, key: str) -> pd.DataFrame:
    sensitivity = complete[complete["stage"] == "sensitivity"]
    if sensitivity.empty:
        return complete
    selected = []
    for index, row in sensitivity.iterrows():
        prior = complete[
            (complete["context_id"] == row["context_id"])
            & (complete["solver"] == row["solver"])
            & (complete["stage"].isin(["refined", "coarse"]))
        ]
        if prior.empty:
            continue
        preferred = prior[prior["stage"] == "refined"]
        if preferred.empty:
            preferred = prior[prior["stage"] == "coarse"]
        anchor = preferred.sort_values(
            ["mean_ndcg_at_10", "mean_validation_loss"], ascending=[False, True],
        ).iloc[0]["parameters"]
        actual_key = (
            "learning_rate" if row["solver"] == "gd" else "alpha_0"
        ) if key == "step" else key
        if actual_key not in row["parameters"]:
            continue
        other_keys = (set(anchor) | set(row["parameters"])) - {actual_key}
        if all(anchor.get(name) == row["parameters"].get(name) for name in other_keys):
            selected.append(index)
    return complete.loc[selected]


def analyze(directory: Path, context_id: str | None = None,
            output_directory: Path | None = None) -> None:
    """Generate plots and a ranked table from persisted successful experiments."""
    results = pd.read_csv(directory / "tuning_results.csv")
    summaries = pd.read_csv(directory / "configuration_summary.csv")
    if context_id is None:
        best_path = directory / "best_configuration.json"
        if best_path.exists():
            context_id = json.loads(best_path.read_text(encoding="utf-8"))["context_id"]
        elif len(results["context_id"].unique()) == 1:
            context_id = results["context_id"].iloc[0]
        else:
            raise ValueError("Multiple experiment contexts; provide --context")
    results = results[results["context_id"] == context_id]
    summaries = summaries[summaries["context_id"] == context_id]
    if results.empty:
        raise ValueError(f"No results for context {context_id}")
    output = output_directory if output_directory is not None else directory
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    successful = results[results["status"] == "success"].drop_duplicates(
        ["configuration_id", "seed"]
    )
    complete = summaries.dropna(subset=["mean_ndcg_at_10"]).copy()
    complete["parameters"] = complete["hyperparameters"].map(json.loads)
    ranked = complete.sort_values(
        ["mean_ndcg_at_10", "mean_validation_loss"], ascending=[False, True],
    )
    ranked.drop(columns=["parameters"]).to_csv(output / "ranked_configurations.csv", index=False)
    if not ranked.empty:
        print(ranked[[
            "stage", "solver", "configuration_id", "mean_ndcg_at_10",
            "std_ndcg_at_10", "mean_validation_loss", "failure_rate",
        ]].to_string(index=False))

    histories = []
    for row in successful.itertuples(index=False):
        with Path(row.history_path).open(encoding="utf-8") as stream:
            histories.append((row, json.load(stream)))
    for filename, title, ylabel, metric in (
        ("training_objective.png", "Training objective", "Regularized training objective", "objective"),
        ("validation_ndcg.png", "Validation ranking", "Ordinary validation NDCG@10", "ndcg"),
        ("validation_loss.png", "Validation loss", "Validation pairwise loss", "validation_loss"),
    ):
        figure, axis = plt.subplots(figsize=(9, 5))
        for row, history in histories:
            checkpoints = history["checkpoints"]
            if not checkpoints:
                continue
            x = [point["gradient_work"] for point in checkpoints]
            if metric == "objective":
                y = [point["train_loss"] + point["penalty"] for point in checkpoints]
            elif metric == "ndcg":
                y = [point["validation"]["ndcg_at_10"] for point in checkpoints]
            else:
                y = [point[metric] for point in checkpoints]
            axis.plot(x, y, marker=".", label=f"{row.solver} {row.configuration_id[:6]} seed {row.seed}")
        _save(figure, axis, plots, filename, title, "Gradient work (triplets)", ylabel)

    for key, filename, title, logarithmic in (
        ("max_iterations", "inner_iterations_sensitivity.png", "Maximum inner iterations", False),
        ("step", "step_size_sensitivity.png", "Learning rate / Armijo initial step", True),
        ("tolerance", "tolerance_sensitivity.png", "Gradient tolerance", True),
        ("cg_tolerance", "cg_tolerance_sensitivity.png", "Newton-CG tolerance", True),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        plotted = _sensitivity_rows(complete, key)
        if not complete[complete["stage"] == "sensitivity"].empty:
            title = f"{title} (one factor at a time)"
        else:
            title = f"{title} (other settings vary)"
        for row in plotted.itertuples(index=False):
            parameter = row.parameters
            actual_key = ("learning_rate" if row.solver == "gd" else "alpha_0") if key == "step" else key
            if actual_key not in parameter:
                continue
            axis.errorbar(
                parameter[actual_key], row.mean_ndcg_at_10,
                yerr=row.std_ndcg_at_10 if pd.notna(row.std_ndcg_at_10) else None,
                fmt="o", capsize=3, label=f"{row.solver} {row.configuration_id[:6]}",
            )
        if logarithmic:
            axis.set_xscale("log")
        _save(figure, axis, plots, filename, title, title, "Mean validation NDCG@10 (seed SD)")

    figure, axis = plt.subplots(figsize=(8, 5))
    for row in complete.itertuples(index=False):
        axis.errorbar(
            row.mean_elapsed_seconds, row.mean_ndcg_at_10,
            yerr=row.std_ndcg_at_10 if pd.notna(row.std_ndcg_at_10) else None,
            fmt="o", capsize=3, label=f"{row.solver} {row.configuration_id[:6]}",
        )
    _save(figure, axis, plots, "time_vs_validation.png", "Runtime versus validation",
          "Mean elapsed time (seconds)", "Mean validation NDCG@10 (seed SD)")

    figure, axis = plt.subplots(figsize=(8, 5))
    for row in complete.itertuples(index=False):
        axis.errorbar(
            row.solver, row.mean_ndcg_at_10,
            yerr=row.std_ndcg_at_10 if pd.notna(row.std_ndcg_at_10) else None,
            fmt="o", capsize=3, label=row.configuration_id[:6],
        )
    _save(figure, axis, plots, "solver_comparison.png", "BCD solver comparison",
          "Inner solver", "Mean validation NDCG@10 (seed SD)")

    figure, axis = plt.subplots(figsize=(8, 5))
    for row in successful.itertuples(index=False):
        axis.scatter(row.accepted_block_updates, row.rejected_block_updates,
                     label=f"{row.solver} {row.configuration_id[:6]} seed {row.seed}")
    _save(figure, axis, plots, "block_acceptance.png", "Block update acceptance",
          "Accepted block updates", "Rejected block updates")

    figure, axis = plt.subplots(figsize=(8, 5))
    for row in successful.itertuples(index=False):
        limit = json.loads(row.hyperparameters)["max_iterations"]
        counts = [entry["inner_iterations"] for entry in json.loads(row.block_history)
                  if entry["inner_iterations"] is not None]
        if counts:
            axis.scatter([limit] * len(counts), counts,
                         label=f"{row.solver} {row.configuration_id[:6]} seed {row.seed}", alpha=0.6)
    _save(figure, axis, plots, "actual_inner_iterations.png", "Actual block iterations",
          "Configured maximum inner iterations", "Actual inner iterations")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results") / "bcd")
    parser.add_argument("--context", help="Experiment context ID; defaults to the current best context")
    args = parser.parse_args(argv)
    execution = create_execution(args.output, "analyze_results", vars(args))
    analyze(args.output, args.context, execution)
    files = [Path("ranked_configurations.csv")]
    files.extend(path.relative_to(execution) for path in (execution / "plots").glob("*.png"))
    copy_outputs(execution, args.output, files)
    print(f"Execution results: {execution}", flush=True)


if __name__ == "__main__":
    main()
