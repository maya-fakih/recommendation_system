"""Compare proposed regularization pairs with the previous Armijo winner fixed."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..experiments import SEEDS
from ..persistence import copy_outputs, create_execution
from .search_space import REGULARIZATION_GRID, grid_configurations
from .tune_bcd import _read_csv, _write_csv, main as tune_main, summarize


FIXED_ARMIJO = {"alpha_0": 0.25, "max_iterations": 3, "tolerance": 1e-5}
FIELDS = [
    "lambda_f", "lambda_w", "status", "failure", "context_id", "configuration_id",
    "successful_seeds", "expected_seeds", "mean_ndcg_at_10", "std_ndcg_at_10",
    "mean_validation_loss", "mean_training_objective", "mean_selected_gradient_work",
    "mean_gradient_work", "pair_directory",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results") / "bcd" / "regularization")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--max-full-gradients", type=int, default=200)
    parser.add_argument("--max-sweeps", type=int, default=200)
    parser.add_argument("--work-interval", type=int)
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if args.max_full_gradients < 1 or args.max_sweeps < 1:
        parser.error("Gradient and sweep limits must be positive")
    if args.work_interval is not None and args.work_interval < 1:
        parser.error("Checkpoint interval must be positive")

    args.output = args.output.resolve()
    args.data = args.data.resolve()
    execution = create_execution(args.output, "tune_regularization", vars(args))
    results = []
    for pair in grid_configurations(REGULARIZATION_GRID):
        pair_dir = args.output / f"lambda_f_{pair['lambda_f']}_lambda_w_{pair['lambda_w']}"
        command = [
            "--solver", "armijo", "--stage", "coarse",
            "--data", str(args.data), "--output", str(pair_dir),
            "--lambda-f", str(pair["lambda_f"]), "--lambda-w", str(pair["lambda_w"]),
            "--seeds", *(str(seed) for seed in args.seeds),
            "--max-full-gradients", str(args.max_full_gradients),
            "--max-sweeps", str(args.max_sweeps),
            "--range", "alpha_0=0.25", "--range", "max_iterations=3",
            "--range", "tolerance=1e-5",
        ]
        if args.work_interval is not None:
            command.extend(["--work-interval", str(args.work_interval)])
        print(f"Regularization pair: lambda_f={pair['lambda_f']}, lambda_w={pair['lambda_w']}", flush=True)
        exit_code = tune_main(command)
        row = {field: "" for field in FIELDS}
        row.update(**pair, status="failed", pair_directory=str(pair_dir))
        if exit_code == 0:
            best = json.loads((pair_dir / "best_configuration.json").read_text(encoding="utf-8"))
            matching = [
                item for item in _read_csv(pair_dir / "tuning_results.csv")
                if item["context_id"] == best["context_id"] and item["stage"] == "coarse"
                and item["solver"] == "armijo" and json.loads(item["hyperparameters"]) == FIXED_ARMIJO
            ]
            summaries = summarize(matching)
            if len(summaries) == 1 and summaries[0]["mean_ndcg_at_10"] != "":
                summary = summaries[0]
                row.update({field: summary[field] for field in (
                    "context_id", "configuration_id", "successful_seeds", "expected_seeds",
                    "mean_ndcg_at_10", "std_ndcg_at_10", "mean_validation_loss",
                    "mean_training_objective", "mean_gradient_work",
                )})
                row["mean_selected_gradient_work"] = float(np.mean([
                    float(item["selected_gradient_work"]) for item in matching
                ]))
                row["status"] = "success"
        if row["status"] == "failed":
            row["failure"] = f"Incomplete or failed seed group; inspect {pair_dir}"
            print(f"FAILED: {row['failure']}", flush=True)
        results.append(row)
        ranked = sorted(results, key=lambda item: (
            item["status"] == "success",
            float(item["mean_ndcg_at_10"]) if item["status"] == "success" else 0,
            -float(item["mean_validation_loss"]) if item["status"] == "success" else 0,
        ), reverse=True)
        _write_csv(args.output / "regularization_summary.csv", FIELDS, ranked)
        copy_outputs(args.output, execution, ["regularization_summary.csv"])

    print(f"Regularization summary: {args.output / 'regularization_summary.csv'}", flush=True)
    print(f"Execution results: {execution}", flush=True)
    return int(any(row["status"] != "success" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
