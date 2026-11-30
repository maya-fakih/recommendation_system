"""Run the proposed Armijo search in two validation-selected stages."""

import argparse
import json
from pathlib import Path

from ..experiments import SEEDS
from ..persistence import copy_outputs, create_execution
from .analyze_results import main as analyze_main
from .search_space import PROPOSED_BCD_ARMIJO_GRID, grid_configurations
from .tune_bcd import _read_csv, main as tune_main, select_best, summarize
from .tune_regularization import FIXED_ARMIJO


def _stage_winner(output: Path, expected: list[dict]) -> dict:
    best = json.loads((output / "best_configuration.json").read_text(encoding="utf-8"))
    context = best["context_id"]
    rows = [
        row for row in _read_csv(output / "tuning_results.csv")
        if row["context_id"] == context and row["stage"] == "coarse" and row["solver"] == "armijo"
        and json.loads(row["hyperparameters"]) in expected
    ]
    summaries = summarize(rows)
    complete = [
        json.loads(row["hyperparameters"]) for row in summaries if row["mean_ndcg_at_10"] != ""
    ]
    missing = [parameters for parameters in expected if parameters not in complete]
    if missing:
        raise RuntimeError(
            f"Incomplete or failed seed groups for {missing}; inspect {output / 'tuning_results.csv'}"
        )
    winner = select_best(summaries, context, "coarse", "armijo")
    if winner is None:
        raise RuntimeError("No complete Armijo configuration available for selection")
    return {
        "context_id": context,
        "configuration_id": winner["configuration_id"],
        "hyperparameters": json.loads(winner["hyperparameters"]),
        "p_settings": json.loads(winner["p_settings"]),
        "qwb_settings": json.loads(winner["qwb_settings"]),
        "mean_ndcg_at_10": winner["mean_ndcg_at_10"],
        "std_ndcg_at_10": winner["std_ndcg_at_10"],
        "mean_validation_loss": winner["mean_validation_loss"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("results") / "bcd" / "regularization" / "lambda_f_0.0005_lambda_w_0.002",
    )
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
    execution = create_execution(args.output, "tune_armijo_progressive", vars(args))
    common = [
        "--solver", "armijo", "--stage", "coarse",
        "--data", str(args.data), "--output", str(args.output),
        "--lambda-f", "0.0005", "--lambda-w", "0.002",
        "--seeds", *(str(seed) for seed in args.seeds),
        "--max-full-gradients", str(args.max_full_gradients),
        "--max-sweeps", str(args.max_sweeps),
    ]
    if args.work_interval is not None:
        common.extend(["--work-interval", str(args.work_interval)])
    steps = [FIXED_ARMIJO["alpha_0"], *PROPOSED_BCD_ARMIJO_GRID["alpha_0"]]
    stages = [
        {
            "alpha_0": steps,
            "max_iterations": [FIXED_ARMIJO["max_iterations"]],
            "tolerance": [FIXED_ARMIJO["tolerance"]],
        },
    ]
    report = {"lambda_f": 0.0005, "lambda_w": 0.002, "seeds": args.seeds, "stages": []}
    for stage_name in ("step", "iterations_and_tolerance"):
        grid = stages[-1]
        command = list(common)
        for key, values in grid.items():
            command.extend(["--range", f"{key}={','.join(str(value) for value in values)}"])
        print(f"Starting {stage_name} stage: {grid}", flush=True)
        if tune_main(command) != 0:
            raise RuntimeError(f"No complete results for {stage_name}; see {args.output}")
        winner = _stage_winner(args.output, grid_configurations(grid))
        if report["stages"] and winner["context_id"] != report["stages"][0]["context_id"]:
            raise RuntimeError("Experiment context changed between stages")
        report["stages"].append({"stage": stage_name, "grid": grid, **winner})
        report_path = args.output / "progressive_armijo.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        copy_outputs(args.output, execution, ["progressive_armijo.json"])
        print(f"Selected {stage_name}: {winner['hyperparameters']}; "
              f"mean NDCG@10={winner['mean_ndcg_at_10']:.9f}", flush=True)
        analyze_main(["--output", str(args.output), "--context", winner["context_id"]])
        if stage_name == "step":
            stages.append({
                "alpha_0": [winner["hyperparameters"]["alpha_0"]],
                "max_iterations": PROPOSED_BCD_ARMIJO_GRID["max_iterations"],
                "tolerance": PROPOSED_BCD_ARMIJO_GRID["tolerance"],
            })
    print(f"Progressive summary: {args.output / 'progressive_armijo.json'}", flush=True)
    print(f"Execution results: {execution}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
