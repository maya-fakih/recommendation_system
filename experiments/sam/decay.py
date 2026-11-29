"""Compare delayed exponential SAM learning-rate schedules on ordinary validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from recommendation_system.data import load_data
from recommendation_system.model import HybridMatrixFactorization
from recommendation_system.objective import PairwiseObjective
from recommendation_system.experiments import run
from recommendation_system.sam import SAM
from evaluate_training import save_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path, default=Path("local_results/sam/decay"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[616, 617, 618])
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected positive epoch count and distinct seeds")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    objective = PairwiseObjective(HybridMatrixFactorization(data.Z, data.q_index),
                                  lambda_f=1e-4, lambda_w=1e-4)
    interval = 2 * len(data.train_triplets)
    schedules = [(0, 1.0)] + [(start, factor) for start in (40, 50)
                               for factor in (0.99, 0.98, 0.95)]
    records = []
    for start, factor in schedules:
        name = "control" if factor == 1 else f"start-{start}-gamma-{factor:g}"
        for seed in args.seeds:
            print(f"{name} seed={seed}", flush=True)
            opt = SAM(learning_rate=2.0, radius=1.0, epochs=args.epochs,
                      batch_size=256, max_gradient_work=interval * args.epochs,
                      decay_start_epoch=start, decay_factor=factor)
            result = run(opt, objective, data, seed=seed, work_interval=interval)
            save_run(args.output / name, name, seed, opt, result,
                     {"lambda_f": 1e-4, "lambda_w": 1e-4, "work_interval": interval})
            if result.failure or result.selected is None:
                raise RuntimeError(result.failure or "No selected checkpoint")
            best = result.selected
            last = result.checkpoints[-1]
            row = dict(schedule=name, seed=seed, decay_start_epoch=start,
                       decay_factor=factor, selected_epoch=best.data_passes,
                       selected_gradient_work=best.gradient_work,
                       selected_elapsed_seconds=best.elapsed_seconds,
                       train_loss=best.train_loss, validation_loss=best.validation_loss,
                       gap=best.validation_loss-best.train_loss, penalty=best.penalty,
                       recall=best.validation.recall_at_10, ndcg=best.validation.ndcg_at_10,
                       final_train_loss=last.train_loss, final_validation_loss=last.validation_loss,
                       final_ndcg=last.validation.ndcg_at_10,
                       total_gradient_work=result.gradient_work,
                       elapsed_seconds=result.elapsed_seconds)
            records.append(row)
            print(json.dumps(row), flush=True)
            with (args.output / "runs.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(records)
    summary = []
    for name in dict.fromkeys(r["schedule"] for r in records):
        group = [r for r in records if r["schedule"] == name]
        row = dict(schedule=name, runs=len(group))
        for key in group[0]:
            if key in ("schedule", "seed", "decay_start_epoch", "decay_factor"):
                continue
            values = [r[key] for r in group]
            row[key + "_mean"] = float(np.mean(values))
            row[key + "_sd"] = float(np.std(values, ddof=1)) if len(values)>1 else None
        summary.append(row)
    summary.sort(key=lambda r: (-r["ndcg_mean"], r["validation_loss_mean"]))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("FINAL RANKING", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
