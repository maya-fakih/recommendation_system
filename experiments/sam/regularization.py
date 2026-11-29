"""Screen SAM regularization on ordinary validation, saving local run histories."""
import argparse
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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2.0)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--seeds", nargs="+", type=int, default=[616, 617, 618])
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path, default=Path("local_results/sam/regularization"))
    args = parser.parse_args()
    if args.epochs < 1 or args.radius <= 0 or args.lr <= 0:
        parser.error("Expected positive epochs, learning rate and radius")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")

    data = load_data(args.data)
    model = HybridMatrixFactorization(data.Z, data.q_index)
    pairs = [(1e-4, 1e-4), (1e-3, 1e-3), (1e-2, 1e-2),
             (1e-3, 1e-4), (1e-4, 1e-3)]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists() or any(output.glob("sam-lf-*")):
        parser.error("Output contains earlier runs; choose a new --output directory")
    batch_size = 256
    work_budget = 2 * args.epochs * len(data.train_triplets)
    work_interval = 2 * len(data.train_triplets)
    summary = []
    for lambda_f, lambda_w in pairs:
        objective = PairwiseObjective(model, lambda_f=lambda_f, lambda_w=lambda_w)
        name = f"sam-lf-{lambda_f:g}-lw-{lambda_w:g}"
        records = []
        for seed in args.seeds:
            print(f"Running {name}, seed={seed}", flush=True)
            optimizer = SAM(learning_rate=args.lr, radius=args.radius,
                            epochs=args.epochs, batch_size=batch_size,
                            max_gradient_work=work_budget)
            result = run(optimizer, objective, data, seed=seed, work_interval=work_interval)
            save_run(output / name, name, seed, optimizer, result,
                     {"lambda_f": lambda_f, "lambda_w": lambda_w,
                      "work_interval": work_interval})
            if result.failure or result.selected is None:
                print(f"FAILED: {result.failure or 'no eligible checkpoint'}", flush=True)
                continue
            best = result.selected
            last = result.checkpoints[-1]
            record = {
                "seed": seed,
                "last_checkpoint_train_loss": last.train_loss,
                "selected_train_loss": best.train_loss,
                "validation_loss": best.validation_loss,
                "objective": best.train_loss + best.penalty,
                "recall_at_10": best.validation.recall_at_10,
                "ndcg_at_10": best.validation.ndcg_at_10,
                "gradient_work": result.gradient_work,
                "elapsed_seconds": result.elapsed_seconds,
            }
            records.append(record)
            print(json.dumps(record, indent=2), flush=True)
        entry = {"lambda_f": lambda_f, "lambda_w": lambda_w,
                 "completed_runs": len(records), "runs": records}
        if len(records) == len(args.seeds):
            for key in records[0]:
                if key != "seed":
                    values = [record[key] for record in records]
                    entry[f"mean_{key}"] = float(np.mean(values))
                    entry[f"std_{key}"] = float(np.std(values))
        summary.append(entry)
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    complete = [row for row in summary if row["completed_runs"] == len(args.seeds)]
    complete.sort(key=lambda row: (-row["mean_ndcg_at_10"], row["mean_validation_loss"]))
    print("FINAL RANKING", flush=True)
    print(json.dumps(complete, indent=2), flush=True)
    return int(len(complete) != len(pairs))


if __name__ == "__main__":
    raise SystemExit(main())
