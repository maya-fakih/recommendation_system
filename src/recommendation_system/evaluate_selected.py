"""Evaluate explicitly selected models on ordinary and cold test catalogs."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .data import load_data
from .evaluation import description_similarity, evaluate, popularity, random_reference
from .model import HybridMatrixFactorization, Parameters
from .persistence import long_path


def evaluate_models(data, models, *, random_seed=616, random_repetitions=1000):
    """Evaluate saved models without training or selecting against test data."""
    model = HybridMatrixFactorization(data.Z, data.q_index)
    rows = []
    for method, seed, path in models:
        with np.load(long_path(path), allow_pickle=False) as arrays:
            params = Parameters(*(arrays[name] for name in ("P", "Q", "W", "b")))
        for task in ("ordinary", "cold"):
            for split in ("validation", "test"):
                metrics = evaluate(
                    data, task, split,
                    lambda user, ids: model.scores(params, user, ids),
                )
                rows.append({
                    "method": method, "seed": seed, "model_path": str(path),
                    "task": task, "split": split, "recall_at_10": metrics.recall_at_10,
                    "ndcg_at_10": metrics.ndcg_at_10, "n_users": metrics.n_users,
                })
    for split in ("validation", "test"):
        for method, task, metrics in (
            ("popularity", "ordinary", evaluate(data, "ordinary", split, popularity(data))),
            ("random", "ordinary", random_reference(
                data, split, seed=random_seed, repetitions=random_repetitions
            )),
            ("description_similarity", "cold", evaluate(
                data, "cold", split, description_similarity(data)
            )),
        ):
            rows.append({
                "method": method, "seed": random_seed if method == "random" else None,
                "model_path": None, "task": task, "split": split,
                "recall_at_10": metrics.recall_at_10, "ndcg_at_10": metrics.ndcg_at_10,
                "n_users": metrics.n_users,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=3, action="append", required=True,
                        metavar=("METHOD", "SEED", "PATH"),
                        help="Previously selected .npz model; repeat for each seed.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=616)
    parser.add_argument("--random-repetitions", type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    models = [(method, int(seed), Path(path)) for method, seed, path in args.model]
    for method in dict.fromkeys(method for method, _, _ in models):
        seeds = [seed for name, seed, _ in models if name == method]
        if sorted(seeds) != [616, 617, 618]:
            raise ValueError(f"{method} must have exactly the three required seeds")
        if method in {"popularity", "random", "description_similarity"}:
            raise ValueError(f"Reserved baseline name: {method}")
    if args.random_repetitions < 1:
        raise ValueError("Random repetitions must be positive")
    data = load_data(args.data, include_test=True)
    rows = evaluate_models(data, models, random_seed=args.random_seed,
                           random_repetitions=args.random_repetitions)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "evaluation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for method in dict.fromkeys(method for method, _, _ in models):
        for task in ("ordinary", "cold"):
            for split in ("validation", "test"):
                group = [r for r in rows if r["method"] == method and
                         r["task"] == task and r["split"] == split]
                summaries.append({
                    "method": method, "task": task, "split": split,
                    **{f"mean_{key}": mean(r[key] for r in group)
                       for key in ("recall_at_10", "ndcg_at_10")},
                    **{f"std_{key}": stdev(r[key] for r in group)
                       for key in ("recall_at_10", "ndcg_at_10")},
                })
    with (args.output / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Final evaluation saved to: {args.output}")


if __name__ == "__main__":
    main()
