"""Ranking metrics, baselines, and evaluation of trained models."""
import argparse
import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .data import Dataset, load_data
from .model import HybridMatrixFactorization, Parameters
from .ordinary_recommendation import load_product_titles, ordinary_candidates, load_trained_parameters
from .persistence import long_path, save_text_report


Scorer = Callable[[int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class RankingMetrics:
    recall_at_10: float
    ndcg_at_10: float
    n_users: int


def top_ten(product_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Sort by decreasing score, breaking ties by increasing product ID."""
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite recommendation score")
    return product_ids[np.lexsort((product_ids, -scores))[:10]]


def evaluate(data: Dataset, task: str, split: str, score: Scorer) -> RankingMetrics:
    """Evaluate every supplied user against the entire eligible catalog."""
    relevant = data.relevant[task, split]
    catalog = data.catalogs["ordinary" if task == "ordinary" else f"cold_{split}"]
    discounts = 1 / np.log2(np.arange(2, 12))
    recall, ndcg = [], []
    for user, targets in relevant.items():
        # Remove training reviews from the eligible catalog before ranking.
        seen = data.reviewed.get(user, set())
        candidates = catalog[~np.isin(catalog, list(seen))]
        ranking = top_ten(candidates, score(user, candidates))
        hits = np.isin(ranking, list(targets))
        recall.append(hits.sum() / len(targets))
        # Normalize discounted hits by the best ranking possible for this user.
        ndcg.append(hits @ discounts[:len(hits)] / discounts[:min(10, len(targets))].sum())
    return RankingMetrics(float(np.mean(recall)), float(np.mean(ndcg)), len(relevant))


def popularity(data: Dataset) -> Scorer:
    """Score ordinary items by their number of positive training reviews."""
    counts = np.zeros(len(data.Z), dtype=float)
    for products in data.positives.values():
        counts[list(products)] += 1
    return lambda user, candidates: counts[candidates]


def description_similarity(data: Dataset) -> Scorer:
    """Score cold items by cosine similarity to each user's mean positive text vector."""
    normalized = {}
    for user, products in data.positives.items():
        profile = data.Z[sorted(products)].mean(axis=0)
        norm = np.linalg.norm(profile)
        if norm > 1e-12:
            normalized[user] = profile / norm
    unit_text = data.Z / np.linalg.norm(data.Z, axis=1, keepdims=True)

    def score(user, candidates):
        if user in normalized:
            return unit_text[candidates] @ normalized[user]
        return np.zeros(len(candidates))

    return score


def random_reference(data: Dataset, split: str, *, seed: int, repetitions: int) -> RankingMetrics:
    """Average uniformly shuffled ordinary rankings with a reported seed and repeat count."""
    if repetitions < 1:
        raise ValueError("Expected at least one repetition")
    rng = np.random.default_rng(seed)
    results = [
        evaluate(data, "ordinary", split, lambda user, ids: rng.permutation(len(ids)))
        for _ in range(repetitions)
    ]
    return RankingMetrics(
        float(np.mean([result.recall_at_10 for result in results])),
        float(np.mean([result.ndcg_at_10 for result in results])),
        results[0].n_users,
    )


RESULTS_DIR = Path("results")


def display_popular_products(data, titles, top_k=10):

    scorer = popularity(data)

    candidates = data.catalogs["ordinary"]

    scores = scorer(0, candidates)

    order = np.lexsort((candidates, -scores))

    print("\nMOST POPULAR ORDINARY PRODUCTS")
    print("=" * 70)

    for rank, index in enumerate(
        order[:top_k],
        start=1,
    ):

        product_id = candidates[index]

        print(f"\nRank: {rank}")
        print(f"Product ID: {product_id}")
        print(f"Title: {titles[product_id]}")
        print(f"Positive reviews: {int(scores[index])}")


def recommend_popularity(data, user_id):

    scorer = popularity(data)

    candidates = ordinary_candidates(
        data,
        user_id,
    )

    scores = scorer(user_id, candidates)

    recommended_ids = top_ten(
        candidates,
        scores,
    )

    recommended_scores = scorer(
        user_id,
        recommended_ids,
    )

    return recommended_ids, recommended_scores


def display_customer_recommendations(
    data,
    titles,
    user_id,
):

    relevant = data.relevant.get(("ordinary", "validation"), {}).get(user_id)

    product_ids, scores = recommend_popularity(
        data,
        user_id,
    )

    print("\nPOPULARITY RECOMMENDATIONS")
    print("=" * 70)

    print("Customer ID:", user_id)

    print("\nRelevant validation products:")

    if relevant is None:
        print("Not available for this customer")
    else:
        for product_id in sorted(relevant):
            print(product_id, titles[product_id])

    for rank, (product_id, score) in enumerate(
        zip(product_ids, scores),
        start=1,
    ):

        print(f"\nRank: {rank}")
        print(f"Product ID: {product_id}")
        print(f"Title: {titles[product_id]}")
        print(f"Positive reviews: {int(score)}")

        print(
            "Relevant:",
            "N/A" if relevant is None else "YES" if product_id in relevant else "NO",
        )

    print("\nRecommendation summary:")
    if relevant is None:
        print("Validation relevance not available for this customer")
    else:
        hits = set(product_ids) & relevant
        print("Relevant products retrieved:", len(hits))
        print("Total relevant products:", len(relevant))
        print("Retrieved IDs:", sorted(hits))
        print("Missed IDs:", sorted(relevant - hits))


def evaluate_popularity(data):

    scorer = popularity(data)

    metrics = evaluate(
        data=data,
        task="ordinary",
        split="validation",
        score=scorer,
    )

    return {
        "baseline": "popularity",
        "task": "ordinary",
        "split": "validation",
        "n_users": metrics.n_users,
        "recall_at_10": metrics.recall_at_10,
        "ndcg_at_10": metrics.ndcg_at_10,
    }


def save_results(results, filename):

    output_dir = Path("results/baselines")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / filename

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")


def evaluate_random(data, seed=616, repetitions=1000):

    metrics = random_reference(
        data=data,
        split="validation",
        seed=seed,
        repetitions=repetitions,
    )

    return {
        "baseline": "random",
        "task": "ordinary",
        "split": "validation",
        "n_users": metrics.n_users,
        "recall_at_10": metrics.recall_at_10,
        "ndcg_at_10": metrics.ndcg_at_10,
        "seed": seed,
        "repetitions": repetitions,
    }


def random_stability_analysis(data, seed=616):

    repetition_values = [100, 500, 1000]

    results = []

    print("\nRANDOM BASELINE STABILITY ANALYSIS")
    print("=" * 70)

    for repetitions in repetition_values:

        result = evaluate_random(
            data,
            seed=seed,
            repetitions=repetitions,
        )

        results.append(result)

        print(f"\nRepetitions: {repetitions}")
        print(f"Recall@10: {result['recall_at_10']:.6f}")
        print(f"NDCG@10: {result['ndcg_at_10']:.6f}")

    return results


def recommend_description(data, user_id):

    scorer = description_similarity(data)

    candidates = np.asarray(
        data.catalogs["cold_validation"],
        dtype=int,
    )

    scores = scorer(user_id, candidates)

    recommended_ids = top_ten(
        candidates,
        scores,
    )

    recommended_scores = scorer(
        user_id,
        recommended_ids,
    )

    return recommended_ids, recommended_scores


def display_description_recommendations(
    data,
    titles,
    user_id,
):

    positives = data.positives.get(
        user_id,
        set(),
    )

    relevant = data.relevant[
        ("cold", "validation")
    ].get(user_id, set())

    product_ids, scores = recommend_description(
        data,
        user_id,
    )

    print("\nDESCRIPTION SIMILARITY RECOMMENDATIONS")
    print("=" * 70)

    print("Customer ID:", user_id)
    print("Positive training reviews:", len(positives))
    print("Cold candidates:", len(data.catalogs["cold_validation"]))

    print("\nProducts liked during training:")

    for product_id in sorted(positives):

        print(product_id, titles[product_id])

    print("\nRelevant cold-validation products:")

    if relevant:

        for product_id in sorted(relevant):
            print(product_id, titles[product_id])

    else:

        print("Not available for this customer")

    for rank, (product_id, score) in enumerate(
        zip(product_ids, scores),
        start=1,
    ):

        print(f"\nRank: {rank}")
        print(f"Product ID: {product_id}")
        print(f"Title: {titles[product_id]}")
        print(f"Cosine similarity: {score:.6f}")

        relevance = (
            "YES" if product_id in relevant else "NO"
        ) if relevant else "N/A"

        print("Relevant:", relevance)

    print("\nRecommendation summary:")

    if relevant:

        hits = set(product_ids) & relevant

        print("Relevant products retrieved:", len(hits))
        print("Total relevant products:", len(relevant))
        print("Retrieved IDs:", sorted(hits))
        print("Missed IDs:", sorted(relevant - hits))

    else:

        print("Validation relevance not available")


def evaluate_description(data):

    scorer = description_similarity(data)

    metrics = evaluate(
        data=data,
        task="cold",
        split="validation",
        score=scorer,
    )

    return {
        "baseline": "description_similarity",
        "task": "cold",
        "split": "validation",
        "n_users": metrics.n_users,
        "recall_at_10": metrics.recall_at_10,
        "ndcg_at_10": metrics.ndcg_at_10,
    }


def baseline_main(argv=None):

    parser = argparse.ArgumentParser(
        description="Evaluate recommendation baselines"
    )

    parser.add_argument(
        "--baseline",
        choices=[
            "popularity",
            "random",
            "description",
            "all",
        ],
        default="all",
    )

    parser.add_argument(
        "--user",
        type=int,
        default=None,
        help="Customer ID (default: all customers)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=616,
    )

    args = parser.parse_args(argv)

    data = load_data("data")
    if args.user is not None and not 0 <= args.user < data.n_users:
        parser.error(f"Customer ID must be between 0 and {data.n_users - 1}")
    users = range(data.n_users) if args.user is None else [args.user]

    with save_text_report(RESULTS_DIR, "evaluate_baseline", label="Baseline report"):
        run_baselines(args, data, users)


def run_baselines(args, data, users):

    # Ordinary popularity baseline
    if args.baseline in ["popularity", "all"]:

        titles = load_product_titles()

        display_popular_products(data, titles)

        for user_id in users:
            display_customer_recommendations(
                data,
                titles,
                user_id,
            )

        result = evaluate_popularity(data)

        print("\nPOPULARITY BASELINE RESULTS")
        print("=" * 70)

        print("Evaluated customers:", result["n_users"])
        print(f"Recall@10: {result['recall_at_10']:.6f}")
        print(f"NDCG@10: {result['ndcg_at_10']:.6f}")

        save_results(
            [result],
            "popularity_validation.csv",
        )

    # Ordinary random baseline
    if args.baseline in ["random", "all"]:

        stability_results = random_stability_analysis(
            data,
            seed=args.seed,
        )

        result = stability_results[-1]

        print("\nRANDOM BASELINE RESULTS")
        print("=" * 70)

        print("Evaluated customers:", result["n_users"])
        print("Seed:", result["seed"])
        print("Repetitions:", result["repetitions"])
        print(f"Recall@10: {result['recall_at_10']:.6f}")
        print(f"NDCG@10: {result['ndcg_at_10']:.6f}")

        save_results(
            [result],
            "random_validation.csv",
        )

        save_results(
            stability_results,
            "random_stability.csv",
        )

    # Cold-start description similarity baseline
    if args.baseline in ["description", "all"]:

        titles = load_product_titles()

        for user_id in users:
            display_description_recommendations(
                data,
                titles,
                user_id,
            )

        # Evaluate all eligible customers
        result = evaluate_description(data)

        print("\nDESCRIPTION SIMILARITY BASELINE RESULTS")
        print("=" * 70)

        print("Evaluated customers:", result["n_users"])

        print(
            f"Recall@10: {result['recall_at_10']:.6f}"
        )

        print(
            f"NDCG@10: {result['ndcg_at_10']:.6f}"
        )

        save_results(
            [result],
            "description_validation.csv",
        )


def evaluate_bcd(solver, model, data):

    # Load the selected trained parameters
    params = load_trained_parameters(solver)

    # Define the scoring function
    def score(user_id, product_ids):

        return model.scores(
            params,
            user_id,
            product_ids,
        )

    # Ordinary validation
    ordinary_metrics = evaluate(
        data=data,
        task="ordinary",
        split="validation",
        score=score,
    )

    # Cold-start validation
    cold_metrics = evaluate(
        data=data,
        task="cold",
        split="validation",
        score=score,
    )

    return {
        "solver": solver,

        "ordinary_users":
            ordinary_metrics.n_users,

        "ordinary_recall":
            ordinary_metrics.recall_at_10,

        "ordinary_ndcg":
            ordinary_metrics.ndcg_at_10,

        "cold_users":
            cold_metrics.n_users,

        "cold_recall":
            cold_metrics.recall_at_10,

        "cold_ndcg":
            cold_metrics.ndcg_at_10,
    }


def print_results(results):

    print("\n" + "=" * 100)
    print("BCD VALIDATION PERFORMANCE")
    print("=" * 100)

    print(
        f"{'Solver':<15}"
        f"{'Ord. Recall':>15}"
        f"{'Ord. NDCG':>15}"
        f"{'Cold Recall':>15}"
        f"{'Cold NDCG':>15}"
    )

    print("-" * 75)

    for result in results:

        print(
            f"{result['solver'].upper():<15}"
            f"{result['ordinary_recall']:>15.6f}"
            f"{result['ordinary_ndcg']:>15.6f}"
            f"{result['cold_recall']:>15.6f}"
            f"{result['cold_ndcg']:>15.6f}"
        )

    print("\nNumber of evaluated customers:")

    print(
        "Ordinary:",
        results[0]["ordinary_users"]
    )

    print(
        "Cold:",
        results[0]["cold_users"]
    )


def save_bcd_results(results):

    output_dir = Path("results/bcd_demo")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "validation_metrics.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")


def bcd_evaluation_main(argv=None):

    parser = argparse.ArgumentParser(
        description="Evaluate trained BCD models"
    )

    parser.add_argument(
        "--solver",
        choices=["gd", "armijo", "newton", "all"],
        default="all",
    )

    args = parser.parse_args(argv)

    # 1. Load the dataset
    data = load_data("data")

    # 2. Construct the model
    model = HybridMatrixFactorization(
        Z=data.Z,
        q_index=data.q_index,
    )

    # 3. Select solvers
    solvers = (
        ["gd", "armijo", "newton"]
        if args.solver == "all"
        else [args.solver]
    )

    results = []

    # 4. Evaluate each trained model
    for solver in solvers:

        print(f"Evaluating BCD-{solver.upper()}...")

        result = evaluate_bcd(
            solver=solver,
            model=model,
            data=data,
        )

        results.append(result)

    # 5. Display results
    print_results(results)

    # 6. Save results
    save_bcd_results(results)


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


def selected_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=3, action="append", required=True,
                        metavar=("METHOD", "SEED", "PATH"),
                        help="Previously selected .npz model; repeat for each seed.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=616)
    parser.add_argument("--random-repetitions", type=int, default=1000)
    args = parser.parse_args(argv)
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



def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate baselines, BCD, or selected models.", add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--mode", choices=("baseline", "bcd", "selected"))
    args, remaining = parser.parse_known_args(argv)
    actions = {"baseline": baseline_main, "bcd": bcd_evaluation_main, "selected": selected_main}
    if args.help:
        if args.mode:
            return actions[args.mode](["--help"])
        parser.print_help()
        return 0
    if args.mode is None:
        parser.error("--mode is required")
    return actions[args.mode](remaining)


if __name__ == "__main__":
    raise SystemExit(main())
