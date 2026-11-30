import argparse
import csv
import numpy as np

from pathlib import Path

from recommendation_system.data import load_data

from recommendation_system.evaluation import (
    evaluate,
    popularity,
    top_ten,
    random_reference,
    description_similarity
)

from recommendation_system.ordinary_recommendation import (
    load_product_titles,
    ordinary_candidates,
)
from recommendation_system.persistence import save_text_report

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

def main():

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

    args = parser.parse_args()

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

if __name__ == "__main__":
    main()