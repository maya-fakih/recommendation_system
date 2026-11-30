import argparse
import csv
import numpy as np
from pathlib import Path

from recommendation_system.data import load_data
from recommendation_system.model import (
    HybridMatrixFactorization,
    Parameters,
)
from recommendation_system.persistence import save_text_report

RESULTS_DIR = Path("results")


def load_trained_parameters(solver):

    directory = Path("results/bcd_demo") / solver
    legacy = directory / "trained_parameters.npz"
    executions = directory / "executions" / "train_bcd"
    candidates = [
        path for path in executions.glob("*/bcd-616.npz")
        if path.with_suffix(".json").is_file()
    ]
    if legacy.is_file():
        candidates.append(legacy)
    if not candidates:
        raise FileNotFoundError(f"No trained BCD model found in {directory}")
    path = max(candidates, key=lambda candidate: candidate.stat().st_mtime_ns)

    with np.load(path) as saved:
        return Parameters(
            P=saved["P"],
            Q=saved["Q"],
            W=saved["W"],
            b=saved["b"],
        )

def load_product_titles():

    titles = {}

    with open(
        "data/products.csv",
        encoding="utf-8",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            product_id = int(row["product_id"])
            titles[product_id] = row["title"]

    return titles

def ordinary_candidates(data, user_id):

    ordinary_products = data.catalogs["ordinary"]

    reviewed_products = data.reviewed.get(
        user_id, set()
    )

    candidates = np.array(
        [
            product_id
            for product_id in ordinary_products
            if product_id not in reviewed_products
        ],
        dtype=int,
    )

    return candidates

def relevant_product_ranks(
    model, params, data, user_id, relevant
):

    candidates = ordinary_candidates(data, user_id)

    scores = model.scores(
        params, user_id, candidates
    )

    order = np.lexsort((candidates, -scores))

    ranked_products = candidates[order]

    ranks = {
        int(product_id): rank
        for rank, product_id in enumerate(
            ranked_products, start=1
        )
    }

    for product_id in sorted(relevant):
        print(
            f"Relevant product {product_id}: "
            f"Rank {ranks.get(product_id, 'Not eligible')}"
            f" / {len(candidates)}"
        )

def recommend_ordinary(
    model,
    params,
    data,
    user_id,
    top_k=10,
):

    # Get all eligible ordinary products
    candidates = ordinary_candidates(
        data, user_id
    )

    # Calculate recommendation scores
    scores = model.scores(
        params,
        user_id,
        candidates,
    )

    # Sort by decreasing score.
    # Break ties by increasing product ID.
    order = np.lexsort(
        (candidates, -scores)
    )

    # Select the top K products
    top_indices = order[:top_k]

    return (
        candidates[top_indices],
        scores[top_indices],
    )

def score_components(model, params, user_id, product_id):

    p_u = params.P[user_id]

    q_row = model.q_index[product_id]

    if q_row < 0:
        raise ValueError(
            "Expected an ordinary product"
        )

    q_i = params.Q[q_row]
    z_i = model.Z[product_id]
    b_i = params.b[q_row]

    bias_score = float(b_i)

    interaction_score = float(p_u @ q_i)

    text_score = float(
        p_u @ (params.W @ z_i)
    )

    total_score = (
        bias_score
        + interaction_score
        + text_score
    )

    return {
        "bias": bias_score,
        "interaction": interaction_score,
        "text": text_score,
        "total": total_score,
    }

def main():

    # 1. Command-line arguments
    parser = argparse.ArgumentParser(
        description="Generate ordinary recommendations"
    )

    parser.add_argument(
        "--solver",
        choices=["gd", "armijo", "newton", "all"],
        default="all",
    )

    parser.add_argument(
        "--user",
        type=int,
        default=None,
        help="Customer ID (default: all customers)",
    )

    args = parser.parse_args()

    # 2. Load data
    data = load_data("data")
    titles = load_product_titles()

    # 3. Construct the scoring model
    model = HybridMatrixFactorization(
        Z=data.Z,
        q_index=data.q_index,
    )

    # 4. Select customers
    validation_users = data.relevant.get(("ordinary", "validation"), {})

    if args.user is not None and not 0 <= args.user < data.n_users:
        parser.error(f"Customer ID must be between 0 and {data.n_users - 1}")
    users = range(data.n_users) if args.user is None else [args.user]

    # 5. Determine which models to use
    solvers = (
        ["gd", "armijo", "newton"]
        if args.solver == "all"
        else [args.solver]
    )
    models = [(solver, load_trained_parameters(solver)) for solver in solvers]

    with save_text_report(RESULTS_DIR, "ordinary_recommendation"):
        print_recommendations(data, titles, model, models, users, validation_users)


def print_recommendations(data, titles, model, models, users, validation_users):
    for user_id in users:
        reviewed = data.reviewed.get(user_id, set())
        positives = data.positives.get(user_id, set())
        relevant = validation_users.get(user_id)
        candidates = ordinary_candidates(data, user_id)

        print("\nCUSTOMER INFORMATION")
        print("=" * 70)
        print("Customer ID:", user_id)
        print("Reviewed products:", len(reviewed))
        print("Positive reviews:", len(positives))
        print("Eligible candidates:", len(candidates))

        print("\nProducts liked during training:")
        for product_id in sorted(positives):
            print(product_id, titles[product_id])

        print("\nRelevant validation products:")
        if relevant is None:
            print("Not available for this customer")
        else:
            for product_id in sorted(relevant):
                print(product_id, titles[product_id])

        for solver, params in models:
            product_ids, scores = recommend_ordinary(
                model=model,
                params=params,
                data=data,
                user_id=user_id,
                top_k=10,
            )

            print("\n" + "=" * 70)
            print(f"BCD-{solver.upper()}")
            print("=" * 70)

            for rank, (product_id, score) in enumerate(
                zip(product_ids, scores),
                start=1,
            ):
                components = score_components(model, params, user_id, product_id)

                print(f"\nRank: {rank}")
                print(f"Product ID: {product_id}")
                print(f"Title: {titles[product_id]}")
                print(f"Score: {score:.6f}")
                print(
                    "Relevant:",
                    "N/A" if relevant is None else "YES" if product_id in relevant else "NO"
                )
                print(f"Bias: {components['bias']:.6f}")
                print(f"Interaction: {components['interaction']:.6f}")
                print(f"Text: {components['text']:.6f}")

            print("\nRecommendation summary:")
            if relevant is None:
                print("Validation relevance not available for this customer")
            else:
                hits = set(product_ids) & relevant
                print("Relevant products retrieved:", len(hits))
                print("Total relevant products:", len(relevant))
                print("Retrieved IDs:", sorted(hits))
                print("Missed IDs:", sorted(relevant - hits))

                relevant_product_ranks(model, params, data, user_id, relevant)


if __name__ == "__main__":
    main()