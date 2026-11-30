import argparse
import numpy as np
from pathlib import Path

from recommendation_system.data import load_data

from recommendation_system.model import (
    HybridMatrixFactorization,
)

from recommendation_system.ordinary_recommendation import (
    load_trained_parameters,
    load_product_titles,
)
from recommendation_system.persistence import save_text_report

RESULTS_DIR = Path("results")

def cold_candidates(data):

    candidates = np.asarray(
        data.catalogs["cold_validation"],
        dtype=int,
    )

    return candidates

def recommend_cold(
    model,
    params,
    data,
    user_id,
    top_k=10,
):

    # Get all cold-validation products
    candidates = cold_candidates(data)

    # Calculate cold-start scores
    scores = model.scores(
        params,
        user_id,
        candidates,
    )

    # Sort by decreasing score
    # Break ties by increasing product ID
    order = np.lexsort(
        (candidates, -scores)
    )

    # Select the top K products
    top_indices = order[:top_k]

    return (
        candidates[top_indices],
        scores[top_indices],
    )

def cold_score_components(
    model,
    params,
    user_id,
    product_id,
):

    if model.q_index[product_id] >= 0:
        raise ValueError(
            "Expected a cold-start product"
        )

    p_u = params.P[user_id]

    z_i = model.Z[product_id]

    text_score = float(
        p_u @ (params.W @ z_i)
    )

    return {
        "bias": 0.0,
        "interaction": 0.0,
        "text": text_score,
        "total": text_score,
    }

def cold_relevant_product_ranks(
    model,
    params,
    data,
    user_id,
    relevant,
):

    candidates = cold_candidates(data)

    scores = model.scores(
        params,
        user_id,
        candidates,
    )

    order = np.lexsort(
        (candidates, -scores)
    )

    ranked_products = candidates[order]

    ranks = {
        int(product_id): rank
        for rank, product_id in enumerate(
            ranked_products,
            start=1,
        )
    }

    for product_id in sorted(relevant):

        print(
            f"Relevant product {product_id}: "
            f"Rank {ranks.get(product_id, 'Not eligible')}"
            f" / {len(candidates)}"
        )

def main():

    # 1. Command-line arguments
    parser = argparse.ArgumentParser(
        description="Generate cold-start recommendations"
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
    validation_users = data.relevant.get(("cold", "validation"), {})
    if args.user is not None and not 0 <= args.user < data.n_users:
        parser.error(f"Customer ID must be between 0 and {data.n_users - 1}")
    users = range(data.n_users) if args.user is None else [args.user]

    # 5. Determine which solvers to use
    solvers = (
        ["gd", "armijo", "newton"]
        if args.solver == "all"
        else [args.solver]
    )
    models = [(solver, load_trained_parameters(solver)) for solver in solvers]

    with save_text_report(RESULTS_DIR, "cold_start_recommendation"):
        print_recommendations(data, titles, model, models, users, validation_users)


def print_recommendations(data, titles, model, models, users, validation_users):
    candidates = cold_candidates(data)
    for user_id in users:
        reviewed = data.reviewed.get(user_id, set())
        positives = data.positives.get(user_id, set())
        relevant = validation_users.get(user_id)

        print("\nCUSTOMER INFORMATION")
        print("=" * 70)
        print("Customer ID:", user_id)
        print("Reviewed products:", len(reviewed))
        print("Positive reviews:", len(positives))
        print("Cold candidates:", len(candidates))

        print("\nProducts liked during training:")
        for product_id in sorted(positives):
            print(product_id, titles[product_id])

        print("\nRelevant cold-validation products:")
        if relevant is None:
            print("Not available for this customer")
        else:
            for product_id in sorted(relevant):
                print(product_id, titles[product_id])

        for solver, params in models:
            product_ids, scores = recommend_cold(
                model=model,
                params=params,
                data=data,
                user_id=user_id,
                top_k=10,
            )

            print("\n" + "=" * 70)
            print(f"BCD-{solver.upper()} — COLD START")
            print("=" * 70)

            for rank, (product_id, score) in enumerate(
                zip(product_ids, scores), start=1,
            ):
                components = cold_score_components(model, params, user_id, product_id)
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
                cold_relevant_product_ranks(model, params, data, user_id, relevant)


if __name__ == "__main__":
    main()