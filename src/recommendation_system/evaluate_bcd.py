import argparse
import csv

from pathlib import Path

from recommendation_system.data import load_data

from recommendation_system.model import (
    HybridMatrixFactorization,
)

from recommendation_system.evaluation import (
    evaluate,
)

from recommendation_system.ordinary_recommendation import (
    load_trained_parameters,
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

def save_results(results):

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

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate trained BCD models"
    )

    parser.add_argument(
        "--solver",
        choices=["gd", "armijo", "newton", "all"],
        default="all",
    )

    args = parser.parse_args()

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
    save_results(results)


if __name__ == "__main__":
    main()