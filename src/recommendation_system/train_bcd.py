import argparse
import numpy as np
from pathlib import Path

from recommendation_system.data import load_data
from recommendation_system.model import HybridMatrixFactorization
from recommendation_system.objective import PairwiseObjective
from recommendation_system.experiments import run

from recommendation_system.optimizers.BCD.block_coordinate_descent import (
    BlockCoordinateDescent,
    gradient_descent_optimizer,
    armijo_gradient_descent_optimizer,
)

from recommendation_system.optimizers.newton import newton


# 1. Configure BCD according to the selected inner solver
def configure_bcd(solver):

    if solver == "gd":

        inner_optimizer = gradient_descent_optimizer

        p_settings = {
            "learning_rate": 10.0,
            "tolerance": 1e-5,
            "max_iterations": 3,
        }

        qwb_settings = p_settings.copy()

    elif solver == "armijo":

        inner_optimizer = armijo_gradient_descent_optimizer

        p_settings = {
            "alpha_0": 100.0,
            "c": 1e-4,
            "beta": 0.5,
            "tolerance": 1e-5,
            "max_iterations": 3,
        }

        qwb_settings = p_settings.copy()

    elif solver == "newton":

        inner_optimizer = newton

        p_settings = {
            "alpha_0": 1.0,
            "c": 1e-4,
            "beta": 0.5,
            "tolerance": 1e-5,
            "max_iterations": 3,
        }

        qwb_settings = {
            **p_settings,
            "cg_tolerance": 1e-3,
            "max_cg_iterations": 50,
        }

    else:
        raise ValueError(f"Unknown solver: {solver}")

    return BlockCoordinateDescent(
        p_optimizer=inner_optimizer,
        qwb_optimizer=inner_optimizer,
        max_sweeps=20,
        p_optimizer_settings=p_settings,
        qwb_optimizer_settings=qwb_settings,
    )


# 2. Train one BCD model
def train_bcd(solver, data, seed=616):

    print("\n" + "=" * 60)
    print(f"Training BCD-{solver.upper()}")
    print("=" * 60)

    # Construct the model
    model = HybridMatrixFactorization(
        Z=data.Z,
        q_index=data.q_index,
    )

    # Define the objective
    objective = PairwiseObjective(
        model=model,
        lambda_f=0.001,
        lambda_w=0.001,
    )

    # Configure the selected optimizer
    optimizer = configure_bcd(solver)

    print("P block settings:", optimizer.p_optimizer_settings)
    print("QWB block settings:", optimizer.qwb_optimizer_settings)

    # Train the model
    result = run(
        optimizer=optimizer,
        objective=objective,
        data=data,
        seed=seed,
        work_interval=len(data.train_triplets),
        max_gradient_work=200 * len(data.train_triplets),
    )

    # Check whether training succeeded
    if result.failure is not None:
        print(f"Training failed: {result.failure}")
        return None

    if result.selected_params is None or result.selected is None:
        print("No valid checkpoint was selected")
        return None

    # Retrieve the selected model
    trained_params = result.selected_params
    best = result.selected

    # Display training results
    print("\nTraining completed")
    print("Stopping reason:", result.stopping_reason)
    print("Gradient work:", result.gradient_work)
    print("Gradient evaluations:", result.gradient_evaluations)
    print("Completed sweeps:", result.completed_sweeps)
    print("Accepted block updates:", result.accepted_block_updates)
    print("Training time:", result.training_seconds)
    print("Elapsed time:", result.elapsed_seconds)

    # Second-order computational cost
    print("Hessian evaluations:", result.hessian_evaluations)
    print("Hessian-vector products:", result.hessian_vector_products)

    # Selected checkpoint
    print("\nSelected checkpoint:")
    print("Gradient work:", best.gradient_work)
    print("Training loss:", best.train_loss)
    print("Validation loss:", best.validation_loss)
    print("Penalty:", best.penalty)
    print("Objective:", best.train_loss + best.penalty)
    print("NDCG@10:", best.validation.ndcg_at_10)
    print("Recall@10:", best.validation.recall_at_10)

    # Inspect the learned parameter norms
    print("\nLearned parameter norms:")

    for name in ("P", "Q", "W", "b"):
        array = getattr(trained_params, name)
        print(f"{name}: {np.linalg.norm(array):.6f}")

    # Save the selected model separately for each solver
    output_dir = Path("results/bcd_demo") / solver
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_dir / "trained_parameters.npz",
        P=trained_params.P,
        Q=trained_params.Q,
        W=trained_params.W,
        b=trained_params.b,
    )

    print(f"\nModel saved to: {output_dir}")

    return result


# 3. Command-line interface
def main():

    parser = argparse.ArgumentParser(
        description="Train BCD using different inner optimizers"
    )

    parser.add_argument(
        "--solver",
        choices=["gd", "armijo", "newton", "all"],
        default="armijo",
        help="Select the BCD inner optimizer",
    )

    args = parser.parse_args()

    # Load datasets only once
    data = load_data("data")

    # Determine which solvers to execute
    if args.solver == "all":
        solvers = ["gd", "armijo", "newton"]
    else:
        solvers = [args.solver]

    results = {}

    # Train each model independently
    for solver in solvers:
        results[solver] = train_bcd(
            solver=solver,
            data=data,
            seed=616,
        )

    # Display comparison
    print("\n" + "=" * 80)
    print("BCD SOLVER COMPARISON")
    print("=" * 80)

    print(
        f"{'Solver':<12}"
        f"{'NDCG@10':>12}"
        f"{'Recall@10':>12}"
        f"{'Val loss':>12}"
        f"{'Work':>14}"
        f"{'Time (s)':>12}"
    )

    for solver, result in results.items():

        if result is None:
            print(f"{solver:<12} FAILED")
            continue

        best = result.selected

        print(
            f"{solver:<12}"
            f"{best.validation.ndcg_at_10:>12.6f}"
            f"{best.validation.recall_at_10:>12.6f}"
            f"{best.validation_loss:>12.6f}"
            f"{result.gradient_work:>14d}"
            f"{result.training_seconds:>12.3f}"
        )


if __name__ == "__main__":
    main()