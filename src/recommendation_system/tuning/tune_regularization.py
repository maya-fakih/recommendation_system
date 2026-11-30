import argparse
import csv
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from ..data import load_data
from ..model import HybridMatrixFactorization
from ..objective import PairwiseObjective
from ..experiments import run
from ..persistence import checkpoint_record, data_hashes, salr_diagnostics

from .configurations import (
    REGULARIZATION_SEED,
    REGULARIZATION_PAIRS,
    N_TRAIN_TRIPLETS,
    WORK_INTERVAL,
    MAX_GRADIENT_WORK,
    OPTIMIZER_FACTORIES,
    get_configuration,
)


# ============================================================
# 1. Save utilities
# ============================================================

def save_json(content, path):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=4)


def save_csv(rows, path):

    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 2. Execute one independent experiment
# ============================================================

def run_experiment(
    data,
    optimizer_name,
    lambda_f,
    lambda_w,
):

    # Create a new optimizer for every experiment.
    optimizer = OPTIMIZER_FACTORIES[optimizer_name]()

    model = HybridMatrixFactorization(
        data.Z,
        data.q_index,
    )

    objective = PairwiseObjective(
        model,
        lambda_f=lambda_f,
        lambda_w=lambda_w,
    )

    result = run(
        optimizer,
        objective,
        data,
        seed=REGULARIZATION_SEED,
        work_interval=WORK_INTERVAL,
        max_gradient_work=MAX_GRADIENT_WORK,
    )

    return result


# ============================================================
# 3. Extract the experimental results
# ============================================================

def summarize_result(
    result,
    optimizer_name,
    lambda_f,
    lambda_w,
):

    selected = result.selected

    summary = {
        "optimizer": optimizer_name,
        "seed": REGULARIZATION_SEED,
        "lambda_f": lambda_f,
        "lambda_w": lambda_w,

        "success": (
            result.failure is None
            and selected is not None
            and result.selected_params is not None
        ),

        "failure": result.failure or (
            "No valid checkpoint was selected"
            if selected is None or result.selected_params is None else None
        ),
        "stopping_reason": result.stopping_reason,

        # Selected checkpoint metrics
        "validation_ndcg": (
            selected.validation.ndcg_at_10
            if selected is not None else None
        ),

        "validation_recall": (
            selected.validation.recall_at_10
            if selected is not None else None
        ),

        "train_loss": (
            selected.train_loss
            if selected is not None else None
        ),

        "validation_loss": (
            selected.validation_loss
            if selected is not None else None
        ),

        "penalty": (
            selected.penalty
            if selected is not None else None
        ),

        "generalization_gap": (
            selected.validation_loss - selected.train_loss
            if selected is not None else None
        ),

        # Selected checkpoint computational cost
        "selected_gradient_work": (
            selected.gradient_work
            if selected is not None else None
        ),

        "selected_updates": selected.updates if selected is not None else None,
        "selected_checkpoint_index": (
            result.checkpoints.index(selected) if selected is not None else None
        ),
        "selected_actual_training_data_passes": (
            checkpoint_record(selected, result.diagnostics)["actual_training_data_passes"]
            if selected is not None else None
        ),

        "selected_training_seconds": (
            selected.training_seconds
            if selected is not None else None
        ),

        "selected_elapsed_seconds": (
            selected.elapsed_seconds
            if selected is not None else None
        ),

        # Complete run computational cost
        "total_gradient_work": result.gradient_work,

        "training_seconds": result.training_seconds,
        "elapsed_seconds": result.elapsed_seconds,

        "completed_sweeps": result.completed_sweeps,
        "accepted_block_updates":
            result.accepted_block_updates,

    }
    if result.hessian_evaluations or result.hessian_vector_products:
        summary.update({
            "hessian_evaluations": result.hessian_evaluations,
            "hessian_vector_products": result.hessian_vector_products,
            "hessian_triplet_work": result.hessian_triplet_work,
            "hvp_triplet_work": result.hvp_triplet_work,
        })
    return summary


# ============================================================
# 4. Save complete training history
# ============================================================

def save_run_history(
    result,
    summary,
    output_directory,
):

    run_name = (
        f"{summary['optimizer']}"
        f"_lf_{summary['lambda_f']:.0e}"
        f"_lw_{summary['lambda_w']:.0e}"
        f"_seed_{summary['seed']}"
    )

    history_directory = (
        output_directory / "histories" / run_name
    )

    history_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_rows = []

    for checkpoint in result.checkpoints:

        row = checkpoint_record(
            checkpoint, result.diagnostics,
            include_second_order=bool(result.hessian_evaluations or result.hessian_vector_products),
        )

        # Flatten the ranking metrics dictionary.
        metrics = row.pop("validation")

        row["validation_ndcg"] = metrics["ndcg_at_10"]
        row["validation_recall"] = metrics["recall_at_10"]
        row["validation_users"] = metrics["n_users"]

        checkpoint_rows.append(row)

    save_csv(
        checkpoint_rows,
        history_directory / "checkpoints.csv",
    )

    if result.block_history:
        save_json(result.block_history, history_directory / "block_history.json")
    if result.diagnostics:
        save_json(
            salr_diagnostics(result.diagnostics),
            history_directory / "diagnostics.json",
        )

    if result.selected_params is not None:

        params = result.selected_params

        np.savez_compressed(
            history_directory / "selected_parameters.npz",
            P=params.P,
            Q=params.Q,
            W=params.W,
            b=params.b,
        )


# ============================================================
# 5. Execute the regularization grid
# ============================================================

def tune_regularization(
    data,
    optimizer_names,
    output_directory,
    pairs=REGULARIZATION_PAIRS,
    data_directory=None,
):
    tuning_started = perf_counter()

    if len(data.train_triplets) != N_TRAIN_TRIPLETS:
        raise ValueError(
            "Unexpected number of training triplets"
        )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    configuration = get_configuration()
    if data_directory is not None:
        configuration["data_directory"] = str(data_directory.resolve())
        configuration["data_hashes"] = data_hashes(data_directory)

    configuration["active_optimizers"] = list(
        optimizer_names
    )

    configuration["active_pairs"] = [
        {
            "lambda_f": lambda_f,
            "lambda_w": lambda_w,
        }
        for lambda_f, lambda_w in pairs
    ]

    save_json(
        configuration,
        output_directory / "configurations.json",
    )

    all_results = []

    total_runs = len(pairs) * len(optimizer_names)

    run_number = 0

    for lambda_f, lambda_w in pairs:

        for optimizer_name in optimizer_names:

            run_number += 1

            print("\n" + "=" * 65)

            print(
                f"Experiment {run_number}/{total_runs}"
            )

            print(f"Optimizer: {optimizer_name}")
            print(f"Lambda f: {lambda_f:.6g}")
            print(f"Lambda w: {lambda_w:.6g}")
            print(f"Seed: {REGULARIZATION_SEED}")

            result = run_experiment(
                data,
                optimizer_name,
                lambda_f,
                lambda_w,
            )

            summary = summarize_result(
                result,
                optimizer_name,
                lambda_f,
                lambda_w,
            )

            all_results.append(summary)

            save_run_history(
                result,
                summary,
                output_directory,
            )

            # Save progressively after every experiment.
            save_csv(
                all_results,
                output_directory / "all_runs.csv",
            )

            if summary["success"]:

                print(
                    f"Validation NDCG@10: "
                    f"{summary['validation_ndcg']:.6f}"
                )

                print(
                    f"Validation Recall@10: "
                    f"{summary['validation_recall']:.6f}"
                )

                print(
                    f"Validation loss: "
                    f"{summary['validation_loss']:.6f}"
                )

                print(
                    f"Selected gradient work: "
                    f"{summary['selected_gradient_work']:,}"
                )

            else:

                print("Experiment unsuccessful.")

                print(
                    f"Failure: {summary['failure']}"
                )

            print(
                f"Total gradient work: "
                f"{result.gradient_work:,}"
            )

            print(
                f"Training time: "
                f"{result.training_seconds:.2f} seconds"
            )

            print(
                f"Stopping reason: "
                f"{result.stopping_reason}"
            )

    save_json({
        "total_tuning_wall_seconds": perf_counter() - tuning_started,
        "total_run_elapsed_seconds": sum(row["elapsed_seconds"] for row in all_results),
        "total_run_training_seconds": sum(row["training_seconds"] for row in all_results),
    }, output_directory / "tuning_cost.json")
    return all_results


# ============================================================
# 6. Command-line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Common regularization grid search"
    )

    parser.add_argument(
        "--optimizer",
        choices=["all", *OPTIMIZER_FACTORIES.keys()],
        default="all",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/regularization/common_pilot"),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run only the pair (0.001, 0.001)",
    )

    args = parser.parse_args()

    data = load_data(
        args.data,
        include_test=False,
    )

    if args.optimizer == "all":

        optimizer_names = list(
            OPTIMIZER_FACTORIES.keys()
        )

    else:

        optimizer_names = [args.optimizer]

    if args.smoke_test:

        pairs = ((1e-3, 1e-3),)

    else:

        pairs = REGULARIZATION_PAIRS

    if args.output.exists() and any(args.output.iterdir()):
        parser.error(
            "Output directory is not empty. "
            "Choose a new --output directory."
        )

    results = tune_regularization(
        data,
        optimizer_names,
        args.output,
        pairs=pairs,
        data_directory=args.data,
    )

    successful = sum(
        row["success"] for row in results
    )

    print("\n" + "=" * 65)
    print("REGULARIZATION EXPERIMENTS COMPLETED")
    print(f"Total experiments: {len(results)}")
    print(f"Successful experiments: {successful}")
    print(f"Unsuccessful experiments: {len(results) - successful}")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
