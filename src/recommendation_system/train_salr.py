
"""Train SALR using the shared experiment runner."""

import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from recommendation_system.data import Dataset, load_data
from recommendation_system.experiments import (
    EarlyStopping,
    RunResult,
    run,
)
from recommendation_system.model import HybridMatrixFactorization
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizers.SALR import SALR
from recommendation_system.persistence import (
    create_execution,
    save_run,
    save_text_report,
)

RESULTS_DIR = Path("results") / "salr_demo"

def print_salr_diagnostics(result: RunResult) -> None:
    """Summarize adaptive learning rates and probe behavior."""

    print("\n" + "=" * 60)
    print("SALR DIAGNOSTICS")
    print("=" * 60)

    diagnostics = [
        values
        for _, _, values in result.diagnostics
    ]

    if not diagnostics:
        print("No completed SGD updates were recorded.")
        return

    rates = np.array([
        d["learning_rate"]
        for d in diagnostics
    ])

    probes = [
        d for d in diagnostics
        if d["probe_performed"]
    ]

    valid_probes = [
        d for d in probes
        if d["probe_status"] == "valid"
    ]

    invalid_probes = [
        d for d in probes
        if d["probe_status"] != "valid"
    ]

    print("\nProbe statistics:")

    print("Completed SGD updates:", len(diagnostics))
    print("Completed probes:", len(probes))
    print("Valid probes:", len(valid_probes))
    print("Invalid probes:", len(invalid_probes))

    if probes:

        valid_percentage = (
            100 * len(valid_probes) / len(probes)
        )

        print(
            f"Valid probe percentage: "
            f"{valid_percentage:.2f}%"
        )

    if invalid_probes:

        print("\nInvalid probe reasons:")

        reasons = {}

        for d in invalid_probes:

            status = d["probe_status"]

            reasons[status] = (
                reasons.get(status, 0) + 1
            )

        for status, count in reasons.items():

            print(f"  {status}: {count}")

    print("\nLearning rate statistics:")

    print(
        f"Base learning rate: "
        f"{diagnostics[0]['base_learning_rate']:.8f}"
    )

    print(f"Initial learning rate: {rates[0]:.8f}")
    print(f"Final learning rate: {rates[-1]:.8f}")
    print(f"Minimum learning rate: {rates.min():.8f}")
    print(f"Maximum learning rate: {rates.max():.8f}")
    print(f"Mean learning rate: {rates.mean():.8f}")
    print(f"Median learning rate: {np.median(rates):.8f}")
    print(f"Learning rate std: {rates.std():.8f}")

    ratios = np.array([
        d["learning_rate_ratio"]
        for d in diagnostics
    ])

    print(
        f"Minimum learning rate ratio: "
        f"{ratios.min():.6f}"
    )

    print(
        f"Maximum learning rate ratio: "
        f"{ratios.max():.6f}"
    )

    print("\nSharpness statistics:")

    if valid_probes:

        sharpness_values = np.array([
            d["sharpness"]
            for d in valid_probes
        ])

        print(
            f"Initial valid sharpness: "
            f"{sharpness_values[0]:.8e}"
        )

        print(
            f"Final valid sharpness: "
            f"{sharpness_values[-1]:.8e}"
        )

        print(
            f"Minimum sharpness: "
            f"{sharpness_values.min():.8e}"
        )

        print(
            f"Maximum sharpness: "
            f"{sharpness_values.max():.8e}"
        )

        print(
            f"Mean sharpness: "
            f"{sharpness_values.mean():.8e}"
        )

        print(
            f"Median sharpness: "
            f"{np.median(sharpness_values):.8e}"
        )

        print(
            f"Sharpness std: "
            f"{sharpness_values.std():.8e}"
        )

    else:

        print("No valid positive sharpness estimates.")

    probe_work = sum(
        d["probe_gradient_work"]
        for d in diagnostics
    )

    sgd_work = sum(
        d["sgd_gradient_work"]
        for d in diagnostics
    )

    recorded_work = probe_work + sgd_work

    unrecorded_work = (
        result.gradient_work - recorded_work
    )

    print("\nComputational work breakdown:")

    print("Probe gradient work:", probe_work)
    print("SGD gradient work:", sgd_work)
    print("Completed-update gradient work:", recorded_work)
    print("Total gradient work:", result.gradient_work)

    if unrecorded_work != 0:

        print(
            "Gradient work outside completed updates:",
            unrecorded_work,
        )

    if result.gradient_work > 0:

        probe_percentage = (
            100 * probe_work / result.gradient_work
        )

        sgd_percentage = (
            100 * sgd_work / result.gradient_work
        )

        print(
            f"Completed-probe work percentage: "
            f"{probe_percentage:.2f}%"
        )

        print(
            f"Completed-SGD work percentage: "
            f"{sgd_percentage:.2f}%"
        )

    print(
        "Actual training data passes:",
        diagnostics[-1]["training_data_passes"],
    )

    print(
        "Gradient-equivalent passes:",
        result.data_passes,
    )


def print_training_results(
    result: RunResult,
    data: Dataset,
) -> None:
    """Print optimization and validation results."""

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)

    print("Stopping reason:", result.stopping_reason)

    print("Gradient work:", result.gradient_work)
    print("Gradient evaluations:", result.gradient_evaluations)
    print("Loss-only evaluations:", result.function_evaluations)

    print(
        "Total function evaluations:",
        result.total_function_evaluations,
    )

    print(
        "Gradient-equivalent passes:",
        result.data_passes,
    )

    print(
        f"Training time: "
        f"{result.training_seconds:.4f} seconds"
    )

    print(
        f"Elapsed time: "
        f"{result.elapsed_seconds:.4f} seconds"
    )

    print(
        "Number of checkpoints:",
        len(result.checkpoints),
    )

    if result.failure is not None:

        print("\nTraining failed:", result.failure)

    elif (
        result.selected is None
        or result.selected_params is None
    ):

        print("\nNo valid checkpoint was selected.")

    else:

        print("\nTraining completed successfully.")

    if (
        result.selected is not None
        and result.selected_params is not None
    ):

        best = result.selected

        print("\n" + "-" * 60)
        print("SELECTED CHECKPOINT")
        print("-" * 60)

        print("Updates:", best.updates)
        print("Gradient work:", best.gradient_work)

        print(
            "Gradient-equivalent passes:",
            best.gradient_work / len(data.train_triplets),
        )

        print(
            "Gradient evaluations:",
            best.gradient_evaluations,
        )

        print(
            "Loss-only evaluations:",
            best.function_evaluations,
        )

        print(
            f"Training time: "
            f"{best.training_seconds:.4f} seconds"
        )

        print(
            f"Elapsed time: "
            f"{best.elapsed_seconds:.4f} seconds"
        )

        print(f"Training loss: {best.train_loss:.8f}")
        print(f"Validation loss: {best.validation_loss:.8f}")
        print(f"Penalty: {best.penalty:.8f}")

        print(
            f"Regularized objective: "
            f"{best.train_loss + best.penalty:.8f}"
        )

        print(
            f"Generalization gap: "
            f"{best.validation_loss - best.train_loss:.8f}"
        )

        print("\nOrdinary validation metrics:")

        print(
            f"NDCG@10: "
            f"{best.validation.ndcg_at_10:.8f}"
        )

        print(
            f"Recall@10: "
            f"{best.validation.recall_at_10:.8f}"
        )

        print("\nStopping information:")

        work_after_best = (
            result.gradient_work
            - best.gradient_work
        )

        print(
            "Gradient work after selected checkpoint:",
            work_after_best,
        )

        print(
            "Gradient-equivalent passes after best:",
            work_after_best / len(data.train_triplets),
        )

        print("\nLearned parameter norms:")

        for name in ("P", "Q", "W", "b"):

            norm = np.linalg.norm(
                getattr(result.selected_params, name)
            )

            print(f"{name}: {norm:.8f}")

        selected_diagnostics = next(
            (
                values
                for work, updates, values
                in result.diagnostics
                if work == best.gradient_work
                and updates == best.updates
            ),
            None,
        )

        if selected_diagnostics is not None:

            print("\nSALR at selected checkpoint:")

            print(
                "Learning rate:",
                selected_diagnostics["learning_rate"],
            )

            print(
                "Latest sharpness:",
                selected_diagnostics["sharpness"],
            )

            print(
                "Median sharpness:",
                selected_diagnostics["median_sharpness"],
            )

            print(
                "Completed probes:",
                selected_diagnostics["probe_count"],
            )

            print(
                "Invalid probes:",
                selected_diagnostics["invalid_probe_count"],
            )

            print(
                "Actual training data passes:",
                selected_diagnostics["training_data_passes"],
            )

    print_salr_diagnostics(result)

def train_salr(
    data: Dataset,
    seed: int = 616,
    *,
    learning_rate: float = 1.0,
    probe_step_size: float = 0.01,
    ascent_steps: int = 1,
    descent_steps: int = 1,
    probe_interval: int = 2,
    max_epochs: int = 10,
    lambda_f: float = 0.001,
    lambda_w: float = 0.001,
    max_full_gradient_equivalents: int | None = 200,
    output_directory: Path = RESULTS_DIR,
    early_stopping: EarlyStopping | None = None,
) -> RunResult:
    """Train and persist one SALR execution."""

    optimizer = SALR(
        learning_rate=learning_rate,
        probe_step_size=probe_step_size,
        ascent_steps=ascent_steps,
        descent_steps=descent_steps,
        probe_interval=probe_interval,
        max_epochs=max_epochs,
    )

    model = HybridMatrixFactorization(
        data.Z,
        data.q_index,
    )

    objective = PairwiseObjective(
        model,
        lambda_f,
        lambda_w,
    )

    work_interval = len(data.train_triplets)

    if work_interval <= 0:
        raise ValueError(
            "Training triplets must be nonempty"
        )

    if max_full_gradient_equivalents is None:
        max_gradient_work = None
    else:
        if max_full_gradient_equivalents <= 0:
            raise ValueError(
                "Gradient budget must be positive"
            )
        max_gradient_work = (
            max_full_gradient_equivalents
            * work_interval
        )

    settings = {
        "lambda_f": lambda_f,
        "lambda_w": lambda_w,
        "work_interval": work_interval,
        "max_gradient_work": max_gradient_work,
        "max_full_gradient_equivalents": (
            max_full_gradient_equivalents
        ),
        "early_stopping": (
            asdict(early_stopping)
            if early_stopping is not None
            else None
        ),
    }

    execution = create_execution(
        output_directory,
        "train_salr",
        {
            "seed": seed,
            "optimizer": asdict(optimizer),
            **settings,
        },
    )

    with save_text_report(
        execution,
        "training_report",
        label="Training report",
    ):

        print("=" * 60)
        print("SALR TRAINING")
        print("=" * 60)

        print("\nSeed:", seed)

        print(
            "Number of training triplets:",
            len(data.train_triplets),
        )

        print("\nOptimizer settings:")

        for name, value in asdict(optimizer).items():

            print(f"  {name}: {value}")

        print("\nRegularization and work settings:")

        for name, value in settings.items():

            print(f"  {name}: {value}")

        print("\nStarting training...")

        result = run(
            optimizer,
            objective,
            data,
            seed=seed,
            work_interval=work_interval,
            max_gradient_work=max_gradient_work,
            early_stopping=early_stopping,
        )

        # SALR naturally completing its training loop
        # means that the maximum epoch count was reached.

        if result.stopping_reason == "completed":

            result.stopping_reason = "max_epochs"

        # Save all available information, including failures.

        save_run(
            execution,
            "salr",
            seed,
            optimizer,
            result,
            settings,
        )

        print_training_results(
            result,
            data,
        )

        print("\nResults saved to:", execution)

    return result

def main() -> int:

    parser = argparse.ArgumentParser(
        description="Run SALR training."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=616,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--probe-step-size",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--ascent-steps",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--descent-steps",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--probe-interval",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--lambda-f",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--lambda-w",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--max-full-gradient-equivalents",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--no-gradient-budget",
        action="store_true",
        help="Train without a gradient-work limit.",
    )

    parser.add_argument(
        "--early-stopping",
        action="store_true",
        help="Enable validation-based early stopping.",
    )

    parser.add_argument(
        "--minimum-passes",
        type=int,
        default=50,
        help="Minimum gradient-equivalent passes.",
    )

    parser.add_argument(
        "--patience-passes",
        type=int,
        default=50,
        help="Gradient-equivalent passes without improvement.",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one epoch to verify the training pipeline.",
    )

    args = parser.parse_args()

    if args.smoke_test:

        args.max_epochs = 1

    max_full_gradient_equivalents = (
        None
        if args.no_gradient_budget
        else args.max_full_gradient_equivalents
    )

    early_stopping = (
        EarlyStopping(
            minimum_passes=args.minimum_passes,
            patience_passes=args.patience_passes,
        )
        if args.early_stopping
        else None
    )

    # Load training and validation data only.

    data = load_data(
        args.data,
        include_test=False,
    )

    result = train_salr(
        data=data,
        seed=args.seed,
        learning_rate=args.learning_rate,
        probe_step_size=args.probe_step_size,
        ascent_steps=args.ascent_steps,
        descent_steps=args.descent_steps,
        probe_interval=args.probe_interval,
        max_epochs=args.max_epochs,
        lambda_f=args.lambda_f,
        lambda_w=args.lambda_w,
        max_full_gradient_equivalents=(
            max_full_gradient_equivalents
        ),
        output_directory=args.output,
        early_stopping=early_stopping,
    )

    success = (
        result.failure is None
        and result.selected is not None
        and result.selected_params is not None
    )

    return 0 if success else 1


if __name__ == "__main__":

    raise SystemExit(main())
