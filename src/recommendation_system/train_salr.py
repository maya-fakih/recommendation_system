
"""Train SALR using the shared experiment runner."""

import argparse
from dataclasses import asdict
from pathlib import Path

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
)

RESULTS_DIR = Path("results") / "salr_demo"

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

    print(f"SALR seed {seed}: starting training")
    print("Optimizer settings:", asdict(optimizer))
    print("Regularization and work settings:", settings)
    result = run(
        optimizer,
        objective,
        data,
        seed=seed,
        work_interval=work_interval,
        max_gradient_work=max_gradient_work,
        early_stopping=early_stopping,
    )
    if result.stopping_reason == "completed":
        result.stopping_reason = "max_epochs"
    result.execution_directory = execution
    save_run(execution, "salr", seed, optimizer, result, settings)
    print("Stopping reason:", result.stopping_reason)
    print("Total gradient work:", result.gradient_work)
    print("Training time:", result.training_seconds)
    print("Elapsed time:", result.elapsed_seconds)
    if result.failure is not None:
        print("Training failed:", result.failure)
    elif result.selected is None or result.selected_params is None:
        print("No valid checkpoint was selected.")
    else:
        selected = result.selected
        print("Selected updates:", selected.updates)
        print("Selected gradient work:", selected.gradient_work)
        print("Training loss:", selected.train_loss)
        print("Validation loss:", selected.validation_loss)
        print("Generalization gap:", selected.validation_loss - selected.train_loss)
        print("Penalty:", selected.penalty)
        print("Validation Recall@10:", selected.validation.recall_at_10)
        print("Validation NDCG@10:", selected.validation.ndcg_at_10)
    print("Invalid probes:", sum(
        values["probe_performed"] and values["probe_status"] != "valid"
        for _, _, values in result.diagnostics
    ))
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
