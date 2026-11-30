"""Train selected optimizer candidates using the shared experiment runner."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .data import Dataset, load_data
from .experiments import EarlyStopping, RunResult, SEEDS, run
from .model import HybridMatrixFactorization
from .objective import PairwiseObjective
from .optimizers.BCD.block_coordinate_descent import (
    BlockCoordinateDescent, gradient_descent_optimizer, armijo_gradient_descent_optimizer,
)
from .optimizers.newton import newton
from .optimizers.SALR import SALR
from .persistence import create_execution, save_run
from .tuning.configurations import (
    BCD_TUNING_DEFAULTS, N_TRAIN_TRIPLETS, SOLVERS,
    create_sam, create_sgd,
)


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

    output_dir = Path("results/bcd_demo") / solver
    settings = {
        "lambda_f": 0.001, "lambda_w": 0.001,
        "work_interval": len(data.train_triplets),
        "max_gradient_work": 200 * len(data.train_triplets),
    }
    execution = create_execution(
        output_dir, "train_bcd", {"solver": solver, "seed": seed, **settings}
    )
    save_run(execution, "bcd", seed, optimizer, result, settings)
    print(f"\nResults saved to: {execution}")

    # Check whether training succeeded
    if result.failure is not None:
        print(f"Training failed: {result.failure}")
        return None

    if result.selected_params is None or result.selected is None:
        print("No valid checkpoint was selected")
        return None

    # Retrieve the selected model
    best = result.selected

    # Display training results
    print("\nTraining completed")
    print("Stopping reason:", result.stopping_reason)
    print("Gradient work:", result.gradient_work)
    print("Completed sweeps:", result.completed_sweeps)
    print("Accepted block updates:", result.accepted_block_updates)
    print("Training time:", result.training_seconds)
    print("Elapsed time:", result.elapsed_seconds)

    # Second-order computational cost
    if solver == "newton":
        print("Hessian evaluations:", result.hessian_evaluations)
        print("Hessian-vector products:", result.hessian_vector_products)

    # Selected checkpoint
    print("\nSelected checkpoint:")
    print("Gradient work:", best.gradient_work)
    print("Training loss:", best.train_loss)
    print("Validation loss:", best.validation_loss)
    print("Penalty:", best.penalty)
    print("NDCG@10:", best.validation.ndcg_at_10)
    print("Recall@10:", best.validation.recall_at_10)

    return result


def bcd_training_main(argv=None):

    parser = argparse.ArgumentParser(
        description="Train BCD using different inner optimizers"
    )

    parser.add_argument(
        "--solver",
        choices=["gd", "armijo", "newton", "all"],
        default="armijo",
        help="Select the BCD inner optimizer",
    )

    args = parser.parse_args(argv)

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


def salr_training_main(argv=None) -> int:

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

    args = parser.parse_args(argv)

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



FINAL_SALR_SETTINGS = {
    "learning_rate": 20.0, "probe_step_size": 0.01,
    "ascent_steps": 3, "descent_steps": 3, "probe_interval": 5,
    "max_epochs": 500,
}
FINAL_BCD_CONFIGURATION = Path("results") / "bcd_tuning_simple" / "best_configuration.json"
FINAL_RESULTS = Path("results") / "final_training"
CONFIGURATION_SOURCES = {
    "SGD": "origin/sgd-results@c8a853379e36bebf4364948453ba371dfbf8bd6e",
    "SAM": "origin/sam-results@e95dd487e683a052b1d773100bd99ba02e8a1ae4",
    "SALR": "results/salr_tuning_provisional/best_configuration.json",
}


def load_bcd_configuration(path: Path) -> dict:
    """Read a BCD selection backed by three successful runs."""
    if not path.is_file():
        raise FileNotFoundError(f"Completed BCD selection not found: {path}")
    with path.open(encoding="utf-8") as file:
        selected = json.load(file)
    if not isinstance(selected, dict):
        raise ValueError(f"Invalid BCD selection: {path}")
    config = selected.get("configuration")
    summary = selected.get("summary")
    runs = selected.get("selected_runs")
    if (not isinstance(config, dict) or config.get("solver") not in SOLVERS
            or not isinstance(config.get("p"), dict)
            or not isinstance(config.get("qwb"), dict)
            or not isinstance(summary, dict) or summary.get("eligible") is not True
            or not isinstance(runs, list) or len(runs) != len(SEEDS)
            or any(not isinstance(row, dict) or row.get("success") is not True
                   or not isinstance(row.get("seed"), int) for row in runs)
            or {row.get("seed") for row in runs} != set(SEEDS)):
        raise ValueError(f"Invalid or ineligible BCD selection: {path}")
    return selected


def final_optimizer(name, data, objective, bcd_config):
    if name == "SGD":
        return create_sgd()
    if name == "SAM":
        return create_sam()
    if name == "SALR":
        return SALR(**FINAL_SALR_SETTINGS)
    if name == "BCD":
        # Reuse the same validation-patience and stabilization rules as tuning.
        from .tune import MonitoredBCD

        config = bcd_config["configuration"]
        solver = SOLVERS[config["solver"]]
        optimizer = MonitoredBCD(
            p_optimizer=solver, qwb_optimizer=solver,
            max_sweeps=BCD_TUNING_DEFAULTS["max_sweeps"],
            p_optimizer_settings=dict(config["p"]),
            qwb_optimizer_settings=dict(config["qwb"]),
        )
        optimizer.raw, optimizer.data = objective, data
        optimizer.minimum = BCD_TUNING_DEFAULTS["minimum"]
        optimizer.patience = BCD_TUNING_DEFAULTS["patience"]
        optimizer.stabilization_window = BCD_TUNING_DEFAULTS["stabilization_window"]
        optimizer.stabilization_tolerance = BCD_TUNING_DEFAULTS["stabilization_tolerance"]
        optimizer.reason = "safety_max_sweeps"
        optimizer.monitoring_history = []
        optimizer.extra_monitoring_seconds = 0.0
        return optimizer
    raise ValueError(f"Unknown optimizer: {name}")


def train_final(data, name, seed, output, bcd_config=None, bcd_path=None):
    objective = PairwiseObjective(HybridMatrixFactorization(data.Z, data.q_index), 0.001, 0.001)
    optimizer = final_optimizer(name, data, objective, bcd_config)
    early_stopping = EarlyStopping(200, 100) if name == "SALR" else None
    settings = {
        "candidate": True, "lambda_f": 0.001, "lambda_w": 0.001,
        "model": {"latent_dim": 32, "init_mean": 0.0, "init_std": 0.01, "bias_init": 0.0},
        "work_interval": N_TRAIN_TRIPLETS,
        "checkpoint_selection": "highest ordinary-validation NDCG@10; earliest on ties",
        "early_stopping": asdict(early_stopping) if early_stopping else None,
        "configuration_source": CONFIGURATION_SOURCES.get(name, str(bcd_path)),
    }
    if name == "BCD":
        settings["bcd_selection"] = str(bcd_path)
        settings["bcd_selection_provisional"] = bcd_config.get("provisional")
        settings["bcd_stopping"] = dict(BCD_TUNING_DEFAULTS)
    print(f"Training {name}, seed {seed}", flush=True)
    result = run(optimizer, objective, data, seed=seed, work_interval=N_TRAIN_TRIPLETS,
                 early_stopping=early_stopping, model_settings=settings["model"])
    if result.failure is None and result.stopping_reason == "completed":
        result.stopping_reason = (
            "max_epochs" if name == "SALR" else optimizer.stopping_reason
        )
    if name == "BCD":
        if result.failure is None:
            result.stopping_reason = optimizer.reason
        # BCD's existing stopping monitor is additional to the shared monitor.
        for checkpoint in result.checkpoints:
            previous = [seconds for work, seconds in optimizer.monitoring_history
                        if work < checkpoint.gradient_work]
            if previous:
                checkpoint.training_seconds = max(0.0, checkpoint.training_seconds - previous[-1])
        result.training_seconds = max(0.0, result.training_seconds - optimizer.extra_monitoring_seconds)
    directory = output / name.lower() / f"seed_{seed}"
    result.execution_directory = directory
    save_run(directory, name.lower(), seed, optimizer, result, settings)
    print(f"{name} seed {seed}: {result.failure or result.stopping_reason}; saved to {directory}",
          flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", required=True, type=str.upper,
                        choices=("SGD", "SAM", "SALR", "BCD", "ALL"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=FINAL_RESULTS)
    parser.add_argument("--bcd-configuration", type=Path, default=FINAL_BCD_CONFIGURATION,
                        help="Completed BCD best_configuration.json")
    args = parser.parse_args(argv)
    names = ("SGD", "SAM", "SALR", "BCD") if args.optimizer == "ALL" else (args.optimizer,)
    bcd_config = None
    if "BCD" in names:
        try:
            bcd_config = load_bcd_configuration(args.bcd_configuration)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            parser.error(str(error))
    data = load_data(args.data, include_test=False)
    if len(data.train_triplets) != N_TRAIN_TRIPLETS:
        parser.error(f"Expected {N_TRAIN_TRIPLETS} training triplets, got {len(data.train_triplets)}")
    execution = create_execution(args.output, "final_training", {
        "optimizers": names, "seeds": SEEDS, "data": str(args.data),
        "bcd_configuration": str(args.bcd_configuration) if bcd_config else None,
    })
    failed = False
    for name in names:
        for seed in SEEDS:
            result = train_final(data, name, seed, execution, bcd_config, args.bcd_configuration)
            failed |= result.failure is not None or result.selected is None or result.selected_params is None
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
