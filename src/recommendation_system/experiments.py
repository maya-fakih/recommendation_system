
"""Shared initialization, gradient-work monitoring, and checkpoint selection."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import Dataset
from .evaluation import RankingMetrics, evaluate
from .model import Parameters
from .objective import PairwiseObjective
from .optimizer import (
    CountedObjective,
    GradientBudgetExceeded,
    Optimizer,
    TrainingState,
)


SEEDS = (616, 617, 618)


def initialize(data: Dataset, seed: int, model_settings: dict | None = None) -> tuple[Parameters, np.random.Generator]:
    """Give each method the same starting arrays and an independent shuffle stream."""
    init_seed, shuffle_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(init_seed)
    settings = model_settings or {"latent_dim": 32, "init_mean": 0.0, "init_std": 0.01, "bias_init": 0.0}
    k = settings["latent_dim"]
    mean, std = settings["init_mean"], settings["init_std"]
    n_products = np.count_nonzero(data.q_index >= 0)

    params = Parameters(
        rng.normal(mean, std, (data.n_users, k)),
        rng.normal(mean, std, (n_products, k)),
        rng.normal(mean, std, (k, data.Z.shape[1])),
        np.full(n_products, settings["bias_init"], dtype=float),
    )

    return params, np.random.default_rng(shuffle_seed)


@dataclass(frozen=True)
class EarlyStopping:
    """Validation-based stopping measured in gradient-equivalent passes."""

    minimum_passes: int = 50
    patience_passes: int = 50

    def __post_init__(self):

        if (
            not isinstance(self.minimum_passes, int)
            or isinstance(self.minimum_passes, bool)
            or self.minimum_passes < 0
        ):
            raise ValueError(
                "Minimum passes must be a nonnegative integer"
            )

        if (
            not isinstance(self.patience_passes, int)
            or isinstance(self.patience_passes, bool)
            or self.patience_passes <= 0
        ):
            raise ValueError(
                "Patience must be a positive integer"
            )


@dataclass
class Checkpoint:

    gradient_work: int
    updates: int
    data_passes: float | None
    elapsed_seconds: float
    training_seconds: float
    train_loss: float
    validation_loss: float
    penalty: float
    validation: RankingMetrics
    function_evaluations: int
    hessian_evaluations: int
    hessian_vector_products: int
    hessian_triplet_work: int
    hvp_triplet_work: int
    completed_sweeps: int | None
    accepted_block_updates: int | None
    gradient_evaluations: int
    total_function_evaluations: int


@dataclass
class RunResult:

    checkpoints: list[Checkpoint]
    selected: Checkpoint | None
    selected_params: Parameters | None
    elapsed_seconds: float
    training_seconds: float
    gradient_work: int
    diagnostics: list[tuple[int, int, dict[str, float]]]
    failure: str | None
    function_evaluations: int
    hessian_evaluations: int
    hessian_vector_products: int
    hessian_triplet_work: int
    hvp_triplet_work: int
    data_passes: float | None
    completed_sweeps: int | None
    accepted_block_updates: int | None
    gradient_evaluations: int
    total_function_evaluations: int
    block_history: list[dict[str, int | str | bool | None]]
    stopping_reason: str
    execution_directory: Path | None = None


def run(
    optimizer: Optimizer,
    objective: PairwiseObjective,
    data: Dataset,
    *,
    seed: int,
    work_interval: int,
    max_gradient_work: int | None = None,
    early_stopping: EarlyStopping | None = None,
    model_settings: dict | None = None,
) -> RunResult:
    """Monitor accepted states and select the best validation checkpoint."""

    if work_interval < 1:
        raise ValueError(
            "Expected a positive gradient-work interval"
        )

    n_train_triplets = len(data.train_triplets)

    if early_stopping is not None:

        if n_train_triplets == 0:
            raise ValueError(
                "Training triplets must be nonempty"
            )

        minimum_work = (
            early_stopping.minimum_passes
            * n_train_triplets
        )

        patience_work = (
            early_stopping.patience_passes
            * n_train_triplets
        )

    start = perf_counter()
    initial, shuffle_rng = initialize(data, seed, model_settings)

    counted = CountedObjective(
        objective,
        max_gradient_work=max_gradient_work,
    )
    checkpoints = []
    diagnostics = []
    block_history = []

    selected = None
    selected_params = None

    next_work = work_interval
    monitoring_seconds = 0.0

    failure = None
    budget_exhausted = False
    early_stopped = False

    completed_sweeps = None
    accepted_block_updates = None

    # --------------------------------------------------------
    # Checkpoint monitoring
    # --------------------------------------------------------

    def record_checkpoint(
        state: TrainingState,
        *,
        initial_state: bool = False,
    ) -> None:

        nonlocal monitoring_seconds
        nonlocal selected
        nonlocal selected_params

        checkpoint_start = perf_counter()

        params = state.params

        if any(
            not np.isfinite(array).all()
            for array in vars(params).values()
        ):
            raise FloatingPointError(
                "Non-finite accepted parameters"
            )

        train_loss = objective.data_loss(
            params,
            data.train_triplets,
        )

        validation_loss = objective.data_loss(
            params,
            data.validation_triplets,
        )

        penalty = objective.penalty(params)

        if not np.isfinite(
            [train_loss, validation_loss, penalty]
        ).all():
            raise FloatingPointError(
                "Non-finite checkpoint loss"
            )

        metrics = evaluate(
            data,
            "ordinary",
            "validation",
            lambda user, ids: objective.model.scores(
                params,
                user,
                ids,
            ),
        )

        if not np.isfinite(
            [metrics.ndcg_at_10, metrics.recall_at_10]
        ).all():
            raise FloatingPointError(
                "Non-finite validation metrics"
            )

        snapshot = Checkpoint(
            gradient_work=counted.gradient_work,
            updates=state.updates,
            data_passes=state.data_passes,
            elapsed_seconds=checkpoint_start - start,
            training_seconds=(
                0.0
                if initial_state
                else checkpoint_start
                - start
                - monitoring_seconds
            ),
            train_loss=train_loss,
            validation_loss=validation_loss,
            penalty=penalty,
            validation=metrics,
            function_evaluations=(
                counted.function_evaluations
            ),
            hessian_evaluations=(
                counted.hessian_evaluations
            ),
            hessian_vector_products=(
                counted.hessian_vector_products
            ),
            hessian_triplet_work=(
                counted.hessian_triplet_work
            ),
            hvp_triplet_work=(
                counted.hvp_triplet_work
            ),
            completed_sweeps=state.completed_sweeps,
            accepted_block_updates=(
                state.accepted_block_updates
            ),
            gradient_evaluations=(
                counted.gradient_evaluations
            ),
            total_function_evaluations=(
                counted.function_evaluations
                + counted.gradient_evaluations
            ),
        )

        checkpoints.append(snapshot)

        # Select the highest validation NDCG.
        # Keep the earliest checkpoint when NDCG ties.

        if not initial_state and (
            selected is None
            or snapshot.validation.ndcg_at_10
            > selected.validation.ndcg_at_10
        ):

            selected = snapshot

            # Optimizers may reuse their parameter arrays.
            selected_params = deepcopy(params)

        monitoring_seconds += (
            perf_counter() - checkpoint_start
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    try:

        record_checkpoint(
            TrainingState(
                initial,
                0,
                data_passes=0.0,
            ),
            initial_state=True,
        )

        for state in optimizer.train(
            counted,
            initial,
            data.train_triplets,
            shuffle_rng,
        ):

            params = state.params

            if any(
                not np.isfinite(array).all()
                for array in vars(params).values()
            ):
                raise FloatingPointError(
                    "Non-finite accepted parameters"
                )

            completed_sweeps = state.completed_sweeps

            accepted_block_updates = (
                state.accepted_block_updates
            )

            # Record block-specific information.

            if state.stopping_reason is not None:

                block_history.append({
                    "updates": state.updates,
                    "block": state.block,
                    "gradient_work": counted.gradient_work,
                    "accepted": state.accepted,
                    "inner_iterations": state.inner_iterations,
                    "stopping_reason": state.stopping_reason,
                })

            # Record optimizer-specific diagnostics.

            if state.diagnostics is not None:

                diagnostics.append((
                    counted.gradient_work,
                    state.updates,
                    dict(state.diagnostics),
                ))

            # Only accepted states can become checkpoints.

            if (
                not state.accepted
                or counted.gradient_work < next_work
            ):
                continue

            record_checkpoint(state)

            next_work = (
                counted.gradient_work // work_interval + 1
            ) * work_interval

            # ------------------------------------------------
            # Validation-based early stopping
            # ------------------------------------------------

            if (
                early_stopping is not None
                and selected is not None
            ):

                current_work = counted.gradient_work

                work_without_improvement = (
                    current_work
                    - selected.gradient_work
                )

                if (
                    current_work >= minimum_work
                    and work_without_improvement
                    >= patience_work
                ):

                    early_stopped = True
                    break

    except FloatingPointError as error:

        failure = str(error)

    except (ValueError, np.linalg.LinAlgError) as error:

        failure = (
            f"{type(error).__name__}: {error}"
        )

    except GradientBudgetExceeded:

        budget_exhausted = True

    elapsed = perf_counter() - start

    # --------------------------------------------------------
    # Determine stopping reason
    # --------------------------------------------------------

    if failure is not None:

        stopping_reason = "failure"

    elif early_stopped:

        stopping_reason = "validation_patience"

    elif budget_exhausted or (
        block_history
        and block_history[-1]["stopping_reason"]
        == "gradient_budget"
    ):

        stopping_reason = "gradient_budget"

    elif completed_sweeps is not None:

        stopping_reason = "max_sweeps"

    else:

        stopping_reason = "completed"

    # --------------------------------------------------------
    # Return complete experiment results
    # --------------------------------------------------------

    return RunResult(
        checkpoints=checkpoints,
        selected=(
            selected
            if failure is None
            else None
        ),
        selected_params=(
            selected_params
            if failure is None
            else None
        ),
        elapsed_seconds=elapsed,
        training_seconds=elapsed - monitoring_seconds,
        gradient_work=counted.gradient_work,
        diagnostics=diagnostics,
        failure=failure,
        function_evaluations=(
            counted.function_evaluations
        ),
        hessian_evaluations=(
            counted.hessian_evaluations
        ),
        hessian_vector_products=(
            counted.hessian_vector_products
        ),
        hessian_triplet_work=(
            counted.hessian_triplet_work
        ),
        hvp_triplet_work=(
            counted.hvp_triplet_work
        ),
        data_passes=(
            counted.gradient_work / n_train_triplets
            if n_train_triplets
            else None
        ),
        completed_sweeps=completed_sweeps,
        accepted_block_updates=accepted_block_updates,
        gradient_evaluations=(
            counted.gradient_evaluations
        ),
        total_function_evaluations=(
            counted.function_evaluations
            + counted.gradient_evaluations
        ),
        block_history=block_history,
        stopping_reason=stopping_reason,
    )


def selection_key(
    results: list[RunResult],
) -> tuple[float, float]:
    """Rank complete run groups by mean NDCG, then lower validation loss."""

    if not results or any(
        result.selected is None
        for result in results
    ):
        raise ValueError(
            "Every run must have a valid selected checkpoint"
        )

    return (
        float(np.mean([
            result.selected.validation.ndcg_at_10
            for result in results
        ])),
        -float(np.mean([
            result.selected.validation_loss
            for result in results
        ])),
    )
