"""Shared initialization, gradient-work monitoring, and checkpoint selection."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .data import Dataset
from .evaluation import RankingMetrics, evaluate
from .model import Parameters
from .objective import PairwiseObjective
from .optimizer import CountedObjective, GradientBudgetExceeded, Optimizer, TrainingState


SEEDS = (616, 617, 618)


def initialize(data: Dataset, seed: int) -> tuple[Parameters, np.random.Generator]:
    """Give each method the same starting arrays and an independent shuffle stream."""
    init_seed, shuffle_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(init_seed)
    n_products = np.count_nonzero(data.q_index >= 0)
    params = Parameters(
        rng.normal(0, 0.01, (data.n_users, 32)),
        rng.normal(0, 0.01, (n_products, 32)),
        rng.normal(0, 0.01, (32, data.Z.shape[1])),
        np.zeros(n_products),
    )
    return params, np.random.default_rng(shuffle_seed)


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


def run(
    optimizer: Optimizer,
    objective: PairwiseObjective,
    data: Dataset,
    *,
    seed: int,
    work_interval: int,
    max_gradient_work: int | None = None,
) -> RunResult:
    """Record the initial model and monitor accepted states at work thresholds."""
    if work_interval < 1:
        raise ValueError("Expected a positive gradient-work interval")
    start = perf_counter()
    initial, shuffle_rng = initialize(data, seed)
    counted = CountedObjective(objective, max_gradient_work=max_gradient_work)
    checkpoints = []
    diagnostics = []
    block_history = []
    selected = selected_params = None
    next_work = work_interval
    monitoring_seconds = 0.0
    failure = None
    budget_exhausted = False
    completed_sweeps = accepted_block_updates = None

    def record_checkpoint(state: TrainingState, *, initial_state: bool = False) -> None:
        nonlocal monitoring_seconds, selected, selected_params
        checkpoint_start = perf_counter()
        params = state.params
        if any(not np.isfinite(array).all() for array in vars(params).values()):
            raise FloatingPointError("Non-finite accepted parameters")
        train_loss = objective.data_loss(params, data.train_triplets)
        validation_loss = objective.data_loss(params, data.validation_triplets)
        penalty = objective.penalty(params)
        if not np.isfinite([train_loss, validation_loss, penalty]).all():
            raise FloatingPointError("Non-finite checkpoint loss")
        metrics = evaluate(
            data, "ordinary", "validation",
            lambda user, ids: objective.model.scores(params, user, ids),
        )
        snapshot = Checkpoint(
            counted.gradient_work, state.updates, state.data_passes,
            checkpoint_start - start,
            0.0 if initial_state else checkpoint_start - start - monitoring_seconds,
            train_loss, validation_loss, penalty, metrics,
            function_evaluations=counted.function_evaluations,
            hessian_evaluations=counted.hessian_evaluations,
            hessian_vector_products=counted.hessian_vector_products,
            hessian_triplet_work=counted.hessian_triplet_work,
            hvp_triplet_work=counted.hvp_triplet_work,
            completed_sweeps=state.completed_sweeps,
            accepted_block_updates=state.accepted_block_updates,
            gradient_evaluations=counted.gradient_evaluations,
            total_function_evaluations=(
                counted.function_evaluations + counted.gradient_evaluations
            ),
        )
        checkpoints.append(snapshot)
        if not initial_state and (
            selected is None or snapshot.validation.ndcg_at_10 > selected.validation.ndcg_at_10
        ):
            # Optimizers may reuse parameter arrays after yielding a state.
            selected, selected_params = snapshot, deepcopy(params)
        monitoring_seconds += perf_counter() - checkpoint_start

    try:
        record_checkpoint(TrainingState(initial, 0, data_passes=0.0), initial_state=True)
        for state in optimizer.train(counted, initial, data.train_triplets, shuffle_rng):
            params = state.params
            if any(not np.isfinite(array).all() for array in vars(params).values()):
                raise FloatingPointError("Non-finite accepted parameters")
            completed_sweeps = state.completed_sweeps
            accepted_block_updates = state.accepted_block_updates
            if state.stopping_reason is not None:
                block_history.append({
                    "updates": state.updates,
                    "block": state.block,
                    "gradient_work": counted.gradient_work,
                    "accepted": state.accepted,
                    "inner_iterations": state.inner_iterations,
                    "stopping_reason": state.stopping_reason,
                })
            if state.diagnostics is not None:
                diagnostics.append((counted.gradient_work, state.updates, dict(state.diagnostics)))
            # Probes consume work, but only accepted states are eligible for checkpoints.
            if not state.accepted or counted.gradient_work < next_work:
                continue
            record_checkpoint(state)
            next_work = (counted.gradient_work // work_interval + 1) * work_interval
    except FloatingPointError as error:
        failure = str(error)
    except (ValueError, np.linalg.LinAlgError) as error:
        failure = f"{type(error).__name__}: {error}"
    except GradientBudgetExceeded:
        budget_exhausted = True
    elapsed = perf_counter() - start
    return RunResult(
        checkpoints, selected if failure is None else None,
        selected_params if failure is None else None, elapsed, elapsed - monitoring_seconds,
        counted.gradient_work, diagnostics, failure,
        function_evaluations=counted.function_evaluations,
        hessian_evaluations=counted.hessian_evaluations,
        hessian_vector_products=counted.hessian_vector_products,
        hessian_triplet_work=counted.hessian_triplet_work,
        hvp_triplet_work=counted.hvp_triplet_work,
        data_passes=(
            counted.gradient_work / len(data.train_triplets)
            if len(data.train_triplets) else None
        ),
        completed_sweeps=completed_sweeps,
        accepted_block_updates=accepted_block_updates,
        gradient_evaluations=counted.gradient_evaluations,
        total_function_evaluations=counted.function_evaluations + counted.gradient_evaluations,
        block_history=block_history,
        stopping_reason=(
            "failure"
            if failure is not None

            else "gradient_budget"
            if budget_exhausted or (
                block_history
                and block_history[-1]["stopping_reason"]
                == "gradient_budget"
            )

            else "max_sweeps"
            if completed_sweeps is not None

            else "completed"
        ),
    )


def selection_key(results: list[RunResult]) -> tuple[float, float]:
    """Rank complete run groups by mean validation NDCG, then lower validation loss."""
    if not results or any(result.selected is None for result in results):
        raise ValueError("Every run must have a valid selected checkpoint")
    return (
        float(np.mean([result.selected.validation.ndcg_at_10 for result in results])),
        -float(np.mean([result.selected.validation_loss for result in results])),
    )
