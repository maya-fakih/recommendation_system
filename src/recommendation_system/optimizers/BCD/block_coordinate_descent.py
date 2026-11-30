from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from ...model import Parameters
from ...objective import PairwiseObjective
from ...optimizer import CountedObjective, GradientBudgetExceeded, Optimizer, TrainingState
from ..armijo import LineSearchError, gradient_descent_armijo
from ..gradient_descent import gradient_descent
from ..newton import newton


InnerOptimizer = Callable[..., object]


def gradient_descent_optimizer(
    *,
    loss_function: Callable[[np.ndarray], float],
    loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    **settings: object,
) -> object:
    """Adapt fixed-step gradient descent to the BCD inner-optimizer interface."""
    del loss_function
    settings.pop("hessian_function", None)
    settings.pop("hessian_vector_product", None)
    return gradient_descent(loss_and_grad=loss_and_grad, x0=x0, **settings)


def armijo_gradient_descent_optimizer(
    *,
    loss_function: Callable[[np.ndarray], float],
    loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    **settings: object,
) -> object:
    """Adapt Armijo gradient descent to the BCD inner-optimizer interface."""
    settings.pop("hessian_function", None)
    settings.pop("hessian_vector_product", None)
    return gradient_descent_armijo(
        loss_function=loss_function,
        loss_and_grad=loss_and_grad,
        x0=x0,
        **settings,
    )


@dataclass
class BlockCoordinateDescent(Optimizer):
    """Alternate optimization of P and the coupled Q/W/b parameter block.

    Each inner optimizer is called with keyword arguments ``loss_function``,
    ``loss_and_grad`` and ``x0``. The P optimizer additionally receives a
    ``hessian_function``; the Q/W/b optimizer receives a
    ``hessian_vector_product``. An inner optimizer must return an array or an
    optimization result with an ``x`` array. A candidate is retained only if
    it does not increase the objective.
    """

    p_optimizer: InnerOptimizer
    qwb_optimizer: InnerOptimizer
    max_sweeps: int = 10
    p_optimizer_settings: dict[str, object] = field(default_factory=dict)
    qwb_optimizer_settings: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_sweeps < 1:
            raise ValueError("Maximum BCD sweeps must be positive")
        if not callable(self.p_optimizer) or not callable(self.qwb_optimizer):
            raise TypeError("Both BCD block optimizers must be callable")

    def train(
        self,
        objective: CountedObjective,
        initial: Parameters,
        triplets: np.ndarray,
        shuffle_rng: np.random.Generator,
    ) -> Iterator[TrainingState]:
        """Optimize P, then Q/W/b, using the full training triplets per solve."""
        del shuffle_rng
        if triplets.ndim != 2 or triplets.shape[1] != 3 or len(triplets) == 0:
            raise ValueError("Expected a nonempty array of (user, positive, comparison) rows")
        if not isinstance(objective.objective, PairwiseObjective):
            raise TypeError("BlockCoordinateDescent requires a PairwiseObjective")

        pairwise_objective = objective.objective
        params = _copy_parameters(initial)
        updates = 0
        accepted_block_updates = 0

        for sweep in range(self.max_sweeps):
            p_initial = params.P.copy()
            p_last = None
            p_evaluated = None
            p_gradient_calls = 0

            def p_params(vector: np.ndarray) -> Parameters:
                return Parameters(
                    vector.reshape(params.P.shape), params.Q, params.W, params.b,
                )

            def p_loss(vector: np.ndarray) -> float:
                objective.function_evaluations += 1
                return objective.loss(p_params(vector), triplets)

            def p_loss_and_grad(vector: np.ndarray) -> tuple[float, np.ndarray]:
                nonlocal p_last, p_evaluated, p_gradient_calls
                try:
                    loss, gradient = objective.loss_and_grad(p_params(vector), triplets)
                except GradientBudgetExceeded:
                    p_last = vector.copy()
                    raise
                p_last = vector.copy()
                p_evaluated = p_last
                p_gradient_calls += 1
                return loss, gradient.P

            def p_hessian(vector: np.ndarray) -> np.ndarray:
                objective.hessian_evaluations += 1
                objective.hessian_triplet_work += len(triplets)
                return pairwise_objective.hessian_P(p_params(vector), triplets)

            p_initial_loss = p_loss(p_initial)
            p_budget_exhausted = False
            p_error = None
            p_recovered_previous = False
            try:
                p_result = self.p_optimizer(
                    loss_function=p_loss,
                    loss_and_grad=p_loss_and_grad,
                    x0=p_initial.copy(),
                    hessian_function=p_hessian,
                    **self.p_optimizer_settings,
                )
            except GradientBudgetExceeded:
                p_budget_exhausted = True
                p_result = (
                    p_last if self.p_optimizer in (
                        gradient_descent_optimizer, armijo_gradient_descent_optimizer, newton,
                    ) and p_last is not None else p_initial
                )
            except FloatingPointError as error:
                p_error = error
                p_result = p_initial
            try:
                p_candidate = _optimized_array(p_result, p_initial.shape)
                p_accepted = (
                    p_error is None
                    and (not p_budget_exhausted or not np.array_equal(p_candidate, p_initial))
                    and p_loss(p_candidate) <= p_initial_loss
                )
                if (p_budget_exhausted and not p_accepted and p_evaluated is not None
                        and self.p_optimizer in (
                            gradient_descent_optimizer, armijo_gradient_descent_optimizer, newton,
                        ) and not np.array_equal(p_evaluated, p_initial)):
                    p_candidate = p_evaluated
                    p_accepted = p_loss(p_candidate) <= p_initial_loss
                    p_recovered_previous = p_accepted
            except FloatingPointError as error:
                p_error = error
                p_accepted = False
            if p_accepted:
                params.P = p_candidate
                accepted_block_updates += 1
            updates += 1
            yield TrainingState(
                _copy_parameters(params), updates,
                data_passes=objective.gradient_work / len(triplets),
                completed_sweeps=sweep,
                accepted_block_updates=accepted_block_updates,
                accepted=p_accepted,
                inner_iterations=(
                    max(0, p_gradient_calls - int(p_recovered_previous))
                    if p_budget_exhausted and self.p_optimizer in (
                        gradient_descent_optimizer, armijo_gradient_descent_optimizer, newton,
                    ) else max(0, p_gradient_calls - 1) if p_error is not None
                    else getattr(p_result, "iterations", None)
                ),
                stopping_reason=(
                    "line_search_failure" if isinstance(p_error, LineSearchError) else
                    "numerical_failure" if p_error is not None else
                    "gradient_budget" if p_budget_exhausted else
                    "gradient_tolerance" if getattr(p_result, "converged", False) else
                    "max_iterations" if hasattr(p_result, "iterations") else "unknown"
                ),
                block="P",
            )
            if p_error is not None:
                raise p_error
            if p_budget_exhausted:
                return

            qwb_initial = _pack_qwb(params)
            qwb_last = None
            qwb_evaluated = None
            qwb_gradient_calls = 0

            def qwb_params(vector: np.ndarray) -> Parameters:
                q_size = params.Q.size
                w_size = params.W.size
                return Parameters(
                    params.P,
                    vector[:q_size].reshape(params.Q.shape),
                    vector[q_size:q_size + w_size].reshape(params.W.shape),
                    vector[q_size + w_size:].reshape(params.b.shape),
                )

            def qwb_loss(vector: np.ndarray) -> float:
                objective.function_evaluations += 1
                return objective.loss(qwb_params(vector), triplets)

            def qwb_loss_and_grad(vector: np.ndarray) -> tuple[float, np.ndarray]:
                nonlocal qwb_last, qwb_evaluated, qwb_gradient_calls
                try:
                    loss, gradient = objective.loss_and_grad(qwb_params(vector), triplets)
                except GradientBudgetExceeded:
                    qwb_last = vector.copy()
                    raise
                qwb_last = vector.copy()
                qwb_evaluated = qwb_last
                qwb_gradient_calls += 1
                return loss, _pack_qwb(gradient)

            def qwb_hessian_vector_product(
                vector: np.ndarray, direction: np.ndarray,
            ) -> np.ndarray:
                current = qwb_params(vector)
                direction_q, direction_w, direction_b = _unpack_qwb_direction(
                    current, direction,
                )
                objective.hessian_vector_products += 1
                objective.hvp_triplet_work += len(triplets)
                product_q, product_w, product_b = pairwise_objective.hessian_vector_QWb(
                    current, triplets, direction_q, direction_w, direction_b,
                )
                return np.concatenate((
                    product_q.ravel(), product_w.ravel(), product_b.ravel(),
                ))

            qwb_initial_loss = qwb_loss(qwb_initial)
            qwb_budget_exhausted = False
            qwb_error = None
            qwb_recovered_previous = False
            try:
                qwb_result = self.qwb_optimizer(
                    loss_function=qwb_loss,
                    loss_and_grad=qwb_loss_and_grad,
                    x0=qwb_initial.copy(),
                    hessian_vector_product=qwb_hessian_vector_product,
                    **self.qwb_optimizer_settings,
                )
            except GradientBudgetExceeded:
                qwb_budget_exhausted = True
                qwb_result = (
                    qwb_last if self.qwb_optimizer in (
                        gradient_descent_optimizer, armijo_gradient_descent_optimizer, newton,
                    ) and qwb_last is not None else qwb_initial
                )
            except FloatingPointError as error:
                qwb_error = error
                qwb_result = qwb_initial
            try:
                qwb_candidate = _optimized_vector(qwb_result, qwb_initial.size)
                qwb_accepted = (
                    qwb_error is None
                    and (not qwb_budget_exhausted or not np.array_equal(qwb_candidate, qwb_initial))
                    and qwb_loss(qwb_candidate) <= qwb_initial_loss
                )
                if (qwb_budget_exhausted and not qwb_accepted and qwb_evaluated is not None
                        and self.qwb_optimizer in (
                            gradient_descent_optimizer, armijo_gradient_descent_optimizer, newton,
                        ) and not np.array_equal(qwb_evaluated, qwb_initial)):
                    qwb_candidate = qwb_evaluated
                    qwb_accepted = qwb_loss(qwb_candidate) <= qwb_initial_loss
                    qwb_recovered_previous = qwb_accepted
            except FloatingPointError as error:
                qwb_error = error
                qwb_accepted = False
            if qwb_accepted:
                params = qwb_params(qwb_candidate)
                accepted_block_updates += 1
            updates += 1
            yield TrainingState(
                _copy_parameters(params), updates,
                data_passes=objective.gradient_work / len(triplets),
                completed_sweeps=sweep if qwb_budget_exhausted or qwb_error is not None else sweep + 1,
                accepted_block_updates=accepted_block_updates,
                accepted=qwb_accepted,
                inner_iterations=(
                    max(0, qwb_gradient_calls - int(qwb_recovered_previous))
                    if qwb_budget_exhausted and self.qwb_optimizer in (
                        gradient_descent_optimizer, armijo_gradient_descent_optimizer, newton,
                    ) else max(0, qwb_gradient_calls - 1) if qwb_error is not None
                    else getattr(qwb_result, "iterations", None)
                ),
                stopping_reason=(
                    "line_search_failure" if isinstance(qwb_error, LineSearchError) else
                    "numerical_failure" if qwb_error is not None else
                    "gradient_budget" if qwb_budget_exhausted else
                    "gradient_tolerance" if getattr(qwb_result, "converged", False) else
                    "max_iterations" if hasattr(qwb_result, "iterations") else "unknown"
                ),
                block="QWB",
            )
            if qwb_error is not None:
                raise qwb_error
            if qwb_budget_exhausted:
                return


def _copy_parameters(params: Parameters) -> Parameters:
    return Parameters(params.P.copy(), params.Q.copy(), params.W.copy(), params.b.copy())


def _pack_qwb(params: Parameters) -> np.ndarray:
    return np.concatenate((params.Q.ravel(), params.W.ravel(), params.b.ravel()))


def _unpack_qwb_direction(
    params: Parameters,
    vector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_size = params.Q.size
    w_size = params.W.size
    return (
        vector[:q_size].reshape(params.Q.shape),
        vector[q_size:q_size + w_size].reshape(params.W.shape),
        vector[q_size + w_size:].reshape(params.b.shape),
    )


def _optimized_vector(result: object, expected_size: int) -> np.ndarray:
    vector = np.asarray(getattr(result, "x", result), dtype=np.float64)
    if vector.shape != (expected_size,):
        raise ValueError("Inner optimizer returned a vector with an invalid shape")
    if not np.isfinite(vector).all():
        raise FloatingPointError("Inner optimizer returned non-finite parameters")
    return vector.copy()


def _optimized_array(result: object, expected_shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(getattr(result, "x", result), dtype=np.float64)
    if array.shape != expected_shape:
        raise ValueError("Inner optimizer returned parameters with an invalid shape")
    if not np.isfinite(array).all():
        raise FloatingPointError("Inner optimizer returned non-finite parameters")
    return array.copy()
