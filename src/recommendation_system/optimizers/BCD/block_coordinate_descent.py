from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from ...model import Parameters
from ...objective import PairwiseObjective
from ...optimizer import CountedObjective, Optimizer, TrainingState
from ..armijo import gradient_descent_armijo
from ..gradient_descent import gradient_descent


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
    optimization result with an ``x`` array.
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

        for _ in range(self.max_sweeps):
            p_initial = params.P.copy()

            def p_params(vector: np.ndarray) -> Parameters:
                return Parameters(
                    vector.reshape(params.P.shape), params.Q, params.W, params.b,
                )

            def p_loss(vector: np.ndarray) -> float:
                objective.function_evaluations += 1
                return objective.loss(p_params(vector), triplets)

            def p_loss_and_grad(vector: np.ndarray) -> tuple[float, np.ndarray]:
                loss, gradient = objective.loss_and_grad(p_params(vector), triplets)
                return loss, gradient.P

            def p_hessian(vector: np.ndarray) -> np.ndarray:
                objective.hessian_evaluations += 1
                objective.hessian_triplet_work += len(triplets)
                return pairwise_objective.hessian_P(p_params(vector), triplets)

            p_result = self.p_optimizer(
                loss_function=p_loss,
                loss_and_grad=p_loss_and_grad,
                x0=p_initial,
                hessian_function=p_hessian,
                **self.p_optimizer_settings,
            )
            params.P = _optimized_array(p_result, p_initial.shape)
            updates += 1
            yield TrainingState(_copy_parameters(params), updates, data_passes=float(updates))

            qwb_initial = _pack_qwb(params)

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
                loss, gradient = objective.loss_and_grad(qwb_params(vector), triplets)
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

            qwb_result = self.qwb_optimizer(
                loss_function=qwb_loss,
                loss_and_grad=qwb_loss_and_grad,
                x0=qwb_initial,
                hessian_vector_product=qwb_hessian_vector_product,
                **self.qwb_optimizer_settings,
            )
            params = qwb_params(_optimized_vector(qwb_result, qwb_initial.size))
            updates += 1
            yield TrainingState(_copy_parameters(params), updates, data_passes=float(updates))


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
