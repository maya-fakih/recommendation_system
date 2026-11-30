"""Training interface shared by SGD, SAM, SALR, and block coordinate descent."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .model import Parameters
from .objective import PairwiseObjective


BATCH_SIZE = 256


class GradientBudgetExceeded(Exception):
    """A gradient call would exceed the configured triplet-work budget."""


def shuffled_batches(
    triplets: np.ndarray, rng: np.random.Generator,
) -> Iterator[np.ndarray]:
    """Shuffle one pass of training triplets and keep the final partial batch."""
    order = rng.permutation(len(triplets))
    for start in range(0, len(order), BATCH_SIZE):
        yield triplets[order[start:start + BATCH_SIZE]]


class CountedObjective:
    """Count triplets in every gradient call, including probes and trial steps."""

    def __init__(self, objective: PairwiseObjective, max_gradient_work: int | None = None):
        if max_gradient_work is not None and max_gradient_work < 0:
            raise ValueError("Gradient-work budget must be nonnegative")
        self._objective = objective
        self.max_gradient_work = max_gradient_work
        self.gradient_work = 0
        self.gradient_evaluations = 0
        self.function_evaluations = 0
        self.hessian_evaluations = 0
        self.hessian_vector_products = 0
        self.hessian_triplet_work = 0
        self.hvp_triplet_work = 0

    @property
    def objective(self) -> PairwiseObjective:
        """Return the wrapped objective for optimizer-specific derivatives."""
        return self._objective

    def loss(
        self,
        params: Parameters,
        triplets: np.ndarray,
    ) -> float:

        self.function_evaluations += 1

        loss = self._objective.loss(params, triplets)

        if not np.isfinite(loss):
            raise FloatingPointError(
                "Non-finite objective loss"
            )

        return loss

    def loss_and_grad(self, params: Parameters, triplets: np.ndarray) -> tuple[float, Parameters]:
        if (self.max_gradient_work is not None
                and self.gradient_work + len(triplets) > self.max_gradient_work):
            raise GradientBudgetExceeded("Gradient-work budget exhausted")
        # Charge work before evaluation so failed probes still count.
        self.gradient_work += len(triplets)
        self.gradient_evaluations += 1
        loss, gradient = self._objective.loss_and_grad(params, triplets)
        if not np.isfinite(loss) or any(
            not np.isfinite(array).all() for array in vars(gradient).values()
        ):
            raise FloatingPointError("Non-finite loss or gradient")
        return loss, gradient

    def normalized_batch_gradient(
        self,
        params: Parameters,
        triplets: np.ndarray,
    ) -> Parameters:
        """Evaluate and count a vectorized SALR probe."""

        work = len(triplets)

        if (
            self.max_gradient_work is not None
            and self.gradient_work + work
            > self.max_gradient_work
        ):
            raise GradientBudgetExceeded(
                "Gradient-work budget exhausted"
            )

        # Charge every individual triplet gradient.
        self.gradient_work += work

        # One vectorized gradient function call.
        self.gradient_evaluations += 1

        gradient = (
            self._objective.normalized_batch_gradient(
                params,
                triplets,
            )
        )

        if any(
            not np.isfinite(array).all()
            for array in vars(gradient).values()
        ):
            raise FloatingPointError(
                "Non-finite normalized gradient"
            )

        return gradient


@dataclass
class TrainingState:
    """One accepted iterate, with optimizer-specific diagnostics if applicable."""

    params: Parameters
    updates: int
    data_passes: float | None = None
    diagnostics: dict[str, float] | None = None
    completed_sweeps: int | None = None
    accepted_block_updates: int | None = None
    accepted: bool = True
    inner_iterations: int | None = None
    stopping_reason: str | None = None
    block: str | None = None


class Optimizer(ABC):
    """Subclasses implement updates and stopping with their own settings."""

    @abstractmethod
    def train(
        self,
        objective: CountedObjective,
        initial: Parameters,
        triplets: np.ndarray,
        shuffle_rng: np.random.Generator,
    ) -> Iterator[TrainingState]:
        """Yield each accepted update or block solve. Use the objective for every gradient call."""
        raise NotImplementedError
