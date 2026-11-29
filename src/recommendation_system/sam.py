"""Sharpness-aware minimization with a plain SGD outer step."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .model import Parameters
from .optimizer import CountedObjective, Optimizer, TrainingState


@dataclass
class SAM(Optimizer):
    """Configure the mini-batch learning rate, L2 radius, and epoch count."""

    learning_rate: float = 0.1
    radius: float = 0.05
    epochs: int = 3
    batch_size: int = 256
    max_gradient_work: int | None = None
    gradient_tolerance: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Expected a finite, positive learning rate")
        if not np.isfinite(self.radius) or self.radius < 0:
            raise ValueError("Expected a finite, nonnegative radius")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, (int, np.integer)):
            raise ValueError("Expected an integer epoch count")
        if self.gradient_tolerance is not None and (not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance <= 0):
            raise ValueError("Expected positive finite gradient tolerance")
        if self.batch_size < 1 or (self.max_gradient_work is not None and self.max_gradient_work < 1):
            raise ValueError("Batch size and work budget must be positive")
        if self.epochs < 1:
            raise ValueError("Expected at least one epoch")

    def _perturb(self, params: Parameters, gradient: Parameters) -> Parameters:
        # Normalize all four blocks together to get a single L2 perturbation.
        norm = np.sqrt(sum(np.vdot(block, block) for block in vars(gradient).values()))
        if norm == 0 or self.radius == 0:
            return params

        return Parameters(**{
            name: block + self.radius * (getattr(gradient, name) / norm)
            for name, block in vars(params).items()
        })

    def _step(
        self, objective: CountedObjective, params: Parameters, batch: np.ndarray,
    ) -> Parameters:
        _, gradient = objective.loss_and_grad(params, batch)
        perturbed = self._perturb(params, gradient)
        if perturbed is not params:
            _, gradient = objective.loss_and_grad(perturbed, batch)

        # Apply the gradient at the perturbed point to the original iterate.
        return Parameters(**{
            name: block - self.learning_rate * getattr(gradient, name)
            for name, block in vars(params).items()
        })

    def train(
        self,
        objective: CountedObjective,
        initial: Parameters,
        triplets: np.ndarray,
        shuffle_rng: np.random.Generator,
    ) -> Iterator[TrainingState]:
        if len(triplets) == 0:
            raise ValueError("Training triplets must not be empty")
        params = initial
        updates = examples_seen = 0
        for _ in range(self.epochs):
            order = shuffle_rng.permutation(len(triplets))
            for start in range(0, len(order), self.batch_size):
                batch = triplets[order[start:start + self.batch_size]]
                cost = len(batch) * (2 if self.radius > 0 else 1)
                if self.max_gradient_work is not None and objective.gradient_work + cost > self.max_gradient_work:
                    return
                params = self._step(objective, params, batch)
                updates += 1
                examples_seen += len(batch)
                yield TrainingState(params, updates, examples_seen / len(triplets))
            if self.gradient_tolerance is not None:
                if self.max_gradient_work is not None and objective.gradient_work + len(triplets) > self.max_gradient_work:
                    return
                _, gradient = objective.loss_and_grad(params, triplets)
                norm = float(np.sqrt(sum(np.vdot(a, a) for a in vars(gradient).values())))
                yield TrainingState(params, updates, examples_seen / len(triplets), {"full_gradient_norm": norm})
                if norm <= self.gradient_tolerance:
                    return
