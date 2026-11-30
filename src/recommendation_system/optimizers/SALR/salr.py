
"""Mini-batch SGD with the SALR sharpness-aware learning-rate schedule.

Based on Algorithms 2 and 3 of:
SALR: Sharpness-aware Learning Rate Scheduler for Improved Generalization.
Yue, Nouiehed, and Al Kontar (2021).
"""

from collections.abc import Iterator
from dataclasses import dataclass
import math

import numpy as np

from ...model import Parameters
from ...optimizer import (
    CountedObjective,
    Optimizer,
    TrainingState,
    shuffled_batches,
)


# ============================================================
# Parameter update
# ============================================================

def _step(
    params: Parameters,
    direction: Parameters,
    scale: float,
) -> Parameters:
    """Return new parameters without modifying the original ones."""

    with np.errstate(over="raise", invalid="raise"):
        result = Parameters(
            params.P + scale * direction.P,
            params.Q + scale * direction.Q,
            params.W + scale * direction.W,
            params.b + scale * direction.b,
        )

    if any(
        not np.isfinite(array).all()
        for array in vars(result).values()
    ):
        raise FloatingPointError(
            "SALR produced non-finite parameters"
        )

    return result


# ============================================================
# Normalized stochastic gradient
# ============================================================

def _normalized_batch_gradient(
    objective: CountedObjective,
    params: Parameters,
    batch: np.ndarray,
) -> Parameters:
    """Average individually normalized triplet gradients."""

    return objective.normalized_batch_gradient(
        params,
        batch,
    )


# ============================================================
# Sharpness estimation
# ============================================================

def _estimate_sharpness(
    objective: CountedObjective,
    params: Parameters,
    batch: np.ndarray,
    probe_step_size: float,
    ascent_steps: int,
    descent_steps: int,
) -> float:
    """Estimate stochastic sharpness using Algorithm 2."""

    # Both probes start from the current model parameters.
    # _step creates new parameters, so params is not modified.
    ascent = params
    descent = params

    # Normalized gradient ascent
    for _ in range(ascent_steps):

        direction = _normalized_batch_gradient(
            objective,
            ascent,
            batch,
        )

        ascent = _step(
            ascent,
            direction,
            probe_step_size,
        )

    # Normalized gradient descent
    for _ in range(descent_steps):

        direction = _normalized_batch_gradient(
            objective,
            descent,
            batch,
        )

        descent = _step(
            descent,
            direction,
            -probe_step_size,
        )

    # Evaluate both endpoints using the same mini-batch
    ascent_loss = objective.loss(ascent, batch)
    descent_loss = objective.loss(descent, batch)

    sharpness = float(ascent_loss - descent_loss)

    if not math.isfinite(sharpness):
        raise FloatingPointError(
            "SALR produced non-finite sharpness"
        )

    return sharpness


# ============================================================
# SGD-SALR optimizer
# ============================================================

@dataclass
class SALR(Optimizer):
    """Mini-batch SGD with sharpness-aware learning rates.

    Hyperparameters
    ---------------
    learning_rate:
        Base SGD learning rate (eta_0).

    probe_step_size:
        Normalized ascent/descent step size (gamma).

    ascent_steps:
        Number of gradient ascent probe steps (n2).

    descent_steps:
        Number of gradient descent probe steps (n1).

    probe_interval:
        Number of SGD updates between sharpness probes (c).

    max_epochs:
        Maximum number of training epochs.

    Notes
    -----
    - Uses plain SGD without momentum.
    - Uses the same batch for all probes and the SGD update.
    - Includes regularization in all objective evaluations.
    - Normalizes individual triplet gradients.
    - Includes each valid new sharpness in the running median.
    - Retains the previous valid learning rate between probes.
    - Counts all gradient work through CountedObjective.
    """

    learning_rate: float = 1.0
    probe_step_size: float = 0.01

    ascent_steps: int = 1
    descent_steps: int = 1

    probe_interval: int = 2
    max_epochs: int = 10

    # ========================================================
    # Hyperparameter validation
    # ========================================================

    def __post_init__(self) -> None:

        if (
            not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError(
                "SALR learning rate must be finite and positive"
            )

        if (
            not math.isfinite(self.probe_step_size)
            or self.probe_step_size <= 0
        ):
            raise ValueError(
                "SALR probe step size must be finite and positive"
            )

        integer_parameters = (
            "ascent_steps",
            "descent_steps",
            "probe_interval",
            "max_epochs",
        )

        for name in integer_parameters:

            value = getattr(self, name)

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                raise ValueError(
                    f"SALR {name} must be a positive integer"
                )

    # ========================================================
    # Training
    # ========================================================

    def train(
        self,
        objective: CountedObjective,
        initial: Parameters,
        triplets: np.ndarray,
        shuffle_rng: np.random.Generator,
    ) -> Iterator[TrainingState]:

        # Validate training triplets
        if (
            triplets.ndim != 2
            or triplets.shape[1] != 3
            or len(triplets) == 0
        ):
            raise ValueError(
                "Expected a nonempty array of "
                "(user, positive, comparison) rows"
            )

        # Copy the initial parameters
        params = Parameters(
            P=initial.P.copy(),
            Q=initial.Q.copy(),
            W=initial.W.copy(),
            b=initial.b.copy(),
        )

        # Initialize SALR state
        sharpness_history: list[float] = []

        updates = 0
        processed_triplets = 0

        sharpness = None
        median = None

        applied_rate = self.learning_rate

        probe_count = 0
        valid_probe_count = 0
        invalid_probe_count = 0

        # ====================================================
        # Training loop
        # ====================================================

        for epoch in range(self.max_epochs):

            for batch in shuffled_batches(
                triplets,
                shuffle_rng,
            ):

                batch_size = len(batch)

                # Diagnostics for the current update
                probe_performed = (
                    updates % self.probe_interval == 0
                )

                probe_status = "not_performed"
                probe_gradient_work = 0

                # ============================================
                # Step 1: Estimate local sharpness
                # ============================================

                if probe_performed:

                    probe_count += 1

                    work_before_probe = objective.gradient_work

                    sharpness = _estimate_sharpness(
                        objective=objective,
                        params=params,
                        batch=batch,
                        probe_step_size=self.probe_step_size,
                        ascent_steps=self.ascent_steps,
                        descent_steps=self.descent_steps,
                    )

                    probe_gradient_work = (
                        objective.gradient_work
                        - work_before_probe
                    )

                    # ========================================
                    # Step 2: Adapt the learning rate
                    # ========================================

                    if sharpness > 0:

                        # Include the new sharpness in the median
                        candidate_history = (
                            sharpness_history + [sharpness]
                        )

                        candidate_median = float(
                            np.median(candidate_history)
                        )

                        if (
                            not math.isfinite(candidate_median)
                            or candidate_median <= 0
                        ):
                            invalid_probe_count += 1
                            probe_status = "invalid_median"

                        else:

                            candidate_rate = (
                                self.learning_rate
                                * (sharpness / candidate_median)
                            )

                            if not math.isfinite(candidate_rate):
                                raise FloatingPointError(
                                    "SALR learning rate is non-finite"
                                )

                            if candidate_rate > 0:

                                sharpness_history.append(
                                    sharpness
                                )

                                median = candidate_median
                                applied_rate = candidate_rate

                                valid_probe_count += 1
                                probe_status = "valid"

                            else:

                                invalid_probe_count += 1
                                probe_status = (
                                    "invalid_learning_rate"
                                )

                    else:

                        # Finite but nonpositive sharpness:
                        # retain the previous valid learning rate.
                        invalid_probe_count += 1
                        probe_status = "nonpositive_sharpness"

                # ============================================
                # Step 3: Perform the actual SGD update
                # ============================================

                batch_loss, gradient = objective.loss_and_grad(
                    params,
                    batch,
                )

                params = _step(
                    params,
                    gradient,
                    -applied_rate,
                )

                updates += 1
                processed_triplets += batch_size

                # ============================================
                # Step 4: Record training diagnostics
                # ============================================

                diagnostics = {
                    "epoch": epoch + 1,
                    "update": updates,
                    "batch_size": batch_size,

                    # Loss before the SGD update
                    "batch_loss": float(batch_loss),

                    # Learning rate information
                    "base_learning_rate": self.learning_rate,
                    "learning_rate": applied_rate,
                    "learning_rate_ratio": (
                        applied_rate / self.learning_rate
                    ),

                    # Sharpness information
                    "sharpness": sharpness,
                    "median_sharpness": median,
                    "sharpness_history_size": len(
                        sharpness_history
                    ),

                    # Probe information
                    "probe_performed": probe_performed,
                    "probe_status": probe_status,
                    "probe_count": probe_count,
                    "valid_probe_count": valid_probe_count,
                    "invalid_probe_count": invalid_probe_count,

                    # Computational work
                    "probe_gradient_work": probe_gradient_work,
                    "sgd_gradient_work": batch_size,
                    "gradient_work": objective.gradient_work,
                    "processed_triplets": processed_triplets,

                    # Actual passes through the training data
                    "training_data_passes": (
                        processed_triplets / len(triplets)
                    ),

                    # Gradient-equivalent full-data passes
                    "gradient_equivalent_passes": (
                        objective.gradient_work / len(triplets)
                    ),
                }

                # ============================================
                # Step 5: Return the accepted model state
                # ============================================

                yield TrainingState(
                    params=params,
                    updates=updates,
                    data_passes=(
                        objective.gradient_work / len(triplets)
                    ),
                    diagnostics=diagnostics,
                )
