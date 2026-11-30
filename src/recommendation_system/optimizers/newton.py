# Newton and Newton-CG optimization routines

import numpy as np
from time import perf_counter
from dataclasses import dataclass

from .gradient_descent import (
    GDResult,
    DEFAULT_TOLERANCE,
)

from .armijo import (
    DEFAULT_ALPHA,
    DEFAULT_C,
    DEFAULT_BETA,
    DEFAULT_MAX_BACKTRACKS,
    LineSearchError,
)

DEFAULT_CG_TOLERANCE = 1e-4
DEFAULT_MAX_CG_ITERATIONS = 100

@dataclass
class NewtonResult(GDResult):
    function_evaluations: int
    hessian_evaluations: int
    hessian_vector_products: int
    cg_iterations: int
    backtracking_steps: int
    gradient_fallbacks: int
    step_sizes: list

def newton_direction(
    gradient: np.ndarray,
    hessian: np.ndarray,
) -> np.ndarray:
    """Solve H d = -g.

    Supports both a full Hessian and independent
    small Hessian blocks, such as the Hessian of P.
    """

    gradient = np.asarray(gradient, dtype=np.float64)
    hessian = np.asarray(hessian, dtype=np.float64)

    if not np.isfinite(hessian).all():
        raise FloatingPointError("Non-finite Hessian")

    # Independent Hessian blocks
    # Example: gradient (170, 32)
    # Hessian (170, 32, 32)
    if gradient.ndim == 2:
        n, k = gradient.shape

        if hessian.shape == (n, k, k):
            direction = np.linalg.solve(
                hessian,
                -gradient[..., None],
            )

            return direction[..., 0]

    # General dense Hessian
    n = gradient.size

    if hessian.shape != (n, n):
        raise ValueError("Invalid Hessian shape")

    direction = np.linalg.solve(
        hessian,
        -gradient.ravel(),
    )

    return direction.reshape(gradient.shape)


# ==========================================================
# CONJUGATE GRADIENT FOR THE NEWTON SYSTEM
# ==========================================================

def conjugate_gradient(
    hessian_vector_product,
    rhs: np.ndarray,
    tolerance: float = DEFAULT_CG_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_CG_ITERATIONS,
):
    """Approximately solve H d = rhs using CG.

    The Hessian is accessed only through H @ v.
    """

    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("CG tolerance must be between 0 and 1")

    if max_iterations < 1:
        raise ValueError("Maximum CG iterations must be positive")

    rhs = np.asarray(rhs, dtype=np.float64)

    if not np.isfinite(rhs).all():
        raise FloatingPointError("Non-finite CG right-hand side")

    # Initial direction: d = 0
    d = np.zeros_like(rhs)

    # Initial residual: r = rhs - H @ d = rhs
    r = rhs.copy()
    p = r.copy()

    rr = float(np.sum(r * r))
    rhs_norm = float(np.linalg.norm(rhs))

    threshold = tolerance * rhs_norm

    hvp_count = 0

    if np.sqrt(rr) <= threshold:
        return d, 0, hvp_count

    for iteration in range(1, max_iterations + 1):

        # Hessian-vector product
        Hp = np.asarray(hessian_vector_product(p))
        hvp_count += 1

        if Hp.shape != p.shape:
            raise ValueError("Invalid Hessian-vector product shape")

        if not np.isfinite(Hp).all():
            raise FloatingPointError("Non-finite Hessian-vector product")

        curvature = float(np.sum(p * Hp))

        # Detect non-positive curvature
        if curvature <= 0:
            return d, iteration - 1, hvp_count

        # CG step size
        alpha = rr / curvature

        # Update solution
        d = d + alpha * p

        # Update residual
        r = r - alpha * Hp

        rr_new = float(np.sum(r * r))

        # Check convergence of the linear system
        if np.sqrt(rr_new) <= threshold:
            return d, iteration, hvp_count

        # Update conjugate direction
        beta = rr_new / rr
        p = r + beta * p

        rr = rr_new

    return d, max_iterations, hvp_count

def newton_backtracking(
    loss_function,
    x: np.ndarray,
    loss: float,
    gradient: np.ndarray,
    direction: np.ndarray,
    alpha_0: float = DEFAULT_ALPHA,
    c: float = DEFAULT_C,
    beta: float = DEFAULT_BETA,
    max_backtracks: int = DEFAULT_MAX_BACKTRACKS,
):
    """Find an acceptable step along the Newton direction."""

    alpha = alpha_0

    directional_derivative = float(
        np.sum(gradient * direction)
    )

    if directional_derivative >= 0:
        raise ValueError("Newton direction is not a descent direction")

    function_evaluations = 0

    for backtracks in range(max_backtracks + 1):

        # Candidate point
        x_trial = x + alpha * direction

        if not np.isfinite(x_trial).all():
            alpha *= beta
            continue

        # Evaluate candidate objective
        function_evaluations += 1

        try:
            trial_loss = loss_function(x_trial)
        except FloatingPointError:
            alpha *= beta
            continue

        # General Armijo condition
        armijo_bound = (
            loss + c * alpha * directional_derivative
        )

        if (
            np.isfinite(trial_loss)
            and trial_loss <= armijo_bound
        ):
            return (
                alpha,
                x_trial,
                function_evaluations,
                backtracks,
            )

        # Reduce step size
        alpha *= beta

    raise LineSearchError(
        "Newton backtracking failed to find an acceptable step"
    )

def newton(
    loss_function,
    loss_and_grad,
    x0: np.ndarray,
    hessian_function=None,
    hessian_vector_product=None,
    alpha_0: float = DEFAULT_ALPHA,
    c: float = DEFAULT_C,
    beta: float = DEFAULT_BETA,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = 100,
    max_backtracks: int = DEFAULT_MAX_BACKTRACKS,
    cg_tolerance: float = DEFAULT_CG_TOLERANCE,
    max_cg_iterations: int = DEFAULT_MAX_CG_ITERATIONS,
) -> NewtonResult:
    """Minimize a function using damped Newton or Newton-CG.

    hessian_function(x):
        Returns the explicit Hessian.

    hessian_vector_product(x, v):
        Returns H(x) @ v without constructing H.

    Exactly one of these must be supplied.
    """

    # ======================================================
    # VALIDATE PARAMETERS
    # ======================================================

    if (hessian_function is None) == (
        hessian_vector_product is None
    ):
        raise ValueError(
            "Provide exactly one Hessian representation"
        )

    if not np.isfinite(alpha_0) or alpha_0 <= 0:
        raise ValueError("Initial step size must be finite and positive")

    if not 0 < c < 1:
        raise ValueError("Armijo parameter c must be between 0 and 1")

    if not 0 < beta < 1:
        raise ValueError("Beta must be between 0 and 1")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be finite and positive")

    if max_iterations < 1:
        raise ValueError("Maximum iterations must be positive")

    if max_backtracks < 0:
        raise ValueError("Maximum backtracks must be nonnegative")

    if not 0 < cg_tolerance < 1:
        raise ValueError("Invalid CG tolerance")

    if max_cg_iterations < 1:
        raise ValueError("Maximum CG iterations must be positive")

    start_time = perf_counter()

    x = np.array(x0, dtype=np.float64, copy=True)

    history = []
    step_sizes = []

    gradient_evaluations = 0
    function_evaluations = 0
    hessian_evaluations = 0
    hvp_count = 0
    total_cg_iterations = 0
    total_backtracking_steps = 0
    gradient_fallbacks = 0

    converged = False

    for iteration in range(max_iterations + 1):

        # Evaluate objective and gradient
        gradient_evaluations += 1
        function_evaluations += 1

        loss, gradient = loss_and_grad(x)

        gradient = np.asarray(
            gradient,
            dtype=np.float64,
        )

        if gradient.shape != x.shape:
            raise ValueError("Invalid gradient shape")

        if (
            not np.isfinite(loss)
            or not np.isfinite(gradient).all()
            or not np.isfinite(x).all()
        ):
            raise FloatingPointError(
                "Newton encountered non-finite values"
            )

        # Calculate gradient norm
        gradient_norm = float(
            np.linalg.norm(gradient)
        )

        # Record convergence metrics
        history.append({
            "iteration": iteration,
            "loss": float(loss),
            "gradient_norm": gradient_norm,
            "gradient_evaluations": gradient_evaluations,
            "function_evaluations": function_evaluations,
            "hessian_evaluations": hessian_evaluations,
            "hessian_vector_products": hvp_count,
            "cg_iterations": total_cg_iterations,
            "backtracking_steps": total_backtracking_steps,
            "gradient_fallbacks": gradient_fallbacks,
            "elapsed_seconds": perf_counter() - start_time,
        })

        # Check convergence
        if gradient_norm <= tolerance:
            converged = True
            break

        # Check iteration limit
        if iteration == max_iterations:
            break

        if hessian_function is not None:

            # DIRECT NEWTON
            hessian_evaluations += 1

            H = hessian_function(x)

            try:
                direction = newton_direction(
                    gradient,
                    H,
                )

            except np.linalg.LinAlgError:

                # Singular Hessian: use GD direction
                direction = -gradient
                gradient_fallbacks += 1

        else:

            # NEWTON-CG
            def current_hvp(v):
                return hessian_vector_product(x, v)

            direction, cg_iters, hvps = (
                conjugate_gradient(
                    hessian_vector_product=current_hvp,
                    rhs=-gradient,
                    tolerance=cg_tolerance,
                    max_iterations=max_cg_iterations,
                )
            )

            total_cg_iterations += cg_iters
            hvp_count += hvps

        directional_derivative = float(
            np.sum(gradient * direction)
        )

        if (
            not np.isfinite(direction).all()
            or not np.isfinite(directional_derivative)
            or directional_derivative >= 0
        ):
            direction = -gradient
            gradient_fallbacks += 1

        alpha, x_trial, evaluations, backtracks = (
            newton_backtracking(
                loss_function=loss_function,
                x=x,
                loss=loss,
                gradient=gradient,
                direction=direction,
                alpha_0=alpha_0,
                c=c,
                beta=beta,
                max_backtracks=max_backtracks,
            )
        )

        function_evaluations += evaluations
        total_backtracking_steps += backtracks

        # Accept new parameters
        x = x_trial

        step_sizes.append(alpha)

    elapsed_seconds = perf_counter() - start_time

    return NewtonResult(
        x=x,
        loss=float(loss),
        gradient_norm=gradient_norm,
        iterations=iteration,
        gradient_evaluations=gradient_evaluations,
        elapsed_seconds=elapsed_seconds,
        converged=converged,
        history=history,
        function_evaluations=function_evaluations,
        hessian_evaluations=hessian_evaluations,
        hessian_vector_products=hvp_count,
        cg_iterations=total_cg_iterations,
        backtracking_steps=total_backtracking_steps,
        gradient_fallbacks=gradient_fallbacks,
        step_sizes=step_sizes,
    )
