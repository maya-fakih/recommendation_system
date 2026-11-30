"""Ready-to-run block-coordinate descent experiment configurations."""

from .block_coordinate_descent import (
    BlockCoordinateDescent,
    armijo_gradient_descent_optimizer,
    gradient_descent_optimizer,
)
from ..newton import newton


def make_bcd_gd(
    *,
    max_sweeps: int = 10,
    p_settings: dict[str, object] | None = None,
    qwb_settings: dict[str, object] | None = None,
) -> BlockCoordinateDescent:
    """Use fixed-step gradient descent for both blocks."""
    return BlockCoordinateDescent(
        p_optimizer=gradient_descent_optimizer,
        qwb_optimizer=gradient_descent_optimizer,
        max_sweeps=max_sweeps,
        p_optimizer_settings=dict(p_settings) if p_settings is not None else {
            "learning_rate": 1.0,
            "max_iterations": 5,
            "tolerance": 1e-6,
        },
        qwb_optimizer_settings=dict(qwb_settings) if qwb_settings is not None else {
            "learning_rate": 1.0,
            "max_iterations": 5,
            "tolerance": 1e-6,
        },
    )


def make_bcd_armijo(
    *,
    max_sweeps: int = 10,
    p_settings: dict[str, object] | None = None,
    qwb_settings: dict[str, object] | None = None,
) -> BlockCoordinateDescent:
    """Use Armijo gradient descent for both blocks."""
    return BlockCoordinateDescent(
        p_optimizer=armijo_gradient_descent_optimizer,
        qwb_optimizer=armijo_gradient_descent_optimizer,
        max_sweeps=max_sweeps,
        p_optimizer_settings=dict(p_settings) if p_settings is not None else {
            "alpha_0": 1.0,
            "c": 1e-4,
            "beta": 0.5,
            "max_iterations": 5,
            "tolerance": 1e-6,
        },
        qwb_optimizer_settings=dict(qwb_settings) if qwb_settings is not None else {
            "alpha_0": 1.0,
            "c": 1e-4,
            "beta": 0.5,
            "max_iterations": 5,
            "tolerance": 1e-6,
        },
    )


def make_bcd_newton(
    *,
    max_sweeps: int = 10,
    p_settings: dict[str, object] | None = None,
    qwb_settings: dict[str, object] | None = None,
) -> BlockCoordinateDescent:
    """Use Newton's method for both blocks."""
    return BlockCoordinateDescent(
        p_optimizer=newton,
        qwb_optimizer=newton,
        max_sweeps=max_sweeps,
        p_optimizer_settings=dict(p_settings) if p_settings is not None else {
            "max_iterations": 5,
            "tolerance": 1e-6,
        },
        qwb_optimizer_settings=dict(qwb_settings) if qwb_settings is not None else {
            "max_iterations": 5,
            "tolerance": 1e-6,
            "cg_tolerance": 1e-3,
            "max_cg_iterations": 50,
        },
    )
