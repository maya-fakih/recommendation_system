"""Search spaces and result-driven BCD grid generation."""

from itertools import product
from typing import Any


BCD_GD_GRID = {
    "learning_rate": [0.1, 1.0, 10.0, 50.0],
    "max_iterations": [1, 5, 10, 20],
    "tolerance": [1e-5],
}
BCD_ARMIJO_GRID = {
    "alpha_0": [1.0, 10.0, 50.0],
    "max_iterations": [1, 5, 10, 20],
    "tolerance": [1e-5],
}
REGULARIZATION_GRID = {
    "lambda_f": [0.0005, 0.001, 0.002],
    "lambda_w": [0.0005, 0.001, 0.002],
}
PROPOSED_BCD_ARMIJO_GRID = {
    "alpha_0": [100.0, 200.0, 400.0],
    "max_iterations": [1, 2, 3, 5],
    "tolerance": [1e-7, 1e-5],
}
BCD_NEWTON_GRID = {
    "max_iterations": [1, 2, 5, 10],
    "tolerance": [1e-5],
    "cg_tolerance": [1e-2, 1e-3, 1e-4],
}
GRIDS = {"gd": BCD_GD_GRID, "armijo": BCD_ARMIJO_GRID, "newton": BCD_NEWTON_GRID}


def grid_configurations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Generate an ordered Cartesian product, without duplicated configurations."""
    if not grid or any(not values for values in grid.values()):
        raise ValueError("Search ranges must be nonempty")
    keys = list(grid)
    configurations = []
    for values in product(*(grid[key] for key in keys)):
        configuration = dict(zip(keys, values))
        if configuration not in configurations:
            configurations.append(configuration)
    return configurations


def refined_grid(solver: str, best: dict[str, Any]) -> dict[str, list[Any]]:
    """Build a local search around measured best settings."""
    if solver not in GRIDS:
        raise ValueError(f"Unknown solver: {solver}")
    iterations = int(best["max_iterations"])
    grid = {key: [value] for key, value in best.items()}
    grid["max_iterations"] = sorted({max(1, iterations - 2), iterations, iterations + 2})
    step_key = {"gd": "learning_rate", "armijo": "alpha_0"}.get(solver)
    if step_key is not None:
        step = float(best[step_key])
        grid[step_key] = [step / 2, step, step * 2]
    return grid


def sensitivity_configurations(solver: str, best: dict[str, Any]) -> list[dict[str, Any]]:
    """Vary one dimension at a time around a measured best configuration."""
    grid = refined_grid(solver, best)
    grid["tolerance"] = [1e-3, 1e-5, 1e-7]
    if solver == "newton":
        grid["cg_tolerance"] = [1e-2, 1e-3, 1e-4]
    configurations = [dict(best)]
    for key, values in grid.items():
        for value in values:
            candidate = {**best, key: value}
            if candidate not in configurations:
                configurations.append(candidate)
    return configurations


def boundary_flags(best: dict[str, Any], tested: list[dict[str, Any]]) -> dict[str, str]:
    """Identify selected numeric endpoints only when a dimension was varied."""
    flags = {}
    for key, value in best.items():
        values = {row[key] for row in tested if key in row}
        if len(values) > 1:
            if value == min(values):
                flags[key] = "minimum"
            elif value == max(values):
                flags[key] = "maximum"
    return flags
