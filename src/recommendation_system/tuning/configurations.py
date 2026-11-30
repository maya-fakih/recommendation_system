
"""Configurations for the common regularization selection experiment."""

from itertools import product

from ..optimizers.BCD.block_coordinate_descent import (
    BlockCoordinateDescent,
    armijo_gradient_descent_optimizer,
)

from ..optimizers.SALR import SALR


# ============================================================
# 1. Common experimental settings
# ============================================================

REGULARIZATION_SEED = 616

N_TRAIN_TRIPLETS = 5436

WORK_INTERVAL = N_TRAIN_TRIPLETS

MAX_FULL_GRADIENT_EQUIVALENTS = 200

MAX_GRADIENT_WORK = (
    MAX_FULL_GRADIENT_EQUIVALENTS * N_TRAIN_TRIPLETS
)


# ============================================================
# 2. Common regularization search space
# ============================================================

# LAMBDA_F_VALUES = (1e-4, 1e-3, 1e-2)

# LAMBDA_W_VALUES = (1e-4, 1e-3, 1e-2)

LAMBDA_F_VALUES = (
    1e-4,
    2e-4,
    5e-4,
    1e-3,
    2e-3,
    5e-3,
    1e-2,
)

# LAMBDA_W_VALUES = LAMBDA_F_VALUES

LAMBDA_W_VALUES = LAMBDA_F_VALUES

REGULARIZATION_PAIRS = tuple(
    product(LAMBDA_F_VALUES, LAMBDA_W_VALUES)
)


# ============================================================
# 3. BCD configuration
# ============================================================

BCD_INNER_SETTINGS = {
    "alpha_0": 100.0,
    "c": 1e-4,
    "beta": 0.5,
    "tolerance": 1e-5,
    "max_iterations": 3,
}

BCD_MAX_SWEEPS = 200

# ============================================================
# SALR configuration
# ============================================================

SALR_SETTINGS = {
    "learning_rate": 20.0,
    "probe_step_size": 0.01,
    "ascent_steps": 1,
    "descent_steps": 1,
    "probe_interval": 2,
    "max_epochs": 200,
}


def create_salr():
    """Create a fresh SALR optimizer for an independent run."""

    return SALR(**SALR_SETTINGS.copy())

def create_bcd():
    """Create a fresh BCD optimizer for an independent run."""

    return BlockCoordinateDescent(
        p_optimizer=armijo_gradient_descent_optimizer,
        qwb_optimizer=armijo_gradient_descent_optimizer,
        max_sweeps=BCD_MAX_SWEEPS,
        p_optimizer_settings=BCD_INNER_SETTINGS.copy(),
        qwb_optimizer_settings=BCD_INNER_SETTINGS.copy(),
    )


def create_salr():
    """Create a fresh SALR optimizer for an independent run."""

    return SALR(**SALR_SETTINGS.copy())


# ============================================================
# 5. Optimizer registry
# ============================================================

OPTIMIZER_FACTORIES = {
    "BCD": create_bcd,
    "SALR": create_salr,

    # Add SGD and SAM when their configurations are available.
    # "SGD": create_sgd,
    # "SAM": create_sam,
}


# ============================================================
# 6. Configuration metadata
# ============================================================

def get_configuration():
    """Return serializable settings for experiment reporting."""

    return {
        "seed": REGULARIZATION_SEED,

        "n_train_triplets": N_TRAIN_TRIPLETS,

        "work_interval": WORK_INTERVAL,

        "max_full_gradient_equivalents":
            MAX_FULL_GRADIENT_EQUIVALENTS,

        "max_gradient_work": MAX_GRADIENT_WORK,

        "lambda_f_values": list(LAMBDA_F_VALUES),

        "lambda_w_values": list(LAMBDA_W_VALUES),

        "regularization_pairs": [
            {
                "lambda_f": lambda_f,
                "lambda_w": lambda_w,
            }
            for lambda_f, lambda_w in REGULARIZATION_PAIRS
        ],

        "optimizers": {
            "BCD": {
                "inner_solver": "Armijo",
                "max_sweeps": BCD_MAX_SWEEPS,
                "p_optimizer_settings":
                    BCD_INNER_SETTINGS.copy(),
                "qwb_optimizer_settings":
                    BCD_INNER_SETTINGS.copy(),
            },

            "SALR": SALR_SETTINGS.copy(),
        },

        "checkpoint_selection":
            "highest ordinary-validation NDCG@10",

        "checkpoint_tie_breaker":
            "earliest checkpoint",

        "regularization_selection":
            "highest mean ordinary-validation NDCG@10",

        "regularization_tie_breaker":
            "lowest mean validation loss",
    }
