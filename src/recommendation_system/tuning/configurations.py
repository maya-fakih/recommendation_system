
"""Configurations for the common regularization selection experiment."""

import hashlib
import json
import math
from itertools import product

from ..optimizers.BCD.block_coordinate_descent import (
    BlockCoordinateDescent,
    armijo_gradient_descent_optimizer,
    gradient_descent_optimizer,
)

from ..optimizers.SALR import SALR
from ..optimizers.newton import newton
from ..experiments import EarlyStopping, SEEDS
from ..sam import SAM
from ..sgd.sgd import SGD


# ============================================================
# 1. Common experimental settings
# ============================================================

REGULARIZATION_SEED = SEEDS[0]

N_TRAIN_TRIPLETS = 5436

WORK_INTERVAL = N_TRAIN_TRIPLETS

MAX_FULL_GRADIENT_EQUIVALENTS = 200

MAX_GRADIENT_WORK = (
    MAX_FULL_GRADIENT_EQUIVALENTS * N_TRAIN_TRIPLETS
)


# ============================================================
# 2. Common regularization search space
# ============================================================

LAMBDA_F_VALUES = (1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2)
LAMBDA_W_VALUES = LAMBDA_F_VALUES
REGULARIZATION_PAIRS = tuple(product(LAMBDA_F_VALUES, LAMBDA_W_VALUES))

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

SALR_TUNING_MAX_EPOCHS = 500
SALR_TUNING_MAX_FULL_GRADIENT_EQUIVALENTS = None
SALR_TUNING_EARLY_STOPPING = EarlyStopping(minimum_passes=200, patience_passes=100)
BCD_TUNING_DEFAULTS = {
    "minimum": 50,
    "patience": 50,
    "max_sweeps": 1000,
    "stabilization_window": 20,
    "stabilization_tolerance": 1e-6,
}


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


SGD_SELECTED_SETTINGS = {
    "learning_rate": 2.0,
    "batch_size": 256,
    "max_gradient_work": 10872000,
    "gradient_tolerance": 1e-4,
}

SAM_SELECTED_SETTINGS = {
    "learning_rate": 2.0,
    "radius": 1.0,
    "epochs": 100,
    "batch_size": 256,
    "max_gradient_work": 1087200,
    "gradient_tolerance": None,
    "decay_start_epoch": 50,
    "decay_factor": 0.99,
}


def create_sgd():
    return SGD(**SGD_SELECTED_SETTINGS)


def create_sam():
    return SAM(**SAM_SELECTED_SETTINGS)


# ============================================================
# 5. Optimizer registry
# ============================================================

REQUIRED_OPTIMIZERS = ("SGD", "SAM", "SALR", "BCD")
OPTIMIZER_FACTORIES = {}
OPTIMIZER_SETTINGS = {}
HYPERPARAMETER_TUNERS = {}


def register_optimizer(name, factory, settings):
    """Register a fresh-optimizer factory and its regularization-run metadata."""
    name = name.upper()
    if not name or name in OPTIMIZER_FACTORIES:
        raise ValueError(f"Optimizer already registered or invalid: {name}")
    if not callable(factory) or not isinstance(settings, dict):
        raise TypeError("An optimizer requires a callable factory and settings dictionary")
    OPTIMIZER_FACTORIES[name] = factory
    OPTIMIZER_SETTINGS[name] = settings


def register_hyperparameter_tuner(name, main, stages):
    """Associate an optimizer with its command adapter and supported stages."""
    if name not in OPTIMIZER_FACTORIES:
        raise ValueError(f"Optimizer is not registered: {name}")
    if name in HYPERPARAMETER_TUNERS or not callable(main):
        raise ValueError(f"Invalid or duplicate tuning strategy: {name}")
    HYPERPARAMETER_TUNERS[name] = (main, tuple(stages))


def resolve_optimizers(name):
    name = name.upper()
    names = REQUIRED_OPTIMIZERS if name == "ALL" else (name,)
    missing = [item for item in names if item not in OPTIMIZER_FACTORIES]
    if missing:
        raise ValueError("Optimizer implementations are not registered: " + ", ".join(missing))
    return list(names)


def validate_regularization(lambda_f, lambda_w):
    if not all(math.isfinite(value) and value > 0 for value in (lambda_f, lambda_w)):
        raise ValueError("Regularization parameters must be finite and positive.")


register_optimizer("BCD", create_bcd, {
    "inner_solver": "Armijo",
    "max_sweeps": BCD_MAX_SWEEPS,
    "p_optimizer_settings": BCD_INNER_SETTINGS.copy(),
    "qwb_optimizer_settings": BCD_INNER_SETTINGS.copy(),
})
register_optimizer("SALR", create_salr, SALR_SETTINGS.copy())
register_optimizer("SGD", create_sgd, SGD_SELECTED_SETTINGS.copy())
register_optimizer("SAM", create_sam, SAM_SELECTED_SETTINGS.copy())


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

        "optimizers": json.loads(json.dumps(OPTIMIZER_SETTINGS)),

        "checkpoint_selection":
            "highest ordinary-validation NDCG@10",

        "checkpoint_tie_breaker":
            "earliest checkpoint",

        "regularization_selection":
            "highest mean ordinary-validation NDCG@10",

        "regularization_tie_breaker":
            "lowest mean validation loss",
    }


BASE_CONFIGURATION = {
    "learning_rate": 20.0,
    "probe_step_size": 0.01,
    "ascent_steps": 1,
    "descent_steps": 1,
    "probe_interval": 2,
}


CONFIGURATION_KEYS = tuple(
    BASE_CONFIGURATION.keys()
)


def configuration_id(config: dict) -> str:

    return (
        f"lr_{config['learning_rate']:.12g}"
        f"_gamma_{config['probe_step_size']:.12g}"
        f"_asc_{config['ascent_steps']}"
        f"_desc_{config['descent_steps']}"
        f"_c_{config['probe_interval']}"
    )


def modify_configuration(
    config: dict,
    **changes,
) -> dict:

    return {
        **config,
        **changes,
    }


def extract_configuration(row: dict) -> dict:

    return {
        key: row[key]
        for key in CONFIGURATION_KEYS
    }


def unique_configurations(
    configurations: list[dict],
) -> list[dict]:

    unique = {}

    for config in configurations:

        unique[configuration_id(config)] = config

    return list(unique.values())


SOLVERS = {'gd': gradient_descent_optimizer, 'armijo': armijo_gradient_descent_optimizer,
           'newton': newton}


def config(solver, step, iterations, qwb_step=None, qwb_iterations=None):
    s = {'learning_rate' if solver == 'gd' else 'alpha_0': step,
         'max_iterations': iterations, 'tolerance': 1e-5}
    if solver != 'gd': s.update(c=1e-4, beta=.5, max_backtracks=50)
    q = dict(s)
    if qwb_step is not None: q['learning_rate' if solver == 'gd' else 'alpha_0'] = qwb_step
    if qwb_iterations is not None: q['max_iterations'] = qwb_iterations
    if solver == 'newton': q.update(cg_tolerance=1e-3, max_cg_iterations=50)
    return {'solver': solver, 'p': s, 'qwb': q}


def identity(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:20]
