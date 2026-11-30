"""Shared tuning entry point and SALR, BCD, and regularization strategies."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from uuid import uuid4

import numpy as np

from .data import load_data
from .evaluation import evaluate
from .experiments import SEEDS, run
from .model import HybridMatrixFactorization
from .objective import PairwiseObjective
from .optimizers.BCD import BlockCoordinateDescent
from .persistence import checkpoint_record, data_hashes, long_path, salr_diagnostics
from .train import train_salr
from .tuning.configurations import (
    BASE_CONFIGURATION, CONFIGURATION_KEYS, configuration_id, modify_configuration,
    extract_configuration, unique_configurations, SALR_TUNING_MAX_EPOCHS as MAX_EPOCHS,
    SALR_TUNING_MAX_FULL_GRADIENT_EQUIVALENTS as MAX_FULL_GRADIENT_EQUIVALENTS,
    SALR_TUNING_EARLY_STOPPING as EARLY_STOPPING, validate_regularization,
    SOLVERS, config, identity, N_TRAIN_TRIPLETS, BCD_TUNING_DEFAULTS,
    REGULARIZATION_SEED, REGULARIZATION_PAIRS, WORK_INTERVAL, MAX_GRADIENT_WORK,
    OPTIMIZER_FACTORIES, get_configuration, resolve_optimizers,
    HYPERPARAMETER_TUNERS, register_hyperparameter_tuner,
)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(content, path: Path, *, indent=2, default=None, suffix=".tmp"):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + suffix)
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=indent, allow_nan=False, default=default)
    temporary.replace(path)


def save_csv(rows, path: Path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_csv_rows(path: Path, *, integer_fields=(), float_fields=(), boolean_fields=()):
    """Read legacy CSV records while restoring fields used by selection."""
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in boolean_fields:
            if key in row:
                value = row[key].lower()
                if value not in ("true", "false"):
                    raise ValueError(f"Invalid boolean {key} in {path}: {row[key]!r}")
                row[key] = value == "true"
        for key in integer_fields:
            if key in row:
                row[key] = int(row[key]) if row[key] else None
        for key in float_fields:
            if key in row:
                row[key] = float(row[key]) if row[key] else None
    return rows


def bcd_json(path, value):
    save_json(value, path, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


def bcd_csv(path, rows):
    save_csv(rows, path)


def complete_seed_group(rows, seeds=SEEDS):
    """Require one successful record for every expected seed."""
    return (
        len(rows) == len(seeds)
        and {row["seed"] for row in rows} == set(seeds)
        and all(row["success"] for row in rows)
    )


def sample_statistics(values, *, numpy=False):
    """Retain the numerical implementation used by each historical tuner."""
    if numpy:
        return float(np.mean(values)), float(np.std(values, ddof=1))
    return mean(values), stdev(values)


def rank_configurations(rows, ndcg_key, loss_key, *, ineligible_loss=0.0, identifier_key=None):
    """Rank eligible configurations by validation NDCG, then validation loss."""
    def key(row):
        rank = (
            not row["eligible"],
            -row[ndcg_key] if row["eligible"] else 0.0,
            row[loss_key] if row["eligible"] else ineligible_loss,
        )
        return (*rank, row[identifier_key]) if identifier_key is not None else rank
    return sorted(rows, key=key)


def run_totals(rows):
    return {
        "total_gradient_work": sum(row["total_gradient_work"] for row in rows),
        "total_training_seconds": sum(row["training_seconds"] for row in rows),
        "total_elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
    }


def run_seeds(identifier, seeds, completed, execute, persist, *, on_existing=None, after_each=None):
    """Execute only unrecorded seeds, persisting each outcome immediately."""
    for seed in seeds:
        key = (identifier, seed)
        if key in completed:
            if on_existing is not None:
                on_existing(seed)
        else:
            row = execute(seed)
            completed[key] = row
            persist(row)
        if after_each is not None:
            after_each()


def new_continuation(source: Path) -> Path:
    """Create a sibling continuation without changing the source experiment."""
    source = source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Resume source does not exist: {source}")
    destination = source.with_name(f"{source.name}_resume_{uuid4().hex[:12]}")
    destination.mkdir()
    save_json({"source": str(source)}, destination / "resume_source.json")
    return destination


def resume_lineage(source: Path):
    """Follow continuation references, rejecting accidental cycles."""
    seen = set()
    current = source.resolve()
    while True:
        if current in seen:
            raise ValueError(f"Cycle in resume lineage: {current}")
        if not current.is_dir():
            raise FileNotFoundError(f"Resume source does not exist: {current}")
        seen.add(current)
        yield current
        reference = current / "resume_source.json"
        if not reference.is_file():
            return
        current = Path(load_json(reference)["source"]).resolve()


def plot_salr_sensitivity(summaries, directory, stage, configuration_keys):
    """Plot eligible three-seed SALR sensitivity results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eligible = [row for row in summaries if row["eligible"]]
    if not eligible:
        return
    plots = directory / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    key = {"01_learning_rate": "learning_rate", "02_probe_step_size": "probe_step_size",
           "03_probe_count": "ascent_steps", "04_probe_frequency": "probe_interval"}.get(stage)
    metric = "validation_ndcg"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if key:
        groups = {}
        for row in eligible:
            group = tuple((k, row[k]) for k in configuration_keys if k != key
                          and not (key == "ascent_steps" and k == "descent_steps"))
            groups.setdefault(group, []).append(row)
        for group, values in groups.items():
            values.sort(key=lambda row: row[key])
            ax.errorbar([row[key] for row in values], [row["mean_" + metric] for row in values],
                        yerr=[row["std_" + metric] for row in values], marker="o", capsize=3,
                        label=", ".join(f"{k}={v}" for k, v in group))
        if key in ("learning_rate", "probe_step_size"):
            ax.set_xscale("log")
        ax.set_xlabel(key.replace("_", " "))
        if len(groups) > 1:
            ax.legend(fontsize=7)
    else:
        ax.errorbar(range(1, len(eligible) + 1), [row["mean_" + metric] for row in eligible],
                    yerr=[row["std_" + metric] for row in eligible], fmt="o", capsize=3)
        ax.set_xlabel("Configuration rank (see summary CSV)")
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(plots / (metric + ".png"), dpi=180)
    plt.close(fig)


def plot_bcd_sensitivity(eligible, configs, solvers, directory):
    """Plot one-factor inner-solver sensitivity around each solver's winner."""
    import matplotlib.pyplot as plt

    plots = directory / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for solver in solvers:
        rows = [row for row in eligible if row["solver"] == solver]
        if not rows:
            continue
        reference = configs[rows[0]["id"]]
        for block in ("p", "qwb", "both"):
            base = "p" if block == "both" else block
            for key in reference[base]:
                if block == "both" and (
                    key not in reference["qwb"] or reference["p"][key] != reference["qwb"][key]
                ):
                    continue
                varying = {("p", key), ("qwb", key)} if block == "both" else {(block, key)}
                values = []
                for row in rows:
                    candidate = configs[row["id"]]
                    if (block != "both" or candidate["p"][key] == candidate["qwb"][key]) and all(
                        candidate[b][k] == reference[b][k]
                        for b in ("p", "qwb") for k in reference[b] if (b, k) not in varying
                    ):
                        values.append((candidate[base][key], row["mean_ndcg"], row["std_ndcg"]))
                if len({value[0] for value in values}) < 2:
                    continue
                values.sort()
                fig, ax = plt.subplots()
                ax.errorbar([v[0] for v in values], [v[1] for v in values],
                            yerr=[v[2] for v in values], marker="o", capsize=3)
                ax.set(xlabel=f"{block} {key}", ylabel="Mean validation NDCG@10",
                       title=f"BCD {solver}: {block} {key}")
                fig.tight_layout()
                fig.savefig(plots / f"{solver}_{block}_{key}.png", dpi=200)
                plt.close(fig)


dump = bcd_json
table = bcd_csv


LEARNING_RATES = (
    0.1,
    1.0,
    5.0,
    10.0,
    20.0,
    50.0,
)


PROBE_STEP_SIZES = (
    0.001,
    0.005,
    0.01,
    0.05,
)


PROBE_COUNTS = (
    1,
    3,
    5,
)


PROBE_INTERVALS = (
    1,
    2,
    5,
    10,
)


def learning_rate_configurations() -> list[dict]:

    return [
        modify_configuration(
            BASE_CONFIGURATION,
            learning_rate=rate,
        )
        for rate in LEARNING_RATES
    ]


def probe_step_configurations(
    candidates: list[dict],
) -> list[dict]:

    configurations = []

    for candidate in candidates:

        base = extract_configuration(candidate)

        for gamma in PROBE_STEP_SIZES:

            configurations.append(
                modify_configuration(
                    base,
                    probe_step_size=gamma,
                )
            )

    return unique_configurations(
        configurations
    )


def probe_count_configurations(
    best: dict,
) -> list[dict]:

    base = extract_configuration(best)

    return [
        modify_configuration(
            base,
            ascent_steps=count,
            descent_steps=count,
        )
        for count in PROBE_COUNTS
    ]


def probe_frequency_configurations(
    best: dict,
) -> list[dict]:

    base = extract_configuration(best)

    return [
        modify_configuration(
            base,
            probe_interval=interval,
        )
        for interval in PROBE_INTERVALS
    ]


def refinement_configurations(
    best: dict,
) -> list[dict]:

    base = extract_configuration(best)

    rate = base["learning_rate"]
    gamma = base["probe_step_size"]

    configurations = []

    # Refine the learning rate around the current best.

    for factor in (
        0.5,
        0.75,
        1.25,
        1.5,
    ):

        configurations.append(
            modify_configuration(
                base,
                learning_rate=rate * factor,
            )
        )

    # Refine the probe step size.

    for factor in (
        0.5,
        2.0,
    ):

        configurations.append(
            modify_configuration(
                base,
                probe_step_size=gamma * factor,
            )
        )

    # Investigate interactions between rate and probe step.

    for rate_factor, gamma_factor in (
        (0.75, 0.5),
        (1.25, 2.0),
    ):

        configurations.append(
            modify_configuration(
                base,
                learning_rate=rate * rate_factor,
                probe_step_size=gamma * gamma_factor,
            )
        )

    return unique_configurations(
        configurations
    )


def boundary_configurations(
    best: dict,
    rows: list[dict],
) -> list[dict]:

    base = extract_configuration(best)

    configurations = []

    rate = base["learning_rate"]
    gamma = base["probe_step_size"]
    interval = base["probe_interval"]
    count = base["ascent_steps"]

    tested_rates = [
        row["learning_rate"]
        for row in rows
    ]

    tested_gammas = [
        row["probe_step_size"]
        for row in rows
    ]

    tested_intervals = [
        row["probe_interval"]
        for row in rows
    ]

    tested_counts = [
        row["ascent_steps"]
        for row in rows
    ]

    if rate <= min(tested_rates):

        configurations.append(
            modify_configuration(
                base,
                learning_rate=rate / 2,
            )
        )

    if rate >= max(tested_rates):

        configurations.append(
            modify_configuration(
                base,
                learning_rate=rate * 2,
            )
        )

    if gamma <= min(tested_gammas):

        configurations.append(
            modify_configuration(
                base,
                probe_step_size=gamma / 2,
            )
        )

    if gamma >= max(tested_gammas):

        configurations.append(
            modify_configuration(
                base,
                probe_step_size=gamma * 2,
            )
        )

    if (
        interval <= min(tested_intervals)
        and interval > 1
    ):

        configurations.append(
            modify_configuration(
                base,
                probe_interval=max(
                    1,
                    interval // 2,
                ),
            )
        )

    if interval >= max(tested_intervals):

        configurations.append(
            modify_configuration(
                base,
                probe_interval=interval * 2,
            )
        )

    if count >= max(tested_counts):

        configurations.append(
            modify_configuration(
                base,
                ascent_steps=count * 2,
                descent_steps=count * 2,
            )
        )

    return unique_configurations(
        configurations
    )


SPACES = {'gd': ([.1, 1, 10, 50, 100, 200, 500], [1, 3, 5, 10, 20]),
          'armijo': ([1, 10, 50, 100, 200, 500], [1, 3, 5, 10, 20]),
          'newton': ([.1, .25, .5, .75, 1], [1, 3, 5, 10])}


def modified(c, block, key, value):
    d = json.loads(json.dumps(c))
    d[block][key] = value
    return d


def neighbors(c):
    key = 'learning_rate' if c['solver'] == 'gd' else 'alpha_0'
    step, m = c['p'][key], c['p']['max_iterations']
    for value in [step/2, step/math.sqrt(2), step*math.sqrt(2), step*2]:
        if c['solver'] == 'newton' and value > 1: continue
        d = modified(c, 'p', key, value)
        d['qwb'][key] = value
        yield d
    for value in sorted({max(1,m-2), max(1,m-1), m+1, m+2}):
        d = modified(c, 'p', 'max_iterations', value)
        d['qwb']['max_iterations'] = value
        yield d


def asymmetric(c):
    key = 'learning_rate' if c['solver'] == 'gd' else 'alpha_0'
    for block in ('p', 'qwb'):
        for factor in (.25,.5,2,4):
            value = c[block][key]*factor
            if c['solver'] == 'newton' and value > 1: continue
            yield modified(c, block, key, value)
        m = c[block]['max_iterations']
        for value in sorted({1,max(1,m//2),m*2,m*3}):
            yield modified(c, block, 'max_iterations', value)


def sensitivity(c):
    spaces = {'tolerance':[1e-7,1e-6,1e-5,1e-4,1e-3],
              'c':[1e-4,1e-3,1e-2], 'beta':[.25,.5,.75],
              'max_backtracks':[20,50,100],
              'cg_tolerance':[1e-2,1e-3,1e-4,1e-5],
              'max_cg_iterations':[10,25,50,100]}
    for key, values in spaces.items():
        for value in values:
            d = json.loads(json.dumps(c))
            for block in ('p','qwb'):
                if key in d[block]: d[block][key] = value
            if d != c: yield d
    for block in ('p','qwb'):
        for value in (1e-7,1e-5,1e-3):
            yield modified(c, block, 'tolerance', value)


def bcd_coarse(solvers, *, smoke=False, spaces=SPACES):
    if smoke:
        return [config(s, 100 if s != 'newton' else 1, 1) for s in solvers]
    return [config(s, step, iterations) for s in solvers
            for step, iterations in product(*spaces[s])]


def bcd_boundary(winners, configs):
    candidates = []
    for c in winners:
        solver = c['solver']
        key = 'learning_rate' if solver == 'gd' else 'alpha_0'
        step, iterations = c['p'][key], c['p']['max_iterations']
        tested = [d for d in configs.values() if d['solver'] == solver]
        steps = [d['p'][key] for d in tested]
        counts = [d['p']['max_iterations'] for d in tested]
        if step == min(steps):
            candidates.append(config(solver, step / 2, iterations))
        if step == max(steps) and solver != 'newton':
            candidates.append(config(solver, step * 2, iterations))
        if iterations == max(counts):
            candidates.append(config(solver, step, iterations * 2))
    return candidates


RESULTS_DIR = (
    Path("results") / "salr_tuning"
)


REGULARIZATION_FILE = (
    Path("results")
    / "regularization"
    / "combined_analysis"
    / "selected_pair.json"
)


def load_regularization(
    path: Path,
) -> tuple[float, float]:
    """Load the common pair selected in Section 9.2."""

    if not path.is_file():

        raise FileNotFoundError(
            f"Common regularization file not found: {path}"
        )

    settings = load_json(path)

    if settings.get("provisional") is not False:

        raise ValueError(
            "The regularization pair must be the final "
            "common pair selected using all four optimizers."
        )

    lambda_f = float(settings["lambda_f"])
    lambda_w = float(settings["lambda_w"])

    validate_regularization(lambda_f, lambda_w)

    return lambda_f, lambda_w


def summarize_salr_result(
    result,
    config: dict,
    stage: str,
    seed: int,
    lambda_f: float,
    lambda_w: float,
    run_directory: Path,
) -> dict:

    selected = result.selected

    diagnostics = [
        values
        for _, _, values in result.diagnostics
    ]

    probes = [
        d for d in diagnostics
        if d["probe_performed"]
    ]

    invalid_probes = [
        d for d in probes
        if d["probe_status"] != "valid"
    ]

    success = (
        result.failure is None
        and selected is not None
        and result.selected_params is not None
    )

    return {
        "optimizer": "SALR",
        "stage": stage,
        "configuration_id": configuration_id(config),

        **config,

        "seed": seed,
        "lambda_f": lambda_f,
        "lambda_w": lambda_w,

        "success": success,
        "failure": result.failure or (
            "No valid checkpoint was selected" if not success else None
        ),
        "stopping_reason": result.stopping_reason,

        "validation_ndcg": (
            float(selected.validation.ndcg_at_10)
            if selected is not None
            else None
        ),

        "validation_recall": (
            float(selected.validation.recall_at_10)
            if selected is not None
            else None
        ),

        "train_loss": (
            float(selected.train_loss)
            if selected is not None
            else None
        ),

        "validation_loss": (
            float(selected.validation_loss)
            if selected is not None
            else None
        ),

        "generalization_gap": (
            float(
                selected.validation_loss
                - selected.train_loss
            )
            if selected is not None
            else None
        ),

        "penalty": (
            float(selected.penalty)
            if selected is not None
            else None
        ),

        "selected_updates": (
            selected.updates
            if selected is not None
            else None
        ),

        "selected_gradient_work": (
            selected.gradient_work
            if selected is not None
            else None
        ),

        "selected_training_seconds": (
            selected.training_seconds
            if selected is not None
            else None
        ),

        "selected_elapsed_seconds": (
            selected.elapsed_seconds
            if selected is not None
            else None
        ),

        "total_gradient_work": result.gradient_work,

        "training_seconds": result.training_seconds,
        "elapsed_seconds": result.elapsed_seconds,

        "actual_training_data_passes": (
            float(
                diagnostics[-1]["training_data_passes"]
            )
            if diagnostics
            else 0.0
        ),

        "invalid_probes": len(invalid_probes),
        "selected_actual_training_data_passes": (
            checkpoint_record(selected, result.diagnostics)["actual_training_data_passes"]
            if selected is not None else None
        ),
        "selected_checkpoint_index": (
            result.checkpoints.index(selected) if selected is not None else None
        ),
        "run_directory": str(result.execution_directory or run_directory),
    }


SUMMARY_METRICS = (
    "validation_ndcg",
    "validation_recall",
    "train_loss",
    "validation_loss",
    "generalization_gap",
    "penalty",
    "selected_gradient_work",
    "selected_training_seconds",
    "selected_elapsed_seconds",
    "selected_updates",
    "selected_actual_training_data_passes",
    "actual_training_data_passes",
    "total_gradient_work",
    "training_seconds",
    "elapsed_seconds",
)


def summarize_configurations(
    rows: list[dict],
) -> list[dict]:

    groups = {}

    for row in rows:

        identifier = row["configuration_id"]

        groups.setdefault(
            identifier,
            [],
        ).append(row)

    summaries = []

    for identifier, group in groups.items():

        successful = [
            row for row in group
            if row["success"]
        ]

        complete = complete_seed_group(group)

        summary = {
            "configuration_id": identifier,
            "stage": group[0]["stage"],

            **extract_configuration(group[0]),

            "number_of_runs": len(group),
            "successful_runs": len(successful),
            "failed_runs": (
                len(group) - len(successful)
            ),
            "eligible": complete,

            "validation_patience_runs": sum(
                row["stopping_reason"]
                == "validation_patience"
                for row in group
            ),

            "max_epochs_runs": sum(
                row["stopping_reason"]
                == "max_epochs"
                for row in group
            ),
        }

        for metric in SUMMARY_METRICS:

            if complete and all(row.get(metric) is not None for row in successful):

                values = [
                    float(row[metric])
                    for row in successful
                ]

                summary[f"mean_{metric}"], summary[f"std_{metric}"] = sample_statistics(values)

            else:

                summary[f"mean_{metric}"] = None
                summary[f"std_{metric}"] = None

        summaries.append(summary)

    # Eligible configurations first.
    # Higher mean NDCG, then lower mean validation loss.

    return rank_configurations(summaries, "mean_validation_ndcg", "mean_validation_loss")


def best_configurations(
    rows: list[dict],
    count: int = 1,
) -> list[dict]:

    summaries = summarize_configurations(rows)

    eligible = [
        row for row in summaries
        if row["eligible"]
    ]

    if not eligible:

        raise RuntimeError(
            "No configuration completed successfully "
            "for all three seeds."
        )

    return eligible[:count]


def restore_legacy_selected_passes(rows):
    """Recover selected actual passes from old per-update histories when available."""
    for row in rows:
        if not row.get("success") or "selected_actual_training_data_passes" in row:
            continue
        directory = long_path(Path(row["run_directory"]))
        histories = list(directory.glob(f"executions/train_salr/*/salr-{row['seed']}.json"))
        values = set()
        for path in histories:
            history = load_json(long_path(path))
            selected = history.get("selected")
            if not selected or (selected["gradient_work"], selected["updates"]) != (
                row["selected_gradient_work"], row["selected_updates"]
            ):
                continue
            for entry in history.get("diagnostics", []):
                if (entry["gradient_work"], entry["updates"]) == (
                    row["selected_gradient_work"], row["selected_updates"]
                ):
                    detail = entry.get("values", entry)
                    if "training_data_passes" in detail:
                        values.add(float(detail["training_data_passes"]))
        if len(values) == 1:
            row["selected_actual_training_data_passes"] = values.pop()
        else:
            row["selected_actual_training_data_passes"] = None
            print(f"Selected actual passes unavailable for {row['run_directory']}")


def save_progress(
    rows: list[dict],
    output_directory: Path,
) -> None:

    save_json(
        rows,
        output_directory / "all_runs.json",
    )

    save_csv(
        rows,
        output_directory / "all_runs.csv",
    )

    save_csv(
        summarize_configurations(rows),
        output_directory / "configuration_summary.csv",
    )


def execute_stage(
    stage: str,
    configurations: list[dict],
    data,
    lambda_f: float,
    lambda_w: float,
    output_directory: Path,
    rows: list[dict],
) -> list[dict]:

    # Save the planned configurations before executing them.
    # On resume, reuse exactly the same stage plan.

    stage_file = (
        output_directory
        / "stages"
        / f"{stage}.json"
    )

    if stage_file.exists():

        configurations = load_json(stage_file)

    else:

        configurations = unique_configurations(
            configurations
        )

        save_json(
            configurations,
            stage_file,
        )

    completed = {(row["configuration_id"], row["seed"]): row for row in rows}

    print("\n" + "=" * 70)
    print(f"STAGE: {stage}")
    print("=" * 70)

    print(
        "Configurations:",
        len(configurations),
    )

    print(
        "Seeds:",
        SEEDS,
    )

    for index, config in enumerate(
        configurations,
        start=1,
    ):

        identifier = configuration_id(config)

        print("\n" + "-" * 70)

        print(
            f"Configuration {index}/"
            f"{len(configurations)}"
        )

        print(identifier)

        def execute_seed(seed):
            run_directory = (
                output_directory
                / "runs"
                / identifier
                / f"seed_{seed}"
            )

            print(
                f"\nTraining seed {seed}"
            )

            result = train_salr(
                data=data,
                seed=seed,
                **config,
                max_epochs=MAX_EPOCHS,
                lambda_f=lambda_f,
                lambda_w=lambda_w,
                max_full_gradient_equivalents=(
                    MAX_FULL_GRADIENT_EQUIVALENTS
                ),
                output_directory=run_directory,
                early_stopping=EARLY_STOPPING,
            )

            return summarize_salr_result(
                result=result,
                config=config,
                stage=stage,
                seed=seed,
                lambda_f=lambda_f,
                lambda_w=lambda_w,
                run_directory=run_directory,
            )

        def persist_seed(row):
            rows.append(row)
            save_progress(rows, output_directory)
            if row["success"]:
                print(
                    f"Validation NDCG: "
                    f"{row['validation_ndcg']:.8f}"
                )

                print(
                    "Stopping reason:",
                    row["stopping_reason"],
                )

                print(
                    "Total gradient work:",
                    row["total_gradient_work"],
                )

            else:
                print(
                    "Run failed:",
                    row["failure"],
                )

        run_seeds(identifier, SEEDS, completed, execute_seed, persist_seed,
                  on_existing=lambda seed: print(
                      f"Skipping completed run: {identifier}, seed={seed}"))

    stage_ids = {
        configuration_id(config)
        for config in configurations
    }

    return [
        row for row in rows
        if row["configuration_id"] in stage_ids
    ]


def plot_stage(rows, directory, stage):
    """Save three-seed sensitivity plots; failed configurations remain in CSV."""
    plot_salr_sensitivity(summarize_configurations(rows), directory, stage, CONFIGURATION_KEYS)


STAGE_NAMES = ("learning-rate", "probe-step", "probe-count", "probe-frequency", "refinement", "boundary")


def tune_salr(
    data,
    lambda_f: float,
    lambda_w: float,
    output_directory: Path,
    rows: list[dict],
    stage: str = "all",
) -> list[dict]:

    completed_stage_rows = []

    def execute(
        stage: str,
        configurations: list[dict],
    ):

        stage_rows = execute_stage(
            stage=stage,
            configurations=configurations,
            data=data,
            lambda_f=lambda_f,
            lambda_w=lambda_w,
            output_directory=output_directory,
            rows=rows,
        )

        # Keep only one copy of each completed run.

        existing = {
            (
                row["configuration_id"],
                row["seed"],
            )
            for row in completed_stage_rows
        }

        for row in stage_rows:

            key = (
                row["configuration_id"],
                row["seed"],
            )

            if key not in existing:

                completed_stage_rows.append(row)
                existing.add(key)

        stage_directory = output_directory / stage
        if stage in ("01_learning_rate", "02_probe_step_size",
                     "03_probe_count", "04_probe_frequency"):
            plot_stage(stage_rows, stage_directory, stage)
        return stage_rows

    if stage == "probe-count":
        if (lambda_f, lambda_w) != (0.001, 0.002):
            raise ValueError(
                "The standalone probe-count experiment requires the "
                "provisional regularization pair (0.001, 0.002)."
            )
        configurations = probe_count_configurations(BASE_CONFIGURATION)
        stage_file = output_directory / "stages" / "03_probe_count.json"
        if stage_file.exists() and load_json(stage_file) != configurations:
            raise ValueError(
                "The saved probe-count plan differs from the fixed experiment. "
                "Use a new output directory to preserve the existing results."
            )
        execute("03_probe_count", configurations)
        return rows

    if stage not in ("all", "learning-rate"):
        stage_names = {
            "probe-step": "02_probe_step_size",
            "probe-frequency": "04_probe_frequency",
            "refinement": "05_refinement",
            "boundary": "06_boundary",
        }
        name = stage_names[stage]
        plan = output_directory / "stages" / f"{name}.json"
        if plan.is_file():
            execute(name, load_json(plan))
            return rows
        prior_names = ("01_learning_rate", "02_probe_step_size", "03_probe_count",
                       "04_probe_frequency", "05_refinement")
        limit = int(name[:2]) - 1
        keys = set()
        for prior in prior_names[:limit]:
            prior_plan = output_directory / "stages" / f"{prior}.json"
            if not prior_plan.is_file():
                raise ValueError(f"Cannot plan {stage}: missing prerequisite {prior_plan}")
            keys.update(configuration_id(config) for config in load_json(prior_plan))
        existing = {(row["configuration_id"], row["seed"]) for row in rows}
        missing = [(identifier, seed) for identifier in keys for seed in SEEDS
                   if (identifier, seed) not in existing]
        if missing:
            raise ValueError(f"Cannot plan {stage}: prerequisite runs are incomplete")
        prior_rows = [row for row in rows if row["configuration_id"] in keys]
        best = best_configurations(prior_rows)[0]
        if stage == "probe-step":
            configurations = probe_step_configurations([best])
        elif stage == "probe-frequency":
            configurations = probe_frequency_configurations(best)
        elif stage == "refinement":
            configurations = [extract_configuration(best), *refinement_configurations(best)]
        else:
            configurations = [extract_configuration(best), *boundary_configurations(best, prior_rows)]
        execute(name, configurations)
        return rows

    # --------------------------------------------------------
    # Stage 1: Broad learning rate search
    # --------------------------------------------------------

    stage_one = execute(
        "01_learning_rate",
        learning_rate_configurations(),
    )

    if stage == "learning-rate":
        return rows

    top_two = best_configurations(
        stage_one,
        count=1,
    )

    # --------------------------------------------------------
    # Stage 2: Probe step size for top two learning rates
    # --------------------------------------------------------

    execute(
        "02_probe_step_size",
        probe_step_configurations(top_two),
    )

    best = best_configurations(
        completed_stage_rows
    )[0]

    if stage == "probe-step":
        return rows

    # --------------------------------------------------------
    # Stage 3: Number of ascent/descent steps
    # --------------------------------------------------------

    execute(
        "03_probe_count",
        probe_count_configurations(best),
    )

    best = best_configurations(
        completed_stage_rows
    )[0]

    # --------------------------------------------------------
    # Stage 4: Probe frequency
    # --------------------------------------------------------

    execute(
        "04_probe_frequency",
        probe_frequency_configurations(best),
    )

    best = best_configurations(
        completed_stage_rows
    )[0]

    if stage == "probe-frequency":
        return rows

    # --------------------------------------------------------
    # Stage 5: Local refinement
    # --------------------------------------------------------

    execute(
        "05_refinement",
        [extract_configuration(best), *refinement_configurations(best)],
    )

    best = best_configurations(
        completed_stage_rows
    )[0]

    if stage == "refinement":
        return rows

    # --------------------------------------------------------
    # Stage 6: Investigate search boundaries
    # --------------------------------------------------------

    execute(
        "06_boundary",
        [extract_configuration(best), *boundary_configurations(
            best,
            completed_stage_rows,
        )],
    )

    return rows


def analyze_results(
    rows: list[dict],
    output_directory: Path,
    lambda_f: float,
    lambda_w: float,
) -> None:

    summaries = summarize_configurations(rows)

    save_csv(
        summaries,
        output_directory / "configuration_summary.csv",
    )

    eligible = [
        row for row in summaries
        if row["eligible"]
    ]

    cost = {
        "number_of_configurations": len(summaries),
        "eligible_configurations": len(eligible),
        "total_runs": len(rows),

        "successful_runs": sum(
            row["success"]
            for row in rows
        ),

        "failed_runs": sum(
            not row["success"]
            for row in rows
        ),

        **run_totals(rows),
    }

    save_json(
        cost,
        output_directory / "tuning_cost.json",
    )

    if not eligible:

        raise RuntimeError(
            "No eligible SALR configuration was found."
        )

    best = eligible[0]

    selected_runs = [
        row for row in rows
        if row["configuration_id"]
        == best["configuration_id"]
    ]

    boundary_flags = {}

    for key in CONFIGURATION_KEYS:

        tested = [
            row[key]
            for row in rows
        ]

        boundary_flags[key] = {
            "lower_boundary": (
                best[key] == min(tested)
            ),
            "upper_boundary": (
                best[key] == max(tested)
            ),
        }

    report = {
        "provisional": load_json((output_directory.parent if output_directory.name[:2].isdigit() else output_directory) / "configurations.json").get("provisional", False),
        "optimizer": "SALR",

        "lambda_f": lambda_f,
        "lambda_w": lambda_w,

        "seeds": list(SEEDS),

        "configuration_id": (
            best["configuration_id"]
        ),

        "configuration": (
            extract_configuration(best)
        ),

        "selection_criterion": (
            "Highest mean ordinary-validation NDCG@10 "
            "across all three seeds; ties resolved "
            "using lower mean validation loss."
        ),

        "training_rule": {
            "type": "validation_patience",
            **asdict(EARLY_STOPPING),
            "maximum_epochs": MAX_EPOCHS,
            "max_gradient_work": None,
        },

        "summary": best,
        "selected_runs": selected_runs,
        "boundary_flags": boundary_flags,

        "requires_duration_review": (
            best["max_epochs_runs"] > 0
        ),
    }

    save_json(
        report,
        output_directory / "best_configuration.json",
    )

    print("\n" + "=" * 70)
    print("SALR HYPERPARAMETER TUNING RESULTS")
    print("=" * 70)

    print("\nBest configuration:")

    for key in CONFIGURATION_KEYS:

        print(
            f"  {key}: {best[key]}"
        )

    print("\nRegularization:")

    print("  lambda_f:", lambda_f)
    print("  lambda_w:", lambda_w)

    print("\nValidation performance:")

    print(
        f"Mean NDCG@10: "
        f"{best['mean_validation_ndcg']:.8f}"
    )

    print(
        f"NDCG standard deviation: "
        f"{best['std_validation_ndcg']:.8f}"
    )

    print(
        f"Mean Recall@10: "
        f"{best['mean_validation_recall']:.8f}"
    )

    print(
        f"Mean training loss: "
        f"{best['mean_train_loss']:.8f}"
    )

    print(
        f"Mean validation loss: "
        f"{best['mean_validation_loss']:.8f}"
    )

    print(
        f"Mean generalization gap: "
        f"{best['mean_generalization_gap']:.8f}"
    )

    print("\nSelected checkpoint cost:")

    print(
        "Mean gradient work:",
        best["mean_selected_gradient_work"],
    )

    print(
        "Mean training seconds:",
        best["mean_selected_training_seconds"],
    )

    print(
        "Mean elapsed seconds:",
        best["mean_selected_elapsed_seconds"],
    )

    print("\nStopping behavior:")

    print(
        "Validation-patience runs:",
        best["validation_patience_runs"],
    )

    print(
        "Maximum-epoch runs:",
        best["max_epochs_runs"],
    )

    if report["requires_duration_review"]:

        print(
            "WARNING: At least one selected configuration "
            "run reached the maximum epoch limit. "
            "Review whether longer training is necessary."
        )

    print("\nBoundary investigation:")

    for key, flags in boundary_flags.items():

        if flags["lower_boundary"]:

            print(
                f"  {key}: lower tested boundary"
            )

        if flags["upper_boundary"]:

            print(
                f"  {key}: upper tested boundary"
            )

    print("\nTotal tuning cost:")

    for key, value in cost.items():

        print(f"  {key}: {value}")

    print(
        "\nResults saved to:",
        output_directory,
    )


def salr_tuning_main(argv=None) -> int:

    tuning_started = perf_counter()
    parser = argparse.ArgumentParser(
        description=(
            "Systematic SALR hyperparameter tuning."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR,
    )

    parser.add_argument(
        "--regularization",
        type=Path,
        default=REGULARIZATION_FILE,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted tuning experiment.",
    )

    parser.add_argument(
        "--stage", choices=(*STAGE_NAMES, "all"), default="learning-rate",
        help="probe-count runs the fixed provisional experiment independently.",
    )
    parser.add_argument("--provisional", action="store_true",
                        help="Use the preliminary SALR-specific pair (0.001, 0.002).")
    args = parser.parse_args(argv)

    provisional = args.provisional or args.stage == "probe-count"
    lambda_f, lambda_w = ((0.001, 0.002) if provisional
                          else load_regularization(args.regularization))

    output_directory = args.output
    if provisional and output_directory == RESULTS_DIR:
        output_directory = RESULTS_DIR.with_name("salr_tuning_provisional")

    manifest = {
        "provisional": provisional,
        "optimizer": "SALR",

        "lambda_f": lambda_f,
        "lambda_w": lambda_w,

        "seeds": list(SEEDS),

        "learning_rates": list(
            LEARNING_RATES
        ),

        "probe_step_sizes": list(
            PROBE_STEP_SIZES
        ),

        "probe_counts": list(
            PROBE_COUNTS
        ),

        "probe_intervals": list(
            PROBE_INTERVALS
        ),

        "base_configuration": BASE_CONFIGURATION,

        "max_epochs": MAX_EPOCHS,

        "max_full_gradient_equivalents": (
            MAX_FULL_GRADIENT_EQUIVALENTS
        ),

        "training_rule": {
            "type": "validation_patience",
            **asdict(EARLY_STOPPING),
            "maximum_epochs": MAX_EPOCHS,
        },

        "data_directory": str(
            args.data.resolve()
        ),
        "data_hashes": data_hashes(args.data),
    }

    manifest_file = (
        output_directory
        / "configurations.json"
    )

    rows_file = (
        output_directory
        / "all_runs.json"
    )

    previous_cost = {}
    if args.resume:

        if not manifest_file.exists():

            raise FileNotFoundError(
                "No existing tuning manifest was found."
            )

        previous_manifest = load_json(
            manifest_file
        )

        expected_manifest = manifest.copy()
        if "data_hashes" not in previous_manifest:
            expected_manifest.pop("data_hashes")
            print("Historical manifest has no data hashes; original inputs cannot be verified.")
        if previous_manifest != expected_manifest:

            raise ValueError(
                "The current experimental settings differ "
                "from the saved settings. Use a new "
                "output directory."
            )

        if rows_file.exists():
            rows = load_json(rows_file)
        elif (output_directory / "all_runs.csv").is_file():
            rows = load_csv_rows(
                output_directory / "all_runs.csv",
                integer_fields=("seed", "ascent_steps", "descent_steps", "probe_interval",
                                "selected_updates", "selected_gradient_work", "total_gradient_work"),
                float_fields=("learning_rate", "probe_step_size", *(
                    metric for metric in SUMMARY_METRICS
                    if metric not in ("selected_updates", "selected_gradient_work", "total_gradient_work")
                )),
                boolean_fields=("success",),
            )
        else:
            if (output_directory / "runs").is_dir() and any((output_directory / "runs").iterdir()):
                raise ValueError("Cannot resume SALR: run histories exist but the run table is missing")
            rows = []
        if len({(row["configuration_id"], row["seed"]) for row in rows}) != len(rows):
            raise ValueError("Duplicate SALR run records")
        restore_legacy_selected_passes(rows)
        source = output_directory
        old_cost = source / "tuning_cost.json"
        previous_cost = load_json(old_cost) if old_cost.is_file() else {}
        output_directory = new_continuation(source)
        save_json(previous_manifest, output_directory / "configurations.json")
        for plan in (source / "stages").glob("*.json"):
            save_json(load_json(plan), output_directory / "stages" / plan.name)
        save_progress(rows, output_directory)

        print(
            "Resuming tuning with",
            len(rows),
            "previously recorded runs.",
        )
        print("Continuation output:", output_directory)

    else:

        if (
            output_directory.exists()
            and any(output_directory.iterdir())
        ):

            raise FileExistsError(
                f"Output directory is not empty: "
                f"{output_directory}. "
                "Use --resume or a new output directory."
            )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_json(
            manifest,
            manifest_file,
        )

        rows = []

    # Never load test data during hyperparameter tuning.

    data = load_data(
        args.data,
        include_test=False,
    )

    print("=" * 70)
    print("SALR HYPERPARAMETER TUNING")
    print("=" * 70)

    print("Seeds:", SEEDS)
    print("Lambda_f:", lambda_f)
    print("Lambda_w:", lambda_w)

    print(
        "Training triplets:",
        len(data.train_triplets),
    )

    print(
        "Minimum gradient-equivalent passes:",
        EARLY_STOPPING.minimum_passes,
    )

    print(
        "Patience passes:",
        EARLY_STOPPING.patience_passes,
    )

    print(
        "Maximum epochs:",
        MAX_EPOCHS,
    )

    print(
        "Fixed gradient budget:",
        MAX_FULL_GRADIENT_EQUIVALENTS,
    )

    cost_file = output_directory / "tuning_cost.json"
    try:
        rows = tune_salr(
            data=data,
            lambda_f=lambda_f,
            lambda_w=lambda_w,
            output_directory=output_directory,
            rows=rows,
            stage=args.stage,
        )
        analyze_results(
            rows=rows,
            output_directory=output_directory,
            lambda_f=lambda_f,
            lambda_w=lambda_w,
        )
    finally:
        cost = load_json(cost_file) if cost_file.is_file() else {}
        cost.update({
            "total_tuning_wall_seconds": (
                previous_cost.get("total_tuning_wall_seconds", 0.0)
                + perf_counter() - tuning_started
            ),
            "previous_tuning_time_unavailable": (
                previous_cost.get("previous_tuning_time_unavailable", False)
                or (args.resume and "total_tuning_wall_seconds" not in previous_cost)
            ),
            "total_runs": len(rows),
            **run_totals(rows),
        })
        save_json(cost, cost_file)

    return 0


N = N_TRAIN_TRIPLETS


class MonitoredBCD(BlockCoordinateDescent):
    """Stop at accepted block boundaries, without changing the shared runner."""
    def train(self, objective, initial, triplets, shuffle_rng):
        self.reason = 'safety_max_sweeps'
        best = -math.inf
        best_work = 0
        next_work = N
        history = []
        monitoring = 0.0
        self.extra_monitoring_seconds = 0.0
        self.extra_monitoring_calls = 0
        self.monitoring_history = []
        for state in super().train(objective, initial, triplets, shuffle_rng):
            yield state
            work = objective.gradient_work
            if not getattr(state, 'accepted', True) or work < next_work:
                continue
            start = perf_counter()
            p = state.params
            loss = self.raw.data_loss(p, triplets) + self.raw.penalty(p)
            score = evaluate(self.data, 'ordinary', 'validation',
                             lambda u, ids: self.raw.model.scores(p, u, ids)).ndcg_at_10
            monitoring += perf_counter() - start
            self.extra_monitoring_seconds = monitoring
            self.extra_monitoring_calls += 1
            self.monitoring_history.append((work, monitoring))
            if not np.isfinite([loss, score]).all():
                raise FloatingPointError('Nonfinite stopping diagnostic')
            if score > best:
                best, best_work = score, work
            history.append((work, loss))
            next_work = (work // N + 1) * N
            if work >= self.minimum * N:
                if work - best_work >= self.patience * N:
                    self.reason = 'validation_patience'; return
                window = self.stabilization_window * N
                old = [v for w, v in history if w <= work - window]
                if old and abs(loss-old[-1])/max(1e-12, abs(old[-1])) <= self.stabilization_tolerance and work-best_work >= window:
                    self.reason = 'objective_stabilization'; return


def execute(data, c, seed, lf, lw, args, directory):
    raw = PairwiseObjective(HybridMatrixFactorization(data.Z, data.q_index), lf, lw)
    opt = MonitoredBCD(p_optimizer=SOLVERS[c['solver']], qwb_optimizer=SOLVERS[c['solver']],
                       max_sweeps=args.max_sweeps, p_optimizer_settings=dict(c['p']),
                       qwb_optimizer_settings=dict(c['qwb']))
    opt.raw, opt.data = raw, data
    opt.minimum, opt.patience = args.minimum, args.patience
    opt.stabilization_window = args.stabilization_window
    opt.stabilization_tolerance = args.stabilization_tolerance
    start = perf_counter()
    r = run(opt, raw, data, seed=seed, work_interval=N)
    row = {'id': identity(c), 'solver': c['solver'], 'seed': seed,
           'lambda_f': lf, 'lambda_w': lw, 'success': r.failure is None and r.selected is not None,
           'failure': r.failure or ('No valid checkpoint was selected' if r.selected is None else None),
           'stopping_reason': opt.reason if r.failure is None else 'failure',
           'total_gradient_work': r.gradient_work, 'elapsed_seconds': perf_counter()-start,
           'training_seconds': max(0, r.training_seconds-getattr(opt,'extra_monitoring_seconds',0))}
    keys = ['completed_sweeps', 'accepted_block_updates']
    if c['solver'] == 'newton':
        keys += ['hessian_evaluations', 'hessian_vector_products',
                 'hessian_triplet_work', 'hvp_triplet_work']
    for key in keys:
        row[key] = getattr(r,key,None)
    directory.mkdir(parents=True, exist_ok=True)
    history = []
    for cp in r.checkpoints:
        d = checkpoint_record(cp, r.diagnostics, include_second_order=c['solver'] == 'newton')
        v = d.pop('validation'); d.update(v)
        previous = [seconds for work, seconds in opt.monitoring_history if work < cp.gradient_work]
        d['training_seconds'] = max(0, d['training_seconds'] - (previous[-1] if previous else 0))
        history.append(d)
    table(directory/'checkpoints.csv', history)
    dump(directory/'block_history.json', getattr(r,'block_history',[]))
    if row['success']:
        cp = r.selected
        selected_index = r.checkpoints.index(cp)
        row.update(ndcg=cp.validation.ndcg_at_10, recall=cp.validation.recall_at_10,
                   validation_loss=cp.validation_loss, train_loss=cp.train_loss,
                   generalization_gap=cp.validation_loss-cp.train_loss, penalty=cp.penalty,
                   selected_work=cp.gradient_work, selected_updates=cp.updates,
                   selected_completed_sweeps=cp.completed_sweeps,
                   selected_accepted_block_updates=cp.accepted_block_updates,
                   selected_checkpoint_index=selected_index,
                   selected_training_seconds=history[selected_index]['training_seconds'],
                   selected_elapsed_seconds=cp.elapsed_seconds,
                   run_directory=str(directory))
        np.savez(directory/'selected_parameters.npz', **vars(r.selected_params))
    dump(directory/'result.json', row)
    return row


def load_record(path):
    """Read legacy or current run records without changing the saved files."""
    path = long_path(path)
    row = json.loads(path.read_text(encoding='utf8'))
    row.setdefault('run_directory', str(path.parent))
    if row['success']:
        with (path.parent / 'checkpoints.csv').open(newline='', encoding='utf8') as f:
            history = list(csv.DictReader(f))
        index = next(
            i for i, checkpoint in enumerate(history)
            if int(checkpoint['gradient_work']) == row['selected_work']
        )
        row.setdefault('selected_checkpoint_index', index)
        row.setdefault('selected_updates', int(history[index]['updates']))
        row.setdefault('selected_completed_sweeps', int(history[index]['completed_sweeps']))
        row.setdefault('selected_accepted_block_updates', int(history[index]['accepted_block_updates']))
        row.setdefault('generalization_gap', row['validation_loss'] - row['train_loss'])
        row.setdefault('penalty', float(history[index]['penalty']))
    return row


def summarize(records, configs):
    out = []
    for cid,c in configs.items():
        rows = [r for r in records if r['id']==cid]
        valid = complete_seed_group(rows)
        d = {'id':cid,'solver':c['solver'],'eligible':valid,'runs':len(rows),
             'failures':sum(not r['success'] for r in rows),'settings':json.dumps(c,sort_keys=True)}
        if valid:
            for key in ('ndcg','recall','train_loss','validation_loss','generalization_gap','penalty','selected_updates','selected_completed_sweeps','selected_accepted_block_updates','selected_work','selected_training_seconds','selected_elapsed_seconds','total_gradient_work','training_seconds','elapsed_seconds'):
                d['mean_'+key], d['std_'+key] = sample_statistics([r[key] for r in rows], numpy=True)
        out.append(d)
    return rank_configurations(out, 'mean_ndcg', 'mean_validation_loss',
                               ineligible_loss=math.inf, identifier_key='id')


def bcd_tuning_main(argv=None):
    tuning_started = perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('results/bcd_tuning_v2'))
    p.add_argument('--regularization',type=Path,default=Path('results/regularization/extended_grid_analysis/provisional_best_pair.json'))
    p.add_argument('--lambda-f',type=float); p.add_argument('--lambda-w',type=float)
    p.add_argument('--solver',choices=['all',*SOLVERS],default='all')
    p.add_argument('--stage',choices=['all','coarse','refinement','boundary',
                                      'asymmetric','sensitivity','asymmetric-refinement'],default='all')
    p.add_argument('--resume',action='store_true'); p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--minimum',type=int,default=BCD_TUNING_DEFAULTS['minimum']); p.add_argument('--patience',type=int,default=BCD_TUNING_DEFAULTS['patience'])
    p.add_argument('--max-sweeps',type=int,default=BCD_TUNING_DEFAULTS['max_sweeps'])
    p.add_argument('--stabilization-window',type=int,default=BCD_TUNING_DEFAULTS['stabilization_window'])
    p.add_argument('--stabilization-tolerance',type=float,default=BCD_TUNING_DEFAULTS['stabilization_tolerance'])
    args=p.parse_args(argv)
    if args.stabilization_window < 1 or not math.isfinite(args.stabilization_tolerance) or args.stabilization_tolerance <= 0:
        p.error('Invalid stabilization settings')
    if args.smoke_test:
        args.max_sweeps=2; args.minimum=1; args.patience=1
        if args.output==Path('results/bcd_tuning_v2'): args.output=Path('results/bcd_smoke_v2')
    if min(args.minimum,args.patience,args.max_sweeps)<1: p.error('Stopping settings must be positive')
    provisional=args.lambda_f is not None or args.lambda_w is not None or args.smoke_test
    if args.lambda_f is not None or args.lambda_w is not None:
        if args.lambda_f is None or args.lambda_w is None: p.error('Supply both penalties')
        lf,lw=args.lambda_f,args.lambda_w
    else:
        pair=json.loads(args.regularization.read_text())
        provisional = pair.get('provisional') is not False or args.smoke_test
        lf,lw=pair['lambda_f'],pair['lambda_w']
    try:
        validate_regularization(lf, lw)
    except ValueError as error:
        p.error(str(error))
    print(f'Regularization: lambda_f={lf}, lambda_w={lw}, provisional={provisional}', flush=True)
    data=load_data(args.data,include_test=False)
    if len(data.train_triplets)!=N: raise ValueError('Unexpected training size')
    source=args.output
    manifest={'search_version':2,'stabilization_window':args.stabilization_window,'stabilization_tolerance':args.stabilization_tolerance,'lambda_f':lf,'lambda_w':lw,'provisional':provisional,'seeds':SEEDS,'minimum':args.minimum,'patience':args.patience,'max_sweeps':args.max_sweeps,'monitoring_interval':N,'solver':args.solver,'stage':args.stage,'smoke':args.smoke_test,'spaces':SPACES,'data_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(args.data.iterdir()) if f.is_file() and 'test' not in f.name.lower()}}
    previous_cost = {}
    sources = []
    if args.resume:
        sources = list(resume_lineage(source))
        path = source/'search_configuration.json'
        if not path.is_file():
            raise FileNotFoundError(f'No BCD search manifest found: {path}')
        saved = json.loads(path.read_text(encoding='utf8'))
        expected = json.loads(json.dumps(manifest))
        expected['stage'] = saved.get('stage')
        if saved != expected:
            raise ValueError('Resume requires identical BCD experimental settings')
        old_cost = source/'tuning_cost.json'
        previous_cost = json.loads(old_cost.read_text(encoding='utf8')) if old_cost.is_file() else {}
        out = new_continuation(source)
        dump(out/'search_configuration.json', saved)
        print('Continuation output:', out, flush=True)
    else:
        out = source
        if out.exists() and any(out.iterdir()):
            raise ValueError('Output exists; use --resume or a new output directory')
        out.mkdir(parents=True,exist_ok=True)
        dump(out/'search_configuration.json', manifest)
    cost_file = out/'tuning_cost.json'
    previous_tuning_seconds = previous_cost.get('total_tuning_wall_seconds', 0.0)
    records = [load_record(path) for folder in reversed(sources)
               for path in long_path(folder/'histories').glob('*/*/result.json')]
    indexed = {(r['id'], r['seed']): r for r in records}
    if len(indexed) != len(records):
        raise ValueError('Duplicate BCD run records in histories')
    if args.resume and (source/'all_runs.csv').is_file():
        with (source/'all_runs.csv').open(newline='', encoding='utf8') as f:
            missing = [(r['id'], int(r['seed'])) for r in csv.DictReader(f)
                       if (r['id'], int(r['seed'])) not in indexed]
        if missing:
            raise ValueError(f'Cannot resume: saved run histories are missing for {missing}')
    table(out/'all_runs.csv', records)
    configs={}
    if args.stage not in ('all', 'coarse'):
        for folder in reversed(sources):
            for path in long_path(folder/'histories').glob('*/configuration.json'):
                saved_config = json.loads(path.read_text(encoding='utf8'))
                cid = identity(saved_config)
                if path.parent.name != cid:
                    raise ValueError(f'Incompatible saved configuration: {path}')
                configs[cid] = saved_config
        if not configs:
            raise ValueError(f'{args.stage} requires completed earlier BCD stages')
    history_file = out/'search_history.json'
    prior_history = source/'search_history.json'
    decisions = json.loads(prior_history.read_text(encoding='utf8')) if args.resume and prior_history.is_file() else []
    solvers=list(SOLVERS) if args.solver=='all' else [args.solver]
    visited = set()
    def save_cost():
        totals = run_totals(records)
        dump(cost_file, {
            'total_tuning_wall_seconds': previous_tuning_seconds + perf_counter() - tuning_started,
            'previous_tuning_time_unavailable': (
                previous_cost.get('previous_tuning_time_unavailable', False)
                or (args.resume and 'total_tuning_wall_seconds' not in previous_cost)
            ),
            'total_run_elapsed_seconds': totals['total_elapsed_seconds'],
            'total_run_training_seconds': totals['total_training_seconds'],
            'total_gradient_work': totals['total_gradient_work'],
            'solvers': [{'solver':s,'runs':sum(r['solver']==s for r in records),
                         'gradient_work':sum(r['total_gradient_work'] for r in records if r['solver']==s),
                         'elapsed_seconds':sum(r['elapsed_seconds'] for r in records if r['solver']==s)}
                        for s in solvers],
        })
    def stage(name,candidates):
        previous_plan = next((folder/'stages'/f'{name}.json' for folder in sources
                              if (folder/'stages'/f'{name}.json').is_file()), None)
        if previous_plan is not None:
            candidates = json.loads(previous_plan.read_text(encoding='utf8'))
        dump(out/'stages'/f'{name}.json', candidates)
        ids=[]
        for c in candidates:
            cid=identity(c)
            if cid in visited: continue
            visited.add(cid)
            configs[cid]=c; ids.append(cid)
            for folder in sources:
                old_configuration = long_path(folder/'histories'/cid/'configuration.json')
                if old_configuration.is_file() and json.loads(old_configuration.read_text(encoding='utf8')) != c:
                    raise ValueError(f'Incompatible saved configuration: {old_configuration}')
            configuration_file = out/'histories'/cid/'configuration.json'
            if configuration_file.is_file():
                if json.loads(configuration_file.read_text(encoding='utf8')) != c:
                    raise ValueError(f'Incompatible saved configuration: {configuration_file}')
            else:
                dump(configuration_file,c)
            def execute_seed(seed):
                directory=out/'histories'/cid/str(seed); result=directory/'result.json'
                print(name,cid,c['solver'],seed,flush=True)
                return load_record(result) if result.exists() else execute(data,c,seed,lf,lw,args,directory)
            def persist_seed(record):
                records.append(record)
            def save_state():
                table(out/'all_runs.csv',records)
                save_cost()
            run_seeds(cid, SEEDS, indexed, execute_seed, persist_seed,
                      on_existing=lambda seed: print(name,cid,c['solver'],seed,flush=True),
                      after_each=save_state)
            table(out/'configuration_summary.csv',summarize(records,configs))
        decision = {'stage':name,'new_configurations':ids}
        decisions[:] = [d for d in decisions if d['stage'] != name]
        decisions.append(decision)
        dump(history_file,decisions)
    def winners():
        ranked=summarize(records,configs)
        return [configs[next(r['id'] for r in ranked if r['eligible'] and r['solver']==s)] for s in solvers if any(r['eligible'] and r['solver']==s for r in ranked)]

    def individual_candidates(name, build):
        for folder in sources:
            plan = folder/'stages'/f'{name}.json'
            if plan.is_file():
                return json.loads(plan.read_text(encoding='utf8'))
        previous = next((d for d in reversed(decisions) if d['stage'] == name), None)
        if previous is not None:
            try:
                return [configs[cid] for cid in previous['new_configurations']]
            except KeyError as error:
                raise ValueError(f'Missing saved BCD configuration {error.args[0]}') from error
        order = ('coarse', 'refined', 'boundary_1', 'boundary_2', 'asymmetric', 'sensitivity')
        prior_names = order[:order.index(name)] if name in order else order
        identifiers = set()
        for prior in prior_names:
            decision = next((d for d in reversed(decisions) if d['stage'] == prior), None)
            if decision is None:
                raise ValueError(f'{name} requires completed BCD stage {prior}')
            identifiers.update(decision['new_configurations'])
        if not identifiers.issubset(configs):
            raise ValueError(f'{name} requires missing saved BCD configurations')
        missing = [(cid, seed) for cid in identifiers for seed in SEEDS if (cid, seed) not in indexed]
        if missing:
            raise ValueError(f'{name} requires complete prior BCD runs')
        prior_configs = {cid: configs[cid] for cid in configs if cid in identifiers}
        ranked = summarize(records, prior_configs)
        prior_winners = [
            prior_configs[next(row['id'] for row in ranked if row['eligible'] and row['solver'] == solver)]
            for solver in solvers if any(row['eligible'] and row['solver'] == solver for row in ranked)
        ]
        if not prior_winners:
            raise ValueError(f'{name} requires an eligible three-seed BCD configuration')
        return build(prior_winners, prior_configs)

    if args.stage in ('all', 'coarse'):
        stage('coarse', bcd_coarse(solvers, smoke=args.smoke_test, spaces=SPACES))
    if args.stage == 'all' and not args.smoke_test:
        stage('refined',[d for c in winners() for d in neighbors(c)])
        for round_no in range(2):
            stage(f'boundary_{round_no+1}',bcd_boundary(winners(), configs))
        stage('asymmetric',[d for c in winners() for d in asymmetric(c)])
        stage('sensitivity',[d for c in winners() for d in sensitivity(c)])
        stage('asymmetric_refinement',[d for c in winners() for d in asymmetric(c)])
    elif args.stage not in ('all', 'coarse') and not args.smoke_test:
        if args.stage == 'boundary':
            for name in ('boundary_1', 'boundary_2'):
                stage(name, individual_candidates(name, bcd_boundary))
        else:
            name, strategy = {
                'refinement': ('refined', neighbors),
                'asymmetric': ('asymmetric', asymmetric),
                'sensitivity': ('sensitivity', sensitivity),
                'asymmetric-refinement': ('asymmetric_refinement', asymmetric),
            }[args.stage]
            stage(name, individual_candidates(name, lambda best, _: [d for c in best for d in strategy(c)]))
    ranked=summarize(records,configs); table(out/'configuration_summary.csv',ranked)
    eligible=[r for r in ranked if r['eligible']]
    save_cost()
    if not eligible: raise RuntimeError('No stable three-seed configuration; inspect all_runs.csv')
    best=eligible[0]; cid=best['id']; dump(out/'best_configuration.json',{'provisional':provisional or args.stage!='all' or args.solver!='all','configuration':configs[cid],'summary':best,'selected_runs':[r for r in records if r['id']==cid]})
    plot_bcd_sensitivity(eligible, configs, solvers, out)
    save_cost()
    print('Best:',json.dumps(best,indent=2))


def run_experiment(
    data,
    optimizer_name,
    lambda_f,
    lambda_w,
):

    # Create a new optimizer for every experiment.
    optimizer = OPTIMIZER_FACTORIES[optimizer_name]()

    model = HybridMatrixFactorization(
        data.Z,
        data.q_index,
    )

    objective = PairwiseObjective(
        model,
        lambda_f=lambda_f,
        lambda_w=lambda_w,
    )

    result = run(
        optimizer,
        objective,
        data,
        seed=REGULARIZATION_SEED,
        work_interval=WORK_INTERVAL,
        max_gradient_work=MAX_GRADIENT_WORK,
    )

    return result


def summarize_regularization_result(
    result,
    optimizer_name,
    lambda_f,
    lambda_w,
):

    selected = result.selected

    summary = {
        "optimizer": optimizer_name,
        "seed": REGULARIZATION_SEED,
        "lambda_f": lambda_f,
        "lambda_w": lambda_w,

        "success": (
            result.failure is None
            and selected is not None
            and result.selected_params is not None
        ),

        "failure": result.failure or (
            "No valid checkpoint was selected"
            if selected is None or result.selected_params is None else None
        ),
        "stopping_reason": result.stopping_reason,

        # Selected checkpoint metrics
        "validation_ndcg": (
            selected.validation.ndcg_at_10
            if selected is not None else None
        ),

        "validation_recall": (
            selected.validation.recall_at_10
            if selected is not None else None
        ),

        "train_loss": (
            selected.train_loss
            if selected is not None else None
        ),

        "validation_loss": (
            selected.validation_loss
            if selected is not None else None
        ),

        "penalty": (
            selected.penalty
            if selected is not None else None
        ),

        "generalization_gap": (
            selected.validation_loss - selected.train_loss
            if selected is not None else None
        ),

        # Selected checkpoint computational cost
        "selected_gradient_work": (
            selected.gradient_work
            if selected is not None else None
        ),

        "selected_updates": selected.updates if selected is not None else None,
        "selected_checkpoint_index": (
            result.checkpoints.index(selected) if selected is not None else None
        ),
        "selected_actual_training_data_passes": (
            checkpoint_record(selected, result.diagnostics)["actual_training_data_passes"]
            if selected is not None else None
        ),

        "selected_training_seconds": (
            selected.training_seconds
            if selected is not None else None
        ),

        "selected_elapsed_seconds": (
            selected.elapsed_seconds
            if selected is not None else None
        ),

        # Complete run computational cost
        "total_gradient_work": result.gradient_work,

        "training_seconds": result.training_seconds,
        "elapsed_seconds": result.elapsed_seconds,

        "completed_sweeps": result.completed_sweeps,
        "accepted_block_updates":
            result.accepted_block_updates,

    }
    if result.hessian_evaluations or result.hessian_vector_products:
        summary.update({
            "hessian_evaluations": result.hessian_evaluations,
            "hessian_vector_products": result.hessian_vector_products,
            "hessian_triplet_work": result.hessian_triplet_work,
            "hvp_triplet_work": result.hvp_triplet_work,
        })
    return summary


def save_run_history(
    result,
    summary,
    output_directory,
):

    run_name = (
        f"{summary['optimizer']}"
        f"_lf_{summary['lambda_f']:.0e}"
        f"_lw_{summary['lambda_w']:.0e}"
        f"_seed_{summary['seed']}"
    )

    history_directory = (
        output_directory / "histories" / run_name
    )

    history_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_rows = []

    for checkpoint in result.checkpoints:

        row = checkpoint_record(
            checkpoint, result.diagnostics,
            include_second_order=bool(result.hessian_evaluations or result.hessian_vector_products),
        )

        # Flatten the ranking metrics dictionary.
        metrics = row.pop("validation")

        row["validation_ndcg"] = metrics["ndcg_at_10"]
        row["validation_recall"] = metrics["recall_at_10"]
        row["validation_users"] = metrics["n_users"]

        checkpoint_rows.append(row)

    save_csv(
        checkpoint_rows,
        history_directory / "checkpoints.csv",
    )

    if result.block_history:
        save_json(result.block_history, history_directory / "block_history.json")
    if result.diagnostics:
        save_json(
            salr_diagnostics(result.diagnostics),
            history_directory / "diagnostics.json",
        )

    if result.selected_params is not None:

        params = result.selected_params

        np.savez_compressed(
            history_directory / "selected_parameters.npz",
            P=params.P,
            Q=params.Q,
            W=params.W,
            b=params.b,
        )


def tune_regularization(
    data,
    optimizer_names,
    output_directory,
    pairs=REGULARIZATION_PAIRS,
    data_directory=None,
    resume=False,
):
    tuning_started = perf_counter()

    if len(data.train_triplets) != N_TRAIN_TRIPLETS:
        raise ValueError(
            "Unexpected number of training triplets"
        )
    for optimizer_name in optimizer_names:
        resolve_optimizers(optimizer_name)

    configuration = get_configuration()
    if data_directory is not None:
        configuration["data_directory"] = str(data_directory.resolve())
        configuration["data_hashes"] = data_hashes(data_directory)

    configuration["active_optimizers"] = list(
        optimizer_names
    )

    configuration["active_pairs"] = [
        {
            "lambda_f": lambda_f,
            "lambda_w": lambda_w,
        }
        for lambda_f, lambda_w in pairs
    ]

    all_results = []
    previous_cost = {}
    source = output_directory
    if resume:
        manifest_path = source / "configurations.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No regularization manifest found: {manifest_path}")
        previous = load_json(manifest_path)
        expected = dict(configuration)
        for field in ("data_directory", "data_hashes"):
            if field not in previous:
                expected.pop(field, None)
                print(f"Historical manifest has no {field}; original inputs cannot be fully verified.")
        expected["optimizers"] = previous.get("optimizers", {})
        for name in optimizer_names:
            if previous.get("optimizers", {}).get(name) != configuration["optimizers"].get(name):
                raise ValueError(f"Regularization settings differ for {name}")
        if previous != expected:
            raise ValueError("Resume requires identical regularization experiment settings")
        results_path = source / "all_runs.csv"
        if results_path.is_file():
            with results_path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if row["success"].lower() not in ("true", "false"):
                        raise ValueError("Invalid success value in historical regularization results")
                    row["success"] = row["success"].lower() == "true"
                    row["seed"] = int(row["seed"])
                    for key in ("lambda_f", "lambda_w", "elapsed_seconds", "training_seconds"):
                        row[key] = float(row[key])
                    row["total_gradient_work"] = int(row["total_gradient_work"])
                    if not row.get("run_directory"):
                        row["run_directory"] = str(source / "histories" /
                            f"{row['optimizer']}_lf_{row['lambda_f']:.0e}_lw_{row['lambda_w']:.0e}_seed_{row['seed']}")
                    all_results.append(row)
        elif (source / "histories").is_dir() and any((source / "histories").iterdir()):
            raise ValueError("Cannot resume regularization: run histories exist but the run table is missing")
        cost_path = source / "tuning_cost.json"
        previous_cost = load_json(cost_path) if cost_path.is_file() else {}
        output_directory = new_continuation(source)
        save_json(previous, output_directory / "configurations.json")
        save_csv(all_results, output_directory / "all_runs.csv")
        print("Continuation output:", output_directory)
    else:
        if output_directory.exists() and any(output_directory.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output_directory}")
        output_directory.mkdir(parents=True, exist_ok=True)
        save_json(configuration, output_directory / "configurations.json")

    completed = {
        ((row["optimizer"], row["lambda_f"], row["lambda_w"]), row["seed"]): row
        for row in all_results
    }
    if len(completed) != len(all_results):
        raise ValueError("Duplicate regularization run records")

    total_runs = len(pairs) * len(optimizer_names)

    run_number = 0

    for lambda_f, lambda_w in pairs:

        for optimizer_name in optimizer_names:

            run_number += 1

            print("\n" + "=" * 65)

            print(
                f"Experiment {run_number}/{total_runs}"
            )

            print(f"Optimizer: {optimizer_name}")
            print(f"Lambda f: {lambda_f:.6g}")
            print(f"Lambda w: {lambda_w:.6g}")
            print(f"Seed: {REGULARIZATION_SEED}")

            def execute_seed(seed):
                result = run_experiment(
                    data,
                    optimizer_name,
                    lambda_f,
                    lambda_w,
                )
                summary = summarize_regularization_result(
                    result,
                    optimizer_name,
                    lambda_f,
                    lambda_w,
                )
                summary["run_directory"] = str(output_directory / "histories" /
                    f"{optimizer_name}_lf_{lambda_f:.0e}_lw_{lambda_w:.0e}_seed_{seed}")
                save_run_history(
                    result,
                    summary,
                    output_directory,
                )
                return summary

            def persist_seed(summary):
                all_results.append(summary)
                save_csv(all_results, output_directory / "all_runs.csv")
                if summary["success"]:
                    print(f"Validation NDCG@10: {summary['validation_ndcg']:.6f}")
                else:
                    print(f"Experiment unsuccessful: {summary['failure']}")
                print(f"Total gradient work: {summary['total_gradient_work']:,}")
                print(f"Training time: {summary['training_seconds']:.2f} seconds")
                print(f"Stopping reason: {summary['stopping_reason']}")

            run_seeds((optimizer_name, lambda_f, lambda_w), (REGULARIZATION_SEED,),
                      completed, execute_seed, persist_seed,
                      on_existing=lambda seed: print(f"Skipping recorded seed {seed}"))

    totals = run_totals(all_results)
    save_json({
        "total_tuning_wall_seconds": previous_cost.get("total_tuning_wall_seconds", 0.0) + perf_counter() - tuning_started,
        "previous_tuning_time_unavailable": (
            previous_cost.get("previous_tuning_time_unavailable", False)
            or (resume and "total_tuning_wall_seconds" not in previous_cost)
        ),
        "total_run_elapsed_seconds": totals["total_elapsed_seconds"],
        "total_run_training_seconds": totals["total_training_seconds"],
        "total_gradient_work": totals["total_gradient_work"],
    }, output_directory / "tuning_cost.json")
    return all_results


def regularization_tuning_main(argv=None):

    parser = argparse.ArgumentParser(
        description="Common regularization grid search"
    )

    parser.add_argument(
        "--optimizer",
        choices=["all", *OPTIMIZER_FACTORIES.keys()],
        default="all",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/regularization/common_pilot"),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run only the pair (0.001, 0.001)",
    )
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args(argv)
    try:
        optimizer_names = resolve_optimizers(args.optimizer)
    except ValueError as error:
        parser.error(str(error))

    data = load_data(args.data, include_test=False)

    if args.smoke_test:

        pairs = ((1e-3, 1e-3),)

    else:

        pairs = REGULARIZATION_PAIRS

    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error(
            "Output directory is not empty. "
            "Choose a new --output directory."
        )

    results = tune_regularization(
        data,
        optimizer_names,
        args.output,
        pairs=pairs,
        data_directory=args.data,
        resume=args.resume,
    )

    successful = sum(
        row["success"] for row in results
    )

    print("\n" + "=" * 65)
    print("REGULARIZATION EXPERIMENTS COMPLETED")
    print(f"Total experiments: {len(results)}")
    print(f"Successful experiments: {successful}")
    print(f"Unsuccessful experiments: {len(results) - successful}")
    if not args.resume:
        print(f"Results saved to: {args.output}")



if "SALR" not in HYPERPARAMETER_TUNERS:
    register_hyperparameter_tuner("SALR", salr_tuning_main, STAGE_NAMES)
if "BCD" not in HYPERPARAMETER_TUNERS:
    register_hyperparameter_tuner(
        "BCD", bcd_tuning_main,
        ("coarse", "refinement", "boundary", "asymmetric", "sensitivity",
         "asymmetric-refinement"),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Tune one optimizer, or run the common regularization experiment.",
        add_help=False,
        epilog=("Remaining options are passed to the selected tuning strategy. "
                "Use --resume with --output pointing to the existing experiment; "
                "the continuation is written to a new sibling directory."),
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show help")
    parser.add_argument("--optimizer", type=str.upper,
                        help="Registered optimizer name, or all for common regularization")
    parser.add_argument("--stage", default="hyperparameters",
                        help="hyperparameters, regularization, or an optimizer-specific stage")
    args, remaining = parser.parse_known_args(argv)
    if args.help:
        if args.optimizer and args.stage == "regularization":
            return regularization_tuning_main(["--help"])
        if args.optimizer in HYPERPARAMETER_TUNERS:
            return HYPERPARAMETER_TUNERS[args.optimizer][0](["--help"])
        parser.print_help()
        return 0
    if args.optimizer is None:
        parser.error("--optimizer is required")
    if args.stage == "regularization":
        try:
            resolve_optimizers(args.optimizer)
        except ValueError as error:
            parser.error(str(error))
        return regularization_tuning_main(["--optimizer", args.optimizer.lower()
                                     if args.optimizer == "ALL" else args.optimizer,
                                     *remaining])

    try:
        names = resolve_optimizers(args.optimizer)
    except ValueError as error:
        parser.error(str(error))
    if len(names) != 1:
        parser.error("Choose one optimizer for hyperparameter tuning.")
    name = names[0]
    if name not in HYPERPARAMETER_TUNERS:
        parser.error(f"No hyperparameter strategy registered for {name}.")
    entrypoint, stages = HYPERPARAMETER_TUNERS[name]
    stage = "all" if args.stage == "hyperparameters" else args.stage
    if stage != "all" and stage not in stages:
        parser.error(f"Unsupported {name} stage {stage!r}; choose from: "
                     + ", ".join(("hyperparameters", *stages)))
    return entrypoint(["--stage", stage, *remaining])


if __name__ == "__main__":
    raise SystemExit(main())
