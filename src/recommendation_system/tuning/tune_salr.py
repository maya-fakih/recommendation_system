
"""Systematic SALR hyperparameter tuning for Section 9.3."""

import argparse
import csv
import json
import math

from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from ..data import load_data
from ..experiments import EarlyStopping, SEEDS
from ..persistence import checkpoint_record, data_hashes, long_path
from ..train_salr import train_salr


# ============================================================
# Experimental settings
# ============================================================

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

MAX_EPOCHS = 500

MAX_FULL_GRADIENT_EQUIVALENTS = None

EARLY_STOPPING = EarlyStopping(
    minimum_passes=200,
    patience_passes=100,
)

RESULTS_DIR = (
    Path("results") / "salr_tuning"
)

REGULARIZATION_FILE = (
    Path("results")
    / "regularization"
    / "combined_analysis"
    / "selected_pair.json"
)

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


# ============================================================
# Persistence utilities
# ============================================================

def save_json(content, path: Path) -> None:
    """Write JSON atomically."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            content,
            file,
            indent=2,
            allow_nan=False,
        )

    temporary.replace(path)


def load_json(path: Path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def save_csv(
    rows: list[dict],
    path: Path,
) -> None:

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


# ============================================================
# Regularization
# ============================================================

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

    if not (
        math.isfinite(lambda_f)
        and math.isfinite(lambda_w)
        and lambda_f > 0
        and lambda_w > 0
    ):

        raise ValueError(
            "Regularization parameters must be "
            "finite and positive."
        )

    return lambda_f, lambda_w


# ============================================================
# Configuration utilities
# ============================================================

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


# ============================================================
# Summarize individual runs
# ============================================================

def summarize_result(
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


# ============================================================
# Configuration-level statistics
# ============================================================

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

        complete = (
            len(group) == len(SEEDS)
            and len(successful) == len(SEEDS)
            and {
                row["seed"]
                for row in group
            } == set(SEEDS)
        )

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

                summary[f"mean_{metric}"] = mean(
                    values
                )

                summary[f"std_{metric}"] = stdev(
                    values
                )

            else:

                summary[f"mean_{metric}"] = None
                summary[f"std_{metric}"] = None

        summaries.append(summary)

    # Eligible configurations first.
    # Higher mean NDCG, then lower mean validation loss.

    summaries.sort(
        key=lambda row: (
            not row["eligible"],

            -row["mean_validation_ndcg"]
            if row["eligible"]
            else 0.0,

            row["mean_validation_loss"]
            if row["eligible"]
            else 0.0,
        )
    )

    return summaries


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


# ============================================================
# Save progressive results
# ============================================================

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


# ============================================================
# Execute one tuning stage
# ============================================================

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

    completed = {
        (
            row["configuration_id"],
            row["seed"],
        )
        for row in rows
    }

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

        for seed in SEEDS:

            key = (identifier, seed)

            if key in completed:

                print(
                    f"Skipping completed run: "
                    f"{identifier}, seed={seed}"
                )

                continue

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

            row = summarize_result(
                result=result,
                config=config,
                stage=stage,
                seed=seed,
                lambda_f=lambda_f,
                lambda_w=lambda_w,
                run_directory=run_directory,
            )

            rows.append(row)
            completed.add(key)

            save_progress(
                rows,
                output_directory,
            )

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

    stage_ids = {
        configuration_id(config)
        for config in configurations
    }

    return [
        row for row in rows
        if row["configuration_id"] in stage_ids
    ]


# ============================================================
# Stage 1: Base learning rate
# ============================================================

def learning_rate_configurations() -> list[dict]:

    return [
        modify_configuration(
            BASE_CONFIGURATION,
            learning_rate=rate,
        )
        for rate in LEARNING_RATES
    ]


# ============================================================
# Stage 2: Probe step size
# ============================================================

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


# ============================================================
# Stage 3: Probe count
# ============================================================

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


# ============================================================
# Stage 4: Probe frequency
# ============================================================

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


# ============================================================
# Stage 5: Local refinement
# ============================================================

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


# ============================================================
# Stage 6: Boundary investigation
# ============================================================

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


# ============================================================
# Main tuning procedure
# ============================================================

def plot_stage(rows, directory, stage):
    """Save three-seed sensitivity plots; failed configurations remain in CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summaries = summarize_configurations(rows)
    eligible = [r for r in summaries if r["eligible"]]
    if not eligible:
        return
    plots = directory / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    key = {"01_learning_rate": "learning_rate", "02_probe_step_size": "probe_step_size",
           "03_probe_count": "ascent_steps", "04_probe_frequency": "probe_interval"}.get(stage)
    for metric in ("validation_ndcg",):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if key:
            groups = {}
            for r in eligible:
                group = tuple((k, r[k]) for k in CONFIGURATION_KEYS if k != key and not (key == "ascent_steps" and k == "descent_steps"))
                groups.setdefault(group, []).append(r)
            for group, values in groups.items():
                values.sort(key=lambda r: r[key])
                ax.errorbar([r[key] for r in values], [r["mean_" + metric] for r in values],
                            yerr=[r["std_" + metric] for r in values], marker="o", capsize=3,
                            label=", ".join(f"{k}={v}" for k,v in group))
            if key in ("learning_rate", "probe_step_size"):
                ax.set_xscale("log")
            ax.set_xlabel(key.replace("_", " "))
            if len(groups) > 1:
                ax.legend(fontsize=7)
        else:
            ax.errorbar(range(1, len(eligible)+1), [r["mean_"+metric] for r in eligible],
                        yerr=[r["std_"+metric] for r in eligible], fmt="o", capsize=3)
            ax.set_xlabel("Configuration rank (see summary CSV)")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(plots / (metric + ".png"), dpi=180)
        plt.close(fig)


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


# ============================================================
# Final analysis
# ============================================================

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

        "total_gradient_work": sum(
            row["total_gradient_work"]
            for row in rows
        ),

        "total_training_seconds": sum(
            row["training_seconds"]
            for row in rows
        ),

        "total_elapsed_seconds": sum(
            row["elapsed_seconds"]
            for row in rows
        ),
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


# ============================================================
# Command-line interface
# ============================================================

def main() -> int:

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
    args = parser.parse_args()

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

        rows = (
            load_json(rows_file)
            if rows_file.exists()
            else []
        )
        restore_legacy_selected_passes(rows)

        print(
            "Resuming tuning with",
            len(rows),
            "previously recorded runs.",
        )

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
    previous_cost = load_json(cost_file) if args.resume and cost_file.is_file() else {}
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
            "total_gradient_work": sum(row["total_gradient_work"] for row in rows),
            "total_training_seconds": sum(row["training_seconds"] for row in rows),
            "total_elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
        })
        save_json(cost, cost_file)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
