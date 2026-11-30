
"""Analyze regularization experiments and generate comparison plots."""

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


REQUIRED_OPTIMIZERS = {"SGD", "SAM", "SALR", "BCD"}

PAIR_COLUMNS = ["lambda_f", "lambda_w"]

RUN_COLUMNS = [
    "optimizer",
    "seed",
    "lambda_f",
    "lambda_w",
]


# ============================================================
# 1. Load experimental results
# ============================================================

def load_results(directories):

    frames = []

    for directory in directories:

        directory = Path(directory)

        path = directory / "all_runs.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        frame = pd.read_csv(path)

        frame["source_directory"] = str(directory)

        frame["optimizer"] = (
            frame["optimizer"].str.upper()
        )

        frame["success"] = (
            frame["success"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        frames.append(frame)

    results = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicates = results.duplicated(
        subset=RUN_COLUMNS,
        keep=False,
    )

    if duplicates.any():

        raise ValueError(
            "Duplicate experiments detected:\n"
            + results.loc[
                duplicates, RUN_COLUMNS
            ].to_string(index=False)
        )

    return results


def get_history_directory(row):

    run_name = (
        f"{row['optimizer']}"
        f"_lf_{row['lambda_f']:.0e}"
        f"_lw_{row['lambda_w']:.0e}"
        f"_seed_{int(row['seed'])}"
    )

    return (
        Path(row["source_directory"])
        / "histories"
        / run_name
    )


def load_history(row):

    path = (
        get_history_directory(row)
        / "checkpoints.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def save_figure(fig, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 2. Summarize regularization pairs
# ============================================================

def summarize_pairs(results):

    active_optimizers = set(
        results["optimizer"].unique()
    )

    summaries = []

    for (lambda_f, lambda_w), group in results.groupby(
        PAIR_COLUMNS
    ):

        successful = group[
            group["success"]
            & group["validation_ndcg"].notna()
            & group["validation_loss"].notna()
        ]

        available_optimizers = set(
            successful["optimizer"]
        )

        complete = (
            available_optimizers == active_optimizers
            and len(successful) == len(group)
            and len(group) == len(active_optimizers)
            and set(group["seed"]) == {616}
        )

        official_eligible = (
            complete
            and available_optimizers
            == REQUIRED_OPTIMIZERS
        )

        summaries.append({

            "lambda_f": lambda_f,
            "lambda_w": lambda_w,

            "total_runs": len(group),
            "successful_runs": len(successful),
            "failed_runs": (
                len(group) - len(successful)
            ),

            "successful_optimizers": ", ".join(
                sorted(available_optimizers)
            ),

            "complete": complete,

            "official_eligible": official_eligible,

            "mean_validation_ndcg": (
                successful["validation_ndcg"].mean()
                if complete else np.nan
            ),

            "mean_validation_recall": (
                successful["validation_recall"].mean()
                if complete else np.nan
            ),

            "mean_validation_loss": (
                successful["validation_loss"].mean()
                if complete else np.nan
            ),

            "mean_selected_gradient_work": (
                successful[
                    "selected_gradient_work"
                ].mean()
                if complete else np.nan
            ),

            "mean_training_seconds": (
                successful["training_seconds"].mean()
                if complete else np.nan
            ),

            "mean_selected_training_seconds": (
                successful[
                    "selected_training_seconds"
                ].mean()
                if complete else np.nan
            ),

        })

    summary = pd.DataFrame(summaries)

    return summary.sort_values(
        by=[
            "complete",
            "mean_validation_ndcg",
            "mean_validation_loss",
        ],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def select_best_pair(summary):

    eligible = summary[summary["complete"]]

    if eligible.empty:

        raise ValueError(
            "No complete regularization pair available."
        )

    best = eligible.iloc[0]

    return {

        "lambda_f": float(best["lambda_f"]),
        "lambda_w": float(best["lambda_w"]),

        "mean_validation_ndcg": float(
            best["mean_validation_ndcg"]
        ),

        "mean_validation_recall": float(
            best["mean_validation_recall"]
        ),

        "mean_validation_loss": float(
            best["mean_validation_loss"]
        ),

        "optimizers": best[
            "successful_optimizers"
        ],

        "provisional": not bool(
            best["official_eligible"]
        ),

    }


# ============================================================
# 3. Regularization heatmaps
# ============================================================

def plot_heatmap(
    results,
    metric,
    title,
    output_path,
    cmap="viridis",
):

    matrix = results.pivot(
        index="lambda_f",
        columns="lambda_w",
        values=metric,
    )

    matrix = matrix.sort_index(
        axis=0
    ).sort_index(axis=1)

    values = matrix.to_numpy(dtype=float)

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=cmap,
        aspect="auto",
    )

    fig.colorbar(
        image,
        ax=ax,
        label=metric,
    )

    ax.set_xticks(
        range(len(matrix.columns))
    )

    ax.set_xticklabels(
        [f"{v:.1e}" for v in matrix.columns],
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        range(len(matrix.index))
    )

    ax.set_yticklabels(
        [f"{v:.1e}" for v in matrix.index]
    )

    ax.set_xlabel(r"$\lambda_w$")
    ax.set_ylabel(r"$\lambda_f$")
    ax.set_title(title)

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            if not np.isfinite(value):

                ax.text(
                    j, i, "N/A",
                    ha="center",
                    va="center",
                )

                continue

            rgba = image.cmap(
                image.norm(value)
            )

            brightness = (
                0.299 * rgba[0]
                + 0.587 * rgba[1]
                + 0.114 * rgba[2]
            )

            ax.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                color=(
                    "black"
                    if brightness > 0.5
                    else "white"
                ),
                fontsize=9,
            )

    save_figure(fig, output_path)


def generate_heatmaps(results, output_directory):

    metrics = [

        (
            "validation_ndcg",
            "Validation NDCG@10",
            "ndcg",
            "viridis",
        ),

        (
            "validation_recall",
            "Validation Recall@10",
            "recall",
            "viridis",
        ),

        (
            "validation_loss",
            "Validation Loss",
            "validation_loss",
            "viridis_r",
        ),

    ]

    for optimizer, group in results.groupby(
        "optimizer"
    ):

        group = group.copy()

        for metric, title, filename, cmap in metrics:

            group.loc[
                ~group["success"], metric
            ] = np.nan

            plot_heatmap(
                group,
                metric,
                f"{optimizer}: {title}",
                output_directory
                / optimizer
                / f"{filename}_heatmap.png",
                cmap=cmap,
            )


# ============================================================
# 4. Convergence plots
# ============================================================

def pair_label(row):

    return (
        rf"$\lambda_f={row['lambda_f']:.0e}$, "
        rf"$\lambda_w={row['lambda_w']:.0e}$"
    )


def plot_convergence(
    results,
    metric,
    ylabel,
    output_path,
    x_metric="gradient_work",
    xlabel="Cumulative triplet-gradient evaluations",
):

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for _, row in results.iterrows():

        if not row["success"]:
            continue

        history = load_history(row)

        line, = ax.plot(
            history[x_metric],
            history[metric],
            label=pair_label(row),
            linewidth=1.6,
        )

        # Mark the selected checkpoint.
        selected = history[
            history["gradient_work"]
            == row["selected_gradient_work"]
        ]

        if not selected.empty:

            point = selected.iloc[0]

            ax.scatter(
                point[x_metric],
                point[metric],
                color=line.get_color(),
                s=35,
                zorder=5,
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} convergence")

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend(
        fontsize=8,
        loc="best",
    )

    save_figure(fig, output_path)


def generate_convergence_plots(
    results,
    output_directory,
):

    metrics = [

        ("objective", "Training Objective"),

        ("train_loss", "Training Data Loss"),

        ("validation_loss", "Validation Loss"),

        ("validation_ndcg", "Validation NDCG@10"),

        ("validation_recall", "Validation Recall@10"),

        ("penalty", "Regularization Penalty"),

    ]

    for optimizer, group in results.groupby(
        "optimizer"
    ):

        for metric, ylabel in metrics:

            plot_convergence(
                group,
                metric,
                ylabel,
                output_directory
                / optimizer
                / f"{metric}_vs_work.png",
            )

        plot_convergence(
            group,
            "validation_ndcg",
            "Validation NDCG@10",
            output_directory
            / optimizer
            / "ndcg_vs_time.png",
            x_metric="training_seconds",
            xlabel="Training time (seconds)",
        )


# ============================================================
# 5. Generalization gap
# ============================================================

def plot_generalization_gap(
    results,
    output_directory,
):

    for optimizer, group in results.groupby(
        "optimizer"
    ):

        fig, ax = plt.subplots(
            figsize=(11, 7)
        )

        for _, row in group.iterrows():

            if not row["success"]:
                continue

            history = load_history(row)

            gap = (
                history["validation_loss"]
                - history["train_loss"]
            )

            ax.plot(
                history["gradient_work"],
                gap,
                label=pair_label(row),
            )

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1,
        )

        ax.set_xlabel(
            "Cumulative triplet-gradient evaluations"
        )

        ax.set_ylabel(
            "Validation loss - Training loss"
        )

        ax.set_title(
            f"{optimizer}: Generalization gap"
        )

        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

        save_figure(
            fig,
            output_directory
            / optimizer
            / "generalization_gap.png",
        )


# ============================================================
# 6. Computational efficiency
# ============================================================

def plot_efficiency(
    results,
    output_directory,
):

    comparisons = [

        (
            "selected_gradient_work",
            "Gradient work to selected checkpoint",
            "ndcg_vs_selected_work.png",
        ),

        (
            "selected_training_seconds",
            "Training time to selected checkpoint (s)",
            "ndcg_vs_selected_time.png",
        ),

    ]

    for optimizer, group in results.groupby(
        "optimizer"
    ):

        group = group[group["success"]]

        for metric, xlabel, filename in comparisons:

            fig, ax = plt.subplots(
                figsize=(11, 7)
            )

            ax.scatter(
                group[metric],
                group["validation_ndcg"],
                s=65,
            )

            for _, row in group.iterrows():

                ax.annotate(
                    (
                        f"({row['lambda_f']:.0e}, "
                        f"{row['lambda_w']:.0e})"
                    ),
                    (
                        row[metric],
                        row["validation_ndcg"],
                    ),
                    xytext=(5, 6),
                    textcoords="offset points",
                    fontsize=8,
                )

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Validation NDCG@10")

            ax.set_title(
                f"{optimizer}: Quality versus cost"
            )

            ax.grid(True, alpha=0.25)

            save_figure(
                fig,
                output_directory
                / optimizer
                / filename,
            )


# ============================================================
# 7. Parameter norm analysis
# ============================================================

def analyze_parameter_norms(
    results,
    output_directory,
):

    rows = []

    for _, row in results.iterrows():

        if not row["success"]:
            continue

        path = (
            get_history_directory(row)
            / "selected_parameters.npz"
        )

        if not path.exists():

            raise FileNotFoundError(path)

        with np.load(path) as params:

            norm_P = float(
                np.linalg.norm(params["P"])
            )

            norm_Q = float(
                np.linalg.norm(params["Q"])
            )

            norm_W = float(
                np.linalg.norm(params["W"])
            )

            norm_b = float(
                np.linalg.norm(params["b"])
            )

        reconstructed_penalty = (
            row["lambda_f"] / 2
            * (
                norm_P ** 2
                + norm_Q ** 2
                + norm_b ** 2
            )
            + row["lambda_w"] / 2
            * norm_W ** 2
        )

        rows.append({

            "optimizer": row["optimizer"],
            "lambda_f": row["lambda_f"],
            "lambda_w": row["lambda_w"],

            "norm_P": norm_P,
            "norm_Q": norm_Q,
            "norm_W": norm_W,
            "norm_b": norm_b,

            "validation_ndcg":
                row["validation_ndcg"],

            "recorded_penalty": row["penalty"],

            "reconstructed_penalty":
                reconstructed_penalty,

            "penalty_matches": bool(
                np.isclose(
                    reconstructed_penalty,
                    row["penalty"],
                    rtol=1e-7,
                    atol=1e-10,
                )
            ),

        })

    norms = pd.DataFrame(rows)

    if norms.empty:
        return norms

    norms.to_csv(
        output_directory / "parameter_norms.csv",
        index=False,
    )

    for optimizer, group in norms.groupby(
        "optimizer"
    ):

        labels = [

            (
                f"({row['lambda_f']:.0e}, "
                f"{row['lambda_w']:.0e})"
            )

            for _, row in group.iterrows()

        ]

        x = np.arange(len(group))

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        width = 0.18

        for i, parameter in enumerate(
            ["P", "Q", "W", "b"]
        ):

            ax.bar(
                x + (i - 1.5) * width,
                group[f"norm_{parameter}"],
                width,
                label=parameter,
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            labels,
            rotation=45,
            ha="right",
        )

        ax.set_xlabel(
            r"Regularization pair $(\lambda_f,\lambda_w)$"
        )

        ax.set_ylabel("Parameter norm")

        ax.set_title(
            f"{optimizer}: Selected parameter norms"
        )

        ax.legend()

        ax.grid(
            True,
            axis="y",
            alpha=0.25,
        )

        save_figure(
            fig,
            output_directory
            / optimizer
            / "parameter_norms.png",
        )

    return norms


# ============================================================
# 8. Search-space and budget analysis
# ============================================================

def analyze_boundaries(best_pair, summary):

    report = {}

    for parameter in PAIR_COLUMNS:

        values = sorted(
            summary[parameter].unique()
        )

        best = best_pair[parameter]

        if len(values) == 1:

            report[parameter] = {
                "position": "single_value",
                "suggestion": "Explore additional values.",
            }

        elif best == values[0]:

            report[parameter] = {
                "position": "lower_boundary",
                "suggested_extension": best / 10,
            }

        elif best == values[-1]:

            report[parameter] = {
                "position": "upper_boundary",
                "suggested_extension": best * 10,
            }

        else:

            index = values.index(best)

            lower = values[index - 1]
            upper = values[index + 1]

            report[parameter] = {

                "position": "interior",

                "suggested_refinement": [

                    float(np.sqrt(lower * best)),

                    float(np.sqrt(best * upper)),

                ],
            }

    return report


def analyze_budget(results):

    rows = []

    for _, row in results.iterrows():

        if not row["success"]:
            continue

        total = row["total_gradient_work"]

        if total <= 0:
            continue

        fraction = (
            row["selected_gradient_work"]
            / total
        )

        history = load_history(row)

        final = history.iloc[-1]

        rows.append({

            "optimizer": row["optimizer"],
            "lambda_f": row["lambda_f"],
            "lambda_w": row["lambda_w"],

            "selected_work_fraction": fraction,

            "late_selected_checkpoint":
                fraction >= 0.90,

            "selected_ndcg":
                row["validation_ndcg"],

            "final_monitored_ndcg":
                final["validation_ndcg"],

            "final_monitored_objective":
                final["objective"],

            "stopping_reason":
                row["stopping_reason"],

        })

    return pd.DataFrame(rows)


# ============================================================
# 9. Main analysis pipeline
# ============================================================

def analyze_regularization(
    directories,
    output_directory,
):

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    plots_directory = (
        output_directory / "plots"
    )

    # Load all experimental results.
    results = load_results(directories)

    results.to_csv(
        output_directory / "combined_runs.csv",
        index=False,
    )

    # Summarize and rank regularization pairs.
    summary = summarize_pairs(results)

    summary.to_csv(
        output_directory / "pair_summary.csv",
        index=False,
    )

    best = select_best_pair(summary)

    boundaries = analyze_boundaries(
        best,
        summary,
    )

    best["boundary_analysis"] = boundaries

    filename = (
        "provisional_best_pair.json"
        if best["provisional"]
        else "selected_pair.json"
    )

    with (
        output_directory / filename
    ).open("w", encoding="utf-8") as file:

        json.dump(best, file, indent=4)

    # Generate optimizer-specific plots.
    generate_heatmaps(
        results,
        plots_directory,
    )

    generate_convergence_plots(
        results,
        plots_directory,
    )

    plot_generalization_gap(
        results,
        plots_directory,
    )

    plot_efficiency(
        results,
        plots_directory,
    )

    # Analyze saved model parameters.
    norms = analyze_parameter_norms(
        results,
        output_directory,
    )

    # Analyze computational budget.
    budget = analyze_budget(results)

    budget.to_csv(
        output_directory / "budget_analysis.csv",
        index=False,
    )

    # Generate common mean-NDCG heatmap.
    plot_heatmap(
        summary,
        "mean_validation_ndcg",
        "Mean Validation NDCG@10",
        plots_directory
        / "mean_ndcg_heatmap.png",
    )

    # Display summary.
    print("\n" + "=" * 70)
    print("REGULARIZATION ANALYSIS")
    print("=" * 70)

    print(f"Total runs: {len(results)}")

    print(
        f"Successful runs: "
        f"{results['success'].sum()}"
    )

    print(
        f"Failed runs: "
        f"{(~results['success']).sum()}"
    )

    print("\nRanked regularization pairs:\n")

    print(

        summary[[
            "lambda_f",
            "lambda_w",
            "mean_validation_ndcg",
            "mean_validation_recall",
            "mean_validation_loss",
            "complete",
        ]].to_string(index=False)

    )

    print("\nBest regularization pair:\n")

    print(json.dumps(best, indent=4))

    if best["provisional"]:

        print(
            "\nWARNING: This is a provisional result. "
            "The official selection requires all "
            "four optimizers."
        )

    if not norms.empty:

        print("\nParameter penalty consistency:")

        print(
            f"{norms['penalty_matches'].sum()}"
            f"/{len(norms)} checks passed."
        )

    if not budget.empty:

        late = budget[
            budget["late_selected_checkpoint"]
        ]

        print("\nLate selected checkpoints:")

        print(

            late[[
                "optimizer",
                "lambda_f",
                "lambda_w",
                "selected_work_fraction",
            ]].to_string(index=False)

        )

    print(
        f"\nAnalysis saved to: {output_directory}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Analyze regularization experiments"
    )

    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[
            Path("results/regularization/bcd_pilot")
        ],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/regularization/bcd_analysis"
        ),
    )

    args = parser.parse_args()

    analyze_regularization(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
