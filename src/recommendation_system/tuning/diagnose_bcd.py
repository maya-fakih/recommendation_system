"""Reproduce selected Armijo runs and diagnose ordinary validation rankings."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from ..data import Dataset, load_data
from ..evaluation import evaluate, popularity, random_reference, top_ten
from ..experiments import initialize, run
from ..model import HybridMatrixFactorization, Parameters
from ..objective import PairwiseObjective
from ..optimizer import Optimizer
from ..optimizers.BCD.configurations import make_bcd_armijo
from ..persistence import copy_outputs, create_execution
from .tune_bcd import _code_hash, _data_hash, select_best


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No data to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_params(history_path: str) -> Parameters:
    with np.load(Path(history_path).with_suffix(".npz")) as arrays:
        return Parameters(*(arrays[name].copy() for name in ("P", "Q", "W", "b")))


def _parameter_stats(params: Parameters, objective: PairwiseObjective, triplets: np.ndarray) -> dict:
    loss, grad = objective.loss_and_grad(params, triplets)
    penalty = objective.penalty(params)
    arrays = (params.P, params.Q, params.W, params.b)
    fingerprint = hashlib.sha256()
    for array in arrays:
        fingerprint.update(np.ascontiguousarray(array).tobytes())
    return {
        "objective": loss,
        "train_loss": loss - penalty,
        "penalty": penalty,
        "P_norm": float(np.linalg.norm(params.P)),
        "Q_norm": float(np.linalg.norm(params.Q)),
        "W_norm": float(np.linalg.norm(params.W)),
        "b_norm": float(np.linalg.norm(params.b)),
        "P_gradient_norm": float(np.linalg.norm(grad.P)),
        "QWB_gradient_norm": float(np.sqrt(sum(
            np.sum(array ** 2) for array in (grad.Q, grad.W, grad.b)
        ))),
        "parameter_sha256": fingerprint.hexdigest(),
    }


class ObservedArmijo(Optimizer):
    """Observe accepted steps without changing optimizer gradient-work accounting."""

    def __init__(self, p_settings: dict, qwb_settings: dict, max_sweeps: int):
        self.steps: dict[str, list[float]] = {"P": [], "QWB": []}
        self.inner = make_bcd_armijo(
            max_sweeps=max_sweeps,
            p_settings={**p_settings, "step_callback": self.steps["P"].append},
            qwb_settings={**qwb_settings, "step_callback": self.steps["QWB"].append},
        )
        self.states: dict[int, dict] = {}
        self.blocks: list[dict] = []
        self.diagnostic_gradient_evaluations = 0

    def _measure(self, params: Parameters, objective: PairwiseObjective, triplets: np.ndarray) -> dict:
        self.diagnostic_gradient_evaluations += 1
        return _parameter_stats(params, objective, triplets)

    def train(self, objective, initial, triplets, shuffle_rng):
        self.states[0] = self._measure(initial, objective.objective, triplets)
        for state in self.inner.train(objective, initial, triplets, shuffle_rng):
            steps = self.steps[state.block]
            outcome = (
                "accepted" if state.accepted else
                "budget_no_candidate" if state.stopping_reason == "gradient_budget"
                and state.inner_iterations == 0 else
                "failed" if state.stopping_reason in ("numerical_failure", "line_search_failure")
                else "rejected_candidate"
            )
            self.blocks.append({
                "updates": state.updates, "block": state.block,
                "gradient_work": objective.gradient_work, "accepted": state.accepted,
                "outcome": outcome, "inner_iterations": state.inner_iterations,
                "stopping_reason": state.stopping_reason,
                "armijo_steps": json.dumps(steps), "armijo_step_count": len(steps),
            })
            steps.clear()
            if state.accepted:
                self.states[state.updates] = self._measure(state.params, objective.objective, triplets)
            yield state


def _stage_winners(summaries: list[dict], context: str) -> list[dict]:
    winners = []
    for stage in ("coarse", "refined", "sensitivity"):
        winner = select_best(summaries, context, stage, "armijo")
        if winner is None:
            raise ValueError(f"No complete Armijo result for stage {stage}")
        winners.append(winner)
    return winners


def _selected_rows(rows: list[dict], stage: str, config: str) -> list[dict]:
    result = [r for r in rows if r["stage"] == stage and r["configuration_id"] == config
              and r["status"] == "success"]
    if {int(r["seed"]) for r in result} != {616, 617, 618} or len(result) != 3:
        raise ValueError(f"Expected three successful seeds for {stage} {config}")
    return sorted(result, key=lambda row: int(row["seed"]))


def _audit_history(row: dict, history: dict, training_size: int) -> None:
    checkpoints = history["checkpoints"]
    index = int(row["selected_checkpoint"])
    if not 0 <= index < len(checkpoints):
        raise ValueError("Invalid selected checkpoint index")
    selected = checkpoints[index]
    best_index = max(range(len(checkpoints)), key=lambda i: checkpoints[i]["validation"]["ndcg_at_10"])
    if index != best_index or history["selected"] != selected:
        raise ValueError("Saved checkpoint selection does not match the first maximum NDCG")
    if (selected["gradient_work"] != int(row["selected_gradient_work"])
            or history["gradient_work"] != int(row["gradient_work"])
            or history["gradient_work"] > int(row["max_gradient_work"])
            or history["gradient_work"] != history["gradient_evaluations"] * training_size):
        raise ValueError("Saved gradient budget or accounting is inconsistent")
    if not np.isclose(selected["validation"]["ndcg_at_10"], float(row["ndcg_at_10"]), atol=1e-14):
        raise ValueError("Saved selected NDCG does not match the result row")
    accepted = {entry["updates"] for entry in history["block_history"] if entry["accepted"]}
    if any(point["updates"] not in accepted for point in checkpoints):
        raise ValueError("A checkpoint refers to a rejected block")
    if len(history["block_history"]) != int(row["attempted_block_updates"]) or sum(
        not entry["accepted"] for entry in history["block_history"]
    ) != int(row["rejected_block_updates"]):
        raise ValueError("Saved block accounting differs from the result row")


def _checkpoint_iterations(history: dict, update: int) -> dict:
    blocks = [block for block in history["block_history"] if block["updates"] <= update]
    if not blocks or blocks[-1]["updates"] != update:
        raise ValueError("Selected checkpoint has no matching block solve")
    iterations = [block["inner_iterations"] for block in blocks]
    return {
        "cumulative_inner_iterations": sum(iterations) if all(
            isinstance(value, int) for value in iterations
        ) else None,
        "selected_block": blocks[-1]["block"],
        "selected_block_inner_iterations": blocks[-1]["inner_iterations"],
        "selected_block_stopping_reason": blocks[-1]["stopping_reason"],
    }


def _refresh_checkpoint_iterations(output: Path, results: Path) -> None:
    checkpoints = _read_csv(output / "selected_checkpoints.csv")
    results_by_key = {
        (row["stage"], row["configuration_id"], row["seed"]): row
        for row in _read_csv(results / "tuning_results.csv")
    }
    for row in checkpoints:
        key = (row["stage"], row["configuration_id"], row["seed"])
        original = results_by_key[key]
        history = json.loads(Path(original["history_path"]).read_text(encoding="utf-8"))
        row.update(_checkpoint_iterations(history, int(row["block_updates"])))
    _write_rows(output / "selected_checkpoints.csv", checkpoints)


def _verify_replay(row: dict, original: dict, replay, observed: ObservedArmijo) -> None:
    if replay.failure or replay.selected is None or replay.selected_params is None:
        raise RuntimeError(f"Representative replay failed: {replay.failure}")
    if replay.gradient_work != original["gradient_work"]:
        raise RuntimeError("Replay gradient work differs from the saved run")
    if len(replay.checkpoints) != len(original["checkpoints"]):
        raise RuntimeError("Replay checkpoint count differs from the saved run")
    for actual, expected in zip(replay.checkpoints, original["checkpoints"]):
        if actual.updates != expected["updates"] or actual.gradient_work != expected["gradient_work"]:
            raise RuntimeError("Replay checkpoint positions differ from the saved run")
        for value, reference in (
            (actual.train_loss, expected["train_loss"]),
            (actual.penalty, expected["penalty"]),
            (actual.validation_loss, expected["validation_loss"]),
            (actual.validation.ndcg_at_10, expected["validation"]["ndcg_at_10"]),
        ):
            if not np.isclose(value, reference, rtol=1e-9, atol=1e-11):
                raise RuntimeError("Replay metrics differ from the saved run")
    saved_params = _load_params(row["history_path"])
    for name in ("P", "Q", "W", "b"):
        if not np.allclose(getattr(replay.selected_params, name), getattr(saved_params, name),
                           rtol=1e-8, atol=1e-10):
            raise RuntimeError(f"Replay selected {name} differs from the saved checkpoint")
    if len(observed.blocks) != len(original["block_history"]):
        raise RuntimeError("Replay block count differs from the saved run")
    for actual, expected in zip(observed.blocks, original["block_history"]):
        for key in ("updates", "block", "gradient_work", "accepted", "inner_iterations", "stopping_reason"):
            if actual[key] != expected[key]:
                raise RuntimeError(f"Replay block diagnostic differs: {key}")


def _reference_checks(data: Dataset, data_dir: Path, model: HybridMatrixFactorization,
                      params: Parameters) -> dict:
    ordinary = set(map(int, data.catalogs["ordinary"]))
    expected: dict[int, set[int]] = {}
    with (data_dir / "validation.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            user, product = int(row["user_id"]), int(row["product_id"])
            if int(row["rating"]) >= 4 and product in ordinary:
                expected.setdefault(user, set()).add(product)
    relevant = data.relevant["ordinary", "validation"]
    if expected != relevant:
        raise ValueError("Ordinary validation relevance differs from positive validation ratings")
    values = []
    for user, targets in relevant.items():
        candidates = [int(i) for i in data.catalogs["ordinary"]
                      if int(i) not in data.reviewed.get(user, set())]
        if not targets or not targets.issubset(candidates):
            raise ValueError("Validation relevance is empty or ineligible")
        scores = model.scores(params, user, np.array(candidates, dtype=int))
        order = sorted(zip(candidates, scores), key=lambda pair: (-pair[1], pair[0]))[:10]
        dcg = sum(1 / np.log2(rank + 2) for rank, (item, _) in enumerate(order) if item in targets)
        ideal = sum(1 / np.log2(rank + 2) for rank in range(min(10, len(targets))))
        values.append(dcg / ideal)
    manual = float(np.mean(values))
    official = evaluate(data, "ordinary", "validation",
                        lambda user, ids: model.scores(params, user, ids))
    if not np.isclose(manual, official.ndcg_at_10, atol=1e-14, rtol=0):
        raise ValueError("Independent NDCG calculation differs from the evaluator")
    return {
        "validation_users": len(relevant), "validation_relevant_items": sum(map(len, relevant.values())),
        "ordinary_catalog_size": len(ordinary), "training_triplets": len(data.train_triplets),
        "relevance_matches_positive_validation_ratings": True,
        "all_targets_eligible_after_review_filter": True,
        "manual_ndcg": manual, "evaluator_ndcg": official.ndcg_at_10,
    }


def _ranking_analysis(data: Dataset, model: HybridMatrixFactorization, params: Parameters,
                      seed: int, config: str) -> tuple[list[dict], list[dict], dict]:
    users = sorted(data.relevant["ordinary", "validation"])
    ids = data.catalogs["ordinary"]
    qrows = data.q_index[ids]
    if np.any(qrows < 0):
        raise ValueError("Ordinary catalog contains a cold product")
    bias = np.broadcast_to(params.b[qrows], (len(users), len(ids)))
    collaborative = params.P[users] @ params.Q[qrows].T
    content = params.P[users] @ (data.Z[ids] @ params.W.T).T
    total = bias + collaborative + content
    eligible = np.array([[int(item) not in data.reviewed.get(user, set()) for item in ids]
                         for user in users])
    components = []
    for name, array in (("bias", bias), ("collaborative", collaborative),
                        ("content", content), ("total", total)):
        values = array[eligible]
        components.append({
            "configuration_id": config, "seed": seed, "component": name,
            "eligible_pairs": len(values), "mean": float(values.mean()),
            "rms": float(np.sqrt(np.mean(values ** 2))), "std": float(values.std()),
            "mean_product_user_std_common_catalog": float(np.mean(np.std(array, axis=0))),
        })
    per_user = []
    common_top = []
    common_bias = top_ten(ids, params.b[qrows])
    for index, user in enumerate(users):
        if not np.allclose(total[index], model.scores(params, user, ids), rtol=1e-12, atol=1e-12):
            raise ValueError("Score decomposition does not reproduce model scores")
        mask = eligible[index]
        learned_top = top_ten(ids[mask], total[index, mask])
        bias_top = top_ten(ids[mask], bias[index, mask])
        if not len(learned_top):
            raise ValueError("Validation user has no eligible candidates")
        common_top.append(set(map(int, top_ten(ids, total[index]))))
        per_user.append({
            "configuration_id": config, "seed": seed, "user": user,
            "eligible_candidates": int(mask.sum()),
            "top10_bias_overlap": len(set(learned_top) & set(bias_top)) / len(learned_top),
            "top10_identical_to_bias": bool(np.array_equal(learned_top, bias_top)),
            "trained_top10": json.dumps(learned_top.tolist()),
            "bias_top10": json.dumps(bias_top.tolist()),
        })
    jaccards = [len(a & b) / len(a | b) for a, b in combinations(common_top, 2)]
    ranking_summary = {
        "configuration_id": config, "seed": seed,
        "mean_top10_bias_overlap_eligible": float(np.mean([r["top10_bias_overlap"] for r in per_user])),
        "fraction_identical_order_to_bias_eligible": float(np.mean([
            r["top10_identical_to_bias"] for r in per_user
        ])),
        "common_catalog_distinct_top10_sets": len({tuple(sorted(x)) for x in common_top}),
        "common_catalog_mean_pairwise_jaccard": float(np.mean(jaccards)) if jaccards else None,
        "common_catalog_fraction_same_set_as_bias": float(np.mean([
            x == set(map(int, common_bias)) for x in common_top
        ])),
    }
    return components, per_user, ranking_summary


def _regularization_stats(params: Parameters, objective: PairwiseObjective,
                          triplets: np.ndarray, config: str, seed: int, point: str) -> list[dict]:
    _, gradient = objective.loss_and_grad(params, triplets)
    rows = []
    for name in ("P", "Q", "W", "b"):
        parameter = getattr(params, name)
        penalty_grad = (objective.lambda_w if name == "W" else objective.lambda_f) * parameter
        data_grad = getattr(gradient, name) - penalty_grad
        data_norm = float(np.linalg.norm(data_grad))
        regularizer_norm = float(np.linalg.norm(penalty_grad))
        rows.append({
            "configuration_id": config, "seed": seed, "point": point, "parameter": name,
            "parameter_norm": float(np.linalg.norm(parameter)), "data_gradient_norm": data_norm,
            "regularization_gradient_norm": regularizer_norm,
            "regularization_to_data_gradient_ratio": regularizer_norm / data_norm if data_norm else None,
            "total_gradient_norm": float(np.linalg.norm(getattr(gradient, name))),
        })
    return rows


def _cross_seed_rankings(data: Dataset, model: HybridMatrixFactorization,
                         selected: list[dict]) -> list[dict]:
    parameters = {int(row["seed"]): _load_params(row["history_path"]) for row in selected}
    rows = []
    for user in sorted(data.relevant["ordinary", "validation"]):
        ids = data.catalogs["ordinary"]
        ids = ids[~np.isin(ids, list(data.reviewed.get(user, set())))]
        tops = {
            seed: top_ten(ids, model.scores(params, user, ids)).tolist()
            for seed, params in parameters.items()
        }
        sets = [set(items) for items in tops.values()]
        if not sets[0]:
            raise ValueError("Validation user has no eligible candidates")
        overlaps = [len(a & b) / len(a) for a, b in combinations(sets, 2)]
        rows.append({
            "user": user, "configuration_id": selected[0]["configuration_id"],
            "identical_top10_order": len({tuple(items) for items in tops.values()}) == 1,
            "mean_pairwise_top10_overlap": float(np.mean(overlaps)),
            "seed_616_top10": json.dumps(tops[616]),
            "seed_617_top10": json.dumps(tops[617]),
            "seed_618_top10": json.dumps(tops[618]),
        })
    return rows


def _plot_trajectories(output: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    for column, label in (
        ("objective", "Regularized training objective"), ("train_loss", "Training pairwise loss"),
        ("penalty", "Regularization penalty"), ("validation_loss", "Validation pairwise loss"),
        ("validation_ndcg", "Ordinary validation NDCG@10"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        for name, group in frame.groupby("label", sort=False):
            axis.plot(group.gradient_work, group[column], label=name)
        axis.set(xlabel="Optimizer gradient work (triplets)", ylabel=label, title=label)
        axis.grid(alpha=0.3)
        axis.legend(fontsize="small")
        figure.tight_layout()
        figure.savefig(output / f"{column}.png", dpi=150)
        plt.close(figure)
    for columns, filename, title in (
        (("P_norm", "Q_norm", "W_norm", "b_norm"), "parameter_norms.png", "Parameter norms"),
        (("P_gradient_norm", "QWB_gradient_norm"), "block_gradient_norms.png", "Full objective block gradients"),
    ):
        figure, axes = plt.subplots(len(columns), 1, figsize=(9, 3 * len(columns)), sharex=True)
        for axis, column in zip(np.atleast_1d(axes), columns):
            for name, group in frame.groupby("label", sort=False):
                axis.plot(group.gradient_work, group[column], label=name)
            axis.set_ylabel(column)
            axis.grid(alpha=0.3)
        axes[0].set_title(title)
        axes[0].legend(fontsize="small")
        axes[-1].set_xlabel("Optimizer gradient work (triplets)")
        figure.tight_layout()
        figure.savefig(output / filename, dpi=150)
        plt.close(figure)


def _requested_measurements(output: Path, results: Path, context_id: str) -> list[str]:
    stages = _read_csv(output / "stage_winners.csv")
    winner = next(row for row in stages if row["stage"] == "sensitivity")
    config = winner["configuration_id"]
    checkpoints = sorted(
        (row for row in _read_csv(output / "selected_checkpoints.csv")
         if row["stage"] == "sensitivity" and row["configuration_id"] == config),
        key=lambda row: int(row["seed"]),
    )
    if not checkpoints:
        raise ValueError("No selected checkpoints for the sensitivity winner")
    recorded = [
        row for row in _read_csv(results / "tuning_results.csv")
        if row["context_id"] == context_id and row["stage"] == "sensitivity"
        and row["configuration_id"] == config and row["status"] == "success"
    ]
    if (len(recorded) != len(checkpoints)
            or {row["seed"] for row in recorded} != {row["seed"] for row in checkpoints}):
        raise ValueError("Selected checkpoints do not match the recorded experiment seeds")
    for field in ("lambda_f", "lambda_w", "max_gradient_work", "max_sweeps"):
        if len({row[field] for row in recorded}) != 1:
            raise ValueError(f"Inconsistent experiment setting: {field}")
    norms = _read_csv(output / "regularization_gradients.csv")
    lines = [
        "",
        "BEST SENSITIVITY CONFIGURATION AND SELECTED CHECKPOINTS",
        f"Configuration {config} (best observed in sensitivity, not a global optimum).",
        f"P settings: {winner['p_settings']}",
        f"Q/W/b settings: {winner['qwb_settings']}",
        f"Regularization: lambda_f={recorded[0]['lambda_f']}, lambda_w={recorded[0]['lambda_w']}; "
        f"max sweeps={recorded[0]['max_sweeps']}; gradient-work budget={recorded[0]['max_gradient_work']}.",
        "Each gradient-equivalent pass is optimizer gradient work divided by training triplets.",
    ]
    for checkpoint in checkpoints:
        seed = checkpoint["seed"]
        values = {}
        for point in ("initial", "selected"):
            for name in ("P", "Q", "W", "b"):
                matching = [
                    row for row in norms if row["configuration_id"] == config and row["seed"] == seed
                    and row["point"] == point and row["parameter"] == name
                ]
                if len(matching) != 1:
                    raise ValueError(f"Expected one {point} {name} norm for seed {seed}")
                values[point, name] = float(matching[0]["parameter_norm"])
        lines.append(
            f"Seed {seed}: checkpoint index={checkpoint['checkpoint_index']}, "
            f"block updates={checkpoint['block_updates']}, sweeps={checkpoint['completed_sweeps']}, "
            f"inner iterations={checkpoint['cumulative_inner_iterations']}, "
            f"gradient work={checkpoint['gradient_work']}, passes={float(checkpoint['data_passes']):.1f}, "
            f"NDCG@10={float(checkpoint['validation_ndcg']):.9f}."
        )
        lines.append("  Norms (initial -> selected): " + ", ".join(
            f"{name}={values['initial', name]:.6g} -> {values['selected', name]:.6g}"
            for name in ("P", "Q", "W", "b")
        ) + ".")

    trajectories = [
        row for row in _read_csv(output / "trajectories.csv")
        if row["configuration_id"] == config
    ]
    seeds = {row["seed"] for row in trajectories}
    if len(seeds) != 1:
        raise ValueError("Expected one representative replay for the sensitivity winner")
    trajectories.sort(key=lambda row: int(row["gradient_work"]))
    selected = [row for row in trajectories if row["selected"] == "True"]
    if len(selected) != 1:
        raise ValueError("Expected one selected point in the representative trajectory")
    end_work = int(trajectories[-1]["gradient_work"])
    points = {0, len(trajectories) - 1, trajectories.index(selected[0])}
    for fraction in (0.25, 0.5, 0.75):
        points.add(min(range(len(trajectories)), key=lambda i: abs(
            int(trajectories[i]["gradient_work"]) - fraction * end_work
        )))
    lines.extend([
        "",
        f"TRAINING EVOLUTION (sensitivity winner, replay seed {next(iter(seeds))}; sampled checkpoints)",
        "gradient_work  updates  objective  train_loss  penalty  validation_loss  NDCG@10",
    ])
    for index in sorted(points):
        row = trajectories[index]
        lines.append(
            f"{int(row['gradient_work']):>13}  {int(row['updates']):>7}  "
            f"{float(row['objective']):.9f}  {float(row['train_loss']):.9f}  "
            f"{float(row['penalty']):.9f}  {float(row['validation_loss']):.9f}  "
            f"{float(row['validation_ndcg']):.9f}"
            f"{'  selected' if row['selected'] == 'True' else ''}"
        )
    return lines


def write_summary(output: Path, results: Path) -> str:
    """Summarize measured diagnostics without rerunning training."""
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    stages = _read_csv(output / "stage_winners.csv")
    baselines = _read_csv(output / "baselines.csv")
    components = _read_csv(output / "score_components.csv")
    regularization = _read_csv(output / "regularization_gradients.csv")
    personalization = _read_csv(output / "personalization.csv")
    cross_seed = _read_csv(output / "cross_seed_rankings.csv")
    step_counts = _read_csv(output / "armijo_steps.csv")
    blocks = _read_csv(output / "block_diagnostics.csv")
    comparisons = _read_csv(output / "trajectory_comparisons.csv")
    trajectories = _read_csv(output / "trajectories.csv")
    zero_path = output / "zero_variance_configurations.csv"
    zero_count = len(_read_csv(zero_path)) if zero_path.exists() else 0

    def mean(rows, field):
        return float(np.mean([float(row[field]) for row in rows]))

    lines = [
        "CONFIRMED MEASUREMENTS",
        f"Context {audit['context_id']}; test relevance was not loaded.",
        f"Relevance matches positive validation ratings and all targets remain eligible: "
        f"{audit['validation_users']} users, {audit['ordinary_catalog_size']} ordinary products.",
        f"Independent NDCG={audit['manual_ndcg']:.9f}; evaluator NDCG={audit['evaluator_ndcg']:.9f}.",
        "All successful saved runs passed checkpoint-selection and gradient-budget audits.",
    ]
    for row in stages:
        lines.append(
            f"{row['stage']}: NDCG={float(row['mean_ndcg_at_10']):.9f}, "
            f"parameters={row['hyperparameters']}, boundaries={row['boundary_flags']}."
        )
    for method in ("trained", "bias_only", "popularity", "random", "untrained"):
        matching = [row for row in baselines if row["method"] == method]
        lines.append(f"{method} validation NDCG@10={mean(matching, 'ndcg_at_10'):.9f}.")
    for name in ("bias", "collaborative", "content"):
        matching = [row for row in components if row["component"] == name]
        lines.append(f"Mean seed-specific eligible-pair {name} score RMS={mean(matching, 'rms'):.9g}.")
    for name in ("P", "Q", "W"):
        matching = [row for row in regularization if row["point"] == "selected"
                    and row["parameter"] == name]
        lines.append(
            f"{name}: mean selected regularization/data gradient-norm ratio="
            f"{mean(matching, 'regularization_to_data_gradient_ratio'):.3f}."
        )
    identical = sum(row["identical_top10_order"] == "True" for row in cross_seed)
    lines.extend(_requested_measurements(output, results, audit["context_id"]))
    lines.extend([
        f"Trained/bias-only mean eligible top-10 overlap="
        f"{mean(personalization, 'mean_top10_bias_overlap_eligible'):.3%}.",
        f"{zero_count} configurations have zero seed NDCG SD; alpha=50, inner=1 has identical "
        f"ordered top-10 across seeds for {identical}/{len(cross_seed)} validation users.",
    ])
    for label in dict.fromkeys(row["label"] for row in step_counts):
        steps = sorted({float(row["step_size"]) for row in step_counts if row["label"] == label})
        selected_blocks = [row for row in blocks if row["label"] == label]
        no_candidate = sum(row["outcome"] == "budget_no_candidate" for row in selected_blocks)
        rejected = sum(row["outcome"] == "rejected_candidate" for row in selected_blocks)
        tolerance = sum(row["stopping_reason"] == "gradient_tolerance" for row in selected_blocks)
        lines.append(f"{label}: accepted step sizes={steps}; candidate rejections={rejected}, "
                     f"budget stops without candidate={no_candidate}, tolerance stops={tolerance}.")
    high_step = [row for row in trajectories if row["label"] == "coarse: alpha=50.0, inner=1"]
    if high_step:
        initial, final = high_step[0], high_step[-1]
        lines.append(
            "Seed 616, alpha=50 at the budget: "
            f"P norm {float(initial['P_norm']):.6g} -> {float(final['P_norm']):.6g}; "
            f"W norm {float(initial['W_norm']):.6g} -> {float(final['W_norm']):.6g}."
        )
    noninitial_matches = sum(
        max(0, int(row["identical_parameter_hashes"]) - 1) for row in comparisons
    )
    lines.append(f"Exact noninitial parameter-hash matches at common work points: {noninitial_matches}.")
    lines.extend([
        "",
        "HYPOTHESES AND LIMITATIONS",
        "Selected rankings are strongly bias-dominated, but nonzero collaborative/content scores and "
        "ranking differences mean this is not proof of complete representation collapse.",
        "Regularization gradients exceed data gradients for P/Q/W and their norms decrease; "
        "this suggests shrinkage, but whether regularization is excessive requires a controlled comparison.",
        "The common-catalog personalization comparison is descriptive, not the filtered validation protocol.",
        "Only seed 616 was replayed for the four representative trajectories. Replays matched saved "
        "histories and selected arrays; additional monitoring gradient work is recorded separately.",
        "Original rejected-update counts include budget-stopped blocks with no candidate.",
        f"Replay code hash: {audit['diagnostic_code_hash']}; report code hash: {_code_hash()}.",
    ])
    report = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results") / "bcd")
    parser.add_argument("--output", type=Path, default=Path("results") / "bcd" / "diagnostics")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=616)
    parser.add_argument("--random-repetitions", type=int, default=100)
    parser.add_argument("--summary-only", action="store_true", help="Regenerate summary from saved diagnostics")
    args = parser.parse_args(argv)
    if args.summary_only:
        execution = create_execution(args.output, "diagnose_bcd", vars(args))
        _refresh_checkpoint_iterations(args.output, args.results)
        print(write_summary(args.output, args.results), end="")
        copy_outputs(args.output, execution, ["summary.txt", "selected_checkpoints.csv"])
        print(f"Execution results: {execution}", flush=True)
        return
    if args.random_repetitions < 1:
        parser.error("Random repetitions must be positive")
    data = load_data(args.data)
    saved_best = json.loads((args.results / "best_configuration.json").read_text(encoding="utf-8"))
    context = saved_best["context_id"]
    settings = saved_best["settings"]
    if settings["data"] != _data_hash(args.data, data):
        raise ValueError("Current training/validation data differ from the saved experiment")
    rows = _read_csv(args.results / "tuning_results.csv")
    summaries = _read_csv(args.results / "configuration_summary.csv")
    winners = _stage_winners(summaries, context)
    output = args.output
    execution = create_execution(output, "diagnose_bcd", vars(args))
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    model = HybridMatrixFactorization(data.Z, data.q_index)
    objective = PairwiseObjective(model, settings["lambda_f"], settings["lambda_w"])

    stage_rows, checkpoint_rows = [], []
    for winner in winners:
        stage_rows.append({
            key: winner[key] for key in (
                "stage", "configuration_id", "hyperparameters", "p_settings", "qwb_settings",
                "mean_ndcg_at_10", "std_ndcg_at_10", "mean_validation_loss", "boundary_flags",
                "failure_rate",
            )
        })
        for row in _selected_rows(rows, winner["stage"], winner["configuration_id"]):
            history = json.loads(Path(row["history_path"]).read_text(encoding="utf-8"))
            _audit_history(row, history, len(data.train_triplets))
            checkpoint = history["checkpoints"][int(row["selected_checkpoint"])]
            checkpoint_rows.append({
                "stage": row["stage"], "configuration_id": row["configuration_id"],
                "seed": int(row["seed"]), "checkpoint_index": int(row["selected_checkpoint"]),
                "gradient_work": checkpoint["gradient_work"], "data_passes": checkpoint["data_passes"],
                "block_updates": checkpoint["updates"], "completed_sweeps": checkpoint["completed_sweeps"],
                "training_objective": checkpoint["train_loss"] + checkpoint["penalty"],
                "validation_loss": checkpoint["validation_loss"],
                "validation_ndcg": checkpoint["validation"]["ndcg_at_10"],
                "total_gradient_work": history["gradient_work"],
                **_checkpoint_iterations(history, checkpoint["updates"]),
            })
    _write_rows(output / "stage_winners.csv", stage_rows)
    _write_rows(output / "selected_checkpoints.csv", checkpoint_rows)

    best = winners[-1]
    best_rows = _selected_rows(rows, "sensitivity", best["configuration_id"])
    params_by_seed = {int(row["seed"]): _load_params(row["history_path"]) for row in best_rows}
    checks = _reference_checks(data, args.data, model, params_by_seed[int(best_rows[0]["seed"])])
    checks.update({
        "context_id": context, "original_code_hash": settings["code_hash"],
        "diagnostic_code_hash": _code_hash(), "test_relevance_loaded": False,
    })
    for row in rows:
        if row["context_id"] == context and row["solver"] == "armijo" and row["status"] == "success":
            history = json.loads(Path(row["history_path"]).read_text(encoding="utf-8"))
            _audit_history(row, history, len(data.train_triplets))
    checks["all_successful_histories_budget_and_selection_verified"] = True
    (output / "audit.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")

    baselines = []
    components, user_rankings, ranking_summaries, regularization = [], [], [], []
    for seed, params in params_by_seed.items():
        initial, _ = initialize(data, seed)
        for name, scorer in (
            ("trained", lambda user, ids: model.scores(params, user, ids)),
            ("bias_only", lambda _user, ids: params.b[data.q_index[ids]]),
            ("untrained", lambda user, ids: model.scores(initial, user, ids)),
        ):
            metrics = evaluate(data, "ordinary", "validation", scorer)
            saved_row = next(row for row in best_rows if int(row["seed"]) == seed)
            if name == "trained" and not np.isclose(
                metrics.ndcg_at_10, float(saved_row["ndcg_at_10"]), rtol=0, atol=1e-14,
            ):
                raise ValueError(f"Saved checkpoint NDCG mismatch for seed {seed}")
            baselines.append({"method": name, "seed": seed, "ndcg_at_10": metrics.ndcg_at_10,
                              "recall_at_10": metrics.recall_at_10, "repetitions": 1})
        c, u, r = _ranking_analysis(data, model, params, seed, best["configuration_id"])
        components.extend(c)
        user_rankings.extend(u)
        ranking_summaries.append(r)
        regularization.extend(_regularization_stats(initial, objective, data.train_triplets,
                                                    best["configuration_id"], seed, "initial"))
        regularization.extend(_regularization_stats(params, objective, data.train_triplets,
                                                    best["configuration_id"], seed, "selected"))
    for name, metrics, repetitions in (
        ("popularity", evaluate(data, "ordinary", "validation", popularity(data)), 1),
        ("random", random_reference(data, "validation", seed=616, repetitions=args.random_repetitions),
         args.random_repetitions),
    ):
        baselines.append({"method": name, "seed": None, "ndcg_at_10": metrics.ndcg_at_10,
                          "recall_at_10": metrics.recall_at_10, "repetitions": repetitions})
    for name, values in (
        ("baselines.csv", baselines), ("score_components.csv", components),
        ("per_user_rankings.csv", user_rankings), ("personalization.csv", ranking_summaries),
        ("regularization_gradients.csv", regularization),
    ):
        _write_rows(output / name, values)

    representative = [next(r for r in best_rows if int(r["seed"]) == args.seed)]
    for alpha in (1.0, 10.0, 50.0):
        matches = [r for r in rows if r["context_id"] == context and r["stage"] == "coarse"
                   and r["solver"] == "armijo" and int(r["seed"]) == args.seed
                   and r["status"] == "success" and json.loads(r["hyperparameters"])["alpha_0"] == alpha
                   and json.loads(r["hyperparameters"])["max_iterations"] == 1]
        if len(matches) != 1:
            raise ValueError(f"Expected one coarse representative for alpha={alpha}, seed={args.seed}")
        representative.append(matches[0])
    zero_configs = [
        row for row in summaries if row["context_id"] == context and row["solver"] == "armijo"
        and row["std_ndcg_at_10"] and float(row["std_ndcg_at_10"]) == 0
    ]
    if zero_configs:
        _write_rows(output / "zero_variance_configurations.csv", [
            {key: row[key] for key in ("stage", "configuration_id", "hyperparameters",
                                       "mean_ndcg_at_10", "std_ndcg_at_10")}
            for row in zero_configs
        ])
    alpha_50 = representative[-1]
    cross_seed = _cross_seed_rankings(
        data, model, _selected_rows(rows, "coarse", alpha_50["configuration_id"]),
    )
    _write_rows(output / "cross_seed_rankings.csv", cross_seed)

    trajectories, blocks, replay_checks = [], [], []
    for row in representative:
        history = json.loads(Path(row["history_path"]).read_text(encoding="utf-8"))
        observer = ObservedArmijo(json.loads(row["p_settings"]), json.loads(row["qwb_settings"]),
                                 int(row["max_sweeps"]))
        replay = run(observer, objective, data, seed=int(row["seed"]), work_interval=int(row["work_interval"]),
                     max_gradient_work=int(row["max_gradient_work"]))
        _verify_replay(row, history, replay, observer)
        parameters = json.loads(row["hyperparameters"])
        label = f"{row['stage']}: alpha={parameters['alpha_0']}, inner={parameters['max_iterations']}"
        initial_params, _ = initialize(data, int(row["seed"]))
        initial_metrics = evaluate(data, "ordinary", "validation",
                                   lambda user, ids: model.scores(initial_params, user, ids))
        initial = {
            "label": label, "configuration_id": row["configuration_id"], "seed": int(row["seed"]),
            "gradient_work": 0, "updates": 0, "selected": False,
            "validation_loss": objective.data_loss(initial_params, data.validation_triplets),
            "validation_ndcg": initial_metrics.ndcg_at_10, **observer.states[0],
        }
        trajectories.append(initial)
        for checkpoint in replay.checkpoints:
            trajectories.append({
                "label": label, "configuration_id": row["configuration_id"], "seed": int(row["seed"]),
                "gradient_work": checkpoint.gradient_work, "updates": checkpoint.updates,
                "selected": checkpoint.updates == replay.selected.updates,
                "validation_loss": checkpoint.validation_loss,
                "validation_ndcg": checkpoint.validation.ndcg_at_10,
                **observer.states[checkpoint.updates],
            })
        for block in observer.blocks:
            blocks.append({"label": label, "configuration_id": row["configuration_id"],
                           "seed": int(row["seed"]), **block})
        replay_checks.append({
            "label": label, "configuration_id": row["configuration_id"], "seed": int(row["seed"]),
            "matched_saved_history_and_selected_parameters": True,
            "optimizer_gradient_work": replay.gradient_work,
            "diagnostic_gradient_evaluations": observer.diagnostic_gradient_evaluations,
            "diagnostic_gradient_work": observer.diagnostic_gradient_evaluations * len(data.train_triplets),
        })
        print(f"Verified replay: {label}", flush=True)
    _write_rows(output / "trajectories.csv", trajectories)
    _write_rows(output / "block_diagnostics.csv", blocks)
    _write_rows(output / "replay_verification.csv", replay_checks)
    _plot_trajectories(plots, trajectories)
    step_counts = []
    for label in dict.fromkeys(block["label"] for block in blocks):
        for block_name in ("P", "QWB"):
            relevant = [block for block in blocks if block["label"] == label and block["block"] == block_name]
            values = [value for block in relevant for value in json.loads(block["armijo_steps"])]
            for value in sorted(set(values)):
                step_counts.append({
                    "label": label, "block": block_name, "step_size": value,
                    "count": values.count(value),
                    "nonaccepted_blocks": sum(not block["accepted"] for block in relevant),
                    "budget_no_candidate_blocks": sum(block["outcome"] == "budget_no_candidate"
                                                      for block in relevant),
                    "rejected_candidate_blocks": sum(block["outcome"] == "rejected_candidate"
                                                     for block in relevant),
                })
    _write_rows(output / "armijo_steps.csv", step_counts)
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for axis, block_name in zip(axes, ("P", "QWB")):
        for label in dict.fromkeys(block["label"] for block in blocks):
            entries = [block for block in blocks if block["label"] == label and block["block"] == block_name]
            x = [block["gradient_work"] for block in entries for _ in json.loads(block["armijo_steps"])]
            y = [step for block in entries for step in json.loads(block["armijo_steps"])]
            if x:
                axis.scatter(x, y, s=12, alpha=0.5, label=label)
        axis.set_yscale("log")
        axis.set_ylabel(f"{block_name} accepted step")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize="small")
    axes[-1].set_xlabel("Optimizer gradient work at block completion (triplets)")
    figure.tight_layout()
    figure.savefig(plots / "armijo_step_sizes.png", dpi=150)
    plt.close(figure)

    comparisons = []
    for left, right in combinations(dict.fromkeys(row["label"] for row in trajectories), 2):
        left_points = {r["gradient_work"]: r for r in trajectories if r["label"] == left}
        right_points = {r["gradient_work"]: r for r in trajectories if r["label"] == right}
        common = sorted(set(left_points) & set(right_points))
        differences = [
            abs(left_points[work]["objective"] - right_points[work]["objective"]) for work in common
        ]
        comparisons.append({
            "left": left, "right": right, "common_work_points": len(common),
            "identical_parameter_hashes": sum(
                left_points[work]["parameter_sha256"] == right_points[work]["parameter_sha256"]
                for work in common
            ),
            "max_absolute_objective_difference": max(differences) if differences else None,
        })
    _write_rows(output / "trajectory_comparisons.csv", comparisons)
    print(write_summary(output, args.results), end="")
    files: list[str | Path] = [
        "stage_winners.csv", "selected_checkpoints.csv", "audit.json", "baselines.csv",
        "score_components.csv", "per_user_rankings.csv", "personalization.csv",
        "regularization_gradients.csv", "cross_seed_rankings.csv", "trajectories.csv",
        "block_diagnostics.csv", "replay_verification.csv", "armijo_steps.csv",
        "trajectory_comparisons.csv", "summary.txt",
    ]
    if zero_configs:
        files.append("zero_variance_configurations.csv")
    files.extend(Path("plots") / name for name in (
        "objective.png", "train_loss.png", "penalty.png", "validation_loss.png",
        "validation_ndcg.png", "parameter_norms.png", "block_gradient_norms.png",
        "armijo_step_sizes.png",
    ))
    copy_outputs(output, execution, files)
    print(f"Execution results: {execution}", flush=True)
    print(f"Diagnostics saved to {output}", flush=True)


if __name__ == "__main__":
    main()
