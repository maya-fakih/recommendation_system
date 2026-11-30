"""Run resumable BCD hyperparameter searches using validation data only."""

import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np

from ..data import load_data
from ..experiments import SEEDS, run
from ..model import HybridMatrixFactorization
from ..objective import PairwiseObjective
from ..optimizers.BCD.configurations import make_bcd_armijo, make_bcd_gd, make_bcd_newton
from ..persistence import copy_outputs, create_execution, save_run
from .search_space import GRIDS, boundary_flags, grid_configurations, refined_grid, sensitivity_configurations


FACTORIES = {"gd": make_bcd_gd, "armijo": make_bcd_armijo, "newton": make_bcd_newton}
DATA_FILES = (
    "products.csv", "product_features.npz", "train.csv", "train_triplets.csv",
    "validation_triplets.csv",
)
RESULT_FIELDS = [
    "context_id", "configuration_id", "attempt_id", "stage", "solver", "seed", "seeds",
    "hyperparameters", "p_settings", "qwb_settings", "lambda_f", "lambda_w",
    "max_gradient_work", "max_sweeps",
    "work_interval", "status", "failure", "history_path", "selected_checkpoint",
    "train_loss", "penalty", "training_objective", "validation_loss", "ndcg_at_10",
    "selected_gradient_work", "gradient_work", "gradient_evaluations", "data_passes",
    "function_evaluations", "total_function_evaluations", "hessian_evaluations", "hessian_vector_products",
    "hessian_triplet_work", "hvp_triplet_work", "completed_sweeps", "attempted_block_updates",
    "accepted_block_updates", "rejected_block_updates", "elapsed_seconds", "stopping_reason",
    "block_history",
]
SUMMARY_FIELDS = [
    "context_id", "configuration_id", "stage", "solver", "hyperparameters", "p_settings", "qwb_settings",
    "successful_seeds", "expected_seeds", "failure_rate", "mean_ndcg_at_10",
    "std_ndcg_at_10", "mean_validation_loss", "mean_training_objective",
    "mean_elapsed_seconds", "mean_gradient_work", "mean_hessian_triplet_work",
    "mean_hvp_triplet_work", "mean_hessian_evaluations", "mean_hessian_vector_products",
    "boundary_flags",
]


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value: object) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()[:20]


def _data_hash(directory: Path, data) -> str:
    digest = hashlib.sha256()
    for name in DATA_FILES:
        digest.update(name.encode("utf-8"))
        with (directory / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    validation = data.relevant.get(("ordinary", "validation"), {})
    digest.update(_json(sorted((user, sorted(ids)) for user, ids in validation.items())).encode("utf-8"))
    return digest.hexdigest()


def _code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _append_attempt(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(_json(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def summarize(rows: list[dict[str, str]]) -> list[dict]:
    """Aggregate only complete, successful seed groups for selection."""
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["stage"], row["configuration_id"]), []).append(row)
    summaries = []
    for (_, _), group in groups.items():
        first = group[0]
        expected = set(json.loads(first["seeds"]))
        successful = [row for row in group if row["status"] == "success"]
        successful_seeds = {int(row["seed"]) for row in successful}
        complete = successful_seeds == expected and len(successful) == len(expected)
        summary = {key: first.get(key, "") for key in (
            "context_id", "configuration_id", "stage", "solver", "hyperparameters", "p_settings", "qwb_settings",
        )}
        summary.update(
            successful_seeds=len(successful_seeds), expected_seeds=len(expected),
            failure_rate=(len(expected) - len(successful_seeds)) / len(expected),
        )
        for field, column in (
            ("mean_ndcg_at_10", "ndcg_at_10"),
            ("mean_validation_loss", "validation_loss"),
            ("mean_training_objective", "training_objective"),
            ("mean_elapsed_seconds", "elapsed_seconds"),
            ("mean_gradient_work", "gradient_work"),
            ("mean_hessian_triplet_work", "hessian_triplet_work"),
            ("mean_hvp_triplet_work", "hvp_triplet_work"),
            ("mean_hessian_evaluations", "hessian_evaluations"),
            ("mean_hessian_vector_products", "hessian_vector_products"),
        ):
            summary[field] = float(np.mean([float(row[column]) for row in successful])) if complete else ""
        summary["std_ndcg_at_10"] = (
            float(np.std([float(row["ndcg_at_10"]) for row in successful], ddof=0))
            if complete and len(successful) > 1 else ""
        )
        summary["boundary_flags"] = "{}"
        summaries.append(summary)
    for summary in summaries:
        same_search = [
            json.loads(other["hyperparameters"]) for other in summaries
            if other["context_id"] == summary["context_id"]
            and other["stage"] == summary["stage"] and other["solver"] == summary["solver"]
        ]
        summary["boundary_flags"] = _json(
            boundary_flags(json.loads(summary["hyperparameters"]), same_search)
        )
    return summaries


def select_best(summaries: list[dict], context_id: str, stage: str, solver: str) -> dict | None:
    """Rank complete configurations by validation NDCG, then validation loss."""
    eligible = [
        row for row in summaries if row["context_id"] == context_id
        and row["stage"] == stage and row["solver"] == solver and row["mean_ndcg_at_10"] != ""
    ]
    return max(eligible, key=lambda row: (
        float(row["mean_ndcg_at_10"]), -float(row["mean_validation_loss"]),
        row["configuration_id"],
    )) if eligible else None


def _ranges(values: list[str], solver: str) -> dict[str, list]:
    result = {}
    for spec in values:
        key, separator, raw = spec.partition("=")
        if not separator or (key not in GRIDS[solver] and not (
            solver == "newton" and key == "max_cg_iterations"
        )):
            raise ValueError(f"Invalid range {spec!r} for {solver}")
        convert = int if key in ("max_iterations", "max_cg_iterations") else float
        parsed = [convert(value) for value in raw.split(",")]
        if not parsed or any(not np.isfinite(value) or value <= 0 for value in parsed):
            raise ValueError(f"Range values must be finite and positive: {spec}")
        if key == "cg_tolerance" and any(value >= 1 for value in parsed):
            raise ValueError("CG tolerance must be less than 1")
        result[key] = parsed
    return result


def _settings(solver: str, parameters: dict, max_cg_iterations: int) -> tuple[dict, dict]:
    p = dict(parameters)
    qwb = dict(parameters)
    if solver == "armijo":
        p.update(c=1e-4, beta=0.5)
        qwb.update(c=1e-4, beta=0.5)
    elif solver == "newton":
        p.pop("cg_tolerance")
        p.pop("max_cg_iterations", None)
        qwb.setdefault("max_cg_iterations", max_cg_iterations)
    return p, qwb


def _write_best(output: Path, best: dict, context: dict, max_cg_iterations: int) -> None:
    parameters = json.loads(best["hyperparameters"])
    p_settings, qwb_settings = _settings(best["solver"], parameters, max_cg_iterations)
    extensions = {}
    for key, boundary in json.loads(best["boundary_flags"]).items():
        value = parameters[key]
        proposal = value / 2 if boundary == "minimum" else value * 2
        if key in ("max_iterations", "max_cg_iterations"):
            proposal = max(1, int(proposal))
        if proposal != value and (key != "cg_tolerance" or proposal < 1):
            extensions[key] = proposal
    content = {
        **best, "hyperparameters": parameters, "p_settings": p_settings,
        "qwb_settings": qwb_settings, "settings": context, "suggested_extensions": extensions,
        "provisional": set(context["seeds"]) != set(SEEDS),
    }
    path = output / "best_configuration.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=FACTORIES, default="armijo")
    parser.add_argument("--stage", choices=("coarse", "refined", "sensitivity"), default="coarse")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results") / "bcd")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--lambda-f", type=float, default=0.01)
    parser.add_argument("--lambda-w", type=float, default=0.01)
    parser.add_argument("--max-full-gradients", type=int, default=None)
    parser.add_argument("--max-gradient-work", type=int)
    parser.add_argument("--max-sweeps", type=int, default=200)
    parser.add_argument("--work-interval", type=int, default=None)
    parser.add_argument("--max-cg-iterations", type=int, default=50)
    parser.add_argument("--range", action="append", default=[], metavar="KEY=V1,V2")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if args.max_full_gradients is not None and args.max_gradient_work is not None:
        parser.error("Specify only one gradient budget")
    if args.max_sweeps < 1 or args.max_cg_iterations < 1:
        parser.error("Sweep and CG limits must be positive")
    try:
        overrides = _ranges(args.range, args.solver)
    except ValueError as error:
        parser.error(str(error))
    data = load_data(args.data)
    triplet_count = len(data.train_triplets)
    if not triplet_count:
        parser.error("Training triplets are empty")
    full_gradients = args.max_full_gradients if args.max_full_gradients is not None else (
        3 if args.smoke else 200
    )
    budget = args.max_gradient_work if args.max_gradient_work is not None else full_gradients * triplet_count
    interval = args.work_interval if args.work_interval is not None else triplet_count
    if budget < 1 or interval < 1:
        parser.error("Budget and checkpoint interval must be positive")
    objective = PairwiseObjective(
        HybridMatrixFactorization(data.Z, data.q_index), args.lambda_f, args.lambda_w,
    )
    seeds = [616] if args.smoke else args.seeds
    context = {
        "data": _data_hash(args.data, data), "seeds": seeds, "lambda_f": args.lambda_f,
        "lambda_w": args.lambda_w, "max_gradient_work": budget, "max_sweeps": args.max_sweeps,
        "work_interval": interval, "max_cg_iterations": args.max_cg_iterations,
        "code_hash": _code_hash(), "python": platform.python_version(), "numpy": np.__version__,
    }
    context_id = _hash(context)
    rows_path = args.output / "tuning_results.csv"
    summary_path = args.output / "configuration_summary.csv"
    rows = _read_csv(rows_path)
    summaries = summarize(rows)
    if args.stage == "coarse":
        grid = {**GRIDS[args.solver], **overrides}
        configurations = grid_configurations(grid)
    else:
        previous = "coarse" if args.stage == "refined" else "refined"
        best = select_best(summaries, context_id, previous, args.solver)
        if best is None and args.stage == "sensitivity":
            best = select_best(summaries, context_id, "coarse", args.solver)
        if best is None:
            parser.error(f"No complete prior search for {args.solver} and current experiment settings")
        best_parameters = json.loads(best["hyperparameters"])
        if args.stage == "refined":
            configurations = grid_configurations({**refined_grid(args.solver, best_parameters), **overrides})
        else:
            configurations = sensitivity_configurations(args.solver, best_parameters)
            for key, values in overrides.items():
                configurations.extend({**best_parameters, key: value} for value in values)
            configurations = list({_json(item): item for item in configurations}.values())
    if args.smoke:
        configurations = configurations[:1]
    execution = create_execution(args.output, "tune_bcd", vars(args))
    for parameters in configurations:
        configuration_id = _hash({"context": context_id, "solver": args.solver, "parameters": parameters})
        p_settings, qwb_settings = _settings(args.solver, parameters, args.max_cg_iterations)
        for seed in seeds:
            existing = next((row for row in rows if row["configuration_id"] == configuration_id
                             and int(row["seed"]) == seed and row["status"] == "success"
                             and Path(row["history_path"]).is_file()
                             and Path(row["history_path"]).with_suffix(".npz").is_file()), None)
            if existing is not None:
                rows = [row for row in rows if not (
                    row["stage"] == args.stage and row["configuration_id"] == configuration_id
                    and int(row["seed"]) == seed
                )]
                rows.append({**existing, "stage": args.stage})
                _write_csv(rows_path, RESULT_FIELDS, rows)
                summaries = summarize(rows)
                _write_csv(summary_path, SUMMARY_FIELDS, summaries)
                best = select_best(summaries, context_id, args.stage, args.solver)
                if best is not None:
                    _write_best(args.output, best, context, args.max_cg_iterations)
                files = ["tuning_results.csv", "configuration_summary.csv"]
                if best is not None:
                    files.append("best_configuration.json")
                copy_outputs(args.output, execution, files)
                continue
            optimizer = FACTORIES[args.solver](
                max_sweeps=args.max_sweeps, p_settings=p_settings, qwb_settings=qwb_settings,
            )
            row = {field: "" for field in RESULT_FIELDS}
            attempt_id = uuid4().hex
            row.update(
                context_id=context_id, configuration_id=configuration_id, attempt_id=attempt_id,
                stage=args.stage,
                solver=args.solver, seed=seed, seeds=_json(seeds), hyperparameters=_json(parameters),
                p_settings=_json(p_settings), qwb_settings=_json(qwb_settings),
                lambda_f=args.lambda_f, lambda_w=args.lambda_w, max_gradient_work=budget,
                max_sweeps=args.max_sweeps, work_interval=interval,
            )
            try:
                result = run(optimizer, objective, data, seed=seed, work_interval=interval,
                             max_gradient_work=budget)
                history_dir = args.output / "histories"
                stem = f"{configuration_id}-{attempt_id}"
                save_run(history_dir, stem, seed, optimizer, result, context)
                row["history_path"] = str(history_dir / f"{stem}-{seed}.json")
                row["failure"] = result.failure or (
                    "No eligible validation checkpoint" if result.selected is None else ""
                )
                row["status"] = "failed" if row["failure"] else "success"
                for field in (
                    "gradient_work", "gradient_evaluations", "data_passes", "function_evaluations",
                    "total_function_evaluations",
                    "hessian_evaluations", "hessian_vector_products", "hessian_triplet_work",
                    "hvp_triplet_work", "completed_sweeps", "accepted_block_updates", "elapsed_seconds",
                    "stopping_reason",
                ):
                    row[field] = getattr(result, field)
                row["block_history"] = _json(result.block_history)
                row["attempted_block_updates"] = len(result.block_history)
                row["rejected_block_updates"] = sum(not entry["accepted"] for entry in result.block_history)
                if result.selected is not None:
                    selected = result.selected
                    row.update(
                        selected_checkpoint=result.checkpoints.index(selected),
                        train_loss=selected.train_loss, penalty=selected.penalty,
                        training_objective=selected.train_loss + selected.penalty,
                        validation_loss=selected.validation_loss,
                        ndcg_at_10=selected.validation.ndcg_at_10,
                        selected_gradient_work=selected.gradient_work,
                    )
            except (FloatingPointError, ValueError, TypeError, np.linalg.LinAlgError) as error:
                logging.exception("Run failed: %s seed %s", configuration_id, seed)
                row.update(status="failed", failure=f"{type(error).__name__}: {error}")
            _append_attempt(args.output / "attempts.jsonl", row)
            rows = [old for old in rows if not (
                old["stage"] == args.stage and old["configuration_id"] == configuration_id
                and int(old["seed"]) == seed
            )]
            rows.append(row)
            _write_csv(rows_path, RESULT_FIELDS, rows)
            summaries = summarize(rows)
            _write_csv(summary_path, SUMMARY_FIELDS, summaries)
            best = select_best(summaries, context_id, args.stage, args.solver)
            if best is not None:
                _write_best(args.output, best, context, args.max_cg_iterations)
            files = ["tuning_results.csv", "configuration_summary.csv"]
            if best is not None:
                files.append("best_configuration.json")
            copy_outputs(args.output, execution, files)
            print(f"{configuration_id} seed={seed} {row['status']}", flush=True)
    print(f"Execution results: {execution}", flush=True)
    return 0 if select_best(summarize(rows), context_id, args.stage, args.solver) else 1


if __name__ == "__main__":
    raise SystemExit(main())
