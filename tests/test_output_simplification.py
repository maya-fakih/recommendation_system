import csv
import json
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from recommendation_system.cleanup_results import plan_cleanup
from recommendation_system.data import Dataset
from recommendation_system.evaluate_selected import evaluate_models
from recommendation_system import evaluate_selected
from recommendation_system import ordinary_recommendation, train_bcd
from recommendation_system.evaluation import RankingMetrics
from recommendation_system.experiments import Checkpoint
from recommendation_system.experiments import run
from recommendation_system.model import HybridMatrixFactorization, Parameters
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizers.SALR import SALR
from recommendation_system.selected_comparison import generate_plots, load_selected_history
from recommendation_system.tuning import analyze_regularization, tune_bcd, tune_regularization


class OutputSimplificationTests(unittest.TestCase):
    def test_cleanup_plan_is_read_only_and_lists_exact_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = root / "all_runs.json"
            original = '[{"seed":616,"gradient_evaluations":9,"objective":1.0}]'
            runs.write_text(original, encoding="utf-8")
            model = root / "selected_parameters.npz"
            model.write_bytes(b"preserve")
            execution = root / "executions" / "train_salr" / "one"
            execution.mkdir(parents=True)
            (execution / "salr-616.json").write_text(
                '{"diagnostics":[{"batch_loss":0.5,"learning_rate":1.0}]}',
                encoding="utf-8",
            )
            report = execution / "training_report_old.txt"
            report.write_text("report", encoding="utf-8")

            plan = {str(path): fields for path, _, fields, _ in plan_cleanup(root)}
            self.assertEqual(
                plan["all_runs.json"], ["$[0].gradient_evaluations", "$[0].objective"]
            )
            self.assertEqual(
                plan[str(Path("executions") / "train_salr" / "one" / "salr-616.json")],
                ["$.diagnostics[0].batch_loss"],
            )
            self.assertEqual(plan[str(report.relative_to(root))], ["<file>"])
            self.assertEqual(runs.read_text(encoding="utf-8"), original)
            self.assertEqual(model.read_bytes(), b"preserve")
            self.assertTrue(report.exists())

    def test_legacy_and_current_histories_generate_required_plots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoints = [
                {"gradient_work": 0, "elapsed_seconds": 0, "train_loss": 1.0,
                 "validation_loss": 1.1, "validation": {"ndcg_at_10": 0.2}},
                {"gradient_work": 6, "elapsed_seconds": 2, "train_loss": 0.8,
                 "validation_loss": 0.9, "validation": {"ndcg_at_10": 0.5}},
            ]
            legacy = root / "salr-616.json"
            legacy.write_text(json.dumps({
                "checkpoints": checkpoints, "selected": checkpoints[1],
                "diagnostics": [
                    {"gradient_work": 3, "updates": 1, "values": {
                        "learning_rate": 1.0, "probe_performed": True, "probe_status": "valid"}},
                    {"gradient_work": 6, "updates": 2, "values": {
                        "learning_rate": 0.8, "probe_performed": True,
                        "probe_status": "nonpositive_sharpness"}},
                ],
            }), encoding="utf-8")
            bcd = root / "bcd"
            bcd.mkdir()
            with (bcd / "checkpoints.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=[
                    "gradient_work", "elapsed_seconds", "train_loss", "validation_loss", "ndcg_at_10"
                ])
                writer.writeheader()
                for cp in checkpoints:
                    writer.writerow({**{k: cp[k] for k in writer.fieldnames[:-1]},
                                     "ndcg_at_10": cp["validation"]["ndcg_at_10"]})
            (bcd / "result.json").write_text('{"success":true,"selected_work":6}', encoding="utf-8")
            histories = [
                ("SALR seed 616", load_selected_history(legacy)),
                ("BCD seed 616", load_selected_history(bcd / "checkpoints.csv")),
            ]
            destination = root / "plots"
            markers = []
            original_scatter = Axes.scatter

            def capture_scatter(axes, x, y, *args, **kwargs):
                markers.append((list(x) if isinstance(x, list) else x, kwargs.get("marker")))
                return original_scatter(axes, x, y, *args, **kwargs)

            with patch.object(Axes, "scatter", new=capture_scatter):
                generate_plots(histories, destination)
            self.assertIn(([3], "o"), markers)
            self.assertIn(([6], "x"), markers)
            self.assertEqual({p.name for p in destination.iterdir()}, {
                "training_loss_vs_work.png", "validation_loss_vs_work.png",
                "ndcg_vs_work.png", "ndcg_vs_elapsed.png", "salr_learning_rate.png",
            })
            with self.assertRaises(FileExistsError):
                generate_plots(histories, destination)

    def test_cleanup_only_marks_provably_duplicated_stage_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{"configuration_id": "a", "seed": 616, "success": True}]
            (root / "all_runs.json").write_text(json.dumps(rows), encoding="utf-8")
            stages = root / "stages"
            stage = root / "01_learning_rate"
            stages.mkdir()
            stage.mkdir()
            plan = [{"learning_rate": 20}]
            (stages / "01_learning_rate.json").write_text(json.dumps(plan), encoding="utf-8")
            (stage / "configurations.json").write_text(json.dumps(plan), encoding="utf-8")
            (stage / "all_runs.json").write_text(json.dumps(rows), encoding="utf-8")
            with (stage / "all_runs.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            planned = {path for path, _, fields, _ in plan_cleanup(root) if fields == ["<file>"]}
            self.assertEqual(planned, {
                Path("01_learning_rate") / name
                for name in ("configurations.json", "all_runs.json", "all_runs.csv")
            })
            (stage / "all_runs.json").write_text(json.dumps([
                {**rows[0], "success": False}
            ]), encoding="utf-8")
            planned = {path for path, _, fields, _ in plan_cleanup(root) if fields == ["<file>"]}
            self.assertFalse(planned)

    def test_cleanup_marks_only_identical_selected_model_copies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identifier = "a" * 20
            (root / "search_configuration.json").write_text("{}", encoding="utf-8")
            (root / "best_configuration.json").write_text(
                json.dumps({"summary": {"id": identifier}}), encoding="utf-8"
            )
            for seed in (616, 617):
                source = root / "histories" / identifier / str(seed) / "selected_parameters.npz"
                copy = root / "selected_models" / f"seed_{seed}.npz"
                source.parent.mkdir(parents=True, exist_ok=True)
                copy.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(b"selected")
                copy.write_bytes(b"selected" if seed == 616 else b"different")
            planned = {path for path, _, fields, _ in plan_cleanup(root) if fields == ["<file>"]}
            self.assertEqual(planned, {Path("selected_models") / "seed_616.npz"})

    def test_selected_models_support_ordinary_and_cold_test(self):
        features = np.array([[1., 0.], [0., 1.], [1., 1.]])
        relevant = {
            ("ordinary", "validation"): {0: {0}},
            ("ordinary", "test"): {0: {1}},
            ("cold", "validation"): {0: {2}},
            ("cold", "test"): {0: {2}},
        }
        data = Dataset(
            features, np.array([0, 1, -1]),
            {"ordinary": np.array([0, 1]), "cold_validation": np.array([2]),
             "cold_test": np.array([2])},
            {}, {0: {0}}, np.array([[0, 0, 1]]), np.array([[0, 0, 1]]), relevant, 1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selected.npz"
            np.savez(path, P=np.array([[1., 0.]]), Q=np.zeros((2, 2)),
                     W=np.eye(2), b=np.zeros(2))
            models = [("SALR", seed, path) for seed in (616, 617, 618)]
            rows = evaluate_models(data, models, random_repetitions=2)
            output = Path(temporary) / "evaluation"
            args = ["evaluate_selected", "--output", str(output), "--random-repetitions", "2"]
            for _, seed, model in models:
                args.extend(["--model", "SALR", str(seed), str(model)])
            with (
                patch.object(sys, "argv", args),
                patch.object(evaluate_selected, "load_data", return_value=data) as loader,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                evaluate_selected.main()
            loader.assert_called_once_with(Path("data"), include_test=True)
            with (output / "evaluation_summary.csv").open(newline="", encoding="utf-8") as file:
                summary = list(csv.DictReader(file))
            self.assertEqual(len(summary), 4)
            self.assertTrue(all(float(row["std_ndcg_at_10"]) == 0 for row in summary))
        salr = [row for row in rows if row["method"] == "SALR"]
        self.assertEqual(len(salr), 12)
        self.assertEqual(
            {(row["task"], row["split"]) for row in salr},
            {(task, split) for task in ("ordinary", "cold") for split in ("validation", "test")},
        )
        self.assertEqual(
            {row["method"] for row in rows if row["model_path"] is None},
            {"popularity", "random", "description_similarity"},
        )

    def test_bcd_resume_reads_legacy_records_without_retraining(self):
        data = SimpleNamespace(
            Z=np.eye(2), q_index=np.array([0, 1]),
            train_triplets=np.zeros((5436, 3), dtype=int),
        )
        checkpoint = Checkpoint(
            gradient_work=5436, updates=1, data_passes=1.0, elapsed_seconds=2.0,
            training_seconds=1.0, train_loss=0.7, validation_loss=0.8, penalty=0.01,
            validation=RankingMetrics(0.5, 0.4, 1), function_evaluations=3,
            hessian_evaluations=0, hessian_vector_products=0, hessian_triplet_work=0,
            hvp_triplet_work=0, completed_sweeps=0, accepted_block_updates=1,
            gradient_evaluations=1, total_function_evaluations=4,
        )
        params = Parameters(np.zeros((1, 2)), np.zeros((2, 2)),
                            np.zeros((2, 2)), np.zeros(2))

        def fake_run(opt, *args, **kwargs):
            opt.reason = "validation_patience"
            opt.monitoring_history = []
            opt.extra_monitoring_seconds = 0.0
            return SimpleNamespace(
                checkpoints=[checkpoint], selected=checkpoint, selected_params=params,
                failure=None, gradient_work=5436, training_seconds=1.0, diagnostics=[],
                block_history=[], hessian_evaluations=0, hessian_vector_products=0,
                hessian_triplet_work=0, hvp_triplet_work=0, completed_sweeps=0,
                accepted_block_updates=1,
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            dataset = root / "data"
            dataset.mkdir()
            args = ["tune_bcd", "--data", str(dataset), "--output", str(output),
                    "--solver", "gd", "--stage", "coarse", "--lambda-f", "0.001",
                    "--lambda-w", "0.002"]
            spaces = {**tune_bcd.SPACES, "gd": ([1, 10], [1])}
            with (
                patch.object(sys, "argv", args),
                patch.object(tune_bcd, "SPACES", spaces),
                patch.object(tune_bcd, "load_data", return_value=data),
                patch.object(tune_bcd, "run", side_effect=fake_run) as run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                tune_bcd.main()
                self.assertEqual(run.call_count, 6)
            self.assertTrue((output / "plots" / "gd_both_learning_rate.png").is_file())
            legacy = next(output.glob("histories/*/616/result.json"))
            record = json.loads(legacy.read_text(encoding="utf-8"))
            for key in ("selected_checkpoint_index", "selected_updates",
                        "selected_completed_sweeps", "selected_accepted_block_updates",
                        "generalization_gap", "penalty", "run_directory"):
                record.pop(key)
            record["objective"] = 0.71
            legacy.write_text(json.dumps(record), encoding="utf-8")
            original = legacy.read_bytes()
            with (
                patch.object(sys, "argv", [*args, "--resume"]),
                patch.object(tune_bcd, "SPACES", spaces),
                patch.object(tune_bcd, "load_data", return_value=data),
                patch.object(tune_bcd, "run") as run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                tune_bcd.main()
                run.assert_not_called()
            self.assertEqual(legacy.read_bytes(), original)
            self.assertFalse((output / "selected_models").exists())
            self.assertTrue((output / "best_configuration.json").is_file())

    def test_bcd_records_block_history_without_redundant_metrics(self):
        data = Dataset(
            np.eye(2), np.array([0, 1]), {"ordinary": np.array([0, 1])}, {}, {},
            np.array([[0, 0, 1], [0, 1, 0]]), np.array([[0, 0, 1]]),
            {("ordinary", "validation"): {0: {0}}}, 1,
        )
        args = SimpleNamespace(
            max_sweeps=1, minimum=50, patience=50,
            stabilization_window=20, stabilization_tolerance=1e-6,
        )
        with tempfile.TemporaryDirectory() as temporary, patch.object(tune_bcd, "N", 2):
            root = Path(temporary)
            row = tune_bcd.execute(data, tune_bcd.config("gd", 1, 1), 616,
                                   0.001, 0.002, args, root)
            self.assertTrue(row["success"])
            self.assertNotIn("gradient_evaluations", row)
            self.assertNotIn("objective", row)
            blocks = json.loads((root / "block_history.json").read_text(encoding="utf-8"))
            self.assertEqual([block["block"] for block in blocks], ["P", "QWB"])
            self.assertTrue(all("gradient_work" in block for block in blocks))
            self.assertTrue((root / "selected_parameters.npz").is_file())
            with (root / "checkpoints.csv").open(newline="", encoding="utf-8") as file:
                checkpoints = list(csv.DictReader(file))
            self.assertNotIn("data_passes", checkpoints[0])
            self.assertIn("accepted_block_updates", checkpoints[-1])

    def test_bcd_demo_saves_unique_history_and_loads_new_model(self):
        data = Dataset(
            np.eye(2), np.array([0, 1]), {"ordinary": np.array([0, 1])}, {}, {},
            np.array([[0, 0, 1], [0, 1, 0]]), np.array([[0, 0, 1]]),
            {("ordinary", "validation"): {0: {0}}}, 1,
        )
        objective = PairwiseObjective(HybridMatrixFactorization(data.Z, data.q_index), 0.001, 0.001)
        optimizer = train_bcd.configure_bcd("gd")
        optimizer.max_sweeps = 1
        result = run(optimizer, objective, data, seed=616, work_interval=2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(train_bcd, "Path", return_value=root),
                patch.object(train_bcd, "run", return_value=result),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train_bcd.train_bcd("gd", data)
            files = list((root / "gd" / "executions" / "train_bcd").glob("*/bcd-616.npz"))
            self.assertEqual(len(files), 1)
            self.assertTrue(files[0].with_suffix(".json").is_file())
            with patch.object(ordinary_recommendation, "Path", return_value=root):
                loaded = ordinary_recommendation.load_trained_parameters("gd")
            np.testing.assert_array_equal(loaded.P, result.selected_params.P)

    def test_regularization_outputs_keep_only_ndcg_heatmaps(self):
        data = Dataset(
            np.eye(2), np.array([0, 1]), {"ordinary": np.array([0, 1])}, {}, {},
            np.array([[0, 0, 1], [0, 1, 0]]), np.array([[0, 0, 1]]),
            {("ordinary", "validation"): {0: {0}}}, 1,
        )
        objective = PairwiseObjective(HybridMatrixFactorization(data.Z, data.q_index), 0.001, 0.002)
        result = run(SALR(max_epochs=1), objective, data, seed=616, work_interval=2)
        row = tune_regularization.summarize_result(result, "SALR", 0.001, 0.002)
        self.assertNotIn("objective", row)
        self.assertNotIn("gradient_evaluations", row)
        self.assertAlmostEqual(row["generalization_gap"], row["validation_loss"] - row["train_loss"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tune_regularization.save_run_history(result, row, root)
            history = root / "histories" / "SALR_lf_1e-03_lw_2e-03_seed_616"
            self.assertTrue((history / "selected_parameters.npz").is_file())
            self.assertFalse((history / "summary.json").exists())
            with (history / "checkpoints.csv").open(newline="", encoding="utf-8") as file:
                checkpoints = list(csv.DictReader(file))
            self.assertNotIn("objective", checkpoints[0])
            self.assertNotIn("gradient_evaluations", checkpoints[0])
            plots = root / "plots"
            analyze_regularization.generate_heatmaps(pd.DataFrame([row]), plots)
            self.assertEqual([path.name for path in (plots / "SALR").iterdir()], ["ndcg_heatmap.png"])


if __name__ == "__main__":
    unittest.main()
