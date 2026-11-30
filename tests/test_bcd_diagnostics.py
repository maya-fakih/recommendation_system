"""Focused tests for BCD replay and ranking diagnostics."""

import csv
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.experiments import run
from recommendation_system.model import HybridMatrixFactorization, Parameters
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizers.BCD.configurations import make_bcd_armijo
from recommendation_system.tuning.diagnose_bcd import (
    ObservedArmijo, _checkpoint_iterations, _ranking_analysis, _reference_checks,
    _regularization_stats, _requested_measurements, main,
)


class BCDDiagnosticTests(unittest.TestCase):
    def setUp(self):
        z = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        q_index = np.array([0, 1, 2])
        triplets = np.array([[0, 1, 0], [1, 2, 0]])
        self.data = Dataset(
            z, q_index, {"ordinary": np.arange(3)}, {0: {0}, 1: {0}}, {},
            triplets, triplets, {("ordinary", "validation"): {0: {1}, 1: {2}}}, 2,
        )
        self.model = HybridMatrixFactorization(z, q_index)
        self.objective = PairwiseObjective(self.model, 0.1, 0.2)
        self.params = Parameters(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([[0.1, 0.2], [0.3, 0.0], [0.0, 0.4]]),
            np.diag([0.2, 0.3]), np.array([0.5, 0.1, 0.0]),
        )

    def test_instrumented_replay_preserves_work_and_selected_parameters(self):
        settings = {"alpha_0": 1.0, "max_iterations": 3, "tolerance": 1e-8}
        original = make_bcd_armijo(max_sweeps=2, p_settings=settings, qwb_settings=settings)
        observed = ObservedArmijo(settings, settings, max_sweeps=2)
        kwargs = {"seed": 616, "work_interval": 2, "max_gradient_work": 10}
        plain = run(original, self.objective, self.data, **kwargs)
        replay = run(observed, self.objective, self.data, **kwargs)
        self.assertIsNone(replay.failure)
        self.assertEqual(plain.gradient_work, replay.gradient_work)
        self.assertEqual(plain.gradient_evaluations, replay.gradient_evaluations)
        self.assertEqual(
            [(p.updates, p.gradient_work, p.validation.ndcg_at_10) for p in plain.checkpoints],
            [(p.updates, p.gradient_work, p.validation.ndcg_at_10) for p in replay.checkpoints],
        )
        for name in ("P", "Q", "W", "b"):
            np.testing.assert_array_equal(
                getattr(plain.selected_params, name), getattr(replay.selected_params, name),
            )
        self.assertGreater(observed.diagnostic_gradient_evaluations, 0)
        self.assertTrue(any(block["armijo_step_count"] for block in observed.blocks))
        self.assertTrue(any(block["stopping_reason"] == "gradient_budget" for block in observed.blocks))
        self.assertEqual(replay.gradient_work, 10)

    def test_decomposition_and_regularization_gradients(self):
        components, users, ranking = _ranking_analysis(self.data, self.model, self.params, 616, "id")
        self.assertEqual({row["component"] for row in components},
                         {"bias", "collaborative", "content", "total"})
        self.assertEqual(components[0]["eligible_pairs"], 4)
        self.assertEqual(len(users), 2)
        self.assertGreater(ranking["common_catalog_distinct_top10_sets"], 0)
        gradient_rows = _regularization_stats(
            self.params, self.objective, self.data.train_triplets, "id", 616, "selected",
        )
        for row in gradient_rows:
            array = getattr(self.params, row["parameter"])
            strength = 0.2 if row["parameter"] == "W" else 0.1
            self.assertAlmostEqual(row["regularization_gradient_norm"], strength * np.linalg.norm(array))

    def test_selected_checkpoint_reports_actual_inner_iterations(self):
        history = {"block_history": [
            {"updates": 1, "block": "P", "inner_iterations": 3, "stopping_reason": "max_iterations"},
            {"updates": 2, "block": "QWB", "inner_iterations": 2, "stopping_reason": "gradient_tolerance"},
            {"updates": 3, "block": "P", "inner_iterations": 1, "stopping_reason": "gradient_budget"},
        ]}
        details = _checkpoint_iterations(history, 2)
        self.assertEqual(details["cumulative_inner_iterations"], 5)
        self.assertEqual(details["selected_block"], "QWB")
        self.assertEqual(details["selected_block_stopping_reason"], "gradient_tolerance")
        history["block_history"][0]["inner_iterations"] = None
        self.assertIsNone(_checkpoint_iterations(history, 2)["cumulative_inner_iterations"])

    def test_terminal_measurements_use_selected_checkpoint_and_replay_work(self):
        def write_rows(path, rows):
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "diagnostics"
            output.mkdir()
            write_rows(output / "stage_winners.csv", [{
                "stage": "sensitivity", "configuration_id": "winner",
                "p_settings": '{"alpha_0":0.25}', "qwb_settings": '{"alpha_0":0.25}',
            }])
            write_rows(output / "selected_checkpoints.csv", [{
                "stage": "sensitivity", "configuration_id": "winner", "seed": 616,
                "checkpoint_index": 1, "block_updates": 2, "completed_sweeps": 1,
                "cumulative_inner_iterations": 6, "gradient_work": 8, "data_passes": 4,
                "validation_ndcg": 0.3,
            }])
            write_rows(root / "tuning_results.csv", [{
                "context_id": "old-context", "stage": "sensitivity", "configuration_id": "winner",
                "status": "success", "seed": 616, "lambda_f": 0.01, "lambda_w": 0.02,
                "max_gradient_work": 20, "max_sweeps": 10,
            }, {
                "context_id": "other-context", "stage": "sensitivity", "configuration_id": "winner",
                "status": "success", "seed": 616, "lambda_f": 99, "lambda_w": 99,
                "max_gradient_work": 99, "max_sweeps": 99,
            }])
            write_rows(output / "regularization_gradients.csv", [
                {"configuration_id": "winner", "seed": 616, "point": point,
                 "parameter": name, "parameter_norm": value}
                for point, value in (("initial", 1.0), ("selected", 0.5))
                for name in ("P", "Q", "W", "b")
            ])
            write_rows(output / "trajectories.csv", [
                {"configuration_id": "winner", "seed": 616, "gradient_work": work,
                 "updates": i, "selected": i == 1, "objective": 1 - i * 0.1,
                 "train_loss": 0.7, "penalty": 0.2, "validation_loss": 0.8,
                 "validation_ndcg": 0.3 if i == 1 else 0.2}
                for i, work in enumerate((0, 8, 20))
            ])
            report = "\n".join(_requested_measurements(output, root, "old-context"))
            self.assertIn("lambda_f=0.01, lambda_w=0.02", report)
            self.assertIn("gradient work=8, passes=4.0", report)
            self.assertIn("P=1 -> 0.5, Q=1 -> 0.5, W=1 -> 0.5, b=1 -> 0.5", report)
            self.assertIn("0.900000000", report)
            self.assertIn("  selected", report)
            self.assertIn("           20", report)
            with self.assertRaisesRegex(ValueError, "do not match"):
                _requested_measurements(output, root, "missing-context")

    def test_summary_only_prints_report_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results" / "diagnostics"
            def refresh(output_dir, _results_dir):
                (output_dir / "selected_checkpoints.csv").write_text("checkpoint\n", encoding="utf-8")
            def report(output_dir, _results_dir):
                text = "measured report\n"
                (output_dir / "summary.txt").write_text(text, encoding="utf-8")
                return text
            with patch("recommendation_system.tuning.diagnose_bcd._refresh_checkpoint_iterations",
                       side_effect=refresh), \
                 patch("recommendation_system.tuning.diagnose_bcd.write_summary", side_effect=report), \
                 contextlib.redirect_stdout(io.StringIO()) as stdout:
                for _ in range(2):
                    main(["--summary-only", "--results", "recorded", "--output", str(output)])
            snapshots = list((output / "executions" / "diagnose_bcd").iterdir())
            self.assertEqual(len(snapshots), 2)
            for snapshot in snapshots:
                self.assertEqual((snapshot / "summary.txt").read_text(encoding="utf-8"), "measured report\n")
                self.assertTrue((snapshot / "selected_checkpoints.csv").is_file())
                self.assertTrue((snapshot / "execution.json").is_file())
            self.assertEqual(stdout.getvalue().count("measured report"), 2)

    def test_reference_checks_relevance_and_filtered_ndcg(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["user_id", "product_id", "rating"])
                writer.writeheader()
                writer.writerows([
                    {"user_id": 0, "product_id": 1, "rating": 5},
                    {"user_id": 1, "product_id": 2, "rating": 4},
                    {"user_id": 0, "product_id": 2, "rating": 2},
                ])
            audit = _reference_checks(self.data, Path(directory), self.model, self.params)
            self.assertEqual(audit["validation_users"], 2)
            self.assertEqual(audit["manual_ndcg"], audit["evaluator_ndcg"])
            self.data.reviewed[0].add(1)
            with self.assertRaisesRegex(ValueError, "ineligible"):
                _reference_checks(self.data, Path(directory), self.model, self.params)


if __name__ == "__main__":
    unittest.main()
