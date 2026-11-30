"""Checks for the model, objective, evaluator, and common experiment runner."""

import csv
from contextlib import ExitStack
import json
import os
import shutil
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.evaluation import evaluate, top_ten
from recommendation_system.experiments import initialize, run, selection_key
from recommendation_system.model import HybridMatrixFactorization, Parameters
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizer import Optimizer, TrainingState, shuffled_batches
from recommendation_system.persistence import copy_outputs, create_execution
from recommendation_system.optimizers.BCD import BlockCoordinateDescent
from recommendation_system.optimizers.newton import newton
from recommendation_system.tuning.search_space import (
    BCD_ARMIJO_GRID, boundary_flags, grid_configurations, refined_grid,
    sensitivity_configurations,
)
from recommendation_system.tuning.tune_bcd import main as tune_main, select_best, summarize
from recommendation_system.tuning.tune_regularization import main as regularization_main
from recommendation_system.tuning.tune_armijo_progressive import (
    _stage_winner as armijo_stage_winner, main as progressive_armijo_main,
)
from recommendation_system.tuning.analyze_results import analyze, main as analyze_main
from recommendation_system.optimizers.BCD import (
    armijo_gradient_descent_optimizer,
    gradient_descent_optimizer,
)
from evaluate_training import main as evaluate_main, save_run


class SharedTests(unittest.TestCase):
    def setUp(self):
        self.Z = np.array([[1., 0.], [0., 1.], [1., 1.]])
        # Swap ordinary factor rows and include a text-only product.
        self.q_index = np.array([1, 0, -1])
        self.model = HybridMatrixFactorization(self.Z, self.q_index)
        self.params = Parameters(
            np.array([[2., 3.], [0.1, 0.2]]), np.array([[4., 1.], [2., 5.]]),
            np.diag([2., 3.]), np.array([7., 11.]),
        )
        self.triplets = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0]])
        self.objective = PairwiseObjective(self.model, 0.01, 0.02)

    def test_scores_with_cold_products_and_permuted_rows(self):
        scores = self.model.scores(self.params, 0, np.array([2, 0, 1]))
        np.testing.assert_allclose(scores, [13., 34., 27.])

    def test_gradient_against_central_differences(self):
        loss, gradient = self.objective.loss_and_grad(self.params, self.triplets)
        self.assertAlmostEqual(loss, self.objective.loss(self.params, self.triplets))
        scores = self.model.scores(self.params, 0, np.array([0, 1]))
        margins = np.array([scores[0] - scores[1], scores[0] - scores[1],
                            scores[1] - scores[0]])
        self.assertAlmostEqual(self.objective.data_loss(self.params, self.triplets),
                               np.logaddexp(0, -margins).mean())
        # Check every analytic derivative against a centered perturbation.
        eps = 1e-5
        for name, values in vars(self.params).items():
            for index in np.ndindex(values.shape):
                original = values[index]
                values[index] = original + eps
                upper = self.objective.loss(self.params, self.triplets)
                values[index] = original - eps
                lower = self.objective.loss(self.params, self.triplets)
                values[index] = original
                self.assertAlmostEqual(getattr(gradient, name)[index],
                                       (upper - lower) / (2 * eps), places=7)

    def test_ranking_ties_and_review_filter(self):
        np.testing.assert_array_equal(
            top_ten(np.array([5, 2, 0]), np.array([1., 1., 0.])), [2, 5, 0]
        )
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.arange(12)}, {0: {0}},
            {}, self.triplets, self.triplets, {("ordinary", "validation"): {0: {2, 11}}}, 1,
        )
        result = evaluate(data, "ordinary", "validation", lambda user, ids: np.zeros(len(ids)))
        self.assertEqual(result.n_users, 1)
        self.assertAlmostEqual(result.recall_at_10, 0.5)
        self.assertAlmostEqual(result.ndcg_at_10, 1 / (1 + np.log2(3)))

    def test_batches_keep_the_last_partial_batch(self):
        triplets = np.arange(513 * 3).reshape(-1, 3)
        batches = list(shuffled_batches(triplets, np.random.default_rng(616)))
        self.assertEqual([len(batch) for batch in batches], [256, 256, 1])
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)[:, 0]), triplets[:, 0])

    def test_repeatable_initialization_and_counted_training(self):
        class TwoGradientOptimizer(Optimizer):
            def train(self, objective, initial, triplets, shuffle_rng):
                objective.loss_and_grad(initial, triplets)
                objective.loss(initial, triplets)
                objective.loss_and_grad(initial, triplets)
                yield TrainingState(initial, 1)
                # Mutate after yielding to check that the checkpoint owns a copy.
                initial.P[:] = 123

        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        first, first_shuffle = initialize(data, 616)
        second, second_shuffle = initialize(data, 616)
        np.testing.assert_array_equal(first.P, second.P)
        np.testing.assert_array_equal(first_shuffle.permutation(100), second_shuffle.permutation(100))
        result = run(TwoGradientOptimizer(), self.objective, data, seed=616, work_interval=4)
        self.assertIsNone(result.failure)
        self.assertEqual(result.gradient_work, 6)
        self.assertEqual(result.selected.gradient_work, 6)
        np.testing.assert_array_equal(result.selected_params.P, first.P)
        self.assertEqual(selection_key([result])[0], result.selected.validation.ndcg_at_10)

    def test_newton_work_is_recorded_at_checkpoints_and_exported(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        optimizer = BlockCoordinateDescent(
            p_optimizer=newton,
            qwb_optimizer=newton,
            max_sweeps=2,
            p_optimizer_settings={"max_iterations": 1},
            qwb_optimizer_settings={"max_iterations": 1},
        )
        result = run(optimizer, self.objective, data, seed=616, work_interval=1)

        self.assertIsNone(result.failure)
        self.assertGreaterEqual(len(result.checkpoints), 2)
        self.assertGreater(result.gradient_work, 0)
        self.assertGreater(result.function_evaluations, 0)
        self.assertEqual(
            result.total_function_evaluations,
            result.function_evaluations + result.gradient_evaluations,
        )
        self.assertGreater(result.hessian_evaluations, 0)
        self.assertGreater(result.hessian_vector_products, 0)
        self.assertEqual(result.hessian_triplet_work, result.hessian_evaluations * len(self.triplets))
        self.assertEqual(result.hvp_triplet_work, result.hessian_vector_products * len(self.triplets))

        names = (
            "gradient_work", "function_evaluations", "hessian_evaluations",
            "hessian_vector_products", "hessian_triplet_work", "hvp_triplet_work",
        )
        for name in names:
            values = [getattr(checkpoint, name) for checkpoint in result.checkpoints]
            self.assertEqual(values, sorted(values))
            self.assertLessEqual(values[-1], getattr(result, name))
        self.assertEqual(result.checkpoints[0].hessian_vector_products, 0)
        for checkpoint in result.checkpoints:
            self.assertEqual(checkpoint.data_passes, checkpoint.gradient_work / len(self.triplets))
        self.assertEqual(result.data_passes, result.gradient_work / len(self.triplets))
        self.assertEqual(result.completed_sweeps, 2)
        self.assertEqual(result.accepted_block_updates, 4)

        with tempfile.TemporaryDirectory() as directory:
            save_run(Path(directory), "newton", 616, optimizer, result, {})
            history = json.loads((Path(directory) / "newton-616.json").read_text(
                encoding="utf-8",
            ))
        for name in names:
            self.assertEqual(history[name], getattr(result, name))
            self.assertEqual(history["selected"][name], getattr(result.selected, name))
            self.assertEqual(
                [checkpoint[name] for checkpoint in history["checkpoints"]],
                [getattr(checkpoint, name) for checkpoint in result.checkpoints],
            )
        self.assertEqual(history["data_passes"], result.data_passes)
        self.assertEqual(history["total_function_evaluations"], result.total_function_evaluations)
        self.assertEqual(history["completed_sweeps"], 2)
        self.assertEqual(history["accepted_block_updates"], 4)
        for exported, checkpoint in zip(history["checkpoints"], result.checkpoints):
            self.assertEqual(exported["data_passes"], checkpoint.data_passes)
            self.assertEqual(exported["completed_sweeps"], checkpoint.completed_sweeps)
            self.assertEqual(exported["accepted_block_updates"], checkpoint.accepted_block_updates)

        no_checkpoints = run(optimizer, self.objective, data, seed=616, work_interval=10**9)
        self.assertEqual(no_checkpoints.checkpoints, [])
        self.assertEqual(no_checkpoints.completed_sweeps, 2)
        self.assertEqual(no_checkpoints.accepted_block_updates, 4)
        self.assertEqual(no_checkpoints.data_passes, no_checkpoints.gradient_work / len(self.triplets))

    def test_bcd_experiment_configurations_run_and_export(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        common = {"max_iterations": 5, "tolerance": 1e-6}
        gd = {**common, "learning_rate": 1.0}
        armijo = {**common, "alpha_0": 1.0, "c": 1e-4, "beta": 0.5}
        cases = (
            ("make_bcd_gd", gradient_descent_optimizer, gd, gd),
            ("make_bcd_armijo", armijo_gradient_descent_optimizer, armijo, armijo),
            ("make_bcd_newton", newton, common, {
                **common, "cg_tolerance": 1e-3, "max_cg_iterations": 50,
            }),
        )
        module = import_module("recommendation_system.optimizers.BCD.configurations")
        asymmetric_p = {"learning_rate": 0.1, "max_iterations": 2}
        asymmetric_qwb = {"learning_rate": 0.2, "max_iterations": 3}
        asymmetric = module.make_bcd_gd(
            max_sweeps=4, p_settings=asymmetric_p, qwb_settings=asymmetric_qwb,
        )
        asymmetric_p["learning_rate"] = 9.0
        self.assertEqual(asymmetric.p_optimizer_settings["learning_rate"], 0.1)
        self.assertEqual(asymmetric.qwb_optimizer_settings, asymmetric_qwb)
        self.assertEqual(asymmetric.max_sweeps, 4)
        for name, inner_optimizer, p_settings, qwb_settings in cases:
            with self.subTest(factory=name), tempfile.TemporaryDirectory() as directory:
                optimizer = getattr(module, name)()
                self.assertIsInstance(optimizer, BlockCoordinateDescent)
                self.assertEqual(optimizer.max_sweeps, 10)
                self.assertIs(optimizer.p_optimizer, inner_optimizer)
                self.assertIs(optimizer.qwb_optimizer, inner_optimizer)
                self.assertEqual(optimizer.p_optimizer_settings, p_settings)
                self.assertEqual(optimizer.qwb_optimizer_settings, qwb_settings)
                self.assertIsNot(optimizer.p_optimizer_settings, optimizer.qwb_optimizer_settings)

                optimizer.max_sweeps = 1
                result = run(optimizer, self.objective, data, seed=616, work_interval=1)
                self.assertIsNone(result.failure)
                self.assertEqual(result.completed_sweeps, 1)
                self.assertIsNotNone(result.selected)
                self.assertGreater(result.gradient_work, 0)
                if name == "make_bcd_newton":
                    self.assertGreater(result.hessian_evaluations, 0)
                    self.assertGreater(result.hessian_vector_products, 0)
                save_run(Path(directory), name, 616, optimizer, result, {})
                history = json.loads((Path(directory) / f"{name}-616.json").read_text(
                    encoding="utf-8",
                ))
                self.assertEqual(history["optimizer_settings"]["p_optimizer_settings"], p_settings)
                self.assertEqual(history["optimizer_settings"]["qwb_optimizer_settings"], qwb_settings)
                self.assertEqual(history["gradient_work"], result.gradient_work)

    def test_tuning_grids_and_validation_selection(self):
        configurations = grid_configurations(BCD_ARMIJO_GRID)
        self.assertEqual(len(configurations), 12)
        best = {"alpha_0": 10.0, "max_iterations": 5, "tolerance": 1e-5}
        self.assertEqual(refined_grid("armijo", best)["alpha_0"], [5.0, 10.0, 20.0])
        self.assertEqual(refined_grid("armijo", best)["max_iterations"], [3, 5, 7])
        self.assertEqual(boundary_flags(configurations[0], configurations), {
            "alpha_0": "minimum", "max_iterations": "minimum",
        })
        for candidate in sensitivity_configurations("armijo", best):
            self.assertLessEqual(sum(candidate[key] != value for key, value in best.items()), 1)

        def row(config, seed, ndcg, loss, status="success"):
            return {
                "configuration_id": config, "context_id": "context", "stage": "coarse",
                "solver": "armijo", "hyperparameters": json.dumps(best),
                "seeds": "[616,617]", "seed": str(seed), "status": status,
                "ndcg_at_10": str(ndcg), "validation_loss": str(loss),
                "training_objective": "2", "elapsed_seconds": "1", "gradient_work": "3",
                "hessian_triplet_work": "0", "hvp_triplet_work": "0",
                "hessian_evaluations": "0", "hessian_vector_products": "0",
            }
        summaries = summarize([
            row("a", 616, 0.5, 0.4), row("a", 617, 0.5, 0.4),
            row("b", 616, 0.5, 0.3), row("b", 617, 0.5, 0.3),
            row("incomplete", 616, 0.9, 0.1),
        ])
        self.assertEqual(select_best(summaries, "context", "coarse", "armijo")[
            "configuration_id"
        ], "b")

    def test_tuning_resume_reuses_successful_run(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["--smoke", "--output", directory, "--max-sweeps", "2"]
            with patch("recommendation_system.tuning.tune_bcd.load_data", return_value=data), \
                    patch("recommendation_system.tuning.tune_bcd._data_hash", return_value="dataset"), \
                    patch("recommendation_system.tuning.tune_bcd.run", wraps=run) as runner:
                self.assertEqual(tune_main(arguments), 0)
                snapshots = list((Path(directory) / "executions" / "tune_bcd").iterdir())
                self.assertEqual(len(snapshots), 1)
                first_path = snapshots[0]
                first_snapshot = (first_path / "tuning_results.csv").read_bytes()
                self.assertEqual(tune_main(arguments), 0)
                self.assertEqual(runner.call_count, 1)
            snapshots = list((Path(directory) / "executions" / "tune_bcd").iterdir())
            self.assertEqual(len(snapshots), 2)
            self.assertEqual((first_path / "tuning_results.csv").read_bytes(), first_snapshot)
            self.assertTrue(all((path / "best_configuration.json").is_file() for path in snapshots))
            with (Path(directory) / "tuning_results.csv").open(
                encoding="utf-8", newline="",
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "success")
            self.assertEqual(json.loads(rows[0]["p_settings"])["c"], 1e-4)
            self.assertEqual(json.loads(rows[0]["qwb_settings"])["beta"], 0.5)
            self.assertEqual(
                int(rows[0]["total_function_evaluations"]),
                int(rows[0]["function_evaluations"]) + int(rows[0]["gradient_evaluations"]),
            )
            self.assertLessEqual(int(rows[0]["gradient_work"]), 3 * len(self.triplets))
            self.assertTrue((Path(directory) / "best_configuration.json").is_file())
            self.assertTrue(json.loads(
                (Path(directory) / "best_configuration.json").read_text(encoding="utf-8")
            )["provisional"])
            analyze(Path(directory))
            self.assertTrue((Path(directory) / "plots" / "training_objective.png").is_file())
            self.assertTrue((Path(directory) / "ranked_configurations.csv").is_file())
            analyze_main(["--output", directory])
            analyze_main(["--output", directory])
            analyses = list((Path(directory) / "executions" / "analyze_results").iterdir())
            self.assertEqual(len(analyses), 2)
            self.assertTrue(all((path / "ranked_configurations.csv").is_file() for path in analyses))
            self.assertTrue(all((path / "plots" / "training_objective.png").is_file() for path in analyses))

    def test_training_executions_keep_separate_results(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results"
            arguments = [
                "evaluate_training.py", "--results", str(results), "--seeds", "616",
                "--work-interval", "3", "--optimizer",
                "armijo=recommendation_system.optimizers.BCD.configurations:make_bcd_armijo",
            ]
            with patch.object(sys, "argv", arguments), patch("evaluate_training.load_data", return_value=data):
                self.assertEqual(evaluate_main(), 0)
                first = next((results / "executions" / "evaluate_training").iterdir())
                first_history = (first / "training_data" / "armijo-616.json").read_bytes()
                self.assertEqual(evaluate_main(), 0)
            executions = list((results / "executions" / "evaluate_training").iterdir())
            self.assertEqual(len(executions), 2)
            self.assertEqual((first / "training_data" / "armijo-616.json").read_bytes(), first_history)
            for path in executions:
                self.assertTrue((path / "training_data" / "armijo-616.npz").is_file())
                self.assertTrue((path / "training_imgs" / "loss.png").is_file())
            self.assertTrue((results / "training_data" / "armijo-616.json").is_file())

    @unittest.skipUnless(os.name == "nt", "Windows extended paths")
    def test_execution_snapshots_support_long_windows_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / ("a" * (160 - len(directory) - 1))
            source = Path(directory) / "source"
            (source / "plots").mkdir(parents=True)
            (source / "plots" / "actual_inner_iterations.png").write_bytes(b"plot")
            try:
                execution = create_execution(output, "tune_armijo_progressive", {})
                copy_outputs(source, execution, [Path("plots") / "actual_inner_iterations.png"])
                self.assertGreaterEqual(len(str(execution / "plots" / "actual_inner_iterations.png")), 260)
                self.assertEqual(
                    (execution / "plots" / "actual_inner_iterations.png").read_bytes(), b"plot",
                )
                self.assertTrue((execution / "execution.json").is_file())
            finally:
                extended_output = Path("\\\\?\\" + str(output))
                if extended_output.exists():
                    shutil.rmtree(extended_output)

    def test_progressive_regularization_search_and_resume(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            arguments = [
                "--output", str(output), "--seeds", "616", "--max-full-gradients", "3",
                "--max-sweeps", "2",
            ]
            with patch("recommendation_system.tuning.tune_bcd.load_data", return_value=data), \
                    patch("recommendation_system.tuning.tune_bcd._data_hash", return_value="dataset"), \
                    patch("recommendation_system.tuning.tune_bcd.run", wraps=run) as runner:
                self.assertEqual(regularization_main(arguments), 0)
                self.assertEqual(regularization_main(arguments), 0)
                self.assertEqual(runner.call_count, 9)
            with (output / "regularization_summary.csv").open(encoding="utf-8", newline="") as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(len(results), 9)
            self.assertEqual({row["status"] for row in results}, {"success"})
            self.assertEqual(len({(row["lambda_f"], row["lambda_w"]) for row in results}), 9)
            for row in results:
                with (Path(row["pair_directory"]) / "tuning_results.csv").open(
                    encoding="utf-8", newline="",
                ) as stream:
                    saved = list(csv.DictReader(stream))
                self.assertEqual(len(saved), 1)
                self.assertEqual(json.loads(saved[0]["hyperparameters"]), {
                    "alpha_0": 0.25, "max_iterations": 3, "tolerance": 1e-5,
                })
            snapshots = list((output / "executions" / "tune_regularization").iterdir())
            self.assertEqual(len(snapshots), 2)
            self.assertTrue(all((path / "regularization_summary.csv").is_file() for path in snapshots))

    def test_regularization_search_reports_failed_seed_groups(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("recommendation_system.tuning.tune_regularization.tune_main", return_value=1):
            self.assertEqual(regularization_main(["--output", directory]), 1)
            with (Path(directory) / "regularization_summary.csv").open(
                encoding="utf-8", newline="",
            ) as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(len(results), 9)
            self.assertTrue(all(row["status"] == "failed" and row["failure"] for row in results))

    def test_progressive_armijo_selects_stage_winner_and_resumes(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            if os.name == "nt":
                output = Path(directory) / ("a" * (160 - len(directory) - 1))
                extended_output = Path("\\\\?\\" + str(output))
                cleanup.callback(lambda: shutil.rmtree(extended_output) if extended_output.exists() else None)
            else:
                output = Path(directory) / "results"
                extended_output = output
            arguments = [
                "--output", str(output), "--seeds", "616", "--max-full-gradients", "3",
                "--max-sweeps", "2",
            ]
            with patch("recommendation_system.tuning.tune_bcd.load_data", return_value=data), \
                    patch("recommendation_system.tuning.tune_bcd._data_hash", return_value="dataset"), \
                    patch("recommendation_system.tuning.tune_bcd.run", wraps=run) as runner, \
                    patch("recommendation_system.tuning.tune_armijo_progressive.analyze_main",
                          wraps=analyze_main) as analysis:
                self.assertEqual(progressive_armijo_main(arguments), 0)
                self.assertEqual(progressive_armijo_main(arguments), 0)
                self.assertEqual(runner.call_count, 11)
                self.assertEqual(analysis.call_count, 4)
            report = json.loads((output / "progressive_armijo.json").read_text(encoding="utf-8"))
            step, refinement = report["stages"]
            self.assertEqual(step["grid"]["alpha_0"], [0.25, 100.0, 200.0, 400.0])
            self.assertEqual(
                refinement["grid"]["alpha_0"], [step["hyperparameters"]["alpha_0"]],
            )
            self.assertEqual(refinement["grid"]["max_iterations"], [1, 2, 3, 5])
            self.assertEqual(refinement["grid"]["tolerance"], [1e-7, 1e-5])
            self.assertEqual(step["context_id"], refinement["context_id"])
            with self.assertRaisesRegex(RuntimeError, "Incomplete or failed seed groups"):
                armijo_stage_winner(output, [{"alpha_0": 999, "max_iterations": 3, "tolerance": 1e-5}])
            snapshots = list((extended_output / "executions" / "tune_armijo_progressive").iterdir())
            self.assertEqual(len(snapshots), 2)
            self.assertTrue(all((path / "progressive_armijo.json").is_file() for path in snapshots))
            self.assertTrue((output / "ranked_configurations.csv").is_file())
            self.assertTrue((output / "plots" / "validation_ndcg.png").is_file())

    def test_progressive_armijo_stops_when_first_stage_fails(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("recommendation_system.tuning.tune_armijo_progressive.tune_main",
                      return_value=1) as tuning, \
                patch("recommendation_system.tuning.tune_armijo_progressive.analyze_main") as analysis:
            with self.assertRaisesRegex(RuntimeError, "No complete results for step"):
                progressive_armijo_main(["--output", directory])
            self.assertEqual(tuning.call_count, 1)
            analysis.assert_not_called()

    def test_tuning_failed_run_remains_incomplete_and_is_retried(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["--smoke", "--output", directory, "--max-gradient-work", "1"]
            with patch("recommendation_system.tuning.tune_bcd.load_data", return_value=data), \
                    patch("recommendation_system.tuning.tune_bcd._data_hash", return_value="dataset"), \
                    patch("recommendation_system.tuning.tune_bcd.run", wraps=run) as runner:
                self.assertEqual(tune_main(arguments), 1)
                self.assertEqual(tune_main(arguments), 1)
                self.assertEqual(runner.call_count, 2)
            with (Path(directory) / "tuning_results.csv").open(
                encoding="utf-8", newline="",
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "failed")
            self.assertEqual(rows[0]["gradient_work"], "0")
            self.assertEqual(rows[0]["stopping_reason"], "gradient_budget")
            self.assertFalse((Path(directory) / "best_configuration.json").exists())
            attempts = [
                json.loads(line) for line in
                (Path(directory) / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(attempts), 2)
            self.assertNotEqual(attempts[0]["history_path"], attempts[1]["history_path"])
            self.assertTrue(all(Path(item["history_path"]).is_file() for item in attempts))

    def test_rejected_block_is_not_a_checkpoint(self):
        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )

        def worsening(*, loss_and_grad, x0, **kwargs):
            loss_and_grad(x0)
            return x0 + 100.0

        def unchanged(*, x0, **kwargs):
            return x0

        optimizer = BlockCoordinateDescent(worsening, unchanged, max_sweeps=1)
        result = run(optimizer, self.objective, data, seed=616, work_interval=1)
        self.assertIsNone(result.failure)
        self.assertEqual([entry["accepted"] for entry in result.block_history], [False, True])
        self.assertEqual([checkpoint.updates for checkpoint in result.checkpoints], [2])
        self.assertEqual(result.accepted_block_updates, 1)

    def test_failed_run_keeps_final_work_after_last_checkpoint(self):
        class FailingOptimizer(Optimizer):
            def train(self, objective, initial, triplets, shuffle_rng):
                objective.loss_and_grad(initial, triplets)
                objective.hessian_vector_products += 1
                objective.hvp_triplet_work += len(triplets)
                yield TrainingState(initial, 1)
                objective.loss_and_grad(initial, triplets)
                objective.hessian_vector_products += 1
                objective.hvp_triplet_work += len(triplets)
                raise FloatingPointError("failed after checkpoint")

        data = Dataset(
            self.Z, self.q_index, {"ordinary": np.array([0, 1])}, {}, {},
            self.triplets, self.triplets, {("ordinary", "validation"): {0: {1}}}, 2,
        )
        result = run(FailingOptimizer(), self.objective, data, seed=616, work_interval=1)
        self.assertEqual(result.failure, "failed after checkpoint")
        self.assertIsNone(result.selected)
        self.assertEqual(result.checkpoints[0].hessian_vector_products, 1)
        self.assertEqual(result.hessian_vector_products, 2)
        self.assertEqual(result.checkpoints[0].hvp_triplet_work, len(self.triplets))
        self.assertEqual(result.hvp_triplet_work, 2 * len(self.triplets))
        self.assertEqual(result.data_passes, 2.0)
        self.assertIsNone(result.completed_sweeps)
        self.assertIsNone(result.accepted_block_updates)
        with tempfile.TemporaryDirectory() as directory:
            save_run(Path(directory), "failed", 616, FailingOptimizer(), result, {})
            history = json.loads((Path(directory) / "failed-616.json").read_text(
                encoding="utf-8",
            ))
        self.assertIsNone(history["selected"])
        self.assertEqual(history["hessian_vector_products"], 2)
        self.assertEqual(history["data_passes"], 2.0)
        self.assertEqual(history["checkpoints"][0]["hessian_vector_products"], 1)
