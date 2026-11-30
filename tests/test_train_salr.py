
"""Integration tests for the SALR training script."""

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.experiments import run
from recommendation_system.model import HybridMatrixFactorization
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizers.SALR import SALR
from recommendation_system import train_salr


# ============================================================
# SALR training integration tests
# ============================================================

class TrainSALRTests(unittest.TestCase):

    def setUp(self):
        """Create an isolated directory and a synthetic dataset."""

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.results = Path(temporary.name) / "results"

        features = np.array([
            [1., 0.],
            [0., 1.],
        ])

        self.data = Dataset(
            features,
            np.array([0, 1]),
            {"ordinary": np.array([0, 1])},
            {},
            {},
            np.array([
                [0, 0, 1],
                [0, 1, 0],
            ]),
            np.array([
                [0, 0, 1],
            ]),
            {
                ("ordinary", "validation"): {
                    0: {0}
                }
            },
            1,
        )

        # Generate a real, small SALR training result.
        optimizer = SALR(max_epochs=1)

        objective = PairwiseObjective(
            HybridMatrixFactorization(
                self.data.Z,
                self.data.q_index,
            ),
            0.001,
            0.001,
        )

        self.reference_result = run(
            optimizer,
            objective,
            self.data,
            seed=616,
            work_interval=2,
        )

        self.assertIsNone(self.reference_result.failure)
        self.assertIsNotNone(self.reference_result.selected)
        self.assertIsNotNone(
            self.reference_result.selected_params
        )

    # ========================================================
    # Helper functions
    # ========================================================

    def invoke(
        self,
        *,
        extra_args=None,
        failure=None,
        missing_checkpoint=False,
        smoke_test=True,
    ):
        """Execute the training CLI with controlled test inputs."""

        result = self.reference_result

        # Simulate a failed experiment
        if failure is not None:

            result = replace(
                result,
                failure=failure,
                selected=None,
                selected_params=None,
            )

        # Simulate a run without a selected checkpoint
        elif missing_checkpoint:

            result = replace(
                result,
                selected=None,
                selected_params=None,
            )

        # Construct command-line arguments
        arguments = [
            "train_salr",
            "--output",
            str(self.results),
        ]

        if smoke_test:
            arguments.append("--smoke-test")

        if extra_args is not None:
            arguments.extend(extra_args)

        output = io.StringIO()

        with (
            patch("sys.argv", arguments),

            patch.object(
                train_salr,
                "load_data",
                return_value=self.data,
            ) as load_data_mock,

            patch.object(
                train_salr,
                "SALR",
                wraps=SALR,
            ) as optimizer_mock,

            patch.object(
                train_salr,
                "PairwiseObjective",
                wraps=PairwiseObjective,
            ) as objective_mock,

            patch.object(
                train_salr,
                "run",
                return_value=result,
            ) as run_mock,

            contextlib.redirect_stdout(output),
        ):

            status = train_salr.main()

        # Ensure that test data are never loaded
        load_data_mock.assert_called_once_with(
            Path("data"),
            include_test=False,
        )

        optimizer_mock.assert_called_once()
        objective_mock.assert_called_once()
        run_mock.assert_called_once()

        return {
            "status": status,
            "output": output.getvalue(),
            "result": result,
            "optimizer_kwargs": optimizer_mock.call_args.kwargs,
            "objective_args": objective_mock.call_args.args,
            "objective_kwargs": objective_mock.call_args.kwargs,
            "run_args": run_mock.call_args.args,
            "run_kwargs": run_mock.call_args.kwargs,
        }

    def get_executions(self):
        """Return all saved execution directories."""

        directory = (
            self.results
            / "executions"
            / "train_salr"
        )

        return sorted(
            path
            for path in directory.iterdir()
            if path.is_dir()
        )

    def get_single_execution(self):
        """Return the only execution directory."""

        executions = self.get_executions()

        self.assertEqual(len(executions), 1)

        return executions[0]

    def read_history(self, execution, seed=616):
        """Read the persisted training history."""

        return json.loads(
            (execution / f"salr-{seed}.json").read_text(
                encoding="utf-8"
            )
        )

    def read_execution_settings(self, execution):
        """Read the persisted execution configuration."""

        return json.loads(
            (execution / "execution.json").read_text(
                encoding="utf-8"
            )
        )

    def read_report(self, execution):
        """Read the generated text report."""

        reports = list(
            execution.glob("training_report_*.txt")
        )

        self.assertEqual(len(reports), 1)

        return reports[0].read_text(
            encoding="utf-8"
        )

    # ========================================================
    # Test 1: Successful execution and persistence
    # ========================================================

    def test_saves_selected_checkpoint_and_history_for_each_run(self):

        first = self.invoke()

        self.assertEqual(first["status"], 0)

        self.assertIn(
            "Training completed",
            first["output"],
        )

        second = self.invoke()

        self.assertEqual(second["status"], 0)

        executions = self.get_executions()

        # Each invocation must create a unique directory
        self.assertEqual(len(executions), 2)

        result = first["result"]

        for execution in executions:

            history = self.read_history(execution)

            settings = self.read_execution_settings(
                execution
            )

            # Verify saved optimizer settings
            self.assertEqual(
                settings["arguments"]["optimizer"]["max_epochs"],
                1,
            )

            self.assertEqual(
                settings["arguments"]["seed"],
                616,
            )

            self.assertEqual(
                settings["arguments"]["lambda_f"],
                0.001,
            )

            self.assertEqual(
                settings["arguments"]["lambda_w"],
                0.001,
            )

            # Verify selected checkpoint
            self.assertEqual(
                history["selected"]["gradient_work"],
                result.selected.gradient_work,
            )

            self.assertEqual(
                history["checkpoints"][0]["gradient_work"],
                0,
            )

            self.assertEqual(
                len(history["checkpoints"]),
                len(result.checkpoints),
            )

            self.assertIsNone(history["failure"])

            # Verify all selected parameter blocks
            with np.load(
                execution / "salr-616.npz"
            ) as params:

                for name in ("P", "Q", "W", "b"):

                    np.testing.assert_array_equal(
                        params[name],
                        getattr(
                            result.selected_params,
                            name,
                        ),
                    )

            # Verify computational counters
            self.assertEqual(
                history["gradient_work"],
                result.gradient_work,
            )

            self.assertEqual(
                history["gradient_evaluations"],
                result.gradient_evaluations,
            )

            self.assertEqual(
                history["function_evaluations"],
                result.function_evaluations,
            )

    # ========================================================
    # Test 2: Failed execution
    # ========================================================

    def test_failed_training_returns_nonzero_and_saves_failure_without_model(self):

        failure = "SALR produced non-finite sharpness"

        execution_result = self.invoke(
            failure=failure
        )

        self.assertEqual(
            execution_result["status"],
            1,
        )

        self.assertIn(
            f"Training failed: {failure}",
            execution_result["output"],
        )

        execution = self.get_single_execution()

        history = self.read_history(execution)

        self.assertEqual(
            history["failure"],
            failure,
        )

        self.assertIsNone(history["selected"])

        # No selected parameters means no model file
        self.assertFalse(
            (execution / "salr-616.npz").exists()
        )

        # Failed-run diagnostics must still be preserved
        self.assertEqual(
            len(history["diagnostics"]),
            len(self.reference_result.diagnostics),
        )

        self.assertEqual(
            history["gradient_work"],
            self.reference_result.gradient_work,
        )

        # Failure must also appear in the text report
        report = self.read_report(execution)

        self.assertIn(
            f"Training failed: {failure}",
            report,
        )

        self.assertIn(
            "SALR DIAGNOSTICS",
            report,
        )

    # ========================================================
    # Test 3: Smoke-test option
    # ========================================================

    def test_smoke_test_uses_one_epoch(self):

        execution_result = self.invoke(
            extra_args=[
                "--max-epochs", "50",
            ],
            smoke_test=True,
        )

        self.assertEqual(
            execution_result["status"],
            0,
        )

        optimizer_kwargs = execution_result[
            "optimizer_kwargs"
        ]

        # Smoke test overrides the requested number of epochs
        self.assertEqual(
            optimizer_kwargs["max_epochs"],
            1,
        )

        execution = self.get_single_execution()

        settings = self.read_execution_settings(
            execution
        )

        self.assertEqual(
            settings["arguments"]["optimizer"]["max_epochs"],
            1,
        )

    # ========================================================
    # Test 4: Custom optimizer hyperparameters
    # ========================================================

    def test_custom_hyperparameters_are_forwarded(self):

        execution_result = self.invoke(
            smoke_test=False,
            extra_args=[
                "--learning-rate", "0.5",
                "--probe-step-size", "0.02",
                "--ascent-steps", "3",
                "--descent-steps", "4",
                "--probe-interval", "5",
                "--max-epochs", "20",
            ],
        )

        self.assertEqual(
            execution_result["status"],
            0,
        )

        expected = {
            "learning_rate": 0.5,
            "probe_step_size": 0.02,
            "ascent_steps": 3,
            "descent_steps": 4,
            "probe_interval": 5,
            "max_epochs": 20,
        }

        self.assertEqual(
            execution_result["optimizer_kwargs"],
            expected,
        )

        execution = self.get_single_execution()

        settings = self.read_execution_settings(
            execution
        )

        self.assertEqual(
            settings["arguments"]["optimizer"],
            expected,
        )

        history = self.read_history(execution)

        self.assertEqual(
            history["optimizer_settings"],
            expected,
        )

    # ========================================================
    # Test 5: Custom regularization parameters
    # ========================================================

    def test_custom_regularization_is_forwarded(self):

        execution_result = self.invoke(
            extra_args=[
                "--lambda-f", "0.0005",
                "--lambda-w", "0.002",
            ],
        )

        self.assertEqual(
            execution_result["status"],
            0,
        )

        objective_args = execution_result[
            "objective_args"
        ]

        # PairwiseObjective(model, lambda_f, lambda_w)
        self.assertAlmostEqual(
            objective_args[1],
            0.0005,
        )

        self.assertAlmostEqual(
            objective_args[2],
            0.002,
        )

        execution = self.get_single_execution()

        settings = self.read_execution_settings(
            execution
        )

        history = self.read_history(execution)

        self.assertAlmostEqual(
            settings["arguments"]["lambda_f"],
            0.0005,
        )

        self.assertAlmostEqual(
            settings["arguments"]["lambda_w"],
            0.002,
        )

        self.assertAlmostEqual(
            history["settings"]["lambda_f"],
            0.0005,
        )

        self.assertAlmostEqual(
            history["settings"]["lambda_w"],
            0.002,
        )

    # ========================================================
    # Test 6: Gradient budget and monitoring interval
    # ========================================================

    def test_gradient_budget_and_monitoring_interval(self):

        execution_result = self.invoke()

        run_kwargs = execution_result["run_kwargs"]

        n_triplets = len(self.data.train_triplets)

        # Monitoring occurs every full-gradient equivalent
        self.assertEqual(
            run_kwargs["work_interval"],
            n_triplets,
        )

        # Default budget is 200 full-gradient equivalents
        self.assertEqual(
            run_kwargs["max_gradient_work"],
            200 * n_triplets,
        )

        self.assertEqual(
            run_kwargs["seed"],
            616,
        )

        # Verify a custom computational budget
        custom_result = self.invoke(
            extra_args=[
                "--max-full-gradient-equivalents",
                "25",
            ],
        )

        self.assertEqual(
            custom_result["run_kwargs"]["max_gradient_work"],
            25 * n_triplets,
        )

        # Verify unrestricted training
        unrestricted_result = self.invoke(
            extra_args=[
                "--no-gradient-budget",
            ],
        )

        self.assertIsNone(
            unrestricted_result["run_kwargs"]["max_gradient_work"]
        )

        self.assertEqual(
            unrestricted_result["status"],
            0,
        )

    # ========================================================
    # Test 7: Missing selected checkpoint
    # ========================================================

    def test_missing_checkpoint_returns_nonzero(self):

        execution_result = self.invoke(
            missing_checkpoint=True
        )

        self.assertEqual(
            execution_result["status"],
            1,
        )

        self.assertIn(
            "No valid checkpoint was selected",
            execution_result["output"],
        )

        execution = self.get_single_execution()

        history = self.read_history(execution)

        self.assertIsNone(history["selected"])
        self.assertIsNone(history["failure"])

        self.assertFalse(
            (execution / "salr-616.npz").exists()
        )

        # History must still be saved
        self.assertEqual(
            len(history["checkpoints"]),
            len(self.reference_result.checkpoints),
        )

    # ========================================================
    # Test 8: Complete SALR diagnostics
    # ========================================================

    def test_salr_diagnostics_are_saved(self):

        execution_result = self.invoke()

        self.assertEqual(
            execution_result["status"],
            0,
        )

        execution = self.get_single_execution()

        history = self.read_history(execution)

        diagnostics = history["diagnostics"]

        self.assertEqual(
            len(diagnostics),
            len(self.reference_result.diagnostics),
        )

        self.assertGreater(len(diagnostics), 0)

        # Verify all per-update diagnostics
        for saved, original in zip(
            diagnostics,
            self.reference_result.diagnostics,
        ):

            work, updates, values = original

            self.assertEqual(
                saved["gradient_work"],
                work,
            )

            self.assertEqual(
                saved["updates"],
                updates,
            )

            self.assertEqual(
                saved["values"],
                values,
            )

        # Verify the first probe
        first = diagnostics[0]["values"]

        self.assertAlmostEqual(
            first["learning_rate"],
            1.0,
        )

        self.assertAlmostEqual(
            first["base_learning_rate"],
            1.0,
        )

        self.assertTrue(
            first["probe_performed"]
        )

        self.assertEqual(
            first["probe_status"],
            "valid",
        )

        self.assertGreater(
            first["sharpness"],
            0,
        )

        self.assertGreater(
            first["median_sharpness"],
            0,
        )

        self.assertEqual(
            first["probe_gradient_work"],
            4,
        )

        self.assertEqual(
            first["sgd_gradient_work"],
            2,
        )

        self.assertEqual(
            first["probe_count"],
            1,
        )

        self.assertEqual(
            first["valid_probe_count"],
            1,
        )

        self.assertEqual(
            first["invalid_probe_count"],
            0,
        )

        # Verify work accounting
        probe_work = sum(
            d["values"]["probe_gradient_work"]
            for d in diagnostics
        )

        sgd_work = sum(
            d["values"]["sgd_gradient_work"]
            for d in diagnostics
        )

        self.assertEqual(
            probe_work + sgd_work,
            history["gradient_work"],
        )

    # ========================================================
    # Test 9: Readable training report
    # ========================================================

    def test_training_report_is_saved(self):

        execution_result = self.invoke()

        self.assertEqual(
            execution_result["status"],
            0,
        )

        execution = self.get_single_execution()

        report = self.read_report(execution)

        expected_sections = (
            "SALR PRELIMINARY TRAINING",
            "TRAINING RESULTS",
            "SELECTED CHECKPOINT",
            "SALR DIAGNOSTICS",
            "Training completed",
            "Ordinary validation metrics",
            "NDCG@10",
            "Recall@10",
            "Learned parameter norms",
            "Learning rate statistics",
            "Sharpness statistics",
            "Probe statistics",
            "Computational work breakdown",
            "Actual training data passes",
            "Gradient-equivalent passes",
        )

        for section in expected_sections:

            with self.subTest(section=section):

                self.assertIn(
                    section,
                    report,
                )


if __name__ == "__main__":

    unittest.main()
