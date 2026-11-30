import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recommendation_system.tuning import tune_salr as tuner


def make_row(config, seed, stage="01_learning_rate"):
    return {
        "configuration_id": tuner.configuration_id(config),
        **config,
        "stage": stage,
        "seed": seed,
        "success": True,
        "stopping_reason": "validation_patience",
        "gradient_evaluations": 3,
        "selected_actual_training_data_passes": 1.0,
        **{metric: 1.0 for metric in tuner.SUMMARY_METRICS},
    }


class ProbeCountTuningTests(unittest.TestCase):
    def test_resume_reuses_previous_runs_and_only_runs_probe_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "provisional"
            args = [
                "tune_salr", "--stage", "probe-count", "--output", str(output)
            ]
            data = SimpleNamespace(train_triplets=[1, 2, 3])

            # Create the same manifest that a new experiment would create.
            with (
                patch.object(sys, "argv", args),
                patch.object(tuner, "load_data", return_value=data),
                patch.object(tuner, "tune_salr", return_value=[]),
                patch.object(tuner, "analyze_results"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                tuner.main()

            manifest = tuner.load_json(output / "configurations.json")
            self.assertTrue(manifest["provisional"])
            self.assertIn("data_hashes", manifest)
            self.assertEqual(
                (manifest["lambda_f"], manifest["lambda_w"]), (0.001, 0.002)
            )
            self.assertEqual(manifest["seeds"], [616, 617, 618])
            manifest.pop("data_hashes")
            tuner.save_json(manifest, output / "configurations.json")

            base = tuner.BASE_CONFIGURATION.copy()
            prior_rows = [make_row(base, seed) for seed in tuner.SEEDS]
            tuner.save_progress(prior_rows, output)
            plot = output / "01_learning_rate" / "plots" / "existing.png"
            checkpoint = (
                output / "runs" / tuner.configuration_id(base)
                / "seed_616" / "history.csv"
            )
            for path in (plot, checkpoint):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"preserve")

            def summarize(**kwargs):
                return make_row(kwargs["config"], kwargs["seed"], kwargs["stage"])

            with (
                patch.object(sys, "argv", [*args, "--resume"]),
                patch.object(tuner, "load_data", return_value=data),
                patch.object(tuner, "train_salr") as train,
                patch.object(tuner, "summarize_result", side_effect=summarize),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(tuner.main(), 0)
                self.assertEqual(train.call_count, 6)
                calls = train.call_args_list
                self.assertEqual(
                    {
                        (c.kwargs["ascent_steps"], c.kwargs["descent_steps"], c.kwargs["seed"])
                        for c in calls
                    },
                    {
                        (count, count, seed)
                        for count in (3, 5) for seed in (616, 617, 618)
                    },
                )
                for call in calls:
                    self.assertEqual(call.kwargs["learning_rate"], 20.0)
                    self.assertEqual(call.kwargs["probe_step_size"], 0.01)
                    self.assertEqual(call.kwargs["probe_interval"], 2)
                    self.assertEqual(
                        (call.kwargs["lambda_f"], call.kwargs["lambda_w"]),
                        (0.001, 0.002),
                    )
                    self.assertEqual(call.kwargs["max_epochs"], tuner.MAX_EPOCHS)
                    self.assertIs(call.kwargs["early_stopping"], tuner.EARLY_STOPPING)
                    self.assertEqual(
                        call.kwargs["max_full_gradient_equivalents"],
                        tuner.MAX_FULL_GRADIENT_EQUIVALENTS,
                    )
                self.assertTrue(
                    (output / "03_probe_count" / "plots" / "validation_ndcg.png").is_file()
                )
                self.assertEqual(tuner.main(), 0)
                self.assertEqual(train.call_count, 6)

            rows = tuner.load_json(output / "all_runs.json")
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[:3], prior_rows)
            plan = tuner.load_json(output / "stages" / "03_probe_count.json")
            self.assertEqual(
                [(c["ascent_steps"], c["descent_steps"]) for c in plan],
                [(1, 1), (3, 3), (5, 5)],
            )
            self.assertEqual(plot.read_bytes(), b"preserve")
            self.assertEqual(checkpoint.read_bytes(), b"preserve")

    def test_incompatible_saved_plan_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            plan = output / "stages" / "03_probe_count.json"
            plan.parent.mkdir()
            original = json.dumps([dict(tuner.BASE_CONFIGURATION, learning_rate=50.0)])
            plan.write_text(original, encoding="utf-8")
            with patch.object(tuner, "train_salr") as train:
                with self.assertRaisesRegex(ValueError, "saved probe-count plan"):
                    tuner.tune_salr(None, 0.001, 0.002, output, [], stage="probe-count")
                train.assert_not_called()
            self.assertEqual(plan.read_text(encoding="utf-8"), original)

    def test_standalone_probe_count_rejects_other_regularization(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "provisional regularization"):
                tuner.tune_salr(None, 0.001, 0.003, Path(temporary), [], stage="probe-count")


if __name__ == "__main__":
    unittest.main()
