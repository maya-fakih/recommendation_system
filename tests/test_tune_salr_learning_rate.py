import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from recommendation_system.tuning import tune_salr_learning_rate as tuner


class SALRLearningRateOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name) / "results" / "salr_lr_pilot"

    def test_new_and_empty_directories_are_used(self):
        first = tuner.create_results_directory(self.base)
        self.assertEqual(first, self.base)
        self.assertTrue((first / "configurations.json").is_file())
        second = self.base.with_name("salr_lr_pilot_2")
        second.mkdir()
        self.assertEqual(tuner.create_results_directory(self.base), second)
        self.assertTrue((second / "configurations.json").is_file())
        self.assertEqual(
            tuner.create_results_directory(self.base),
            self.base.with_name("salr_lr_pilot_3"),
        )

    def test_occupied_names_are_preserved_and_next_available_used(self):
        self.base.mkdir(parents=True)
        original = self.base / "old_results.txt"
        original.write_text("keep", encoding="utf-8")
        second = self.base.with_name("salr_lr_pilot_2")
        second.write_text("also keep", encoding="utf-8")
        third = self.base.with_name("salr_lr_pilot_3")
        third.mkdir()
        self.assertEqual(tuner.create_results_directory(self.base), third)
        self.assertEqual(original.read_text(encoding="utf-8"), "keep")
        self.assertEqual(second.read_text(encoding="utf-8"), "also keep")
        self.assertTrue((third / "configurations.json").is_file())

    def test_search_and_analysis_use_the_same_numbered_directory(self):
        self.base.mkdir(parents=True)
        marker = self.base / "previous.txt"
        marker.write_text("preserved", encoding="utf-8")

        def summarize(_result, rate):
            return {
                "learning_rate": rate, "success": True,
                "validation_ndcg": rate / 10, "validation_recall": 0.5,
                "validation_loss": 0.7, "selected_gradient_work": 256,
                "training_seconds": 1.0, "invalid_probes": 0,
            }

        with (
            patch.object(tuner, "RESULTS_DIR", self.base),
            patch.object(tuner, "LEARNING_RATES", (1.0, 2.0)),
            patch.object(tuner, "load_data", return_value=object()),
            patch.object(tuner, "train_salr") as train,
            patch.object(tuner, "summarize_result", side_effect=summarize),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            status = tuner.main()

        destination = self.base.with_name("salr_lr_pilot_2")
        self.assertEqual(status, 0)
        self.assertEqual(marker.read_text(encoding="utf-8"), "preserved")
        self.assertEqual(
            [call.kwargs["output_directory"] for call in train.call_args_list],
            [destination / "lr_1", destination / "lr_2"],
        )
        for name in ("configurations.json", "all_runs.csv", "ranked_results.csv",
                     "best_learning_rate.json"):
            self.assertTrue((destination / name).is_file(), name)
        best = json.loads((destination / "best_learning_rate.json").read_text(encoding="utf-8"))
        self.assertEqual(best["learning_rate"], 2.0)
        self.assertIn(str(destination), output.getvalue())


if __name__ == "__main__":
    unittest.main()
