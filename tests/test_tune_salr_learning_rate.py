"""Tests for the consolidated SALR learning-rate stage."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recommendation_system import tune


class SALRLearningRateTests(unittest.TestCase):
    def test_learning_rate_grid_preserves_other_settings(self):
        configurations = tune.learning_rate_configurations()
        self.assertEqual([config["learning_rate"] for config in configurations],
                         [0.1, 1.0, 5.0, 10.0, 20.0, 50.0])
        for config in configurations:
            self.assertEqual(
                {key: value for key, value in config.items() if key != "learning_rate"},
                {key: value for key, value in tune.BASE_CONFIGURATION.items() if key != "learning_rate"},
            )

    def test_nonempty_new_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            output = root / "output"
            output.mkdir()
            marker = output / "previous.txt"
            marker.write_text("preserve", encoding="utf-8")
            with patch.object(tune, "load_data") as load, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(FileExistsError):
                    tune.salr_tuning_main(["--data", str(data), "--output", str(output),
                                           "--stage", "learning-rate", "--provisional"])
            load.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_learning_rate_stage_runs_each_configuration_for_three_seeds(self):
        def summarize(**kwargs):
            return {
                "configuration_id": tune.configuration_id(kwargs["config"]),
                **kwargs["config"], "stage": kwargs["stage"], "seed": kwargs["seed"],
                "success": True, "stopping_reason": "validation_patience",
                **{key: 1.0 for key in tune.SUMMARY_METRICS},
            }

        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(tune, "train_salr") as train, \
             patch.object(tune, "summarize_salr_result", side_effect=summarize), \
             patch.object(tune, "plot_stage"), contextlib.redirect_stdout(io.StringIO()):
            output = Path(temporary)
            rows = tune.tune_salr(SimpleNamespace(train_triplets=[1]), .001, .002,
                                  output, [], stage="learning-rate")
            self.assertEqual(len(rows), 18)
            self.assertEqual(train.call_count, 18)
            self.assertEqual(
                {(call.kwargs["learning_rate"], call.kwargs["seed"]) for call in train.call_args_list},
                {(rate, seed) for rate in tune.LEARNING_RATES for seed in tune.SEEDS},
            )
            self.assertTrue((output / "all_runs.json").is_file())
            self.assertTrue((output / "stages" / "01_learning_rate.json").is_file())
            self.assertFalse((output / "stages" / "02_probe_step_size.json").exists())


if __name__ == "__main__":
    unittest.main()
