"""Smoke tests for the unified training and evaluation entry points."""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recommendation_system import evaluation, train
from recommendation_system.data import Dataset


class ConsolidatedEntrypointTests(unittest.TestCase):
    def test_training_dispatches_optimizer_options(self):
        for optimizer, entrypoint in (("SALR", "salr_training_main"), ("BCD", "bcd_training_main")):
            with self.subTest(optimizer=optimizer), patch.object(train, entrypoint, return_value=0) as run:
                self.assertEqual(train.main(["--optimizer", optimizer, "--seed", "616"]), 0)
                run.assert_called_once_with(["--seed", "616"])

    def test_evaluation_dispatches_requested_mode(self):
        for mode, entrypoint in (("baseline", "baseline_main"), ("bcd", "bcd_evaluation_main"),
                                 ("selected", "selected_main")):
            with self.subTest(mode=mode), patch.object(evaluation, entrypoint) as run:
                evaluation.main(["--mode", mode, "--option", "value"])
                run.assert_called_once_with(["--option", "value"])

    def test_selected_model_evaluation_uses_saved_models_and_test_data(self):
        data = Dataset(
            Z=np.array([[1., 0.], [0., 1.], [1., 1.]]),
            q_index=np.array([0, 1, -1]),
            catalogs={"ordinary": np.array([0, 1]), "cold_validation": np.array([2]),
                      "cold_test": np.array([2])},
            reviewed={}, positives={0: {0}},
            train_triplets=np.empty((0, 3), dtype=int),
            validation_triplets=np.empty((0, 3), dtype=int),
            relevant={("ordinary", "validation"): {0: {1}}, ("ordinary", "test"): {0: {1}},
                      ("cold", "validation"): {0: {2}}, ("cold", "test"): {0: {2}}},
            n_users=1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "selected.npz"
            np.savez(model, P=np.ones((1, 2)), Q=np.ones((2, 2)),
                     W=np.ones((2, 2)), b=np.zeros(2))
            output = root / "evaluation"
            args = ["--mode", "selected", "--output", str(output), "--random-repetitions", "2"]
            for seed in (616, 617, 618):
                args.extend(["--model", "SALR", str(seed), str(model)])
            with patch.object(evaluation, "load_data", return_value=data) as load, \
                 contextlib.redirect_stdout(io.StringIO()):
                evaluation.main(args)
            load.assert_called_once_with(Path("data"), include_test=True)
            with (output / "evaluation.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 18)
            self.assertEqual({row["task"] for row in rows}, {"ordinary", "cold"})
            self.assertEqual({row["split"] for row in rows}, {"validation", "test"})
            self.assertTrue((output / "evaluation_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
