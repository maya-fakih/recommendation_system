"""Smoke tests for the unified training and evaluation entry points."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recommendation_system import evaluation, train, tune
from recommendation_system.data import Dataset
from recommendation_system.sam import SAM
from recommendation_system.sgd.sgd import SGD


class ConsolidatedEntrypointTests(unittest.TestCase):
    def test_final_training_preflights_bcd_before_loading_data(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(train, "load_data") as load, \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train.main(["--optimizer", "all", "--bcd-configuration",
                        str(Path(temporary) / "missing.json")])
        load.assert_not_called()

    def test_final_bcd_selection_requires_complete_configuration(self):
        config = {"solver": "armijo", "p": {"alpha_0": 1.0}, "qwb": {"alpha_0": 2.0}}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best_configuration.json"
            runs = [{"seed": seed, "success": True} for seed in (616, 617, 618)]
            for eligible, records in ((False, runs), (True, runs[:2])):
                path.write_text(json.dumps({"provisional": True, "configuration": config,
                                            "summary": {"eligible": eligible}, "selected_runs": records}))
                with self.assertRaises(ValueError):
                    train.load_bcd_configuration(path)
            selected = {"provisional": True, "configuration": config,
                        "summary": {"eligible": True}, "selected_runs": runs}
            path.write_text(json.dumps(selected))
            self.assertEqual(train.load_bcd_configuration(path), selected)

    def test_final_training_all_seeds_uses_validation_only(self):
        data = unittest.mock.Mock()
        data.train_triplets = [None] * 5436
        result = unittest.mock.Mock(failure=None, selected=object(), selected_params=object())
        config = {"configuration": {"solver": "gd", "p": {}, "qwb": {}}}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(train, "load_bcd_configuration", return_value=config), \
             patch.object(train, "load_data", return_value=data) as load, \
             patch.object(train, "train_final", return_value=result) as run:
            self.assertEqual(train.main(["--optimizer", "all", "--output", temporary]), 0)
        load.assert_called_once_with(Path("data"), include_test=False)
        self.assertEqual([(call.args[1], call.args[2]) for call in run.call_args_list],
                         [(name, seed) for name in ("SGD", "SAM", "SALR", "BCD")
                          for seed in (616, 617, 618)])

    def test_final_runs_persist_history_and_selected_parameters(self):
        triplets = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
        data = Dataset(
            Z=np.eye(2), q_index=np.array([0, 1]), catalogs={"ordinary": np.array([0, 1])},
            reviewed={}, positives={}, train_triplets=triplets, validation_triplets=triplets,
            relevant={("ordinary", "validation"): {0: {0}}}, n_users=1,
        )
        bcd = {"provisional": True,
               "configuration": {"solver": "gd", "p": {"learning_rate": 1., "max_iterations": 1},
                                 "qwb": {"learning_rate": 1., "max_iterations": 1}}}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(train, "N_TRAIN_TRIPLETS", 3), patch.object(tune, "N", 3), \
             patch.object(train, "create_sgd", return_value=SGD(2., 256, 6)), \
             patch.object(train, "create_sam", return_value=SAM(2., 1., 1, 256, 6)), \
             patch.object(train, "FINAL_SALR_SETTINGS", {
                 "learning_rate": 2., "probe_step_size": .01, "ascent_steps": 1,
                 "descent_steps": 1, "probe_interval": 2, "max_epochs": 1,
             }), patch.dict(train.BCD_TUNING_DEFAULTS, {"max_sweeps": 1}):
            for name in ("SGD", "SAM", "SALR", "BCD"):
                with self.subTest(name=name), contextlib.redirect_stdout(io.StringIO()):
                    result = train.train_final(data, name, 616, Path(temporary), bcd, Path("best.json"))
                    self.assertIsNone(result.failure)
                    self.assertIsNotNone(result.selected)
                    root = Path(temporary) / name.lower() / "seed_616"
                    history = json.loads((root / f"{name.lower()}-616.json").read_text())
                    self.assertTrue(history["success"])
                    self.assertEqual(history["stopping_reason"], {
                        "SGD": "gradient_budget", "SAM": "max_epochs",
                        "SALR": "max_epochs", "BCD": "safety_max_sweeps",
                    }[name])
                    self.assertEqual(history["settings"]["work_interval"], 3)
                    self.assertEqual(history["selected_checkpoint_index"], 1)
                    self.assertTrue((root / f"{name.lower()}-616.npz").is_file())
                    if name in ("SGD", "SAM"):
                        self.assertEqual(history["selected"]["actual_training_data_passes"], 1.)
                    if name == "SALR":
                        self.assertTrue(history["diagnostics"][0]["probe_performed"])
                    if name == "BCD":
                        self.assertTrue(history["block_history"])

    def test_sgd_gradient_tolerance_is_reported(self):
        triplets = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
        data = Dataset(
            Z=np.eye(2), q_index=np.array([0, 1]), catalogs={"ordinary": np.array([0, 1])},
            reviewed={}, positives={}, train_triplets=triplets, validation_triplets=triplets,
            relevant={("ordinary", "validation"): {0: {0}}}, n_users=1,
        )
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(train, "N_TRAIN_TRIPLETS", 3), \
             patch.object(train, "create_sgd", return_value=SGD(2., 256, 9, gradient_tolerance=1e6)), \
             contextlib.redirect_stdout(io.StringIO()):
            result = train.train_final(data, "SGD", 616, Path(temporary))
            history = json.loads((Path(temporary) / "sgd" / "seed_616" / "sgd-616.json").read_text())
        self.assertEqual(result.stopping_reason, "gradient_tolerance")
        self.assertTrue(any("full_gradient_norm" in row for row in history["diagnostics"]))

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
