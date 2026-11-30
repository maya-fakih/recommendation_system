"""Compatibility and orchestration tests without running training sweeps."""

import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from recommendation_system import tune
from recommendation_system.evaluation import RankingMetrics
from recommendation_system.experiments import Checkpoint, SEEDS
from recommendation_system.model import Parameters
from recommendation_system.tuning import analyze_regularization
from recommendation_system.tuning import configurations

_bcd = _regularization = _salr = search_spaces = tune

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


def checkpoint():
    return Checkpoint(
        gradient_work=2, updates=1, data_passes=1, elapsed_seconds=2,
        training_seconds=1, train_loss=.7, validation_loss=.8, penalty=.01,
        validation=RankingMetrics(.5, .4, 1), function_evaluations=3,
        hessian_evaluations=0, hessian_vector_products=0, hessian_triplet_work=0,
        hvp_triplet_work=0, completed_sweeps=0, accepted_block_updates=1,
        gradient_evaluations=1, total_function_evaluations=4,
    )


def fake_result(failed=False):
    cp = checkpoint()
    return SimpleNamespace(
        checkpoints=[cp], selected=None if failed else cp,
        selected_params=None if failed else Parameters(
            np.zeros((1, 2)), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2)),
        failure="synthetic failure" if failed else None, stopping_reason="failure" if failed else "completed",
        gradient_work=2, training_seconds=1., elapsed_seconds=2., diagnostics=[],
        block_history=[], hessian_evaluations=0, hessian_vector_products=0,
        hessian_triplet_work=0, hvp_triplet_work=0, completed_sweeps=0,
        accepted_block_updates=1,
    )


def salr_row(config, seed, stage="01_learning_rate", success=True):
    return {
        "configuration_id": _salr.configuration_id(config), **config,
        "stage": stage, "seed": seed, "success": success, "failure": None if success else "failed",
        "stopping_reason": "validation_patience", "selected_actual_training_data_passes": 1.,
        **{metric: 1. for metric in _salr.SUMMARY_METRICS},
    }


class UnifiedTuningTests(unittest.TestCase):
    def test_search_spaces_match_pre_refactor_fingerprints(self):
        base = _salr.BASE_CONFIGURATION
        gd = _bcd.config("gd", 10, 3)
        newton = _bcd.config("newton", 1, 3)
        fixtures = {
            "f58777641e31bacffb4bb3a409c5841925f6b7577403bd4b420953b78a4443a3": search_spaces.learning_rate_configurations(),
            "19ba84d8618716b501b646dc4f53a7907d7aa95ddd233a46f7dc5498bb089336": search_spaces.probe_step_configurations([base]),
            "a58aca4fdccbf6f17394862cff8949394bd8387a112d0a7cfed1a46238f5ade6": search_spaces.probe_count_configurations(base),
            "eea3961293206a33deff6e1b11bb5932bb09a104679fe8bde83b92e2d3d90c3c": search_spaces.probe_frequency_configurations(base),
        }
        fixtures.update({
            "25375ddc845de4f7acf647bc99d73594db654345fe0fdfc67366dd3cea0780f9": search_spaces.refinement_configurations(base),
            "4cedfdffe83f0c9d6498c56e36d71719a99ba1c6161d725101d1c4a88a51e28b": search_spaces.boundary_configurations(base, [base]),
            "92b20179de0cc1473a59040ae20ed14be8ad83d80f49a04482c0ab62de8efd92": search_spaces.SPACES,
            "0832684f2c706e4e089850cf01f2f077edb17f1c2d8911935297fa186a34be9a": gd,
            "53ee57cf7b83cd8955c73925a7d01beef0b6d6c54bb0aa29afc49b43dee6fee8": newton,
            "5bc050aaef64889a5ea768062407d9ec3680739376a0cb60cabf637e774e3594": list(search_spaces.neighbors(gd)),
            "472e13f7c804d4420695737ff87c1aea0cd375113152a04640374082e007c575": list(search_spaces.asymmetric(newton)),
            "7d226607e6166a2cad8f4ec33455171156b82321d5902b312dbc4e5fd1ba0768": list(search_spaces.sensitivity(newton)),
        })
        for expected, value in fixtures.items():
            self.assertEqual(digest(value), expected)
        self.assertEqual(_bcd.identity(gd), "0832684f2c706e4e0898")

    def test_salr_resume_uses_only_requested_stage_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            data_dir.mkdir()
            source = root / "salr"
            data = SimpleNamespace(train_triplets=[1, 2])
            args = ["--data", str(data_dir), "--output", str(source), "--provisional"]
            with patch.object(_salr, "load_data", return_value=data) as loader, \
                 patch.object(_salr, "tune_salr", return_value=[]), \
                 patch.object(_salr, "analyze_results"), contextlib.redirect_stdout(io.StringIO()):
                _salr.salr_tuning_main([*args, "--stage", "learning-rate"])
            loader.assert_called_once_with(data_dir, include_test=False)
            prior = [salr_row(_salr.BASE_CONFIGURATION, seed) for seed in SEEDS]
            _salr.save_progress(prior, source)
            before = snapshot(source)
            with patch.object(_salr, "load_data", return_value=data), \
                 patch.object(_salr, "train_salr") as train, \
                 patch.object(_salr, "summarize_salr_result",
                              side_effect=lambda **kw: salr_row(kw["config"], kw["seed"], kw["stage"])), \
                 contextlib.redirect_stdout(io.StringIO()):
                _salr.salr_tuning_main([*args, "--stage", "probe-count", "--resume"])
            self.assertEqual(train.call_count, 6)
            self.assertEqual(snapshot(source), before)
            continuation = next(root.glob("salr_resume_*"))
            rows = _salr.load_json(continuation / "all_runs.json")
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[:3], prior)
            self.assertTrue((continuation / "stages" / "03_probe_count.json").is_file())
            self.assertTrue((continuation / "03_probe_count" / "plots" / "validation_ndcg.png").is_file())

    def test_bcd_resume_preserves_failed_records_and_old_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "data"
            dataset.mkdir()
            source = root / "bcd"
            data = SimpleNamespace(Z=np.eye(2), q_index=np.array([0, 1]), train_triplets=[1, 2])
            spaces = {**_bcd.SPACES, "gd": ([1, 10], [1])}
            args = ["--data", str(dataset), "--output", str(source), "--solver", "gd",
                    "--stage", "coarse", "--lambda-f", "0.001", "--lambda-w", "0.002"]

            def execute(opt, *args, **kwargs):
                opt.reason = "validation_patience"
                opt.monitoring_history = []
                opt.extra_monitoring_seconds = 0.
                return fake_result(opt.p_optimizer_settings["learning_rate"] == 1 and kwargs["seed"] == 617)

            with patch.object(_bcd, "N", 2), patch.object(_bcd, "SPACES", spaces), \
                 patch.object(_bcd, "load_data", return_value=data) as loader, \
                 patch.object(_bcd, "run", side_effect=execute) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                _bcd.bcd_tuning_main(args)
                self.assertEqual(run.call_count, 6)
                loader.assert_called_once_with(dataset, include_test=False)
            before = snapshot(source)
            with patch.object(_bcd, "N", 2), patch.object(_bcd, "SPACES", spaces), \
                 patch.object(_bcd, "load_data", return_value=data), patch.object(_bcd, "run") as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                _bcd.bcd_tuning_main([*args, "--resume"])
                run.assert_not_called()
            self.assertEqual(snapshot(source), before)
            continuation = next(root.glob("bcd_resume_*"))
            with (continuation / "all_runs.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(row["success"] == "False" for row in rows), 1)
            self.assertTrue(all(int(row["total_gradient_work"]) == 2 for row in rows))
            second_before = snapshot(continuation)
            second_args = [*args]
            second_args[second_args.index(str(source))] = str(continuation)
            with patch.object(_bcd, "N", 2), patch.object(_bcd, "SPACES", spaces), \
                 patch.object(_bcd, "load_data", return_value=data), patch.object(_bcd, "run") as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                _bcd.bcd_tuning_main([*second_args, "--resume"])
                run.assert_not_called()
            self.assertEqual(snapshot(continuation), second_before)

            refinement_args = [*args]
            refinement_args[refinement_args.index("coarse")] = "refinement"
            refinement_args[refinement_args.index(str(source))] = str(continuation)
            new_config = _bcd.config("gd", 20, 1)
            with patch.object(_bcd, "N", 2), patch.object(_bcd, "SPACES", spaces), \
                 patch.object(_bcd, "load_data", return_value=data), \
                 patch.object(_bcd, "neighbors", return_value=[new_config]), \
                 patch.object(_bcd, "run", side_effect=execute) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                _bcd.bcd_tuning_main([*refinement_args, "--resume"])
                self.assertEqual(run.call_count, 3)
            refinement = next(path for path in root.glob(f"{continuation.name}_resume_*")
                              if (path / "stages" / "refined.json").is_file())
            self.assertEqual(json.loads((refinement / "stages" / "refined.json").read_text()), [new_config])
            (refinement / "stages" / "refined.json").unlink()
            refinement_args[refinement_args.index(str(continuation))] = str(refinement)
            with patch.object(_bcd, "N", 2), patch.object(_bcd, "SPACES", spaces), \
                 patch.object(_bcd, "load_data", return_value=data), patch.object(_bcd, "run") as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                _bcd.bcd_tuning_main([*refinement_args, "--resume"])
                run.assert_not_called()

    def test_regularization_resume_skips_successes_and_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "regularization"
            data = SimpleNamespace(train_triplets=[1, 2])
            pairs = ((.001, .001), (.002, .001))
            with patch.object(_regularization, "N_TRAIN_TRIPLETS", 2), \
                 patch.object(_regularization, "run_experiment",
                              side_effect=lambda data, name, lf, lw: fake_result(lf == .002)) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                _regularization.tune_regularization(data, ["SALR"], source, pairs)
                self.assertEqual(run.call_count, 2)
            before = snapshot(source)
            with patch.object(_regularization, "N_TRAIN_TRIPLETS", 2), \
                 patch.object(_regularization, "run_experiment") as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                rows = _regularization.tune_regularization(data, ["SALR"], source, pairs, resume=True)
                run.assert_not_called()
            self.assertEqual(snapshot(source), before)
            self.assertEqual([row["success"] for row in rows], [True, False])
            self.assertEqual(rows[1]["failure"], "synthetic failure")

    def test_regularization_official_selection_requires_all_four_optimizers(self):
        rows = [dict(optimizer=name, seed=616, lambda_f=.001, lambda_w=.001, success=True,
                     validation_ndcg=.5, validation_recall=.4, validation_loss=.8,
                     selected_gradient_work=2, training_seconds=1, selected_training_seconds=.5)
                for name in ("SALR", "BCD")]
        summary = analyze_regularization.summarize_pairs(pd.DataFrame(rows))
        self.assertTrue(analyze_regularization.select_best_pair(summary)["provisional"])
        rows.extend([{**rows[0], "optimizer": name} for name in ("SGD", "SAM")])
        summary = analyze_regularization.summarize_pairs(pd.DataFrame(rows))
        self.assertFalse(analyze_regularization.select_best_pair(summary)["provisional"])

    def test_cli_rejects_missing_optimizers_before_loading_data(self):
        with patch.object(_regularization, "resolve_optimizers", side_effect=ValueError("SAM unavailable")), \
             patch.object(_regularization, "load_data") as load, \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            tune.main(["--optimizer", "all", "--stage", "regularization"])
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()

    def test_sgd_and_sam_are_registered_with_fresh_factories(self):
        self.assertEqual(set(configurations.resolve_optimizers("all")), {"SGD", "SAM", "SALR", "BCD"})
        for name in ("SGD", "SAM"):
            self.assertIsNot(configurations.OPTIMIZER_FACTORIES[name](),
                             configurations.OPTIMIZER_FACTORIES[name]())

    def test_registered_optimizer_dispatches_without_runner_changes(self):
        entrypoint = unittest.mock.Mock(return_value=7)
        name = "EXAMPLE"
        self.addCleanup(configurations.OPTIMIZER_FACTORIES.pop, name)
        self.addCleanup(configurations.OPTIMIZER_SETTINGS.pop, name)
        self.addCleanup(configurations.HYPERPARAMETER_TUNERS.pop, name)
        configurations.register_optimizer(name, lambda: object(), {"setting": 1})
        configurations.register_hyperparameter_tuner(name, entrypoint, ("custom",))
        self.assertEqual(tune.main(["--optimizer", name, "--stage", "custom", "--data", "data"]), 7)
        entrypoint.assert_called_once_with(["--stage", "custom", "--data", "data"])

    def test_cli_dispatches_existing_strategies_and_resume(self):
        for optimizer in ("SALR", "BCD"):
            callback = unittest.mock.Mock(return_value=0)
            _, stages = configurations.HYPERPARAMETER_TUNERS[optimizer]
            with patch.dict(configurations.HYPERPARAMETER_TUNERS, {optimizer: (callback, stages)}):
                self.assertEqual(tune.main(["--optimizer", optimizer, "--stage", "hyperparameters",
                                            "--output", "results", "--resume"]), 0)
            callback.assert_called_once_with(["--stage", "all", "--output", "results", "--resume"])
        with patch.object(_regularization, "regularization_tuning_main", return_value=0) as callback:
            self.assertEqual(tune.main(["--optimizer", "SALR", "--stage", "regularization",
                                        "--resume"]), 0)
        callback.assert_called_once_with(["--optimizer", "SALR", "--resume"])

    def test_salr_individual_stage_requires_or_reuses_its_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaisesRegex(ValueError, "missing prerequisite"):
                _salr.tune_salr(None, .001, .002, output, [], stage="probe-frequency")
            configs = search_spaces.probe_frequency_configurations(_salr.BASE_CONFIGURATION)
            _salr.save_json(configs, output / "stages" / "04_probe_frequency.json")
            rows = [salr_row(config, seed, "04_probe_frequency")
                    for config in configs for seed in SEEDS]
            with patch.object(_salr, "train_salr") as train, contextlib.redirect_stdout(io.StringIO()):
                _salr.tune_salr(None, .001, .002, output, rows, stage="probe-frequency")
            train.assert_not_called()
            self.assertFalse((output / "stages" / "01_learning_rate.json").exists())

    def test_salr_legacy_csv_can_be_resumed_without_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            data_dir.mkdir()
            source = root / "salr"
            data = SimpleNamespace(train_triplets=[1, 2])
            args = ["--data", str(data_dir), "--output", str(source), "--provisional"]
            with patch.object(_salr, "load_data", return_value=data), \
                 patch.object(_salr, "tune_salr", return_value=[]), \
                 patch.object(_salr, "analyze_results"), contextlib.redirect_stdout(io.StringIO()):
                _salr.salr_tuning_main([*args, "--stage", "learning-rate"])
            rows = [salr_row(config, seed, "04_probe_frequency")
                    for config in search_spaces.probe_frequency_configurations(_salr.BASE_CONFIGURATION)
                    for seed in SEEDS]
            for row in rows:
                for key in ("selected_updates", "selected_gradient_work", "total_gradient_work"):
                    row[key] = int(row[key])
            _salr.save_csv(rows, source / "all_runs.csv")
            _salr.save_json(search_spaces.probe_frequency_configurations(_salr.BASE_CONFIGURATION),
                            source / "stages" / "04_probe_frequency.json")
            before = snapshot(source)
            with patch.object(_salr, "load_data", return_value=data), \
                 patch.object(_salr, "train_salr") as train, contextlib.redirect_stdout(io.StringIO()):
                _salr.salr_tuning_main([*args, "--stage", "probe-frequency", "--resume"])
            train.assert_not_called()
            self.assertEqual(snapshot(source), before)
            continuation = next(root.glob("salr_resume_*"))
            self.assertEqual(len(_salr.load_json(continuation / "all_runs.json")), len(rows))


if __name__ == "__main__":
    unittest.main()
