import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.evaluate_baseline import evaluate_random, main


class EvaluateBaselineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results_dir = Path(directory.name) / "results"
        self.data = Dataset(
            Z=np.array([[1., 0.], [0., 1.], [1., 1.], [1., 0.]]),
            q_index=np.array([0, 1, 2, -1]),
            catalogs={"ordinary": np.array([0, 1, 2]), "cold_validation": np.array([3])},
            reviewed={0: {0}, 1: {1}},
            positives={0: {0}, 1: {1}},
            train_triplets=np.empty((0, 3), dtype=int),
            validation_triplets=np.empty((0, 3), dtype=int),
            relevant={
                ("ordinary", "validation"): {0: {1}},
                ("cold", "validation"): {0: {3}},
            },
            n_users=2,
        )

    def run_main(self, args):
        output = io.StringIO()
        with (
            patch("sys.argv", ["evaluate_baseline", *args]),
            patch("recommendation_system.evaluate_baseline.load_data", return_value=self.data),
            patch("recommendation_system.evaluate_baseline.load_product_titles",
                  return_value={0: "Zero", 1: "One", 2: "Two", 3: "Cold"}),
            patch("recommendation_system.evaluate_baseline.save_results") as save_results,
            patch("recommendation_system.evaluate_baseline.random_stability_analysis",
                  return_value=[evaluate_random(self.data, repetitions=3)]),
            patch("recommendation_system.evaluate_baseline.RESULTS_DIR", self.results_dir),
            contextlib.redirect_stdout(output),
        ):
            main()
        saved = {call.args[1]: call.args[0] for call in save_results.call_args_list}
        return output.getvalue(), saved

    def test_default_displays_all_users_with_and_without_labels(self):
        output, metrics = self.run_main([])
        first, second = output.split("POPULARITY RECOMMENDATIONS")[1:]
        self.assertIn("Customer ID: 0", first)
        self.assertIn("Relevant products retrieved: 1", first)
        self.assertNotIn("Product ID: 0", first)
        self.assertIn("Customer ID: 1", second)
        self.assertNotIn("Product ID: 1", second)
        self.assertIn("Relevant: N/A", second)
        self.assertIn("Validation relevance not available for this customer", second)
        self.assertEqual(metrics["popularity_validation.csv"][0]["n_users"], 1)
        self.assertEqual(metrics["popularity_validation.csv"][0]["recall_at_10"], 1.0)
        self.assertEqual(metrics["description_validation.csv"][0]["n_users"], 1)
        self.assertEqual(metrics["description_validation.csv"][0]["recall_at_10"], 1.0)
        self.assertEqual(
            set(metrics),
            {"popularity_validation.csv", "random_validation.csv",
             "random_stability.csv", "description_validation.csv"},
        )
        descriptions = output.split("DESCRIPTION SIMILARITY RECOMMENDATIONS")[1:]
        self.assertEqual(len(descriptions), 2)
        self.assertIn("Customer ID: 0", descriptions[0])
        self.assertIn("Customer ID: 1", descriptions[1])
        self.assertIn("Validation relevance not available", descriptions[1])

    def test_saves_complete_output_separately_for_each_run(self):
        output, _ = self.run_main([])
        files = list(self.results_dir.glob("evaluate_baseline_*.txt"))
        self.assertEqual(len(files), 1)
        saved = files[0].read_text(encoding="utf-8")
        self.assertEqual(output, saved + f"\nBaseline report saved to: {files[0]}\n")
        self.assertIn("Customer ID: 0", saved)
        self.assertIn("Customer ID: 1", saved)
        self.assertIn("POPULARITY BASELINE RESULTS", saved)
        self.assertIn("RANDOM BASELINE RESULTS", saved)
        self.assertIn("DESCRIPTION SIMILARITY BASELINE RESULTS", saved)
        self.assertIn("Evaluated customers: 1", saved)
        self.run_main(["--user", "1"])
        self.assertEqual(len(list(self.results_dir.glob("evaluate_baseline_*.txt"))), 2)
        self.assertEqual(files[0].read_text(encoding="utf-8"), saved)

    def test_single_user_does_not_change_aggregate_metrics(self):
        _, all_metrics = self.run_main([])
        output, single_metrics = self.run_main(["--user", "1"])
        self.assertIn("Customer ID: 1", output)
        self.assertNotIn("Customer ID: 0", output)
        self.assertEqual(single_metrics, all_metrics)

    def test_invalid_user_is_rejected(self):
        for user in ("-1", "2"):
            with self.subTest(user=user), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.run_main(["--user", user])
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
