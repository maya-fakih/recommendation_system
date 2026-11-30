import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.model import Parameters
from recommendation_system.ordinary_recommendation import main


class OrdinaryRecommendationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results_dir = Path(directory.name) / "results"
        self.data = Dataset(
            Z=np.array([[1.0], [2.0], [3.0]]),
            q_index=np.array([0, 1, 2]),
            catalogs={"ordinary": np.array([0, 1, 2])},
            reviewed={0: {0}, 1: {1}},
            positives={0: {0}},
            train_triplets=np.empty((0, 3), dtype=int),
            validation_triplets=np.empty((0, 3), dtype=int),
            relevant={("ordinary", "validation"): {0: {1}}},
            n_users=2,
        )
        self.params = Parameters(
            P=np.array([[1.0], [1.0]]),
            Q=np.zeros((3, 1)),
            W=np.zeros((1, 1)),
            b=np.array([3.0, 2.0, 1.0]),
        )

    def run_main(self, args):
        output = io.StringIO()
        with (
            patch("sys.argv", ["ordinary_recommendation", *args]),
            patch("recommendation_system.ordinary_recommendation.load_data", return_value=self.data),
            patch("recommendation_system.ordinary_recommendation.load_product_titles",
                  return_value={0: "Zero", 1: "One", 2: "Two"}),
            patch("recommendation_system.ordinary_recommendation.load_trained_parameters",
                  return_value=self.params) as load_params,
            patch("recommendation_system.ordinary_recommendation.RESULTS_DIR", self.results_dir),
            contextlib.redirect_stdout(output),
        ):
            main()
        return output.getvalue(), load_params

    def test_default_recommends_for_all_users_and_loads_each_model_once(self):
        output, load_params = self.run_main([])
        self.assertEqual(load_params.call_count, 3)
        first, second = output.split("CUSTOMER INFORMATION")[1:]
        self.assertIn("Customer ID: 0", first)
        self.assertIn("Relevant products retrieved: 1", first)
        self.assertNotIn("Product ID: 0", first)
        self.assertIn("Customer ID: 1", second)
        self.assertIn("Validation relevance not available for this customer", second)
        self.assertIn("Relevant: N/A", second)
        self.assertNotIn("Product ID: 1", second)

    def test_saves_complete_output_separately_for_each_run(self):
        output, _ = self.run_main(["--solver", "armijo"])
        files = list(self.results_dir.glob("ordinary_recommendation_*.txt"))
        self.assertEqual(len(files), 1)
        saved = files[0].read_text(encoding="utf-8")
        self.assertEqual(output, saved + f"\nRecommendations saved to: {files[0]}\n")
        self.assertIn("Relevant product 1: Rank", saved)
        self.assertIn("Customer ID: 1", saved)

        self.run_main(["--user", "1", "--solver", "armijo"])
        self.assertEqual(len(list(self.results_dir.glob("ordinary_recommendation_*.txt"))), 2)
        self.assertEqual(files[0].read_text(encoding="utf-8"), saved)

    def test_single_user_without_validation_labels(self):
        self.data.relevant = {}
        output, load_params = self.run_main(["--user", "1", "--solver", "armijo"])
        self.assertEqual(load_params.call_count, 1)
        self.assertIn("Customer ID: 1", output)
        self.assertNotIn("Customer ID: 0", output)
        self.assertIn("Validation relevance not available for this customer", output)

    def test_invalid_user_is_rejected(self):
        for user in ("-1", "2"):
            with self.subTest(user=user), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.run_main(["--user", user])
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
