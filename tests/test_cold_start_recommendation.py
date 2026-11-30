import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.model import Parameters
from recommendation_system.cold_start_recommendation import main


class ColdStartRecommendationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results_dir = Path(directory.name) / "results"
        self.data = Dataset(
            Z=np.array([[0.0], [1.0], [2.0]]),
            q_index=np.array([0, -1, -1]),
            catalogs={"cold_validation": np.array([1, 2])},
            reviewed={0: {0}, 1: {0}},
            positives={0: {0}},
            train_triplets=np.empty((0, 3), dtype=int),
            validation_triplets=np.empty((0, 3), dtype=int),
            relevant={("cold", "validation"): {0: {1}}},
            n_users=2,
        )
        self.params = Parameters(
            P=np.array([[1.0], [-1.0]]),
            Q=np.zeros((1, 1)),
            W=np.ones((1, 1)),
            b=np.zeros(1),
        )

    def run_main(self, args):
        output = io.StringIO()
        with (
            patch("sys.argv", ["cold_start_recommendation", *args]),
            patch("recommendation_system.cold_start_recommendation.load_data", return_value=self.data),
            patch("recommendation_system.cold_start_recommendation.load_product_titles",
                  return_value={0: "Zero", 1: "One", 2: "Two"}),
            patch("recommendation_system.cold_start_recommendation.load_trained_parameters",
                  return_value=self.params) as load_params,
            patch("recommendation_system.cold_start_recommendation.RESULTS_DIR", self.results_dir),
            contextlib.redirect_stdout(output),
        ):
            main()
        return output.getvalue(), load_params

    def test_default_all_users_and_saved_report(self):
        output, load_params = self.run_main([])
        self.assertEqual(load_params.call_count, 3)
        first, second = output.split("CUSTOMER INFORMATION")[1:]
        self.assertIn("Customer ID: 0", first)
        self.assertLess(first.index("Product ID: 2"), first.index("Product ID: 1"))
        self.assertIn("Relevant product 1: Rank 2 / 2", first)
        self.assertIn("Customer ID: 1", second)
        self.assertLess(second.index("Product ID: 1"), second.index("Product ID: 2"))
        self.assertIn("Relevant: N/A", second)
        self.assertIn("Validation relevance not available for this customer", second)
        files = list(self.results_dir.glob("cold_start_recommendation_*.txt"))
        self.assertEqual(len(files), 1)
        saved = files[0].read_text(encoding="utf-8")
        self.assertEqual(output, saved + f"\nRecommendations saved to: {files[0]}\n")

        self.run_main(["--user", "1", "--solver", "armijo"])
        self.assertEqual(len(list(self.results_dir.glob("cold_start_recommendation_*.txt"))), 2)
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
        self.assertFalse(self.results_dir.exists())


if __name__ == "__main__":
    unittest.main()
