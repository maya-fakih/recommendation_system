import unittest
import numpy as np

from recommendation_system.data import load_data
from recommendation_system.experiments import (
    initialize,
    SEEDS,
)


class TestInitialization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_data("data")

    def test_required_seeds(self):

        self.assertEqual(
            tuple(SEEDS),
            (616, 617, 618),
        )

    def test_parameter_shapes(self):

        for seed in SEEDS:

            params, _ = initialize(self.data, seed)

            self.assertEqual(params.P.shape, (170, 32))
            self.assertEqual(params.Q.shape, (206, 32))
            self.assertEqual(params.W.shape, (32, 384))
            self.assertEqual(params.b.shape, (206,))

    def test_parameter_count(self):

        params, _ = initialize(self.data, 616)

        total = sum(
            array.size
            for array in vars(params).values()
        )

        self.assertEqual(total, 24526)

    def test_zero_bias(self):

        for seed in SEEDS:

            params, _ = initialize(self.data, seed)

            np.testing.assert_array_equal(
                params.b,
                np.zeros(206),
            )

    def test_initialization_statistics(self):

        for seed in SEEDS:

            params, _ = initialize(self.data, seed)

            for name in ["P", "Q", "W"]:

                array = getattr(params, name)

                self.assertTrue(
                    np.isfinite(array).all()
                )

                self.assertAlmostEqual(
                    np.mean(array),
                    0.0,
                    delta=0.001,
                )

                self.assertAlmostEqual(
                    np.std(array),
                    0.01,
                    delta=0.001,
                )

    def test_same_seed_same_parameters(self):

        for seed in SEEDS:

            params1, _ = initialize(self.data, seed)
            params2, _ = initialize(self.data, seed)

            for name in ["P", "Q", "W", "b"]:

                np.testing.assert_array_equal(
                    getattr(params1, name),
                    getattr(params2, name),
                )

    def test_different_seeds(self):

        for i, seed1 in enumerate(SEEDS):

            for seed2 in SEEDS[i + 1:]:

                params1, _ = initialize(self.data, seed1)
                params2, _ = initialize(self.data, seed2)

                for name in ["P", "Q", "W"]:

                    self.assertFalse(
                        np.array_equal(
                            getattr(params1, name),
                            getattr(params2, name),
                        )
                    )

    def test_shuffle_reproducibility(self):

        for seed in SEEDS:

            _, rng1 = initialize(self.data, seed)
            _, rng2 = initialize(self.data, seed)

            for _ in range(3):

                permutation1 = rng1.permutation(5436)
                permutation2 = rng2.permutation(5436)

                np.testing.assert_array_equal(
                    permutation1,
                    permutation2,
                )

    def test_separate_random_streams(self):

        for seed in SEEDS:

            _, shuffle_rng = initialize(self.data, seed)

            init_seed, shuffle_seed = (
                np.random.SeedSequence(seed).spawn(2)
            )

            init_rng = np.random.default_rng(init_seed)

            # Consume additional initialization randomness.
            init_rng.normal(size=10000)

            expected_shuffle_rng = (
                np.random.default_rng(shuffle_seed)
            )

            np.testing.assert_array_equal(
                shuffle_rng.permutation(5436),
                expected_shuffle_rng.permutation(5436),
            )

    def test_expected_batch_partition(self):

        n_triplets = len(self.data.train_triplets)

        self.assertEqual(n_triplets, 5436)

        indices = np.arange(n_triplets)

        batches = [
            indices[start:start + 256]
            for start in range(0, n_triplets, 256)
        ]

        self.assertEqual(len(batches), 22)

        for batch in batches[:-1]:
            self.assertEqual(len(batch), 256)

        self.assertEqual(len(batches[-1]), 60)

        np.testing.assert_array_equal(
            np.concatenate(batches),
            indices,
        )


if __name__ == "__main__":
    unittest.main()