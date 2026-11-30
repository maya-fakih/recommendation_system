
"""Unit and integration tests for the SALR optimizer."""

import math
import unittest

import numpy as np

from recommendation_system.data import Dataset
from recommendation_system.experiments import run
from recommendation_system.model import (
    HybridMatrixFactorization,
    Parameters,
)
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizer import (
    CountedObjective,
    GradientBudgetExceeded,
)
from recommendation_system.optimizers.SALR import SALR


# ============================================================
# Simple analytical objective for testing
# ============================================================

class QuadraticObjective:

    def loss_and_grad(self, params, triplets):

        x, y = params.P[0]

        targets = 2.0 * triplets[:, 0]

        loss = np.mean(
            ((x - targets) ** 2 + y ** 2) / 2
        )

        gradient = Parameters(
            np.array([[np.mean(x - targets), y]]),
            np.zeros_like(params.Q),
            np.zeros_like(params.W),
            np.zeros_like(params.b),
        )

        return float(loss), gradient

    def loss(self, params, triplets):

        return self.loss_and_grad(params, triplets)[0]

    def normalized_batch_gradient(self, params, triplets):
        total = Parameters(*(np.zeros_like(array) for array in vars(params).values()))
        for row in triplets:
            _, gradient = self.loss_and_grad(params, row.reshape(1, 3))
            norm = math.hypot(*(float(np.linalg.norm(array)) for array in vars(gradient).values()))
            if norm:
                for name in vars(total):
                    getattr(total, name)[:] += getattr(gradient, name) / norm
        for array in vars(total).values():
            array /= len(triplets)
        return total


# ============================================================
# SALR tests
# ============================================================

class SALRTests(unittest.TestCase):

    def setUp(self):

        self.initial = Parameters(
            np.array([[1., 2.]]),
            np.zeros((1, 2)),
            np.zeros((2, 1)),
            np.zeros(1),
        )

        self.triplets = np.array([
            [0, 0, 0],
            [1, 0, 0],
        ])

        self.objective = CountedObjective(
            QuadraticObjective()
        )

    # ========================================================
    # Test 1: Mathematical correctness
    # ========================================================

    def test_per_triplet_probes_median_schedule_and_original_sgd_gradient(self):

        optimizer = SALR(
            learning_rate=0.25,
            probe_step_size=0.1,
            probe_interval=1,
            max_epochs=2,
        )

        states = list(
            optimizer.train(
                self.objective,
                self.initial,
                self.triplets,
                np.random.default_rng(616),
            )
        )

        self.assertEqual(len(states), 2)

        # Analytical sharpness values
        first_sharpness = 0.8 / math.sqrt(5)

        second_sharpness = (
            0.2 * 1.5 ** 2
            / math.sqrt(1 + 1.5 ** 2)
        )

        second_median = np.median([
            first_sharpness,
            second_sharpness,
        ])

        second_rate = (
            0.25 * second_sharpness / second_median
        )

        # First update
        self.assertAlmostEqual(
            states[0].diagnostics["sharpness"],
            first_sharpness,
        )

        self.assertAlmostEqual(
            states[0].diagnostics["learning_rate"],
            0.25,
        )

        np.testing.assert_allclose(
            states[0].params.P,
            [[1., 1.5]],
        )

        # Second update
        self.assertAlmostEqual(
            states[1].diagnostics["sharpness"],
            second_sharpness,
        )

        self.assertAlmostEqual(
            states[1].diagnostics["median_sharpness"],
            second_median,
        )

        self.assertAlmostEqual(
            states[1].diagnostics["learning_rate"],
            second_rate,
        )

        np.testing.assert_allclose(
            states[1].params.P,
            [[1., 1.5 * (1 - second_rate)]],
        )

        # Initial parameters must remain unchanged
        np.testing.assert_array_equal(
            self.initial.P,
            [[1., 2.]],
        )

        # Computational cost
        self.assertEqual(
            self.objective.gradient_work, 12
        )

        self.assertEqual(
            self.objective.gradient_evaluations, 6
        )

        self.assertEqual(
            self.objective.function_evaluations, 4
        )

        self.assertEqual(
            states[1].data_passes, 6.0
        )

        self.assertEqual(
            states[1].diagnostics["training_data_passes"],
            2.0,
        )

    # ========================================================
    # Test 2: Probe frequency and learning rate reuse
    # ========================================================

    def test_probe_interval_reuses_last_rate(self):

        optimizer = SALR(
            learning_rate=0.25,
            probe_interval=2,
            max_epochs=3,
        )

        states = list(
            optimizer.train(
                self.objective,
                self.initial,
                self.triplets,
                np.random.default_rng(616),
            )
        )

        self.assertEqual(len(states), 3)

        d0 = states[0].diagnostics
        d1 = states[1].diagnostics
        d2 = states[2].diagnostics

        # Probes occur on updates 1 and 3
        self.assertTrue(d0["probe_performed"])
        self.assertFalse(d1["probe_performed"])
        self.assertTrue(d2["probe_performed"])

        # Retain the previous learning rate between probes
        self.assertEqual(
            d0["learning_rate"],
            d1["learning_rate"],
        )

        self.assertEqual(
            d0["sharpness"],
            d1["sharpness"],
        )

        self.assertEqual(
            d0["median_sharpness"],
            d1["median_sharpness"],
        )

        self.assertEqual(
            d1["probe_status"],
            "not_performed",
        )

        self.assertEqual(
            d1["probe_gradient_work"], 0
        )

        self.assertEqual(
            d2["probe_count"], 2
        )

        # Computational cost
        self.assertEqual(
            self.objective.gradient_work, 14
        )

        self.assertEqual(
            self.objective.gradient_evaluations, 7
        )

        self.assertEqual(
            self.objective.function_evaluations, 4
        )

    # ========================================================
    # Test 3: Gradient budget exhaustion
    # ========================================================

    def test_budget_exhaustion_does_not_yield_partial_update(self):

        counted = CountedObjective(
            QuadraticObjective(),
            max_gradient_work=5,
        )

        states = SALR().train(
            counted,
            self.initial,
            self.triplets,
            np.random.default_rng(616),
        )

        # The probes consume four triplet-gradient evaluations.
        # The subsequent SGD update requires two more.
        with self.assertRaises(GradientBudgetExceeded):

            next(states)

        self.assertEqual(
            counted.gradient_work, 4
        )

        np.testing.assert_array_equal(
            self.initial.P,
            [[1., 2.]],
        )

    # ========================================================
    # Test 4: Hyperparameter validation
    # ========================================================

    def test_nonpositive_or_invalid_settings_rejected(self):

        invalid_settings = (
            {"learning_rate": 0},
            {"learning_rate": -1},
            {"learning_rate": float("inf")},
            {"learning_rate": float("nan")},

            {"probe_step_size": 0},
            {"probe_step_size": -0.1},
            {"probe_step_size": float("nan")},

            {"ascent_steps": 0},
            {"ascent_steps": 1.5},
            {"ascent_steps": True},

            {"descent_steps": 0},
            {"descent_steps": -1},

            {"probe_interval": 0},
            {"probe_interval": 1.5},

            {"max_epochs": 0},
            {"max_epochs": True},
        )

        for options in invalid_settings:

            with self.subTest(options=options):

                with self.assertRaises(ValueError):

                    SALR(**options)

    # ========================================================
    # Test 5: Zero sharpness
    # ========================================================

    def test_zero_sharpness_retains_learning_rate(self):

        class ConstantObjective(QuadraticObjective):

            def loss_and_grad(self, params, triplets):

                return 0.0, Parameters(
                    np.zeros_like(params.P),
                    np.zeros_like(params.Q),
                    np.zeros_like(params.W),
                    np.zeros_like(params.b),
                )

            def loss(self, params, triplets):

                return 0.0

        counted = CountedObjective(
            ConstantObjective()
        )

        optimizer = SALR(
            learning_rate=0.25,
            max_epochs=1,
        )

        state = next(
            optimizer.train(
                counted,
                self.initial,
                self.triplets,
                np.random.default_rng(616),
            )
        )

        d = state.diagnostics

        self.assertEqual(d["sharpness"], 0.0)
        self.assertEqual(d["learning_rate"], 0.25)

        self.assertEqual(
            d["probe_status"],
            "nonpositive_sharpness",
        )

        self.assertEqual(
            d["invalid_probe_count"], 1
        )

        self.assertEqual(
            d["valid_probe_count"], 0
        )

        self.assertEqual(
            d["sharpness_history_size"], 0
        )

        self.assertIsNone(
            d["median_sharpness"]
        )

        # Zero gradient means no parameter changes
        for name in ("P", "Q", "W", "b"):

            np.testing.assert_array_equal(
                getattr(state.params, name),
                getattr(self.initial, name),
            )

    # ========================================================
    # Test 6: Negative sharpness
    # ========================================================

    def test_negative_sharpness_retains_learning_rate(self):

        initial = Parameters(
            np.array([[1., 0.]]),
            np.zeros((1, 2)),
            np.zeros((2, 1)),
            np.zeros(1),
        )

        triplets = np.array([
            [0, 0, 0],
            [0, 0, 0],
            [2, 0, 0],
        ])

        optimizer = SALR(
            learning_rate=0.25,
            max_epochs=1,
        )

        state = next(
            optimizer.train(
                self.objective,
                initial,
                triplets,
                np.random.default_rng(616),
            )
        )

        d = state.diagnostics

        self.assertLess(
            d["sharpness"], 0
        )

        self.assertEqual(
            d["learning_rate"], 0.25
        )

        self.assertEqual(
            d["probe_status"],
            "nonpositive_sharpness",
        )

        self.assertEqual(
            d["invalid_probe_count"], 1
        )

        self.assertEqual(
            d["valid_probe_count"], 0
        )

        self.assertEqual(
            d["sharpness_history_size"], 0
        )

        self.assertIsNone(
            d["median_sharpness"]
        )

        # The ordinary SGD update must still be performed
        expected_x = 1.0 - 0.25 * (1.0 - 4.0 / 3.0)

        np.testing.assert_allclose(
            state.params.P,
            [[expected_x, 0.0]],
        )

    # ========================================================
    # Test 7: Reproducibility
    # ========================================================

    def test_reproducibility(self):

        def execute():

            counted = CountedObjective(
                QuadraticObjective()
            )

            optimizer = SALR(max_epochs=3)

            return list(
                optimizer.train(
                    counted,
                    self.initial,
                    self.triplets,
                    np.random.default_rng(616),
                )
            )

        first = execute()
        second = execute()

        self.assertEqual(
            len(first),
            len(second),
        )

        for a, b in zip(first, second):

            for name in ("P", "Q", "W", "b"):

                np.testing.assert_array_equal(
                    getattr(a.params, name),
                    getattr(b.params, name),
                )

            self.assertEqual(
                a.diagnostics,
                b.diagnostics,
            )

            self.assertEqual(
                a.data_passes,
                b.data_passes,
            )

    # ========================================================
    # Test 8: Multiple ascent and descent steps
    # ========================================================

    def test_multiple_probe_steps(self):

        optimizer = SALR(
            ascent_steps=3,
            descent_steps=2,
            probe_interval=1,
            max_epochs=1,
        )

        state = next(
            optimizer.train(
                self.objective,
                self.initial,
                self.triplets,
                np.random.default_rng(616),
            )
        )

        batch_size = len(self.triplets)

        expected_probe_work = (
            (3 + 2) * batch_size
        )

        expected_total_work = (
            expected_probe_work + batch_size
        )

        self.assertEqual(
            self.objective.gradient_work,
            expected_total_work,
        )

        self.assertEqual(
            state.diagnostics["probe_gradient_work"],
            expected_probe_work,
        )

        self.assertEqual(
            state.diagnostics["sgd_gradient_work"],
            batch_size,
        )

        self.assertEqual(
            self.objective.gradient_evaluations,
            3 + 2 + 1,
        )

        self.assertEqual(
            self.objective.function_evaluations,
            2,
        )

    # ========================================================
    # Test 9: Initial parameter preservation
    # ========================================================

    def test_initial_parameters_are_not_modified(self):

        original = {
            name: array.copy()
            for name, array in vars(self.initial).items()
        }

        states = list(
            SALR(max_epochs=3).train(
                self.objective,
                self.initial,
                self.triplets,
                np.random.default_rng(616),
            )
        )

        for name, expected in original.items():

            np.testing.assert_array_equal(
                getattr(self.initial, name),
                expected,
            )

            for state in states:

                self.assertFalse(
                    np.shares_memory(
                        getattr(state.params, name),
                        getattr(self.initial, name),
                    )
                )

        # Previously yielded states must also remain independent
        for previous, current in zip(states, states[1:]):

            for name in ("P", "Q", "W", "b"):

                self.assertFalse(
                    np.shares_memory(
                        getattr(previous.params, name),
                        getattr(current.params, name),
                    )
                )

    # ========================================================
    # Test 10: Non-finite sharpness detection
    # ========================================================

    def test_nonfinite_sharpness_is_rejected(self):

        class InvalidObjective(QuadraticObjective):

            def loss(self, params, triplets):

                return float("nan")

        counted = CountedObjective(
            InvalidObjective()
        )

        with self.assertRaises(FloatingPointError):

            next(
                SALR().train(
                    counted,
                    self.initial,
                    self.triplets,
                    np.random.default_rng(616),
                )
            )

    # ========================================================
    # Test 11: Integration with the experiment runner
    # ========================================================

    def test_experiment_runner_records_work_and_learning_rate(self):

        features = np.array([
            [1., 0.],
            [0., 1.],
        ])

        data = Dataset(
            features,
            np.array([0, 1]),
            {"ordinary": np.array([0, 1])},
            {},
            {},
            np.array([
                [0, 0, 1],
                [0, 1, 0],
            ]),
            np.array([
                [0, 0, 1],
            ]),
            {
                ("ordinary", "validation"): {
                    0: {0}
                }
            },
            1,
        )

        model = HybridMatrixFactorization(
            data.Z,
            data.q_index,
        )

        objective = PairwiseObjective(
            model,
            0.01,
            0.01,
        )

        # ----------------------------------------------------
        # Normal execution
        # ----------------------------------------------------

        result = run(
            SALR(max_epochs=1),
            objective,
            data,
            seed=616,
            work_interval=1,
        )

        self.assertIsNone(result.failure)
        self.assertIsNotNone(result.selected)

        self.assertEqual(
            result.gradient_work, 6
        )

        self.assertEqual(
            result.selected.gradient_work, 6
        )

        diagnostics = result.diagnostics[0][2]

        self.assertAlmostEqual(
            diagnostics["learning_rate"], 1.0
        )

        self.assertTrue(
            diagnostics["probe_performed"]
        )

        self.assertEqual(
            diagnostics["probe_gradient_work"], 4
        )

        self.assertEqual(
            diagnostics["sgd_gradient_work"], 2
        )

        # ----------------------------------------------------
        # Execution with gradient budget exhaustion
        # ----------------------------------------------------

        exhausted = run(
            SALR(
                max_epochs=2,
                probe_interval=1,
            ),
            objective,
            data,
            seed=616,
            work_interval=1,
            max_gradient_work=7,
        )

        self.assertIsNone(exhausted.failure)
        self.assertIsNotNone(exhausted.selected)

        self.assertEqual(
            exhausted.stopping_reason,
            "gradient_budget",
        )

        self.assertEqual(
            exhausted.gradient_work, 6
        )

        self.assertEqual(
            exhausted.selected.gradient_work, 6
        )

        self.assertEqual(
            len(exhausted.diagnostics), 1
        )


if __name__ == "__main__":

    unittest.main()
