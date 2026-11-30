"""Focused tests for block-coordinate descent."""

import unittest
from unittest.mock import patch

import numpy as np

from recommendation_system.model import HybridMatrixFactorization, Parameters
from recommendation_system.objective import PairwiseObjective
from recommendation_system.optimizer import CountedObjective
from recommendation_system.optimizers.BCD import (
    BlockCoordinateDescent,
    armijo_gradient_descent_optimizer,
    gradient_descent_optimizer,
)


class BlockCoordinateDescentTests(unittest.TestCase):
    def test_budget_recovers_previous_improving_fixed_step_if_next_step_is_worse(self):
        model = HybridMatrixFactorization(np.eye(2), np.array([0, 1]))
        initial = Parameters(
            np.array([[0.2, -0.1]]), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2),
        )
        triplets = np.array([[0, 0, 1]])
        counted = CountedObjective(PairwiseObjective(model, 0.1, 0.1), max_gradient_work=2)

        def partial_solver(*, loss_and_grad, x0, **settings):
            loss_and_grad(x0)
            loss_and_grad(x0 * 0.9)
            loss_and_grad(x0 * 100)

        optimizer = BlockCoordinateDescent(
            gradient_descent_optimizer, gradient_descent_optimizer, max_sweeps=1,
        )
        with patch(
            "recommendation_system.optimizers.BCD.block_coordinate_descent.gradient_descent",
            side_effect=partial_solver,
        ):
            states = list(optimizer.train(counted, initial, triplets, np.random.default_rng(42)))
        self.assertEqual(len(states), 1)
        self.assertTrue(states[0].accepted)
        self.assertEqual(states[0].inner_iterations, 1)
        np.testing.assert_array_equal(states[0].params.P, initial.P * 0.9)
        self.assertEqual(counted.gradient_evaluations, 2)

    def test_nonfinite_candidate_is_rejected_and_failure_reported(self):
        model = HybridMatrixFactorization(np.eye(2), np.array([0, 1]))
        initial = Parameters(
            np.array([[0.2, -0.1]]), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2),
        )
        counted = CountedObjective(PairwiseObjective(model, 0.1, 0.1))
        triplets = np.array([[0, 0, 1]])

        def nonfinite(*, loss_and_grad, x0, **kwargs):
            loss_and_grad(x0)
            return np.full_like(x0, np.inf)

        optimizer = BlockCoordinateDescent(nonfinite, nonfinite, max_sweeps=1)
        states = optimizer.train(counted, initial, triplets, np.random.default_rng(42))
        state = next(states)
        self.assertFalse(state.accepted)
        self.assertEqual(state.stopping_reason, "numerical_failure")
        np.testing.assert_array_equal(state.params.P, initial.P)
        with self.assertRaises(FloatingPointError):
            next(states)
        self.assertEqual(counted.gradient_evaluations, 1)

    def test_armijo_function_probes_do_not_count_as_gradient_calls(self):
        model = HybridMatrixFactorization(np.eye(2), np.array([0, 1]))
        initial = Parameters(
            np.array([[1.0, -0.5]]), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2),
        )
        counted = CountedObjective(PairwiseObjective(model, 0.1, 0.1))
        triplets = np.array([[0, 0, 1]])
        optimizer = BlockCoordinateDescent(
            armijo_gradient_descent_optimizer, armijo_gradient_descent_optimizer,
            max_sweeps=1,
            p_optimizer_settings={"alpha_0": 1000.0, "max_iterations": 1},
            qwb_optimizer_settings={"alpha_0": 1000.0, "max_iterations": 1},
        )
        states = list(optimizer.train(counted, initial, triplets, np.random.default_rng(42)))
        self.assertTrue(all(state.accepted for state in states))
        self.assertEqual(counted.gradient_evaluations, 4)
        self.assertEqual(counted.gradient_work, 4 * len(triplets))
        self.assertGreater(counted.function_evaluations, 4 + 2)

    def test_gradient_budget_stops_during_a_block_without_losing_accepted_progress(self):
        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1]),
        )
        objective = PairwiseObjective(model, 0.1, 0.1)
        triplets = np.array([[0, 0, 1], [0, 1, 0]])
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.array([[0.1, 0.3], [-0.2, 0.4]]),
            np.array([[0.2, 0.0], [0.0, -0.1]]),
            np.array([0.0, 0.1]),
        )
        counted = CountedObjective(objective, max_gradient_work=2 * len(triplets))
        optimizer = BlockCoordinateDescent(
            p_optimizer=armijo_gradient_descent_optimizer,
            qwb_optimizer=armijo_gradient_descent_optimizer,
            max_sweeps=2,
            p_optimizer_settings={"max_iterations": 5, "tolerance": 1e-12},
        )
        states = list(optimizer.train(counted, initial, triplets, np.random.default_rng(42)))

        self.assertEqual(counted.gradient_work, 2 * len(triplets))
        self.assertEqual(counted.gradient_evaluations, 2)
        self.assertEqual(len(states), 1)
        self.assertTrue(states[0].accepted)
        self.assertEqual(states[0].inner_iterations, 2)
        self.assertEqual(states[0].stopping_reason, "gradient_budget")
        self.assertLess(objective.loss(states[0].params, triplets), objective.loss(initial, triplets))
        np.testing.assert_array_equal(states[0].params.Q, initial.Q)

    def test_rejects_worsening_block_even_when_optimizer_mutates_x0(self):
        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([0, 1, -1]),
        )
        pairwise_objective = PairwiseObjective(model, 0.1, 0.1)
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.array([[0.1, 0.3], [-0.2, 0.4]]),
            np.array([[0.2, 0.0], [0.0, -0.1]]),
            np.array([0.0, 0.1]),
        )
        triplets = np.array([[0, 0, 1], [0, 1, 0]])

        def worsening_step(*, x0, **kwargs):
            x0 += 100.0
            return x0

        def improving_step(*, loss_and_grad, x0, **kwargs):
            _, gradient = loss_and_grad(x0)
            return x0 - 0.01 * gradient

        for rejected_block in ("P", "QWB"):
            with self.subTest(rejected_block=rejected_block):
                counted = CountedObjective(pairwise_objective)
                optimizer = BlockCoordinateDescent(
                    p_optimizer=worsening_step if rejected_block == "P" else improving_step,
                    qwb_optimizer=worsening_step if rejected_block == "QWB" else improving_step,
                    max_sweeps=2,
                )
                states = list(optimizer.train(
                    counted, initial, triplets, np.random.default_rng(42),
                ))
                losses = [pairwise_objective.loss(initial, triplets)] + [
                    pairwise_objective.loss(state.params, triplets) for state in states
                ]

                self.assertEqual(len(states), 4)
                self.assertTrue(all(new <= old for old, new in zip(losses, losses[1:])))
                self.assertEqual([state.completed_sweeps for state in states], [0, 1, 1, 2])
                if rejected_block == "P":
                    self.assertEqual(
                        [state.accepted_block_updates for state in states], [0, 1, 1, 2],
                    )
                    for state in states:
                        np.testing.assert_array_equal(state.params.P, initial.P)
                    self.assertFalse(np.array_equal(states[-1].params.Q, initial.Q))
                else:
                    self.assertEqual(
                        [state.accepted_block_updates for state in states], [1, 1, 2, 2],
                    )
                    for state in states:
                        for name in ("Q", "W", "b"):
                            np.testing.assert_array_equal(
                                getattr(state.params, name), getattr(initial, name),
                            )
                    self.assertFalse(np.array_equal(states[-1].params.P, initial.P))
                self.assertEqual(counted.function_evaluations, 8)

    def test_fixed_step_overshoot_is_rejected_for_both_blocks(self):
        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([0, 1, -1]),
        )
        counted = CountedObjective(PairwiseObjective(model, 0.1, 0.1))
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.array([[0.1, 0.3], [-0.2, 0.4]]),
            np.array([[0.2, 0.0], [0.0, -0.1]]),
            np.array([0.0, 0.1]),
        )
        triplets = np.array([[0, 0, 1], [0, 1, 0]])
        settings = {"max_iterations": 1, "learning_rate": 1000.0}
        optimizer = BlockCoordinateDescent(
            p_optimizer=gradient_descent_optimizer,
            qwb_optimizer=gradient_descent_optimizer,
            max_sweeps=1,
            p_optimizer_settings=settings,
            qwb_optimizer_settings=settings,
        )

        states = list(optimizer.train(counted, initial, triplets, np.random.default_rng(42)))

        self.assertEqual([state.updates for state in states], [1, 2])
        self.assertEqual([state.data_passes for state in states], [2.0, 4.0])
        self.assertEqual([state.accepted_block_updates for state in states], [0, 0])
        self.assertEqual([state.completed_sweeps for state in states], [0, 1])
        for state in states:
            for name in ("P", "Q", "W", "b"):
                np.testing.assert_array_equal(getattr(state.params, name), getattr(initial, name))

    def test_equal_loss_candidate_is_accepted(self):
        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([0, 1]),
        )
        counted = CountedObjective(PairwiseObjective(model, 0.1, 0.1))
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros(2),
        )
        triplets = np.array([[0, 0, 1]])

        def reverse(*, x0, **kwargs):
            return -x0

        def unchanged(*, x0, **kwargs):
            return x0

        optimizer = BlockCoordinateDescent(reverse, unchanged, max_sweeps=1)
        states = list(optimizer.train(counted, initial, triplets, np.random.default_rng(42)))

        np.testing.assert_array_equal(states[0].params.P, -initial.P)
        self.assertEqual([state.accepted_block_updates for state in states], [1, 2])
        self.assertEqual([state.data_passes for state in states], [0.0, 0.0])
        self.assertEqual(
            counted.objective.loss(states[0].params, triplets),
            counted.objective.loss(initial, triplets),
        )

    def test_injected_optimizers_update_each_block_in_order(self):
        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([0, 1, -1]),
        )
        pairwise_objective = PairwiseObjective(model, 0.1, 0.1)
        counted = CountedObjective(pairwise_objective)
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.array([[0.1, 0.3], [-0.2, 0.4]]),
            np.array([[0.2, 0.0], [0.0, -0.1]]),
            np.array([0.0, 0.1]),
        )
        triplets = np.array([[0, 0, 1], [0, 1, 0]])
        calls = []

        def take_gradient_step(*, loss_and_grad, x0, **kwargs):
            calls.append((x0.shape, "hessian_function" in kwargs,
                          "hessian_vector_product" in kwargs))
            for _ in range(5 if "hessian_function" in kwargs else 1):
                _, gradient = loss_and_grad(x0)
            return x0 - 0.01 * gradient

        optimizer = BlockCoordinateDescent(
            p_optimizer=take_gradient_step,
            qwb_optimizer=take_gradient_step,
            max_sweeps=1,
        )
        states = list(optimizer.train(
            counted, initial, triplets, np.random.default_rng(42),
        ))

        self.assertEqual(len(states), 2)
        self.assertEqual(calls, [
            (initial.P.shape, True, False),
            ((initial.Q.size + initial.W.size + initial.b.size,), False, True),
        ])
        self.assertEqual(counted.gradient_work, 6 * len(triplets))
        self.assertEqual([state.updates for state in states], [1, 2])
        self.assertEqual([state.data_passes for state in states], [5.0, 6.0])
        self.assertEqual([state.completed_sweeps for state in states], [0, 1])
        self.assertEqual([state.accepted_block_updates for state in states], [1, 2])
        self.assertFalse(np.array_equal(states[0].params.P, initial.P))
        self.assertTrue(np.array_equal(states[0].params.Q, initial.Q))
        self.assertFalse(np.array_equal(states[1].params.Q, initial.Q))
        np.testing.assert_array_equal(initial.P, np.array([[0.2, -0.1]]))

    def test_newton_optimizers_receive_the_block_hessian_callbacks(self):
        from recommendation_system.optimizers.newton import newton

        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([0, 1, -1]),
        )
        pairwise_objective = PairwiseObjective(model, 0.1, 0.1)
        counted = CountedObjective(pairwise_objective)
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.array([[0.1, 0.3], [-0.2, 0.4]]),
            np.array([[0.2, 0.0], [0.0, -0.1]]),
            np.array([0.0, 0.1]),
        )
        triplets = np.array([[0, 0, 1], [0, 1, 0]])
        optimizer = BlockCoordinateDescent(
            p_optimizer=newton,
            qwb_optimizer=newton,
            max_sweeps=1,
            p_optimizer_settings={"max_iterations": 1},
            qwb_optimizer_settings={"max_iterations": 1},
        )

        states = list(optimizer.train(
            counted, initial, triplets, np.random.default_rng(42),
        ))

        self.assertEqual(len(states), 2)
        self.assertEqual(counted.hessian_evaluations, 1)
        self.assertGreater(counted.hessian_vector_products, 0)
        self.assertEqual(counted.hessian_triplet_work, len(triplets))
        self.assertGreater(counted.hvp_triplet_work, 0)

    def test_existing_gradient_optimizers_can_be_injected(self):
        model = HybridMatrixFactorization(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([0, 1, -1]),
        )
        pairwise_objective = PairwiseObjective(model, 0.1, 0.1)
        counted = CountedObjective(pairwise_objective)
        initial = Parameters(
            np.array([[0.2, -0.1]]),
            np.array([[0.1, 0.3], [-0.2, 0.4]]),
            np.array([[0.2, 0.0], [0.0, -0.1]]),
            np.array([0.0, 0.1]),
        )
        triplets = np.array([[0, 0, 1], [0, 1, 0]])
        optimizer = BlockCoordinateDescent(
            p_optimizer=gradient_descent_optimizer,
            qwb_optimizer=armijo_gradient_descent_optimizer,
            max_sweeps=1,
            p_optimizer_settings={"max_iterations": 1, "learning_rate": 0.01},
            qwb_optimizer_settings={"max_iterations": 1, "alpha_0": 0.01},
        )

        states = list(optimizer.train(
            counted, initial, triplets, np.random.default_rng(42),
        ))

        self.assertEqual(len(states), 2)
        self.assertEqual(counted.gradient_work, 4 * len(triplets))


if __name__ == "__main__":
    unittest.main()
