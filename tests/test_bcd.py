"""Focused tests for block-coordinate descent."""

import unittest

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
        self.assertEqual(counted.gradient_work, 2 * len(triplets))
        self.assertEqual([state.updates for state in states], [1, 2])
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
