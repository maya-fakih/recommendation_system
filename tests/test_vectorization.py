import unittest
from unittest.mock import patch

import numpy as np

from recommendation_system.model import (
    HybridMatrixFactorization,
    Parameters,
)

from recommendation_system.objective import (
    PairwiseObjective,
)

from recommendation_system.optimizer import (
    CountedObjective,
    GradientBudgetExceeded,
)


def reference_gradient(objective, params, batch):

    total = Parameters(
        P=np.zeros_like(params.P),
        Q=np.zeros_like(params.Q),
        W=np.zeros_like(params.W),
        b=np.zeros_like(params.b),
    )

    for row in batch:

        _, gradient = objective.loss_and_grad(
            params,
            row.reshape(1, 3),
        )

        norm = np.hypot.reduce([
            np.linalg.norm(gradient.P),
            np.linalg.norm(gradient.Q),
            np.linalg.norm(gradient.W),
            np.linalg.norm(gradient.b),
        ])

        if norm > 0:

            for name in ("P", "Q", "W", "b"):

                getattr(total, name)[:] += (
                    getattr(gradient, name) / norm
                )

    for name in ("P", "Q", "W", "b"):

        getattr(total, name)[:] /= len(batch)

    return total


class TestSALRVectorization(unittest.TestCase):

    def setUp(self):

        rng = np.random.default_rng(616)

        Z = rng.normal(size=(12, 8))

        Z /= np.linalg.norm(
            Z, axis=1, keepdims=True
        )

        self.model = HybridMatrixFactorization(
            Z,
            np.arange(12),
        )

        self.params = Parameters(
            P=rng.normal(size=(5, 4)),
            Q=rng.normal(size=(12, 4)),
            W=rng.normal(size=(4, 8)),
            b=rng.normal(size=12),
        )

        self.batch = np.array([
            [0, 1, 2],
            [0, 1, 3],
            [1, 2, 4],
            [2, 3, 5],
            [2, 3, 5],
            [3, 4, 6],
            [4, 7, 8],
        ])

    def test_equivalence(self):

        for lf in (1e-4, 1e-3, 1e-2):

            for lw in (1e-4, 1e-3, 1e-2):

                with self.subTest(lf=lf, lw=lw):

                    objective = PairwiseObjective(
                        self.model, lf, lw
                    )

                    expected = reference_gradient(
                        objective,
                        self.params,
                        self.batch,
                    )

                    actual = (
                        objective.normalized_batch_gradient(
                            self.params,
                            self.batch,
                        )
                    )

                    for name in ("P", "Q", "W", "b"):

                        np.testing.assert_allclose(
                            getattr(actual, name),
                            getattr(expected, name),
                            rtol=1e-9,
                            atol=1e-11,
                        )

    def test_zero_gradient(self):

        objective = PairwiseObjective(
            self.model, 0.001, 0.001
        )

        params = Parameters(
            P=np.zeros_like(self.params.P),
            Q=np.zeros_like(self.params.Q),
            W=np.zeros_like(self.params.W),
            b=np.zeros_like(self.params.b),
        )

        batch = np.array([[0, 1, 1]])

        gradient = (
            objective.normalized_batch_gradient(
                params, batch
            )
        )

        for array in vars(gradient).values():

            np.testing.assert_array_equal(
                array,
                np.zeros_like(array),
            )

    def test_gradient_work(self):

        objective = CountedObjective(
            PairwiseObjective(
                self.model, 0.001, 0.001
            )
        )

        objective.normalized_batch_gradient(
            self.params,
            self.batch,
        )

        self.assertEqual(
            objective.gradient_work,
            len(self.batch),
        )

        self.assertEqual(
            objective.gradient_evaluations,
            1,
        )

    def test_gradient_budget(self):

        objective = CountedObjective(
            PairwiseObjective(
                self.model, 0.001, 0.001
            ),
            max_gradient_work=len(self.batch) - 1,
        )

        with self.assertRaises(
            GradientBudgetExceeded
        ):

            objective.normalized_batch_gradient(
                self.params,
                self.batch,
            )

        self.assertEqual(
            objective.gradient_work, 0
        )
        self.assertEqual(
            objective.gradient_evaluations, 0
        )

    def test_nonfinite_gradient_is_charged_and_rejected(self):

        underlying = PairwiseObjective(
            self.model, 0.001, 0.001
        )
        objective = CountedObjective(underlying)
        gradient = Parameters(
            P=np.full_like(self.params.P, np.nan),
            Q=np.zeros_like(self.params.Q),
            W=np.zeros_like(self.params.W),
            b=np.zeros_like(self.params.b),
        )

        with patch.object(
            underlying, "normalized_batch_gradient", return_value=gradient
        ):
            with self.assertRaises(FloatingPointError):
                objective.normalized_batch_gradient(self.params, self.batch)

        self.assertEqual(objective.gradient_work, len(self.batch))
        self.assertEqual(objective.gradient_evaluations, 1)


if __name__ == "__main__":

    unittest.main()