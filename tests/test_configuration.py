
"""Tests for regularization experiment configurations."""

import json
import unittest

from recommendation_system.tuning.configurations import (
    REGULARIZATION_SEED,
    REGULARIZATION_PAIRS,
    LAMBDA_F_VALUES,
    LAMBDA_W_VALUES,
    WORK_INTERVAL,
    MAX_GRADIENT_WORK,
    BCD_INNER_SETTINGS,
    create_bcd,
    get_configuration,
)


class TestConfigurations(unittest.TestCase):

    def test_regularization_seed(self):
        self.assertEqual(REGULARIZATION_SEED, 616)

    def test_number_of_pairs(self):
        self.assertEqual(len(REGULARIZATION_PAIRS), 49)

    def test_unique_pairs(self):
        self.assertEqual(
            len(set(REGULARIZATION_PAIRS)), 49
        )

    def test_positive_regularization(self):
        for lambda_f, lambda_w in REGULARIZATION_PAIRS:
            self.assertGreater(lambda_f, 0)
            self.assertGreater(lambda_w, 0)

    def test_complete_grid(self):
        for lambda_f in LAMBDA_F_VALUES:
            for lambda_w in LAMBDA_W_VALUES:
                self.assertIn(
                    (lambda_f, lambda_w),
                    REGULARIZATION_PAIRS,
                )

    def test_work_interval(self):
        self.assertEqual(WORK_INTERVAL, 5436)

    def test_gradient_budget(self):
        self.assertEqual(MAX_GRADIENT_WORK, 1087200)

    def test_independent_optimizer_instances(self):
        first = create_bcd()
        second = create_bcd()

        self.assertIsNot(first, second)

    def test_identical_block_settings(self):
        optimizer = create_bcd()

        self.assertEqual(
            optimizer.p_optimizer_settings,
            BCD_INNER_SETTINGS,
        )

        self.assertEqual(
            optimizer.qwb_optimizer_settings,
            BCD_INNER_SETTINGS,
        )

    def test_independent_settings(self):
        first = create_bcd()
        second = create_bcd()

        self.assertIsNot(
            first.p_optimizer_settings,
            second.p_optimizer_settings,
        )

        self.assertIsNot(
            first.p_optimizer_settings,
            first.qwb_optimizer_settings,
        )

    def test_serializable_configuration(self):
        configuration = get_configuration()

        serialized = json.dumps(configuration)

        self.assertIsInstance(serialized, str)


if __name__ == "__main__":
    unittest.main()
