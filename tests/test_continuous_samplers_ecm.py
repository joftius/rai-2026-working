import unittest

import numpy as np
import pandas as pd

from src.continuous_samplers_ecm import (
    ContinuousCase1Generator,
    ContinuousCase2Generator,
    continuous_case1_bin_truth,
    continuous_case1_predict,
    continuous_case2_bin_truth,
)
from src.samplers_ecm import Case1Generator, Case2Generator, Case3Generator, case2_truth


class ExerciseGeneratorTest(unittest.TestCase):
    def test_seeds_are_local_to_each_generator(self):
        for case in (Case1Generator, Case2Generator, Case3Generator,
                     ContinuousCase1Generator, ContinuousCase2Generator):
            with self.subTest(case=case.__name__):
                first, second = case(seed=7), case(seed=7)
                for _ in range(2):
                    pd.testing.assert_frame_equal(first.generate(50).data, second.generate(50).data)

    def test_continuous_graph_prediction_and_intervention(self):
        for case, valid in [(ContinuousCase1Generator, True), (ContinuousCase2Generator, False)]:
            with self.subTest(case=case.__name__):
                generator = case(seed=42)
                ecm = generator.generate(500)
                self.assertEqual(ecm.adjustment_set(), (["W"], valid))
                self.assertEqual(set(ecm.dag.predecessors("Y_hat")), {"A", "M"})
                self.assertTrue(ecm.data.A.between(0, 10).all())
                np.testing.assert_allclose(ecm.data.Y_hat, continuous_case1_predict(ecm.data.A, ecm.data.M))
                exact = 0.15 - 0.002 * 4 + 0.1 * np.exp(-0.35 * 4)
                self.assertAlmostEqual(generator.interventional_mean("A", 4, n=30_000), exact, delta=0.003)

    def test_hidden_confounding_changes_adjusted_targets(self):
        edges = np.arange(0, 11, 2)
        causal, adjusted = continuous_case2_bin_truth(edges)
        np.testing.assert_allclose(causal, continuous_case1_bin_truth(edges))
        np.testing.assert_allclose(causal, [0.21992, 0.17971, 0.15773, 0.14481, 0.13637], atol=1e-5)
        self.assertGreater(adjusted[0], causal[0])
        self.assertLess(adjusted[-1], causal[-1])

        levels, causal, adjusted = case2_truth(a_bins=5)
        np.testing.assert_allclose(causal, 0.23 - 0.08 * levels)
        self.assertAlmostEqual(adjusted[2], causal[2])
        self.assertGreater(adjusted[0], causal[0])
