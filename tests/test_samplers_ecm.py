import unittest
from unittest.mock import patch

import numpy as np

from src import samplers_ecm
from src.ecm import ECM


class SamplerTest(unittest.TestCase):
    def test_adjustment_and_prediction_inputs(self):
        case1 = samplers_ecm.Case1Generator().generate(10)
        case2 = samplers_ecm.Case2Generator().generate(10)
        case3 = samplers_ecm.Case3Generator().generate(10)

        self.assertEqual(case1.adjustment_set(), (["W"], True))
        self.assertIn("U", case2.data)
        self.assertEqual(case2.adjustment_set(), (["W"], False))
        self.assertEqual(case3.adjustment_set(), (["W"], True))
        self.assertEqual(set(case3.dag.predecessors("Y_hat")), {"A", "M", "R"})
        data = case3.data
        np.testing.assert_allclose(data["Y_hat"], 0.1 + 0.1 * data["M"] + 0.2 * data["R"] - 0.02 * data["A"])

    def test_interventional_means(self):
        cases = [
            (samplers_ecm.Case1Generator, 0.230, -0.080),
            (samplers_ecm.Case2Generator, 0.230, -0.080),
            (samplers_ecm.Case3Generator, 0.254, -0.055),
        ]
        with patch.object(samplers_ecm, "rng", np.random.default_rng(42)):
            for case, intercept, slope in cases:
                for continuous in (False, True):
                    with self.subTest(case=case.__name__, continuous=continuous):
                        generator = case(a_bins=5, w_continuous=continuous)
                        for a in (0, 0.5, 1):
                            mean = generator.interventional_mean("A", a, n=30_000)
                            self.assertAlmostEqual(mean, intercept + slope * a, delta=0.003)

    def test_generated_ecms_support_both_age_distributions(self):
        cases = (samplers_ecm.Case1Generator, samplers_ecm.Case2Generator, samplers_ecm.Case3Generator)
        with patch.object(samplers_ecm, "rng", np.random.default_rng(42)):
            for case in cases:
                for continuous in (False, True):
                    with self.subTest(case=case.__name__, continuous=continuous):
                        ecm = case(a_bins=5, w_continuous=continuous).generate(500)
                        self.assertIsInstance(ecm, ECM)
                        self.assertEqual(len(ecm.data), 500)
                        self.assertEqual(set(ecm.data["A"]), {0.0, 0.25, 0.5, 0.75, 1.0})
                        self.assertEqual(ecm.data["W"].dtype.kind, "f" if continuous else "i")
