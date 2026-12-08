import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

from src import samplers_ecm
from src.discrete_aipw_ecm import cross_fitted_aipw
from src.ecm import ECM


class ECMEstimatorTest(unittest.TestCase):
    def test_discrete_ecm_with_adjustment(self):
        with patch.object(samplers_ecm, "rng", np.random.default_rng(42)):
            ecm = samplers_ecm.Case1Generator(a_bins=3).generate(500)
        result = cross_fitted_aipw(ecm, k=2, a_levels=[1, 0.5, 0])
        self.assertEqual(result["adjustment_set"], ["W"])
        self.assertTrue(result["has_valid_observed_adjustment_set"])
        np.testing.assert_allclose(result["thetas"], [0.15, 0.19, 0.23], atol=0.035)
        self.assertEqual(result["pi_hat"].shape, (3, 500))
        self.assertTrue(np.isfinite(result["se"]).all())

    def test_observed_ecm_with_no_adjustment(self):
        data = pd.DataFrame({"T": [0, 1] * 4, "Y_hat": [1, 4, 3, 6, 2, 7, 4, 9]})
        ecm = ECM(data, nx.DiGraph([("T", "Y_hat")]))
        result = cross_fitted_aipw(ecm, k=2, a_levels=[1, 0], treatment="T")
        self.assertEqual(result["adjustment_set"], [])
        self.assertTrue(result["has_valid_observed_adjustment_set"])
        scores = np.array([[8, 0, 8, 4, 5, 9, 5, 13], [-1, 3, 3, 3, 2, 2, 6, 2]])
        np.testing.assert_allclose(result["thetas"], [6.5, 2.5])
        np.testing.assert_allclose(result["se"], scores.std(axis=1) / np.sqrt(8))
        np.testing.assert_array_equal(result["pi_hat"], np.full((2, 8), 0.5))
        np.testing.assert_array_equal(result["edge_pi"], [0, 0])

    def test_hidden_confounding_uses_observed_only_fallback(self):
        with patch.object(samplers_ecm, "rng", np.random.default_rng(42)):
            ecm = samplers_ecm.Case2Generator(a_bins=3).generate(500)
        result = cross_fitted_aipw(ecm, k=2)
        self.assertEqual(result["adjustment_set"], ["W"])
        self.assertFalse(result["has_valid_observed_adjustment_set"])
        self.assertTrue(np.isfinite(result["thetas"]).all())
        self.assertIn("U", ecm.dag)
        self.assertEqual(ecm.adjustment_set(), (["W"], False))

    def test_empty_fallback_set_does_not_count_as_valid(self):
        data = pd.DataFrame({"A": [0, 1] * 4, "Y_hat": [1, 2] * 4})
        dag = nx.DiGraph([("U", "A"), ("U", "Y_hat"), ("A", "Y_hat")])
        ecm = ECM(data, dag)
        result = cross_fitted_aipw(ecm, k=2)
        self.assertEqual(result["adjustment_set"], [])
        self.assertFalse(result["has_valid_observed_adjustment_set"])
        np.testing.assert_allclose(result["thetas"], [1, 2])

    def test_invalid_treatment_is_not_a_fallback(self):
        data = pd.DataFrame({"A": [0, 1], "Y_hat": [1, 2]})
        ecm = ECM(data, nx.DiGraph([("A", "Y_hat")]))
        with self.assertRaisesRegex(ValueError, "Treatment must be an observed DAG variable"):
            cross_fitted_aipw(ecm, treatment="missing")
