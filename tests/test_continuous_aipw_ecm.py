import unittest

import networkx as nx
import numpy as np
import pandas as pd

from src.continuous_aipw import fit_aipw as fit_arrays
from src.continuous_aipw_ecm import fit_aipw, fit_continuous_toy_bins
from src.continuous_samplers_ecm import (
    ContinuousCase1Generator,
    ContinuousCase2Generator,
    continuous_case1_density,
    continuous_case1_mu,
)
from src.discrete_aipw_ecm import cross_fitted_aipw
from src.ecm import ECM
from src.samplers_ecm import Case1Generator


class ECMInferenceTest(unittest.TestCase):
    def assert_matches_arrays(self, ecm, **options):
        data = ecm.data
        reference = fit_arrays(data.W, data.A, data.Y_hat, **options)
        fit = fit_aipw(ecm, **options)
        for key, expected in reference.items():
            with self.subTest(key=key):
                np.testing.assert_allclose(fit[key], expected, atol=1e-12)

    def test_discrete_levels_keep_order_and_joint_inference(self):
        ecm = Case1Generator(a_bins=3, seed=42).generate(600)
        self.assert_matches_arrays(ecm, a_levels=[1, 0, 0.5], seed=13, k=2, normal_draws=1000)

    def test_continuous_oracle_matches_array_estimator(self):
        ecm = ContinuousCase1Generator(seed=42).generate(500)
        self.assert_matches_arrays(
            ecm, bins=[0, 1, 5, 10], seed=13, normal_draws=1000,
            known_mu=continuous_case1_mu, known_density=continuous_case1_density,
        )

    def test_bin_boundaries_and_residual_correction(self):
        data = pd.DataFrame({"T": [0, 1, 2, 3], "Y_hat": [1, 2, 3, 4]})
        ecm = ECM(data, nx.DiGraph([("T", "Y_hat")]))
        fit = fit_continuous_toy_bins(
            ecm, [0, 1, 3], treatment="T", n_splits=2, seed=12,
            known_mu=lambda a, w: a, known_density=lambda a, w: 1 / 3,
        )
        # The shared boundary belongs to the second bin, as does the final endpoint.
        expected = np.array([[3.5, 2], [0.5, 3.5], [0.5, 3.5], [0.5, 3.5]])
        np.testing.assert_allclose(fit["scores"], expected)
        np.testing.assert_allclose(fit["covariance"], np.cov(expected.T) / 4)
        self.assertEqual(fit["adjustment_set"], [])
        self.assertTrue(fit["has_valid_observed_adjustment_set"])

    def test_hidden_column_never_enters_learned_models(self):
        ecm = ContinuousCase2Generator(seed=42).generate(800)
        observed = ECM(ecm.data.drop(columns="U"), ecm.dag)
        options = dict(bins=[0, 3, 10], density_bins=[0, 2, 4, 10], seed=10, k=2)
        fit = cross_fitted_aipw(ecm, **options)
        self.assertFalse(fit["has_valid_observed_adjustment_set"])
        self.assertEqual(fit["adjustment_set"], ["W"])
        np.testing.assert_allclose(fit["scores"], fit_aipw(observed, **options)["scores"])
        np.testing.assert_allclose(fit["pi_hat"].sum(axis=0), 1, atol=1e-6)

    def test_learned_models_without_adjustment(self):
        a = np.linspace(0, 1, 400)
        data = pd.DataFrame({"A": a, "Y_hat": (a >= 0.25).astype(float)})
        ecm = ECM(data, nx.DiGraph([("A", "Y_hat")]))
        fit = fit_aipw(ecm, bins=[0, 0.5, 1], seed=7, k=2)
        np.testing.assert_allclose(fit["estimates"], [0.5, 1], atol=0.03)

    def test_reject_ambiguous_targets_and_incomplete_density_grid(self):
        ecm = ContinuousCase1Generator(seed=2).generate(10)
        for options in (dict(a_levels=[1]), dict(density_bins=[0, 1])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fit_aipw(ecm, bins=[0, 5, 10], **options)
