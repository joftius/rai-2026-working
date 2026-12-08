import unittest

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm
from sklearn.linear_model import LinearRegression

from src.ecm import ECM
from src.ecm_generator import ECMGenerator


class ECMTest(unittest.TestCase):
    def test_existing_data_uses_prediction_not_actual_outcome(self):
        data = pd.DataFrame({"W": [0, 1], "A": [1, 0], "M": [1, 0],
                             "Z": [0, 1], "Y": [0, 1], "Y_hat": [.8, .2]})
        dag = nx.DiGraph([("W", "A"), ("W", "M"), ("A", "M"), ("M", "Y_hat"),
                          ("Z", "A"), ("Z", "Y")])
        ecm = ECM(data, dag)
        pd.testing.assert_frame_equal(ecm.data, data)
        self.assertEqual(ecm.adjustment_set(), (["W"], True))

    def test_hidden_confounder_cannot_be_used_for_adjustment(self):
        dag = nx.DiGraph([("U", "A"), ("U", "M"), ("A", "M"), ("M", "Y_hat")])
        data = pd.DataFrame({"U": [0], "A": [1], "M": [1], "Y_hat": [.5]})
        self.assertEqual(ECM(data, dag).adjustment_set(), (["U"], True))
        self.assertEqual(ECM(data, dag, hidden=["U"]).adjustment_set(), ([], False))
        self.assertEqual(ECM(data.drop(columns="U"), dag).adjustment_set(), ([], False))

    def test_randomized_treatment_needs_no_adjustment(self):
        dag = nx.DiGraph([("A", "Y_hat")])
        data = pd.DataFrame({"A": [0, 1], "Y_hat": [0, 2]})
        self.assertEqual(ECM(data, dag).adjustment_set(), ([], True))


class ECMGeneratorTest(unittest.TestCase):
    def test_intervention_propagates_through_mediator(self):
        model = gcm.create_causal_model_from_equations("""
            W = norm(loc=0, scale=1)
            A = W + norm(loc=0, scale=1)
            M = A + W + norm(loc=0, scale=0)
        """)
        training = pd.DataFrame({"M": [0, 1, 0], "W": [0, 0, 1]})
        predictor = LinearRegression().fit(training, [0, 1, -1])
        generator = ECMGenerator(model, predictor, features=["M", "W"])
        ecm = generator.generate(20)
        self.assertEqual(set(ecm.data.columns), {"W", "A", "M", "Y_hat"})
        self.assertEqual(len(ecm.data), 20)
        self.assertEqual(set(ecm.dag.predecessors("Y_hat")), {"M", "W"})
        self.assertNotIn("Y_hat", model.graph)
        np.testing.assert_allclose(ecm.data["Y_hat"], ecm.data["M"] - ecm.data["W"])
        self.assertEqual(ecm.adjustment_set(), (["W"], True))
        self.assertAlmostEqual(generator.interventional_mean("A", 1.5, n=20), 1.5)

    def test_plain_function_as_predictor(self):
        model = gcm.create_causal_model_from_equations("A = bernoulli(p=0.5)")
        generator = ECMGenerator(model, lambda rows: 2 * rows["A"], features=["A"])
        data = generator.generate(10).data
        np.testing.assert_array_equal(data["Y_hat"], 2 * data["A"])
