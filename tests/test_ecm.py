import unittest

from dowhy import gcm

from src.ecm import ECM


class ECMTest(unittest.TestCase):
    def test_intervention_propagates_through_mediator(self):
        model = gcm.create_causal_model_from_equations("""
            W = norm(loc=0, scale=1)
            A = W + norm(loc=0, scale=1)
            M = A + W + norm(loc=0, scale=0)
            Y = M - W + norm(loc=0, scale=0)
        """)
        ecm = ECM(model)
        data = ecm.sample(20)
        self.assertEqual(list(data.columns), ecm.order)
        self.assertEqual(set(data.columns), {"W", "A", "M", "Y"})
        self.assertEqual(len(data), 20)
        self.assertEqual(ecm.adjustment_set(), ["W"])
        self.assertAlmostEqual(ecm.doA(1.5, n=20), 1.5)
        self.assertAlmostEqual(ecm.doA(-2, n=1), -2)

        hidden = ECM(model, hidden=["W"])
        self.assertIn("W", hidden.sample(1))
        with self.assertRaisesRegex(ValueError, "No observed backdoor"):
            hidden.adjustment_set()

    def test_randomized_treatment_needs_no_adjustment(self):
        model = gcm.create_causal_model_from_equations("""
            A = bernoulli(p=0.5)
            Y = 2 * A + norm(loc=0, scale=0)
        """)
        ecm = ECM(model)
        self.assertEqual(ecm.adjustment_set(), [])
        self.assertEqual(ecm.doA(1, n=10), 2)
