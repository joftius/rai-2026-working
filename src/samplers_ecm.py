"""Data generators for the three exercise examples."""

import numpy as np
from dowhy import gcm
from dowhy.gcm.causal_mechanisms import ConditionalStochasticModel
from dowhy.gcm.causal_models import PARENTS_DURING_FIT
from dowhy.graph import get_ordered_predecessors

from .ecm_generator import ECMGenerator

rng = np.random.default_rng(42)
_DEFAULT_A_BINS = 21  # An odd number of levels includes 0.5.


class Case1Generator(ECMGenerator):
    """Age W is a common cause of exercise A and the mediator M."""

    def __init__(self, a_bins=_DEFAULT_A_BINS, w_continuous=False):
        trials = _trial_count(a_bins)
        model = _model_from_equations(
            f"""
            W = {_age_distribution(w_continuous)}
            A -> W
            M -> A, W
        """,
            A=lambda W: _exercise(W, trials, w_continuous),
            M=lambda A, W: rng.binomial(1, 0.5 - 0.3 * A + 0.3 * W),
        )
        super().__init__(model, _predict_risk, features=["A", "M"])


class Case2Generator(ECMGenerator):
    """Hidden U affects exercise and the mediator."""

    def __init__(self, a_bins=_DEFAULT_A_BINS, w_continuous=False):
        trials = _trial_count(a_bins)
        model = _model_from_equations(
            f"""
            W = {_age_distribution(w_continuous)}
            U = bernoulli(p=0.5)
            A -> W, U
            M -> A, W, U
        """,
            A=lambda W, U: rng.binomial(trials, 0.45 - 0.3 * W + 0.4 * U) / trials,
            M=lambda A, W, U: rng.binomial(1, 0.6 - 0.3 * A + 0.3 * W - 0.2 * U),
        )
        super().__init__(model, _predict_risk, features=["A", "M"], hidden=["U"])


class Case3Generator(ECMGenerator):
    """Hidden U affects M and R, but not exercise assignment."""

    def __init__(self, a_bins=_DEFAULT_A_BINS, w_continuous=False):
        trials = _trial_count(a_bins)
        model = _model_from_equations(
            f"""
            W = {_age_distribution(w_continuous)}
            U = bernoulli(p=0.5)
            A -> W
            M -> A, W, U
            R -> M, U
        """,
            A=lambda W: _exercise(W, trials, w_continuous),
            M=lambda A, W, U: rng.binomial(1, 0.3 - 0.25 * A + 0.1 * W + 0.5 * U),
            R=lambda M, U: rng.binomial(1, 0.1 + 0.2 * M + 0.5 * U),
        )

        def predict(rows):
            return 0.1 + 0.1 * rows["M"] + 0.2 * rows["R"] - 0.02 * rows["A"]

        super().__init__(model, predict, features=["A", "M", "R"], hidden=["U"])


def _predict_risk(rows):
    return 0.1 + 0.2 * rows["M"] - 0.02 * rows["A"]


def _age_distribution(continuous):
    return "uniform(loc=0, scale=1)" if continuous else "bernoulli(p=0.5)"


def _trial_count(levels):
    if not isinstance(levels, (int, np.integer)) or levels < 2:
        raise ValueError("a_bins must be an integer of at least 2")
    return levels - 1


def _exercise(W, trials, w_continuous):
    if w_continuous:
        probability = 0.8 - 0.6 * W
    else:
        p = rng.beta(5, 2, size=len(W))
        probability = np.where(W == 0, p, 1 - p)
    return rng.binomial(trials, probability) / trials


class _ConditionalDraw(ConditionalStochasticModel):
    def __init__(self, draw, parents):
        self.draw = draw
        self.parents = parents

    def draw_samples(self, parent_samples):
        return self.draw(**dict(zip(self.parents, parent_samples.T)))

    def fit(self, X, Y):
        pass  # The case specifies the mechanism, so there is nothing to fit.

    def clone(self):
        return _ConditionalDraw(self.draw, self.parents)


def _model_from_equations(equations, **draws):
    # In DoWhy's syntax, 'child -> parents' declares a node with a custom draw.
    graph = gcm.create_causal_model_from_equations(equations).graph
    model = gcm.ProbabilisticCausalModel(graph)
    for node, draw in draws.items():
        parents = get_ordered_predecessors(graph, node)
        model.set_causal_mechanism(node, _ConditionalDraw(draw, parents))
        graph.nodes[node][PARENTS_DURING_FIT] = parents
    for node, degree in graph.in_degree:
        if degree == 0:
            model.causal_mechanism(node).parameters["random_state"] = rng
    return model
