"""Data generators for the three exercise examples."""

import numpy as np
from dowhy import gcm
from dowhy.gcm.causal_mechanisms import ConditionalStochasticModel
from dowhy.gcm.causal_models import PARENTS_DURING_FIT
from dowhy.graph import get_ordered_predecessors
from scipy.stats import binom

from .ecm_generator import ECMGenerator

rng = np.random.default_rng(42)
_DEFAULT_A_BINS = 21  # An odd number of levels includes 0.5.


class Case1Generator(ECMGenerator):
    """Age W is a common cause of exercise A and the mediator M."""

    def __init__(self, a_bins=_DEFAULT_A_BINS, w_continuous=False, *, seed=None):
        random = rng if seed is None else np.random.default_rng(seed)
        trials = _trial_count(a_bins)
        model = _model_from_equations(
            random,
            f"""
            W = {_age_distribution(w_continuous)}
            A -> W
            M -> A, W
            """,
            A=lambda W: _exercise(random, W, trials, w_continuous),
            M=lambda A, W: random.binomial(1, 0.5 - 0.3 * A + 0.3 * W),
        )
        super().__init__(model, _predict_risk, features=["A", "M"])


class Case2Generator(ECMGenerator):
    """Hidden U affects exercise and the mediator."""

    def __init__(self, a_bins=_DEFAULT_A_BINS, w_continuous=False, *, seed=None):
        random = rng if seed is None else np.random.default_rng(seed)
        trials = _trial_count(a_bins)
        model = _model_from_equations(
            random,
            f"""
            W = {_age_distribution(w_continuous)}
            U = randint(low=0, high=2)
            A -> W, U
            M -> A, W, U
            """,
            A=lambda W, U: random.binomial(trials, 0.45 - 0.3 * W + 0.4 * U) / trials,
            M=lambda A, W, U: random.binomial(1, 0.6 - 0.3 * A + 0.3 * W - 0.2 * U),
        )
        super().__init__(model, _predict_risk, features=["A", "M"], hidden=["U"])


class Case3Generator(ECMGenerator):
    """Hidden U affects M and R, but not exercise assignment."""

    def __init__(self, a_bins=_DEFAULT_A_BINS, w_continuous=False, *, seed=None):
        random = rng if seed is None else np.random.default_rng(seed)
        trials = _trial_count(a_bins)
        model = _model_from_equations(
            random,
            f"""
            W = {_age_distribution(w_continuous)}
            U = randint(low=0, high=2)
            A -> W
            M -> A, W, U
            R -> M, U
            """,
            A=lambda W: _exercise(random, W, trials, w_continuous),
            M=lambda A, W, U: random.binomial(1, 0.3 - 0.25 * A + 0.1 * W + 0.5 * U),
            R=lambda M, U: random.binomial(1, 0.1 + 0.2 * M + 0.5 * U),
        )

        def predict(rows):
            return 0.1 + 0.1 * rows["M"] + 0.2 * rows["R"] - 0.02 * rows["A"]

        super().__init__(model, predict, features=["A", "M", "R"], hidden=["U"])


def _predict_risk(rows):
    return 0.1 + 0.2 * rows["M"] - 0.02 * rows["A"]


def _age_distribution(continuous):
    return "uniform(loc=0, scale=1)" if continuous else "randint(low=0, high=2)"


def _trial_count(levels):
    if not isinstance(levels, (int, np.integer)) or levels < 2:
        raise ValueError("a_bins must be an integer of at least 2")
    return levels - 1


def _exercise(random, W, trials, w_continuous):
    if w_continuous:
        return binom.isf(random.random(len(W)), trials, 0.8 - 0.6 * W) / trials
    p = random.beta(5, 2, size=len(W))
    probability = np.where(W == 0, p, 1 - p)
    return random.binomial(trials, probability) / trials


def case2_truth(a_bins=_DEFAULT_A_BINS):
    """Return levels, causal means and W-adjusted means for binary age."""
    trials = _trial_count(a_bins)
    counts = np.arange(a_bins)
    levels = counts / trials
    w = np.array([0, 1])
    p = 0.45 - 0.30 * w
    # Equal prior odds for U make its posterior a ratio of two likelihoods.
    likelihood0 = binom.pmf(counts[:, None], trials, p)
    likelihood1 = binom.pmf(counts[:, None], trials, p + 0.40)
    mean_u = likelihood1 / (likelihood0 + likelihood1)
    mean_m = 0.60 - 0.30 * levels[:, None] + 0.30 * w - 0.20 * mean_u
    adjusted = 0.10 + 0.20 * mean_m.mean(axis=1) - 0.02 * levels
    return levels, 0.23 - 0.08 * levels, adjusted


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


def _model_from_equations(random, equations, **draws):
    # In DoWhy's syntax, 'child -> parents' declares a node with a custom draw.
    graph = gcm.create_causal_model_from_equations(equations).graph
    model = gcm.ProbabilisticCausalModel(graph)
    for node, draw in draws.items():
        parents = get_ordered_predecessors(graph, node)
        model.set_causal_mechanism(node, _ConditionalDraw(draw, parents))
        graph.nodes[node][PARENTS_DURING_FIT] = parents
    for node, degree in graph.in_degree:
        if degree == 0:
            model.causal_mechanism(node).parameters["random_state"] = random
    return model
