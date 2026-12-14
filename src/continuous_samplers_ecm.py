"""Exercise measured in hours per week, with and without hidden confounding."""

import numpy as np

from .ecm_generator import ECMGenerator
from .samplers_ecm import _model_from_equations

_AGE_TILT = 0.75
_HIDDEN_TILT = 0.20
_HIDDEN_MEDIATOR_EFFECT = 0.14


class ContinuousCase1Generator(ECMGenerator):
    """Age W suffices to adjust for exercise A."""

    def __init__(self, *, seed=None):
        rng = np.random.default_rng(seed)

        def exercise(W):
            uniform = rng.random(len(W)) < 1 - _AGE_TILT
            beta = rng.beta(2, 1, size=len(W))
            tilted = np.where(W == 0, beta, 1 - beta)
            return 10 * np.where(uniform, rng.random(len(W)), tilted)

        model = _model_from_equations(
            rng,
            """
            W = randint(low=0, high=2)
            A -> W
            M -> A, W
            """,
            A=exercise,
            M=lambda A, W: rng.binomial(1, _mediator_probability(A, W)),
        )
        super().__init__(model, _predict, features=["A", "M"])


class ContinuousCase2Generator(ECMGenerator):
    """Hidden U changes both exercise and the mediator, even conditional on age."""

    def __init__(self, *, seed=None):
        rng = np.random.default_rng(seed)

        def exercise(W, U):
            tilt = _AGE_TILT * (1 - 2 * W) + _HIDDEN_TILT * (2 * U - 1)
            beta = rng.beta(2, 1, size=len(W))
            tilted = np.where(tilt > 0, beta, 1 - beta)
            uniform = rng.random(len(W))
            return 10 * np.where(rng.random(len(W)) < np.abs(tilt), tilted, uniform)

        def mediator(A, W, U):
            p = _mediator_probability(A, W) - _HIDDEN_MEDIATOR_EFFECT * (2 * U - 1)
            return rng.binomial(1, p)

        model = _model_from_equations(
            rng,
            """
            W = randint(low=0, high=2)
            U = randint(low=0, high=2)
            A -> W, U
            M -> A, W, U
            """,
            A=exercise,
            M=mediator,
        )
        super().__init__(model, _predict, features=["A", "M"], hidden=["U"])


def _mediator_probability(a, w):
    return 0.15 + 0.50 * np.exp(-0.35 * a) + 0.20 * w


def continuous_case1_predict(a, m):
    return 0.10 + 0.20 * m - 0.002 * a


def _predict(rows):
    return continuous_case1_predict(rows["A"], rows["M"])


def continuous_case1_mu(a, w):
    return continuous_case1_predict(a, _mediator_probability(a, w))


def continuous_case1_density(a, w):
    density = (1 + _AGE_TILT * (1 - 2 * w) * (a / 5 - 1)) / 10
    return np.where((0 <= a) & (a <= 10), density, 0.0)


def continuous_case1_bin_truth(edges):
    """Exact causal means for uniform interventions within each bin."""
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or edges[-1] > 10 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Bin edges must increase within [0, 10]")
    mean_exp = -np.diff(np.exp(-0.35 * edges)) / (0.35 * np.diff(edges))
    return 0.15 - 0.001 * (edges[:-1] + edges[1:]) + 0.10 * mean_exp


def continuous_case2_bin_truth(edges):
    """Exact causal means and the distinct means obtained by adjusting only for W."""
    causal = continuous_case1_bin_truth(edges)
    x = np.asarray(edges) / 5 - 1
    # Averaging E[2U-1 | A,W] over W gives hidden_tilt*x / (1 - (age_tilt*x)^2).
    # Integrate its effect on the prediction over each uniform bin.
    log_term = np.log1p(-(_AGE_TILT * x) ** 2)
    scale = 0.20 * _HIDDEN_MEDIATOR_EFFECT * _HIDDEN_TILT * 5 / (2 * _AGE_TILT**2)
    return causal, causal + scale * np.diff(log_term) / np.diff(edges)
