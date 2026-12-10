import numpy as np

size = 10000

def continuous_case1_predict(a, m):
    return 0.10 + 0.20 * m - 0.002 * a

def continuous_case1_density(a, w):
    scaled_a = 2 * a / 10 - 1
    density = (1 + 0.75 * (1 - 2 * w) * scaled_a) / 10
    return np.where((0 <= a) & (a <= 10), density, 0.0)


def continuous_case1_bin_truth(edges):
    edges = np.asarray(edges)
    lower, upper = edges[:-1], edges[1:]
    mean_exp = (np.exp(-0.35 * lower) - np.exp(-0.35 * upper)) / (0.35 * (upper - lower))
    return 0.15 - 0.001 * (lower + upper) + 0.10 * mean_exp


def sample_continuous_case1(size, *, seed):
    sample_rng = np.random.default_rng(seed)
    w = sample_rng.integers(0, 2, size=size)

    # sample a given w
    uniform_component = sample_rng.random(size) < 0.25
    beta_draw = sample_rng.beta(2, 1, size=size)
    age_component = np.where(w == 0, beta_draw, 1 - beta_draw)
    a = 10 * np.where(uniform_component, sample_rng.random(size), age_component)

    # probability from the hints file - can be replaced/compared against 
    # original linear fn. -0.3 -> -.03 as a lies in [0, 10]
    # prob_m = 0.5 - 0.03*a +0.3*w
    prob_m = 0.15 + 0.50 * np.exp(-0.35 * a) + 0.20 * w
    m = sample_rng.binomial(1, prob_m)

    y = continuous_case1_predict(a, m)
    return (w, a, m, y)


_CASE2_AGE_TILT = 0.75
_CASE2_HIDDEN_TILT = 0.20
_CASE2_HIDDEN_MEDIATOR_EFFECT = 0.14


def sample_continuous_case2(size, *, seed):
    """Return W, exercise, mediator, prediction, and the hidden binary U."""
    sample_rng = np.random.default_rng(seed)
    w = sample_rng.integers(0, 2, size=size)
    u = sample_rng.integers(0, 2, size=size)
    hidden = 2 * u - 1

    # On the exercise scale x = 2a/10 - 1, the density is (1 + tilt*x)/10.
    # Mix a uniform draw with a Beta draw tilted in the given direction.
    tilt = _CASE2_AGE_TILT * (1 - 2 * w) + _CASE2_HIDDEN_TILT * hidden
    beta_draw = sample_rng.beta(2, 1, size=size)
    tilted_draw = np.where(tilt > 0, beta_draw, 1 - beta_draw)
    uniform_draw = sample_rng.random(size)
    a = 10 * np.where(sample_rng.random(size) < np.abs(tilt), tilted_draw, uniform_draw)

    prob_m = 0.15 + 0.50 * np.exp(-0.35 * a) + 0.20 * w - _CASE2_HIDDEN_MEDIATOR_EFFECT * hidden
    m = sample_rng.binomial(1, prob_m)
    return w, a, m, continuous_case1_predict(a, m), u


def continuous_case2_bin_truth(edges):
    """Return exact causal and W-adjusted means for uniform exercise bins."""
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or edges[-1] > 10 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Bin edges must increase within [0, 10].")

    causal = continuous_case1_bin_truth(edges)
    # Bayes' rule gives E[2U-1 | a,w] = hidden_tilt*x/(1 + age_tilt*(1-2w)*x).
    # Averaging over W gives hidden_tilt*x/(1 - (age_tilt*x)^2).
    x = 2 * edges / 10 - 1
    age_tilt_squared = _CASE2_AGE_TILT ** 2
    log_term = np.log1p(-age_tilt_squared * x ** 2)
    scale = 0.20 * _CASE2_HIDDEN_MEDIATOR_EFFECT * _CASE2_HIDDEN_TILT * 5 / (2 * age_tilt_squared)
    adjusted = causal + scale * np.diff(log_term) / np.diff(edges)
    return causal, adjusted
