import pandas as pd
import numpy as np
from scipy.stats import binom

rng = np.random.default_rng(seed=42)

size = 1000000
# must be odd so we have a value for .5
a_bins = 21

# case 1
def sample_case1(size=size, a_bins=a_bins, w_continuous=False, *, seed=None):
    sample_rng = rng if seed is None else np.random.default_rng(seed)
    if (w_continuous):
        w = sample_rng.uniform(0, 1, size=size)
        a_prob = 0.8 - 0.6 * w
        a_tmp = sample_rng.uniform(0, 1, size=size)

        # a: as in case 1
        a = binom.isf(a_tmp, n=a_bins - 1, p=a_prob).astype(int)
    else:
        w = sample_rng.integers(0, 2, size=size)
        a_prob = sample_rng.beta(5, 2, size=size)
        a_prob = np.where(w == 0, a_prob, 1 - a_prob)
        a = sample_rng.binomial(a_bins - 1, a_prob)
    
    a = a / (a_bins - 1)
    
    prob_m = 0.5 - 0.3*a +0.3*w
    # ok, there's a better way =)
    m = sample_rng.binomial(n=1, p=prob_m)
    
    y = .1 + .2*m - .02*a

    return (w, a, m, y, np.zeros(size))

# case 2
def sample_case2(size=size, a_bins=a_bins, w_continuous=False, *, seed=None):
    sample_rng = rng if seed is None else np.random.default_rng(seed)
    if (w_continuous):
        w = sample_rng.uniform(0, 1, size=size)
    else:
        w = sample_rng.integers(0, 2, size=size)
    u = sample_rng.integers(0, 2, size=size)

    prob_a = .45 - .3*w + .4*u
    a = sample_rng.binomial(n=a_bins - 1, p=prob_a) / (a_bins - 1)
    
    prob_m = .6 - .3*a +.3*w - .2*u
    m = sample_rng.binomial(n=1, p=prob_m)
    
    y = .1 + .2*m - .02*a

    return (w, a, m, y, u)

# case 3
def sample_case3(size=size, a_bins=a_bins, w_continuous=False, *, seed=None):
    sample_rng = rng if seed is None else np.random.default_rng(seed)
    if (w_continuous):
        w = sample_rng.uniform(0, 1, size=size)
        a_prob = 0.8 - 0.6 * w
        a_tmp = sample_rng.uniform(0, 1, size=size)

        # a: as in case 1
        a = binom.isf(a_tmp, n=a_bins - 1, p=a_prob).astype(int)
    else:
        w = sample_rng.integers(0, 2, size=size)
        a_prob = sample_rng.beta(5, 2, size=size)
        a_prob = np.where(w == 0, a_prob, 1 - a_prob)
        a = sample_rng.binomial(a_bins - 1, a_prob)
    
    a = a / (a_bins - 1)

    u = sample_rng.integers(0, 2, size=size)
    
    prob_m = 0.3 - 0.25*a + 0.1*w +0.5*u
    m = sample_rng.binomial(n=1, p=prob_m)

    prob_r = .1 + .2*m + .5*u
    r = sample_rng.binomial(n=1, p=prob_r)
    
    y = .1 + .1*m + .2*r - .02*a

    return (w, a, m, y, u)


def case2_truth(a_bins=a_bins):
    """Return treatment levels, causal means, and W-adjusted means for binary W."""
    counts = np.arange(a_bins)
    a_levels = counts / (a_bins - 1)
    w = np.array([0, 1])
    u = np.array([0, 1])
    p_a = 0.45 - 0.30 * w[:, None] + 0.40 * u
    likelihood = binom.pmf(counts[:, None, None], a_bins - 1, p_a)
    # U is equally likely a priori. Conditioning on A changes its probability.
    mean_u_given_aw = likelihood[:, :, 1] / likelihood.sum(axis=2)
    mean_m_given_aw = (
        0.60 - 0.30 * a_levels[:, None] + 0.30 * w - 0.20 * mean_u_given_aw
    )
    adjusted = 0.10 + 0.20 * mean_m_given_aw.mean(axis=1) - 0.02 * a_levels
    # A do-intervention leaves the marginal means of W and U at 0.5.
    causal = 0.23 - 0.08 * a_levels
    return a_levels, causal, adjusted
