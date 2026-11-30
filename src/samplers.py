import pandas as pd
import numpy as np
from scipy.stats import binom

rng = np.random.default_rng(seed=42)

size = 1000000
# must be odd so we have a value for .5
a_bins = 21

# case 1
def sample_case1(size=size, a_bins=a_bins, w_continuous=False):
    if (w_continuous):
        w = rng.uniform(0, 1, size=size)
        a_prob = 0.8 - 0.6 * w
        a_tmp = rng.uniform(0, 1, size=size)

        # a: as in case 1
        a = binom.isf(a_tmp, n=a_bins - 1, p=a_prob).astype(int)
    else:
        w = rng.integers(0, 2, size=size)
        a_prob = rng.beta(5, 2, size=size)
        a_prob = np.where(w == 0, a_prob, 1 - a_prob)
        a = rng.binomial(a_bins - 1, a_prob)
    
    a = a / (a_bins - 1)
    
    prob_m = 0.5 - 0.3*a +0.3*w
    # ok, there's a better way =)
    m = rng.binomial(n=1, p=prob_m)
    
    y = .1 + .2*m - .02*a

    return (w, a, m, y, np.zeros(size))

# case 2
def sample_case2(size=size, a_bins=a_bins, w_continuous=False):
    if (w_continuous):
        w = rng.uniform(0, 1, size=size)
    else:
        w = rng.integers(0, 2, size=size)
    u = rng.integers(0, 2, size=size)

    prob_a = .45 - .3*w + .4*u
    a = rng.binomial(n=a_bins - 1, p=prob_a) / (a_bins - 1)
    
    prob_m = .6 - .3*a +.3*w - .2*u
    m = rng.binomial(n=1, p=prob_m)
    
    y = .1 + .2*m - .02*a

    return (w, a, m, y, u)

# case 3
def sample_case3(size=size, a_bins=a_bins, w_continuous=False):
    if (w_continuous):
        w = rng.uniform(0, 1, size=size)
        a_prob = 0.8 - 0.6 * w
        a_tmp = rng.uniform(0, 1, size=size)

        # a: as in case 1
        a = binom.isf(a_tmp, n=a_bins - 1, p=a_prob).astype(int)
    else:
        w = rng.integers(0, 2, size=size)
        a_prob = rng.beta(5, 2, size=size)
        a_prob = np.where(w == 0, a_prob, 1 - a_prob)
        a = rng.binomial(a_bins - 1, a_prob)
    
    a = a / (a_bins - 1)

    u = rng.integers(0, 2, size=size)
    
    prob_m = 0.3 - 0.25*a + 0.1*w +0.5*u
    m = rng.binomial(n=1, p=prob_m)

    prob_r = .1 + .2*m + .5*u
    r = rng.binomial(n=1, p=prob_r)
    
    y = .1 + .1*m + .2*r - .02*a

    return (w, a, m, y, u)
