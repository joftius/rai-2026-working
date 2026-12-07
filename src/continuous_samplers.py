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