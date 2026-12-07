import numpy as np
from scipy.stats import norm
from sklearn.model_selection import KFold


def _regression_basis(a, w):
    scaled_a = 2 * a / 10 - 1
    return np.column_stack([np.polynomial.legendre.legvander(scaled_a, 4), w])


def _fit_regression(a, w, y_star):
    coefficients = np.linalg.lstsq(_regression_basis(a, w), y_star, rcond=None)[0]

    def predict(a, w):
        return _regression_basis(a, w) @ coefficients

    return predict


def _fit_density(a, w):
    # For a linear density (1 + slope * x) / 10 on [0, 10], E[x | W] = slope / 3.
    scaled_a = 2 * a / 10 - 1
    group_totals = np.bincount(w, weights=scaled_a, minlength=2)
    group_means = group_totals / np.bincount(w, minlength=2)
    slopes = np.clip(3 * group_means, -0.95, 0.95)

    def predict(a, w):
        return (1 + slopes[w] * (2 * a / 10 - 1)) / 10

    return predict


def fit_continuous_toy_bins(
    w, a, y_star, edges, *, seed, n_splits=5, normal_draws=50_000,
    quadrature_order=16, known_mu=None, known_density=None,
):
    w, a, y_star, edges = map(np.asarray, (w, a, y_star, edges))
    if w.ndim != 1 or w.shape != a.shape or w.shape != y_star.shape:
        raise ValueError("Age, exercise hours, and predictions must be aligned vectors.")
    if not np.isin(w, (0, 1)).all():
        raise ValueError("Age must use the two groups 0 and 1.")
    if not np.isfinite(a).all() or not np.isfinite(y_star).all() or np.any((a < 0) | (a > 10)):
        raise ValueError("Exercise hours must lie in [0, 10], and predictions must be finite.")
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or edges[-1] > 10 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Bin edges must be strictly increasing within [0, 10].")

    w = w.astype(int)
    widths = np.diff(edges)
    # Interior edges start a new bin. The last bin includes its right endpoint.
    in_bin = (a[:, None] >= edges[:-1]) & (a[:, None] < edges[1:])
    in_bin[:, -1] |= a == edges[-1]
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    grid = (edges[1:] + edges[:-1])[:, None] / 2 + widths[:, None] * nodes / 2
    scores = np.empty((len(a), len(widths)))
    fold_ids = np.empty(len(a), dtype=int)

    rng = np.random.default_rng(seed)
    split_seed = int(rng.integers(0, 2**32, dtype=np.uint32))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    for fold_id, (train, test) in enumerate(folds.split(a)):
        if np.unique(w[train]).size != 2:
            raise ValueError(f"Training fold {fold_id} must contain both age groups.")
        mu, density = known_mu, known_density
        if mu is None:
            mu = _fit_regression(a[train], w[train], y_star[train])
        if density is None:
            density = _fit_density(a[train], w[train])
        fold_ids[test] = fold_id

        regression_by_group = np.stack([
            mu(grid.ravel(), np.full(grid.size, group)).reshape(grid.shape) @ (weights / 2)
            for group in (0, 1)
        ])
        residual = y_star[test] - mu(a[test], w[test])
        conditional_density = density(a[test], w[test])
        if np.any(~np.isfinite(conditional_density) | (conditional_density <= 0)):
            raise ValueError(f"Nonpositive or nonfinite density in fold {fold_id}.")
        scores[test] = (
            regression_by_group[w[test]]
            + (residual / conditional_density)[:, None] * in_bin[test] / widths
        )

    estimates = scores.mean(axis=0)
    covariance = np.atleast_2d(np.cov(scores, rowvar=False, ddof=1)) / len(a)
    se = np.sqrt(np.diag(covariance))
    if np.any(~np.isfinite(se) | (se <= 0)):
        raise ValueError("Each bin needs a positive, finite standard error for joint inference.")
    correlation = covariance / np.outer(se, se)
    z = rng.multivariate_normal(np.zeros(len(widths)), correlation, size=normal_draws)
    pointwise_critical = norm.ppf(0.975)
    simultaneous_critical = np.quantile(np.max(np.abs(z), axis=1), 0.95)
    return {
        "estimates": estimates,
        "se": se,
        "pointwise_intervals": np.column_stack([
            estimates - pointwise_critical * se, estimates + pointwise_critical * se,
        ]),
        "simultaneous_intervals": np.column_stack([
            estimates - simultaneous_critical * se, estimates + simultaneous_critical * se,
        ]),
        "simultaneous_critical": simultaneous_critical,
        "scores": scores,
        "fold_ids": fold_ids,
        "covariance": covariance,
    }
