"""Cross-fitted AIPW for discrete levels and uniform treatment bins in an ECM."""

import numpy as np
from scipy.stats import norm
from xgboost import XGBClassifier, XGBRegressor

from .ecm import ECM


def fit_aipw(
    ecm: ECM, *, treatment="A", a_levels=None, bins=None, density_bins=None,
    k=5, threshold=0.1, seed=None, normal_draws=50_000, quadrature_order=32,
    known_mu=None, known_density=None,
):
    """Estimate adjusted mean predictions and pointwise and simultaneous 95% intervals.

    Omit bins for discrete levels. For a continuous treatment, supply bin edges
    or (lower, upper) pairs. density_bins controls the separate density histogram.
    Optional oracle functions take (dose, W), with a vector for a single covariate.

    If has_valid_observed_adjustment_set is false, the estimates describe the
    observed adjustment formula without a causal guarantee from the full DAG.
    """
    adjustment, valid = ecm.adjustment_set(treatment)
    w = ecm.data[adjustment].to_numpy()
    a = ecm.data[treatment].to_numpy()
    y = ecm.data["Y_hat"].to_numpy(dtype=float)
    n = len(y)
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= n:
        raise ValueError("k must be between 2 and the number of rows")
    if not np.isfinite(y).all() or ecm.data[treatment].isna().any():
        raise ValueError("Predictions must be finite and treatment values cannot be missing")

    continuous = bins is not None
    if continuous:
        if a_levels is not None:
            raise ValueError("Supply either a_levels or bins")
        a = a.astype(float)
        if not np.isfinite(a).all():
            raise ValueError("Continuous treatment values must be finite")
        targets = _bin_ranges(bins)
    else:
        if any(x is not None for x in (density_bins, known_mu, known_density)):
            raise ValueError("Density bins and known nuisances require continuous bins")
        levels, labels = np.unique(a, return_inverse=True)
        targets = levels if a_levels is None else np.asarray(a_levels)
        if targets.ndim != 1 or not targets.size or not np.isin(targets, levels).all():
            raise ValueError("a_levels must be a nonempty sequence of observed levels")
        columns = np.searchsorted(levels, targets)

    rng = np.random.default_rng(seed)
    fold_ids = _fold_ids(n, k, rng, shuffle=continuous or seed is not None)
    scores = np.empty((n, len(targets)))
    probabilities = np.empty_like(scores)
    for i in range(k):
        test = fold_ids == i
        if continuous:
            scores[test], probabilities[test] = _continuous_scores(
                w, a, y, test, targets, density_bins, known_mu, known_density, quadrature_order,
            )
        else:
            scores[test], probabilities[test] = _discrete_scores(
                w, labels, y, test, columns, len(levels),
            )

    # Preserve the discrete estimator's 1/n convention and the bin estimator's 1/(n-1).
    inference = _inference(scores, rng, normal_draws, ddof=1 if continuous else 0)
    return {
        **inference,
        "targets": targets,
        "fold_ids": fold_ids,
        "pi_hat": probabilities.T,
        "edge_pi": ((probabilities < threshold) | (probabilities > 1 - threshold)).sum(axis=0),
        "adjustment_set": adjustment,
        "has_valid_observed_adjustment_set": valid,
    }


def _fold_ids(n, k, rng, *, shuffle):
    rows = np.arange(n)
    if shuffle:
        # Use the same split stream as the original experiments.
        split_seed = rng.integers(0, 2**32, dtype=np.uint32)
        np.random.RandomState(split_seed).shuffle(rows)
    fold_ids = np.empty(n, dtype=int)
    for i, fold in enumerate(np.array_split(rows, k)):
        fold_ids[fold] = i
    return fold_ids


def _class_probabilities(w_train, labels, w_test, n_classes, **options):
    """Restore the original column indices if a fold omits some classes."""
    classes, encoded = np.unique(labels, return_inverse=True)
    if not w_train.shape[1] or len(classes) == 1:
        frequencies = np.bincount(labels, minlength=n_classes) / len(labels)
        return np.broadcast_to(frequencies, (len(w_test), n_classes))

    model = XGBClassifier(n_jobs=1, **options).fit(w_train, encoded)
    probabilities = np.zeros((len(w_test), n_classes))
    probabilities[:, classes] = model.predict_proba(w_test)
    return probabilities


def _discrete_scores(w, labels, y, test, columns, n_levels):
    train = ~test
    if not np.isin(columns, labels[train]).all():
        raise ValueError("A training fold lacks a requested treatment level")
    if np.unique(labels[train]).size < 2:
        raise ValueError("A training fold needs at least two treatment levels")

    # One multinomial propensity fit serves all requested levels in this fold.
    pi = _class_probabilities(w[train], labels[train], w[test], n_levels)[:, columns]
    mu = np.empty_like(pi)
    for j, level in enumerate(columns):
        treated = train & (labels == level)
        if w.shape[1]:
            model = XGBRegressor(n_jobs=1).fit(w[treated], y[treated])
            mu[:, j] = model.predict(w[test])
        else:
            mu[:, j] = y[treated].mean()

    active = labels[test, None] == columns
    return mu + _correction(y[test, None] - mu, pi, active), pi


def _continuous_scores(w, a, y, test, bins, density_bins, known_mu, known_density, order):
    train = ~test
    w_test, a_test = w[test], a[test]
    covariates = w_test[:, 0] if w.shape[1] == 1 else w_test
    lower, upper = bins.T
    widths = upper - lower

    if known_mu is None:
        model = XGBRegressor(n_jobs=1).fit(np.column_stack((a[train], w[train])), y[train])
        mu = _tree_bin_average(model, w_test, bins)
        fitted = model.predict(np.column_stack((a_test, w_test)))
    else:
        mu = _bin_average(known_mu, covariates, bins, order)
        fitted = known_mu(a_test, covariates)

    if known_density is None:
        edges = _density_edges(density_bins, bins, train.sum())
        density, masses = _histogram_predictions(w[train], a[train], w_test, a_test, bins, edges)
    else:
        density = np.broadcast_to(known_density(a_test, covariates), a_test.shape)
        masses = _bin_average(known_density, covariates, bins, order) * widths

    dose = a_test[:, None]
    active = (lower <= dose) & (dose < upper)
    active |= (dose == upper) & (upper == upper.max())
    residual = (y[test] - fitted)[:, None]
    return mu + _correction(residual, density[:, None] * widths, active), masses


def _correction(residual, denominator, active):
    # Every row contributes the regression term. Only rows in the target
    # level or bin need a positive denominator for the residual correction.
    required = denominator[active]
    if not np.isfinite(required).all() or np.any(required <= 0):
        raise ValueError("Invalid treatment probability or density in a held-out fold")
    return np.divide(residual, denominator, out=np.zeros_like(denominator), where=active)


def _bin_ranges(bins):
    bins = np.asarray(bins, dtype=float)
    if bins.ndim == 1:
        bins = np.column_stack((bins[:-1], bins[1:]))
    if (bins.ndim != 2 or bins.shape[1] != 2 or not len(bins)
            or not np.isfinite(bins).all() or np.any(bins[:, 0] >= bins[:, 1])):
        raise ValueError("Supply increasing finite edges or (lower, upper) pairs with lower < upper")
    return bins


def _density_edges(edges, bins, train_size):
    lower, upper = bins.min(), bins.max()
    if edges is None:
        cells = min(20, max(1, train_size // 40))
        return np.linspace(lower, upper, cells + 1)

    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or edges[0] > lower or edges[-1] < upper):
        raise ValueError("density_bins must be increasing finite edges spanning the targets")
    return edges


def _histogram_predictions(w_train, a_train, w_test, a_test, bins, edges):
    def cell_ids(a):
        # Reserve the two outer classes for observations beyond the histogram.
        cells = np.searchsorted(edges, a, side="right")
        cells[a == edges[-1]] = len(edges) - 1
        return cells

    labels = cell_ids(a_train)
    widths = np.diff(edges)
    lower, upper = bins.T
    overlap = np.minimum(edges[1:, None], upper) - np.maximum(edges[:-1, None], lower)
    fractions = np.maximum(overlap, 0) / widths[:, None]
    required = np.flatnonzero((fractions > 0).any(axis=1)) + 1
    if not np.isin(required, labels).all():
        raise ValueError("Empty density cell in a training fold. Use coarser density_bins.")

    masses = _class_probabilities(
        w_train, labels, w_test, len(edges) + 1,
        max_depth=2, min_child_weight=20, n_estimators=50,
    )
    cells = cell_ids(a_test)
    inside = (cells > 0) & (cells < len(edges))
    density = np.zeros(len(a_test))
    density[inside] = masses[inside, cells[inside]] / widths[cells[inside] - 1]
    return density, masses[:, 1:-1] @ fractions


def _tree_bin_average(model, w, bins):
    """Integrate the fitted step function exactly for each distinct W."""
    trees = model.get_booster().trees_to_dataframe()
    splits = np.unique(trees.loc[trees["Feature"] == "f0", "Split"])
    unique_w, inverse = np.unique(w, axis=0, return_inverse=True)
    averages = np.empty((len(unique_w), len(bins)))

    for j, (lower, upper) in enumerate(bins):
        # At fixed W, only splits on the treatment (feature 0) can change a prediction.
        edges = np.r_[lower, splits[(lower < splits) & (splits < upper)], upper]
        midpoints = (edges[:-1] + edges[1:]) / 2
        weights = np.diff(edges) / (upper - lower)
        batch_size = max(1, 65_536 // len(midpoints))
        for start in range(0, len(unique_w), batch_size):
            batch = unique_w[start:start + batch_size]
            doses = np.tile(midpoints, len(batch))
            inputs = np.column_stack((doses, np.repeat(batch, len(midpoints), axis=0)))
            predictions = model.predict(inputs).reshape(len(batch), len(midpoints))
            averages[start:start + len(batch), j] = predictions @ weights
    return averages[inverse]


def _bin_average(function, w, bins, order):
    """Use Gauss–Legendre quadrature for a supplied regression or density."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    repeated_w = np.repeat(w, order, axis=0)
    averages = np.empty((len(w), len(bins)))
    for j, (lower, upper) in enumerate(bins):
        grid = (lower + upper) / 2 + (upper - lower) / 2 * nodes
        values = function(np.tile(grid, len(w)), repeated_w)
        values = np.broadcast_to(values, (len(repeated_w),))
        averages[:, j] = values.reshape(len(w), order) @ weights / 2
    return averages


def _inference(scores, rng, normal_draws, ddof):
    estimates = scores.mean(axis=0)
    covariance = np.atleast_2d(np.cov(scores, rowvar=False, ddof=ddof)) / len(scores)
    se = np.sqrt(np.diag(covariance))
    pointwise = norm.ppf(0.975)
    simultaneous = pointwise
    varying = se > 0
    if varying.any():
        sd = se[varying]
        correlation = covariance[np.ix_(varying, varying)] / np.outer(sd, sd)
        draws = rng.multivariate_normal(np.zeros(len(sd)), correlation, size=normal_draws)
        simultaneous = np.quantile(np.max(np.abs(draws), axis=1), 0.95)

    def intervals(critical):
        return np.column_stack((estimates - critical * se, estimates + critical * se))

    return {
        "thetas": estimates,
        "estimates": estimates,
        "se": se,
        "pointwise_intervals": intervals(pointwise),
        "simultaneous_intervals": intervals(simultaneous),
        "simultaneous_critical": simultaneous,
        "scores": scores,
        "covariance": covariance,
    }


def fit_continuous_toy_bins(ecm, edges, *, seed, n_splits=5, quadrature_order=16, **options):
    """Run the original continuous toy workflow on an ECM."""
    return fit_aipw(
        ecm, bins=edges, k=n_splits, seed=seed, quadrature_order=quadrature_order, **options,
    )
