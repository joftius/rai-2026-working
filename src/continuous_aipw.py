import numpy as np
from scipy.stats import norm
from xgboost import XGBClassifier, XGBRegressor


def _bin_ranges(bins):
    """Accept adjacent bin edges or an ordered sequence of (lower, upper) pairs."""
    bins = np.asarray(bins, dtype=float)
    if bins.ndim == 1 and bins.size >= 2:
        if np.any(np.diff(bins) <= 0):
            raise ValueError("Bin edges must be strictly increasing.")
        bins = np.column_stack((bins[:-1], bins[1:]))
    if (bins.ndim != 2 or bins.shape[1] != 2 or not len(bins)
            or not np.isfinite(bins).all() or np.any(bins[:, 0] >= bins[:, 1])):
        raise ValueError("Supply finite bin edges or (lower, upper) pairs with lower < upper.")
    return bins


def _class_probabilities(w_train, labels, w_test, n_classes, **classifier_options):
    """Fit on the classes present in this fold and restore their original columns."""
    classes, encoded = np.unique(labels, return_inverse=True)
    probabilities = np.zeros((len(w_test), n_classes))
    if len(classes) == 1:
        probabilities[:, classes[0]] = 1.0
    else:
        prop_model = XGBClassifier(n_jobs=1, **classifier_options)
        prop_model.fit(w_train, encoded)
        probabilities[:, classes] = prop_model.predict_proba(w_test)
    return probabilities


def _density_labels(a, edges):
    # Class 0 and the last class collect observations outside the finite cells.
    labels = np.searchsorted(edges, a, side="right")
    labels[a == edges[-1]] = len(edges) - 1
    return labels


def _histogram_predictions(w_train, a_train, w_test, a_test, bins, edges):
    labels = _density_labels(a_train, edges)
    # Histogram classes can be sparse. Use shallow trees to stabilize the
    # fitted cell probabilities before they are used as inverse weights.
    masses = _class_probabilities(
        w_train, labels, w_test, len(edges) + 1,
        max_depth=2, min_child_weight=20, n_estimators=50,
    )
    widths = np.diff(edges)
    # Column j is the fraction of each density cell lying inside target bin j.
    intersection = np.minimum(edges[1:, None], bins[:, 1]) - np.maximum(edges[:-1, None], bins[:, 0])
    fractions = np.maximum(intersection, 0) / widths[:, None]
    active_cells = np.flatnonzero((fractions > 0).any(axis=1)) + 1
    if not np.isin(active_cells, labels).all():
        raise ValueError("A density cell inside the target bins is empty in a training fold. "
                         "Use coarser density_bins or restrict the targets to supported ranges.")

    test_cells = _density_labels(a_test, edges)
    inside = (test_cells > 0) & (test_cells < len(edges))
    pi_at_a = np.zeros(len(a_test))
    pi_at_a[inside] = masses[np.flatnonzero(inside), test_cells[inside]] / widths[test_cells[inside] - 1]
    return pi_at_a, masses[:, 1:-1] @ fractions


def _bin_average(predict, w_test, bins, nodes, weights):
    averages = np.empty((len(w_test), len(bins)))
    repeated_w = np.repeat(w_test, len(nodes), axis=0)
    for j, (lower, upper) in enumerate(bins):
        grid = (lower + upper) / 2 + (upper - lower) / 2 * nodes
        predictions = np.broadcast_to(
            predict(np.tile(grid, len(w_test)), repeated_w), (len(repeated_w),),
        )
        averages[:, j] = predictions.reshape(len(w_test), len(nodes)) @ weights
    return averages


def _tree_bin_average(model, w_test, bins):
    """Average a fitted tree ensemble over uniform treatment bins."""
    tree_nodes = model.get_booster().trees_to_dataframe()
    # Treatment is the first model feature. With W fixed, predictions can
    # change only at a split on that feature.
    splits = np.unique(tree_nodes.loc[tree_nodes["Feature"] == "f0", "Split"])
    covariates, inverse = np.unique(w_test, axis=0, return_inverse=True)
    averages = np.empty((len(covariates), len(bins)))
    for j, (lower, upper) in enumerate(bins):
        boundaries = np.r_[lower, splits[(lower < splits) & (splits < upper)], upper]
        widths = np.diff(boundaries)
        midpoints = boundaries[:-1] + widths / 2
        weights = widths / (upper - lower)
        # Bound each prediction matrix even when every row has distinct W.
        batch_size = max(1, 65_536 // len(midpoints))
        for start in range(0, len(covariates), batch_size):
            batch = covariates[start:start + batch_size]
            inputs = np.column_stack((
                np.tile(midpoints, len(batch)), np.repeat(batch, len(midpoints), axis=0),
            ))
            predictions = model.predict(inputs).reshape(len(batch), len(midpoints))
            averages[start:start + len(batch), j] = predictions @ weights
    return averages[inverse]


def fit_aipw(
    w, a, y_star, *, a_levels=None, bins=None, density_bins=None, k=5,
    threshold=0.1, seed=None, normal_draws=50_000, quadrature_order=32,
    known_mu=None, known_density=None,
):
    """Cross-fit AIPW for categorical levels or uniform continuous bin targets.

    Supply bins to use continuous treatment. Bins are left-closed and
    right-open, with the largest endpoint included. density_bins sets the
    optional histogram edges for the conditional density, separately from the
    targets. W can be a vector or a matrix of numeric adjustment features.
    Fitted trees are integrated over their treatment splits. quadrature_order
    applies to supplied known nuisance functions.
    """
    # Guide 6, §4, step 1: take held-out explanatory rows and fixed predictions.
    w, a, y_star = map(np.asarray, (w, a, y_star))
    if (a.ndim != 1 or y_star.shape != a.shape or w.ndim not in (1, 2)
            or w.shape[0] != len(a) or not np.isfinite(y_star).all()):
        raise ValueError("W, A, and finite model predictions must have aligned rows.")
    features = w[:, None] if w.ndim == 1 else w
    continuous = bins is not None

    if continuous:
        if a_levels is not None:
            raise ValueError("Supply either a_levels or bins.")
        bins = _bin_ranges(bins)
        a = np.asarray(a, dtype=float)
        if not np.isfinite(a).all():
            raise ValueError("Continuous treatment values must be finite.")
        lower, upper = bins[:, 0], bins[:, 1]
        right_endpoint = (a[:, None] == upper) & (upper == upper.max())
        in_target = (a[:, None] >= lower) & ((a[:, None] < upper) | right_endpoint)
        nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
        weights = weights / 2
        n_targets = len(bins)
        if density_bins is not None:
            density_bins = np.asarray(density_bins, dtype=float)
            if (density_bins.ndim != 1 or len(density_bins) < 2
                    or not np.isfinite(density_bins).all()
                    or np.any(np.diff(density_bins) <= 0)
                    or density_bins[0] > lower.min() or density_bins[-1] < upper.max()):
                raise ValueError("density_bins must be increasing finite edges spanning the targets.")
    else:
        if density_bins is not None or known_mu is not None or known_density is not None:
            raise ValueError("density_bins and known nuisances apply to continuous bins.")
        observed_levels, labels = np.unique(a, return_inverse=True)
        a_levels = observed_levels if a_levels is None else np.asarray(a_levels)
        if (a_levels.ndim != 1 or not len(a_levels)
                or not np.isin(a_levels, observed_levels).all()):
            raise ValueError("a_levels must be a nonempty sequence of observed levels.")
        level_columns = np.searchsorted(observed_levels, a_levels)
        n_targets = len(a_levels)
        in_target = a[:, None] == a_levels

    # Step 2: split row indices as in the discrete notebook, and reuse the folds.
    n = len(a)
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= n:
        raise ValueError("The number of folds must be an integer between 2 and the number of rows.")
    rng = np.random.default_rng(seed)
    row_ids = np.arange(n)
    if seed is not None or continuous:
        split_seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        np.random.RandomState(split_seed).shuffle(row_ids)
    folds = np.array_split(row_ids, k)
    phi = np.empty((n, n_targets))
    pi_hat = np.empty((n_targets, n))
    fold_ids = np.empty(n, dtype=int)

    for fold_id, fold in enumerate(folds):
        # Preserve the input row order within the training and held-out sets.
        test = np.sort(fold)
        train = np.sort(np.concatenate(folds[:fold_id] + folds[fold_id + 1:]))
        fold_ids[test] = fold_id
        # Step 3: fit the nuisance models on the other folds, then predict here.
        if continuous:
            if known_mu is None:
                outcome_model = XGBRegressor(n_jobs=1)
                outcome_model.fit(np.column_stack((a[train], features[train])), y_star[train])
                mu_hat = _tree_bin_average(outcome_model, features[test], bins)
                mu_at_a = outcome_model.predict(np.column_stack((a[test], features[test])))
            else:
                mu_hat = _bin_average(known_mu, w[test], bins, nodes, weights)
                mu_at_a = known_mu(a[test], w[test])
            residual = (y_star[test] - mu_at_a)[:, None]
            if known_density is None:
                density_edges = density_bins
                if density_edges is None:
                    cells = min(20, max(1, len(train) // 40))
                    density_edges = np.linspace(lower.min(), upper.max(), cells + 1)
                pi_at_a, probabilities = _histogram_predictions(
                    features[train], a[train], features[test], a[test], bins, density_edges,
                )
            else:
                pi_at_a = np.broadcast_to(known_density(a[test], w[test]), (len(test),))
                probabilities = _bin_average(known_density, w[test], bins, nodes, weights) * (upper - lower)

            # The classifier estimates cell masses. Divide by widths to get
            # densities. The uniform target density is 1 / target bin width.
            correction_denominator = pi_at_a[:, None] * (upper - lower)
        else:
            if not np.isin(level_columns, labels[train]).all():
                raise ValueError(f"Training fold {fold_id + 1} lacks a requested level.")
            probabilities = _class_probabilities(
                features[train], labels[train], features[test], len(observed_levels),
            )[:, level_columns]
            mu_hat = np.empty((len(test), n_targets))
            for j, level in enumerate(a_levels):
                treated = train[a[train] == level]
                outcome_model = XGBRegressor(n_jobs=1)
                outcome_model.fit(features[treated], y_star[treated])
                mu_hat[:, j] = outcome_model.predict(features[test])
            residual = y_star[test, None] - mu_hat
            correction_denominator = probabilities

        # Step 6 (overlap): only observed values inside a target need a weight.
        # pi_hat retains target probabilities for the original overlap diagnostics.
        active = in_target[test]
        denominators = correction_denominator[active]
        if np.any(~np.isfinite(denominators) | (denominators <= 0)):
            raise ValueError(f"Invalid treatment weight in fold {fold_id + 1}.")
        # Step 4: combine held-out predictions and weighted residuals.
        correction = np.divide(
            residual, correction_denominator, out=np.zeros_like(mu_hat), where=active,
        )
        phi[test] = mu_hat + correction
        pi_hat[:, test] = probabilities.T

    # Step 5: collect the per-target means and their joint covariance.
    thetas = phi.mean(axis=0)
    covariance = np.atleast_2d(np.cov(phi, rowvar=False, ddof=int(continuous))) / n
    se = np.sqrt(np.diag(covariance))
    pointwise_critical = norm.ppf(0.975)
    nonconstant = se > 0
    simultaneous_critical = pointwise_critical
    if nonconstant.any():
        sd = se[nonconstant]
        correlation = covariance[np.ix_(nonconstant, nonconstant)] / np.outer(sd, sd)
        z = rng.multivariate_normal(np.zeros(len(sd)), correlation, size=normal_draws)
        simultaneous_critical = np.quantile(np.max(np.abs(z), axis=1), 0.95)

    # Step 7: repeat the whole fit on fresh data to check oracle coverage.
    return {
        "thetas": thetas,
        "estimates": thetas,
        "se": se,
        "edge_pi": np.sum((pi_hat < threshold) | (pi_hat > 1 - threshold), axis=1),
        "pi_hat": pi_hat,
        "pointwise_intervals": np.column_stack((thetas - pointwise_critical * se, thetas + pointwise_critical * se)),
        "simultaneous_intervals": np.column_stack((
            thetas - simultaneous_critical * se, thetas + simultaneous_critical * se,
        )),
        "simultaneous_critical": simultaneous_critical,
        "scores": phi,
        "fold_ids": fold_ids,
        "covariance": covariance,
        "targets": bins if continuous else a_levels,
    }


def fit_continuous_toy_bins(
    w, a, y_star, edges, *, seed, n_splits=5, normal_draws=50_000,
    quadrature_order=16, known_mu=None, known_density=None,
):
    """Compatibility entry point for the original continuous toy notebook."""
    return fit_aipw(
        w, a, y_star, bins=edges, k=n_splits, seed=seed, normal_draws=normal_draws,
        quadrature_order=quadrature_order, known_mu=known_mu, known_density=known_density,
    )
