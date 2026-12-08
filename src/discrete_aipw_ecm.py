"""Cross-fitted AIPW for discrete treatments in an ECM."""

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from .ecm import ECM


def cross_fitted_aipw(ecm: ECM, k=5, threshold=0.1, *, a_levels=None, treatment="A"):
    """Estimate the adjusted mean prediction and report whether the full DAG supports it."""
    adjustment, has_valid_set = ecm.adjustment_set(treatment)
    w = ecm.data[adjustment].to_numpy()
    a = ecm.data[treatment].to_numpy()
    y = ecm.data["Y_hat"].to_numpy()
    n = len(y)
    if not 2 <= k <= n:
        raise ValueError("k must be between 2 and the number of rows")

    levels = np.unique(a) if a_levels is None else np.asarray(a_levels)
    folds = np.array_split(np.arange(n), k)
    scores = np.empty((len(levels), n))
    pi_hat = np.empty_like(scores)

    for j, level in enumerate(levels):
        for i, test in enumerate(folds):
            train = np.concatenate(folds[:i] + folds[i + 1:])
            a_train = a[train]
            treated = a_train == level
            if not treated.any():
                raise ValueError(f"Training fold {i + 1} lacks treatment level {level}.")

            train_levels, labels = np.unique(a_train, return_inverse=True)
            if train_levels.size < 2:
                raise ValueError(f"Training fold {i + 1} needs at least two treatment levels.")

            if adjustment:
                outcome = XGBRegressor().fit(w[train[treated]], y[train[treated]])
                propensity = XGBClassifier().fit(w[train], labels)
                column = np.flatnonzero(train_levels[propensity.classes_] == level)[0]
                mu = outcome.predict(w[test])
                pi = propensity.predict_proba(w[test])[:, column]
            else:
                # With no adjustment covariates, both fits are simple training-fold averages.
                mu = y[train[treated]].mean()
                pi = treated.mean()

            pi_hat[j, test] = pi
            scores[j, test] = mu + (a[test] == level) / pi * (y[test] - mu)

    return {
        "thetas": scores.mean(axis=1),
        "se": scores.std(axis=1) / np.sqrt(n),
        "edge_pi": np.sum((pi_hat < threshold) | (pi_hat > 1 - threshold), axis=1),
        "pi_hat": pi_hat,
        "adjustment_set": adjustment,
        "has_valid_observed_adjustment_set": has_valid_set,
    }
