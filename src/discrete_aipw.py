import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from samplers import sample_case1, size

# def cross_fitted_aipw(size = size, k = 5, threshold = 0.1, sampler = sample_case1):
def cross_fitted_aipw(size = size, k = 5, threshold = 0.1, sampler = sample_case1, *, a_levels = None):
    (w, a, m, y, u) = sampler(size)
    phis = []
    merged_all = []

    a_levels = np.unique(a) if a_levels is None else np.asarray(a_levels)
    for a_value in a_levels:
        # The Sachs sampler supplies multiple W columns. A and Y are the last two.
        data = np.column_stack([w, a, y])
        folds = np.array_split(data, k)
        
        for i in range(k):
            training =   np.concatenate([fold[:, :data.shape[1]] for j, fold in enumerate(folds) if j != i])
            outcome_model = XGBRegressor()
            # handle lack of treated data
            treated = training[:, -2] == a_value
            if not treated.any():
                raise ValueError(f'Training fold {i + 1} lacks treatment level {a_value}.')
            outcome_model.fit(training[treated, :-2], training[treated, -1])
    
            prop_model = XGBClassifier()
            # handle missing levels
            train_levels, labels = np.unique(training[:, -2], return_inverse=True)
            if train_levels.size < 2:
                raise ValueError(f'Training fold {i + 1} needs at least two treatment levels.')
            prop_model.fit(training[:, :-2], labels)
            # Match the probability column to this level in the current fold.
            prop_column = np.flatnonzero(train_levels[prop_model.classes_] == a_value)[0]
            w_test = folds[i][:, :-2]
    
            folds[i] = np.column_stack([
                folds[i],
                outcome_model.predict(w_test),
                prop_model.predict_proba(w_test)[:, prop_column]
            ])
    
        # doubly-robust estimation with previously predicted data
        merged = np.row_stack(folds)
        merged_all.append(merged)

        phis.append(
            merged[:, -2] +
            np.where(merged[:, -4] == a_value, 1, 0) / merged[:, -1] *
            (merged[:, -3] - merged[:, -2])
        )

    phis = np.array(phis)
    thetas = phis.mean(axis=1)
    se = phis.std(axis=1) / np.sqrt(size)

    # p.6 -- how many pi-hat's is close to 0 or 1
    merged_all = np.array(merged_all)
    merged_all.shape
    
    # Use this level's probabilities and count predictions in either tail.
    # edge_pi = np.sum((merged_all[:,:,5] < threshold) & (merged_all[:,:,5] > (1 - threshold)), axis=1)
    pi_hat = merged_all[:, :, -1]
    edge_pi = np.sum((pi_hat < threshold) | (pi_hat > (1 - threshold)), axis=1)

    return {
        "thetas": thetas,
        "se": se,
        "edge_pi": edge_pi,
        "pi_hat": pi_hat
    }
