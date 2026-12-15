import numpy as np


def permutation_importance(predict, X, y, metric, n_repeats=10, random_state=None):
    """Drop in score when one feature column is shuffled (Breiman, 2001).

    metric(y_true, y_pred) must be "higher is better".
    Returns (mean_importance, std_importance), one value per feature.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(random_state)
    base = metric(y, predict(X))
    drops = np.zeros((X.shape[1], n_repeats))
    for j in range(X.shape[1]):
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops[j, r] = base - metric(y, predict(Xp))
    return drops.mean(axis=1), drops.std(axis=1)
