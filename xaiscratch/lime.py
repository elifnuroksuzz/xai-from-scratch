"""LIME for tabular data (Ribeiro et al., 2016), continuous features."""

import numpy as np


def lime_tabular(f, x, X_train, n_samples=5000, kernel_width=None, alpha=1e-3,
                 random_state=None):
    """Fit a locally weighted linear surrogate around x.

    Perturbations are drawn from a Gaussian with the training data's
    per-feature scale, centred on x. Each sample is weighted by an
    exponential kernel on its standardised distance to x, and a weighted
    ridge regression is fitted in standardised units.

    Returns a dict with
        coef       : surrogate slopes in the original feature units
        intercept  : surrogate prediction at x
        score      : weighted R^2 of the surrogate (local fidelity)
    """
    x = np.asarray(x, dtype=float)
    X_train = np.asarray(X_train, dtype=float)
    d = len(x)
    rng = np.random.default_rng(random_state)
    scale = X_train.std(axis=0)
    scale[scale == 0] = 1.0
    kernel_width = kernel_width or 0.75 * np.sqrt(d)

    U = rng.normal(size=(n_samples, d))      # standardised offsets from x
    Z = x + U * scale
    y = np.asarray(f(Z), dtype=float)
    dist = np.linalg.norm(U, axis=1)
    w = np.exp(-(dist**2) / kernel_width**2)

    A = np.c_[np.ones(n_samples), U]
    Aw = A * w[:, None]
    reg = alpha * np.eye(d + 1)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Aw.T @ A + reg, Aw.T @ y)

    pred = A @ beta
    ybar = np.average(y, weights=w)
    score = 1 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - ybar) ** 2)
    return {"coef": beta[1:] / scale, "intercept": beta[0], "score": float(score)}
