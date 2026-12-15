import numpy as np


def _grid(X, feature, grid_resolution):
    col = X[:, feature]
    if len(np.unique(col)) <= grid_resolution:
        return np.unique(col)
    return np.linspace(np.percentile(col, 5), np.percentile(col, 95), grid_resolution)


def ice_curves(predict, X, feature, grid=None, grid_resolution=20):
    """Individual conditional expectation: one curve per row of X.

    Returns (grid, curves) where curves has shape (n_rows, len(grid)).
    """
    X = np.asarray(X, dtype=float)
    grid = _grid(X, feature, grid_resolution) if grid is None else np.asarray(grid, dtype=float)
    stacked = np.repeat(X[None, :, :], len(grid), axis=0)
    stacked[:, :, feature] = grid[:, None]
    preds = np.asarray(predict(stacked.reshape(-1, X.shape[1])), dtype=float)
    return grid, preds.reshape(len(grid), len(X)).T


def partial_dependence(predict, X, feature, grid=None, grid_resolution=20):
    """Partial dependence (Friedman, 2001): the average of the ICE curves."""
    grid, curves = ice_curves(predict, X, feature, grid, grid_resolution)
    return grid, curves.mean(axis=0)
