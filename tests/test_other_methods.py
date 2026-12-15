import numpy as np
import pytest

from xaiscratch import (
    attribution_stability,
    exact_shapley,
    ice_curves,
    integrated_gradients,
    lime_tabular,
    partial_dependence,
    permutation_importance,
)
from xaiscratch.stability import spearman, top_k_jaccard


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def test_lime_recovers_linear_slopes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)) * [1, 2, 0.5, 3]
    w = np.array([2.0, -1.0, 4.0, 0.0])
    out = lime_tabular(lambda Z: Z @ w + 1, X[0], X, random_state=0)
    np.testing.assert_allclose(out["coef"], w, atol=1e-2)
    assert out["score"] > 0.999


def test_lime_local_fidelity_on_nonlinear():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2))
    f = lambda Z: Z[:, 0] ** 2 + Z[:, 1]
    x = np.array([1.0, 0.0])
    out = lime_tabular(f, x, X, kernel_width=0.3, random_state=0)
    # local gradient at x is (2*x0, 1) = (2, 1)
    np.testing.assert_allclose(out["coef"], [2.0, 1.0], atol=0.15)


def test_permutation_importance_ranks_used_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = 3 * X[:, 0] + 0.5 * X[:, 1]
    predict = lambda Z: 3 * Z[:, 0] + 0.5 * Z[:, 1]
    r2 = lambda t, p: 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
    mean, std = permutation_importance(predict, X, y, r2, n_repeats=5, random_state=0)
    assert mean[0] > mean[1] > mean[2]
    assert mean[2] == pytest.approx(0.0, abs=1e-12)
    assert std.shape == (3,)


def test_pdp_of_additive_model_matches_component():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    predict = lambda Z: np.sin(Z[:, 0]) + 2 * Z[:, 1]
    grid, pd = partial_dependence(predict, X, 0, grid=np.linspace(-1, 1, 7))
    np.testing.assert_allclose(pd, np.sin(grid) + 2 * X[:, 1].mean(), atol=1e-12)


def test_ice_shows_heterogeneity_pdp_hides():
    rng = np.random.default_rng(0)
    X = np.c_[rng.normal(size=200), rng.choice([-1.0, 1.0], size=200)]
    predict = lambda Z: Z[:, 0] * Z[:, 1]     # slope flips with the sign of x1
    grid, curves = ice_curves(predict, X, 0, grid=np.linspace(-2, 2, 5))
    slopes = (curves[:, -1] - curves[:, 0]) / 4
    assert set(np.round(slopes, 6)) == {-1.0, 1.0}
    _, pd = partial_dependence(predict, X, 0, grid=grid)
    assert np.ptp(pd) < np.ptp(curves[0])     # averaged curve is much flatter


def test_integrated_gradients_completeness_logistic():
    w, b = np.array([1.2, -0.7, 2.0]), -0.4
    F = lambda X: sigmoid(X @ w + b)
    grad = lambda X: (F(X) * (1 - F(X)))[:, None] * w
    x = np.array([0.5, 1.5, -0.3])
    base = np.zeros(3)
    attr = integrated_gradients(grad, x, base, steps=200)
    assert attr.sum() == pytest.approx(F(x[None])[0] - F(base[None])[0], abs=1e-5)


def test_integrated_gradients_linear_exact():
    w = np.array([2.0, -3.0])
    attr = integrated_gradients(lambda X: np.tile(w, (len(X), 1)), np.array([1.0, 2.0]), steps=1)
    np.testing.assert_allclose(attr, [2.0, -6.0])


def test_rank_helpers():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert top_k_jaccard(np.array([5, 4, 0, 0]), np.array([4, 5, 0, 1]), 2) == 1.0


def test_stability_zero_noise_is_perfect_and_noise_degrades():
    rng = np.random.default_rng(0)
    bg = rng.normal(size=(20, 4))
    f = lambda X: np.tanh(X[:, 0] * X[:, 1]) + X[:, 2] ** 2 + 0.1 * X[:, 3]
    explain = lambda x: exact_shapley(f, x, bg)
    x = np.array([0.8, -0.5, 1.2, 0.3])
    calm = attribution_stability(explain, x, 0.0, n_trials=3, random_state=0)
    assert calm["spearman"] == pytest.approx(1.0)
    assert calm["relative_change"] == pytest.approx(0.0, abs=1e-12)
    noisy = attribution_stability(explain, x, 1.0, n_trials=10, random_state=0)
    assert noisy["relative_change"] > 0.1
