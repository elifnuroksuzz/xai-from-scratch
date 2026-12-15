import numpy as np
import pytest

from xaiscratch import exact_shapley, kernel_shap


def linear(w, b=0.3):
    return lambda X: X @ w + b


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    w = np.array([1.5, -2.0, 0.5, 0.0, 3.0])
    bg = rng.normal(size=(30, 5))
    x = rng.normal(size=5)
    return w, bg, x


def test_linear_closed_form(setup):
    # For a linear model, phi_i = w_i * (x_i - E[x_i]).
    w, bg, x = setup
    phi = exact_shapley(linear(w), x, bg)
    np.testing.assert_allclose(phi, w * (x - bg.mean(axis=0)), atol=1e-10)


def test_efficiency_nonlinear(setup):
    _, bg, x = setup
    f = lambda X: np.sin(X[:, 0]) * X[:, 1] + X[:, 2] ** 2 - X[:, 3] * X[:, 4]
    phi = exact_shapley(f, x, bg)
    assert phi.sum() == pytest.approx(f(x[None])[0] - f(bg).mean(), abs=1e-10)


def test_dummy_and_symmetry():
    rng = np.random.default_rng(1)
    bg = rng.normal(size=(20, 3))
    f = lambda X: X[:, 0] * X[:, 1]           # feature 2 is never used
    x = np.array([2.0, 2.0, 5.0])
    bg_sym = np.c_[bg[:, 0], bg[:, 0], bg[:, 2]]   # features 0 and 1 interchangeable
    phi = exact_shapley(f, x, bg_sym)
    assert phi[2] == pytest.approx(0.0, abs=1e-12)
    assert phi[0] == pytest.approx(phi[1], abs=1e-12)


def test_kernel_shap_full_enumeration_is_exact(setup):
    _, bg, x = setup
    f = lambda X: np.tanh(X[:, 0] + X[:, 1] * X[:, 2]) + 0.5 * X[:, 3] - X[:, 4] ** 3
    np.testing.assert_allclose(kernel_shap(f, x, bg), exact_shapley(f, x, bg), atol=1e-8)


def test_kernel_shap_sampled_is_close_and_efficient(setup):
    _, bg, x = setup
    f = lambda X: np.tanh(X[:, 0] + X[:, 1] * X[:, 2]) + 0.5 * X[:, 3] - X[:, 4]
    phi = kernel_shap(f, x, bg, n_samples=20, random_state=0)
    exact = exact_shapley(f, x, bg)
    assert phi.sum() == pytest.approx(exact.sum(), abs=1e-10)
    assert np.abs(phi - exact).max() < 0.15
