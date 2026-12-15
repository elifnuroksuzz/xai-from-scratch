"""Shapley value attributions.

Both functions explain f(x) relative to a background set B using the
interventional value function

    v(S) = mean_{b in B} f(x_S, b_{not S})

i.e. features in coalition S take their values from x and the rest are
filled in from each background row. The attributions satisfy efficiency:

    sum_i phi_i = f(x) - mean_{b in B} f(b).
"""

from itertools import combinations
from math import comb, factorial

import numpy as np


def _value(f, x, background, masks):
    """v(S) for every row of a boolean mask matrix (n_masks, d)."""
    masks = np.asarray(masks, dtype=bool)
    n_bg = len(background)
    # Build all hybrid points at once: (n_masks * n_bg, d)
    hybrid = np.where(masks[:, None, :], x[None, None, :], background[None, :, :])
    out = np.asarray(f(hybrid.reshape(-1, len(x))), dtype=float)
    return out.reshape(len(masks), n_bg).mean(axis=1)


def exact_shapley(f, x, background):
    """Exact Shapley values by enumerating all 2^d coalitions.

    Cost is O(2^d * |B|) model evaluations, so this is for d <= ~15.
    """
    x = np.asarray(x, dtype=float)
    background = np.atleast_2d(np.asarray(background, dtype=float))
    d = len(x)
    masks = np.array([[(m >> j) & 1 for j in range(d)] for m in range(2**d)], dtype=bool)
    v = _value(f, x, background, masks)
    index = {tuple(m): i for i, m in enumerate(masks)}
    phi = np.zeros(d)
    for i in range(d):
        others = [j for j in range(d) if j != i]
        for size in range(d):
            weight = factorial(size) * factorial(d - size - 1) / factorial(d)
            for S in combinations(others, size):
                m = np.zeros(d, dtype=bool)
                m[list(S)] = True
                without = v[index[tuple(m)]]
                m[i] = True
                with_i = v[index[tuple(m)]]
                phi[i] += weight * (with_i - without)
    return phi


def _shapley_kernel(d, s):
    return (d - 1) / (comb(d, s) * s * (d - s))


def kernel_shap(f, x, background, n_samples=None, random_state=None):
    """Kernel SHAP (Lundberg & Lee, 2017).

    Solves the Shapley-kernel weighted least-squares problem
        min sum_z pi(z) (v(z) - phi_0 - z . phi)^2
    subject to the efficiency constraint, which is imposed exactly by
    eliminating the last coefficient.

    n_samples=None enumerates every coalition (then the result equals the
    exact Shapley values); otherwise coalitions are sampled by size in
    proportion to the kernel weight.
    """
    x = np.asarray(x, dtype=float)
    background = np.atleast_2d(np.asarray(background, dtype=float))
    d = len(x)
    rng = np.random.default_rng(random_state)

    if n_samples is None or n_samples >= 2**d - 2:
        Z = np.array([[(m >> j) & 1 for j in range(d)] for m in range(1, 2**d - 1)], dtype=bool)
        w = np.array([_shapley_kernel(d, int(z.sum())) for z in Z])
    else:
        sizes = np.arange(1, d)
        size_w = np.array([_shapley_kernel(d, s) * comb(d, s) for s in sizes])
        drawn = rng.choice(sizes, size=n_samples, p=size_w / size_w.sum())
        Z = np.zeros((n_samples, d), dtype=bool)
        for r, s in enumerate(drawn):
            Z[r, rng.choice(d, s, replace=False)] = True
        w = np.ones(n_samples)  # sizes already drawn in proportion to the kernel

    phi0 = _value(f, x, background, np.zeros((1, d), dtype=bool))[0]
    fx = _value(f, x, background, np.ones((1, d), dtype=bool))[0]
    v = _value(f, x, background, Z)

    # Substitute phi_d = (fx - phi0) - sum_{i<d} phi_i
    y = v - phi0 - Z[:, -1] * (fx - phi0)
    Zf = Z.astype(float)
    A = Zf[:, :-1] - Zf[:, [-1]]
    Aw = A * w[:, None]
    phi_head = np.linalg.lstsq(Aw.T @ A, Aw.T @ y, rcond=None)[0]
    phi = np.append(phi_head, (fx - phi0) - phi_head.sum())
    return phi
