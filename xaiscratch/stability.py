"""How much do attributions change when the input is perturbed?

A model can keep its prediction while its explanation reorders the
features. These scores measure that, comparing a reference attribution
vector with attributions computed on perturbed inputs.
"""

import numpy as np


def _rank(a):
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    # average ranks for ties
    for v in np.unique(a):
        idx = a == v
        r[idx] = r[idx].mean()
    return r


def spearman(a, b):
    ra, rb = _rank(np.asarray(a, float)), _rank(np.asarray(b, float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 1.0


def top_k_jaccard(a, b, k):
    ta = set(np.argsort(-np.abs(a))[:k])
    tb = set(np.argsort(-np.abs(b))[:k])
    return len(ta & tb) / len(ta | tb)


def attribution_stability(explain, x, noise_std, n_trials=20, k=3, random_state=None):
    """Compare explain(x) with explain(x + noise) over n_trials draws.

    noise_std may be a scalar or a per-feature array. Ranks use absolute
    attribution size. Returns mean Spearman rank correlation, mean top-k
    Jaccard overlap and the mean relative L2 change.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(random_state)
    ref = np.asarray(explain(x), dtype=float)
    rho, jac, rel = [], [], []
    for _ in range(n_trials):
        a = np.asarray(explain(x + rng.normal(0, noise_std, size=x.shape)), dtype=float)
        rho.append(spearman(np.abs(ref), np.abs(a)))
        jac.append(top_k_jaccard(ref, a, k))
        rel.append(np.linalg.norm(a - ref) / (np.linalg.norm(ref) + 1e-12))
    return {"spearman": float(np.mean(rho)), "top_k_jaccard": float(np.mean(jac)),
            "relative_change": float(np.mean(rel))}
