"""Explain one prediction of a logistic regression on the breast cancer data
with every method in the package, and check how far the methods agree.

Run: python examples/explain_breast_cancer.py   (needs scikit-learn)
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

from xaiscratch import (
    attribution_stability,
    exact_shapley,
    integrated_gradients,
    kernel_shap,
    lime_tabular,
    permutation_importance,
)
from xaiscratch.stability import spearman

data = load_breast_cancer()
cols = [0, 1, 6, 7, 20, 21, 26, 27]           # 8 features keep exact Shapley cheap
X = data.data[:, cols]
names = [data.feature_names[c] for c in cols]
X = (X - X.mean(0)) / X.std(0)
y = data.target

model = LogisticRegression(max_iter=1000).fit(X, y)
logit = lambda Z: model.decision_function(Z)    # explain the log-odds
w = model.coef_[0]

rng = np.random.default_rng(0)
background = X[rng.choice(len(X), 50, replace=False)]
x = X[0]

shap_exact = exact_shapley(logit, x, background)
shap_kernel = kernel_shap(logit, x, background, n_samples=120, random_state=0)
lime = lime_tabular(logit, x, X, random_state=0)
ig = integrated_gradients(lambda P: np.tile(w, (len(P), 1)), x, background.mean(0))
acc = lambda t, p: np.mean(t == p)
perm, _ = permutation_importance(model.predict, X, y, acc, n_repeats=5, random_state=0)

print(f"{'feature':<24}{'exact SHAP':>11}{'kernelSHAP':>11}{'LIME*x':>9}{'IG':>8}{'perm imp':>10}")
for i, n in enumerate(names):
    print(f"{n:<24}{shap_exact[i]:>11.3f}{shap_kernel[i]:>11.3f}"
          f"{lime['coef'][i] * (x[i] - background[:, i].mean()):>9.3f}{ig[i]:>8.3f}{perm[i]:>10.3f}")

print(f"\nsum of SHAP = {shap_exact.sum():.4f}, f(x) - E[f] = {logit(x[None])[0] - logit(background).mean():.4f}")
print(f"rank agreement exact SHAP vs LIME: {spearman(np.abs(shap_exact), np.abs(lime['coef'] * (x - background.mean(0)))):.3f}")
print(f"LIME local fidelity (weighted R^2): {lime['score']:.3f}")

stab = attribution_stability(lambda z: kernel_shap(logit, z, background, n_samples=120, random_state=0),
                             x, noise_std=0.1, n_trials=10, k=3, random_state=0)
print("kernelSHAP stability under 0.1-sd input noise:", {k: round(v, 3) for k, v in stab.items()})

# --- Part 2: a non-linear model, where the methods stop agreeing -----------
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
proba = lambda Z: rf.predict_proba(Z)[:, 1]
rf_shap = exact_shapley(proba, x, background)
rf_lime = lime_tabular(proba, x, X, random_state=0)
rf_lime_attr = rf_lime["coef"] * (x - background.mean(0))

print("\nRandom forest, P(benign):")
print(f"{'feature':<24}{'exact SHAP':>11}{'LIME*x':>9}")
for i, n in enumerate(names):
    print(f"{n:<24}{rf_shap[i]:>11.3f}{rf_lime_attr[i]:>9.3f}")
print(f"rank agreement exact SHAP vs LIME: {spearman(np.abs(rf_shap), np.abs(rf_lime_attr)):.3f}")
print(f"LIME local fidelity (weighted R^2): {rf_lime['score']:.3f}")
stab = attribution_stability(lambda z: exact_shapley(proba, z, background), x,
                             noise_std=0.1, n_trials=10, k=3, random_state=0)
print("exact SHAP stability under 0.1-sd input noise:", {k: round(v, 3) for k, v in stab.items()})
