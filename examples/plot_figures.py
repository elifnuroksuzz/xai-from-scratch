"""Figures for the README.

Left: exact SHAP and LIME attributions for one random forest prediction.
Right: ICE curves and the partial dependence curve for a model whose slope
flips sign with another feature, where the PDP alone hides the effect.

Run: python examples/plot_figures.py   (needs matplotlib, scikit-learn)
Writes docs/shap_lime_ice.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from xaiscratch import exact_shapley, ice_curves, lime_tabular, partial_dependence
from xaiscratch.stability import spearman

# --- left panel: SHAP vs LIME on a random forest -------------------------------
data = load_breast_cancer()
cols = [0, 1, 6, 7, 20, 21, 26, 27]
X = data.data[:, cols]
X = (X - X.mean(0)) / X.std(0)
names = [data.feature_names[c] for c in cols]
rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, data.target)
proba = lambda Z: rf.predict_proba(Z)[:, 1]
rng = np.random.default_rng(0)
background = X[rng.choice(len(X), 50, replace=False)]
x = X[0]
shap = exact_shapley(proba, x, background)
lime = lime_tabular(proba, x, X, random_state=0)
lime_attr = lime["coef"] * (x - background.mean(0))
rho = spearman(np.abs(shap), np.abs(lime_attr))

# --- right panel: ICE vs PDP ----------------------------------------------------
r2 = np.random.default_rng(1)
Xi = np.c_[r2.normal(size=60), r2.choice([-1.0, 1.0], size=60), r2.normal(size=60)]
f = lambda Z: Z[:, 0] * Z[:, 1] + 0.5 * Z[:, 2]
grid, curves = ice_curves(f, Xi, 0, grid=np.linspace(-2, 2, 21))
_, pd = partial_dependence(f, Xi, 0, grid=grid)

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
order = np.argsort(np.abs(shap))
y = np.arange(len(names))
a.barh(y + 0.2, shap[order], height=0.38, color="#4b5bd6", label="Kesin SHAP")
a.barh(y - 0.2, lime_attr[order], height=0.38, color="#e39b3b", label="LIME")
a.set_yticks(y, [names[i] for i in order], fontsize=9)
a.axvline(0, color="#777", lw=0.8)
a.set_xlabel("P(iyi huylu) üzerindeki katkı")
a.set_title(f"Rastgele orman: SHAP ve LIME\nsıra uyumu (Spearman) = {rho:.2f}, LIME yerel R² = {lime['score']:.2f}", fontsize=11)
a.legend(frameon=False, loc="lower left")

for c, s in zip(curves, Xi[:, 1]):
    b.plot(grid, c, color="#4b5bd6" if s > 0 else "#d0473f", alpha=0.25, lw=1)
b.plot(grid, pd, color="black", lw=2.5, label="PDP (ortalama)")
b.set_xlabel("x₀"); b.set_ylabel("f(x) = x₀ · x₁ + 0.5 · x₂")
b.set_title("ICE eğrileri ve PDP\nmavi: x₁ = +1, kırmızı: x₁ = −1; ortalama etkiyi gizliyor", fontsize=11)
b.legend(frameon=False, loc="upper left")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "shap_lime_ice.png"
fig.savefig(out, dpi=110)
print("wrote", out)
