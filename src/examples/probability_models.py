"""Example for vault note `02 Math/Probability Models`.

Synthetic journal (known truth, see synthetic_journal.py). Walk-forward out-of-sample P(win) from:
BaseRate, logistic regression (main effects), gradient boosting (HistGradientBoostingClassifier).
Brier / log loss, bootstrap CI of the per-trade loss difference, recovery of the planted
breakout x high-vol interaction, odds ratios, permutation importance on held-out data, small-n run.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tstats as ts  # noqa: E402
from synthetic_journal import features, make_journal  # noqa: E402

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"

MODELS = {
    "BaseRate": ts.BaseRate,
    "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    "Logistic-strong-L2": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=1000)),
    "GBM": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=0),
}


def evaluate(n, seed, show=True):
    df = make_journal(n, seed=seed)
    X, y = features(df), df["win"].to_numpy()
    preds = {k: ts.walk_forward_predict(f, X, y, n_splits=5) for k, f in MODELS.items()}
    m = ~np.isnan(preds["Logistic"])
    rows = {k: {"brier": ts.brier(y[m], p[m]), "log_loss": log_loss(y[m], p[m])} for k, p in preds.items()}
    rows["Truth (true_p)"] = {"brier": ts.brier(y[m], df.true_p[m]), "log_loss": log_loss(y[m], df.true_p[m])}
    res = pd.DataFrame(rows).T
    if show:
        print(f"\n=== n = {n} trades, out-of-sample rows = {m.sum()} ===")
        print(res.round(4).to_string())
        for a, b in [("Logistic", "BaseRate"), ("Logistic-strong-L2", "BaseRate"), ("GBM", "BaseRate"), ("GBM", "Logistic"), ("GBM", "Logistic-strong-L2")]:
            d = (preds[a][m] - y[m]) ** 2 - (preds[b][m] - y[m]) ** 2  # < 0 means `a` is better
            est, lo, hi = ts.bootstrap_ci(d, n_boot=5000, block=20, seed=0)
            print(f"Brier({a}) - Brier({b}) = {est:+.4f}  95% block-bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
    return df, X, y, preds, m


df, X, y, preds, m = evaluate(2000, seed=1)

# --- interaction recovery: breakout trades, metals x London-NY overlap, mean OOS prediction vs planted truth ---
oos = df[m].assign(**{k: preds[k][m] for k in ["Logistic", "GBM"]})
oos = oos[oos.setup == "breakout"]
oos = oos.assign(market=np.where(oos.pair_group == "metals", "metals", "FX"),
                 window=np.where(oos.session == "overlap", "overlap", "other"))
cell = oos.groupby(["market", "window"]).agg(n=("win", "size"), observed=("win", "mean"), truth=("true_p", "mean"),
                                             Logistic=("Logistic", "mean"), GBM=("GBM", "mean"))
print("\nBreakout trades, mean out-of-sample P(win) per cell:")
print(cell.round(3).to_string())
for col in ["truth", "Logistic", "GBM"]:
    gap = lambda g: cell.loc[(g, "overlap"), col] - cell.loc[(g, "other"), col]
    print(f"{col:8s}: overlap-minus-other gap  metals {gap('metals'):+.3f} | FX {gap('FX'):+.3f}")

# --- odds ratios on the discovery part (first 70%) ---
cut = int(0.7 * len(df))
logit = sm.Logit(y[:cut], sm.add_constant(X.iloc[:cut])).fit(disp=0)
orr = pd.DataFrame({"OR": np.exp(logit.params), "ci_low": np.exp(logit.conf_int()[0]),
                    "ci_high": np.exp(logit.conf_int()[1]), "p": logit.pvalues})
print(f"\nOdds ratios, statsmodels Logit on first {cut} trades:")
print(orr.round(3).to_string())
p0, OR = 0.35, orr.loc["setup_pullback", "OR"]  # reading an odds ratio: from a 35% baseline
print(f"OR {OR:.3f}: P = {p0} -> odds {p0 / (1 - p0):.3f} -> x OR = {OR * p0 / (1 - p0):.3f} -> P = {OR * p0 / (1 - p0) / (1 + OR * p0 / (1 - p0)):.3f}")
print(f"truth: per extra trade above 3 OR = exp(-0.12) = {np.exp(-0.12):.3f}; prev loss OR = exp(-0.20) = {np.exp(-0.20):.3f}")

# --- permutation importance on held-out last 30% ---
for name in ["Logistic", "GBM"]:
    model = MODELS[name]().fit(X.iloc[:cut], y[:cut])
    pi = permutation_importance(model, X.iloc[cut:], y[cut:], scoring="neg_brier_score", n_repeats=30, random_state=0)
    imp = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, X.columns).sort_values("mean", ascending=False)
    print(f"\nPermutation importance ({name}, test = last {len(df) - cut} trades, Brier increase x1000, std over 30 shuffles):")
    print((imp * 1000).round(2).head(8).to_string())

# --- small n ---
for seed in [2, 3, 4]:
    evaluate(300, seed=seed)
evaluate(6000, seed=1)  # large n: does the more flexible model start to pay off?

# --- figure: cell means ---
labels = [g + "\n" + ("London-NY overlap" if w == "overlap" else "інші сесії") for g, w in cell.index]
x = np.arange(len(cell))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(x - 0.27, cell.truth, 0.27, label="правда (закладена)", color="0.6")
ax.bar(x, cell.Logistic, 0.27, label="логістична регресія", color="tab:blue")
ax.bar(x + 0.27, cell.GBM, 0.27, label="gradient boosting", color="tab:orange")
for xi, n in zip(x, cell.n):
    ax.text(xi, 0.01, f"n={n}", ha="center", fontsize=8, color="white")
ax.set_xticks(x, labels, fontsize=8); ax.set_ylabel("середня P(win) поза вибіркою")
ax.set_title("Синтетичний журнал, сетап breakout: чи бачить модель взаємодію metals × overlap", fontsize=10)
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(ATT / "probability-models-interaction.png", dpi=120)
print("saved", ATT / "probability-models-interaction.png")
