"""Example for vault note `02 Math/Calibration`.

Synthetic FX/metals journal (see synthetic_journal.py). Walk-forward out-of-sample P(win) from a
regularised logistic regression, an unregularised (over-confident) gradient boosting model, and the same
GBM fixed with Platt (sigmoid) and isotonic calibration. Brier score + Murphy decomposition, reliability
tables with Wilson intervals, a reliability diagram, bin-size arithmetic, and the data cost of calibration.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tstats as ts  # noqa: E402
from synthetic_journal import features, make_journal  # noqa: E402

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"
deep = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, min_samples_leaf=2,  # noqa: E731
                                              max_leaf_nodes=63, random_state=0)  # unregularised on purpose
MODELS = {
    "Logistic (L2)": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=1000)),
    "GBM unregularised": deep,
    "GBM + Platt": lambda: CalibratedClassifierCV(deep(), method="sigmoid", cv=TimeSeriesSplit(3)),
    "GBM + isotonic": lambda: CalibratedClassifierCV(deep(), method="isotonic", cv=TimeSeriesSplit(3)),
}


def murphy(y, p, n_bins=10):
    """Brier ≈ reliability - resolution + uncertainty (binned; exact only if p is constant inside each bin)."""
    t = ts.reliability_table(y, p, n_bins)
    m = ~np.isnan(p)
    N, obar = t.n.sum(), y[m].mean()
    rel = (t.n * (t.p_pred - t.freq) ** 2).sum() / N
    res = (t.n * (t.freq - obar) ** 2).sum() / N
    return rel, res, obar * (1 - obar)


def run(n, seed, show=True):
    df = make_journal(n, seed=seed)
    X, y = features(df), df["win"].to_numpy()
    preds = {k: ts.walk_forward_predict(f, X, y, n_splits=5) for k, f in MODELS.items()}
    preds["BaseRate"] = ts.walk_forward_predict(ts.BaseRate, X, y, n_splits=5)
    preds["Truth (true_p)"] = np.where(np.isnan(preds["BaseRate"]), np.nan, df.true_p)
    rows = {}
    for k, p in preds.items():
        rel, res, unc = murphy(y, p)
        m = ~np.isnan(p)
        rows[k] = {"brier": ts.brier(y, p), "reliability": rel, "resolution": res, "uncertainty": unc,
                   "rel-res+unc": rel - res + unc, "p_min": p[m].min(), "p_max": p[m].max(), "p_std": p[m].std()}
    out = pd.DataFrame(rows).T
    if show:
        print(f"\n=== n = {n} trades, out-of-sample rows = {(~np.isnan(preds['BaseRate'])).sum()} ===")
        print(out.round(4).to_string())
    return df, y, preds, out


df, y, preds, out = run(2000, seed=1)

for k in ["Logistic (L2)", "GBM unregularised", "GBM + isotonic"]:
    print(f"\nReliability table: {k}")
    print(ts.reliability_table(y, preds[k]).round(3).to_string(index=False))

# "the model says ~60%": all OOS trades where the logistic model predicted 0.55-0.65
for k in ["Logistic (L2)", "GBM unregularised"]:
    p = preds[k]
    sel = (p >= 0.55) & (p < 0.65)
    lo, hi = ts.wilson_ci(int(y[sel].sum()), int(sel.sum()))
    print(f"{k}: predicted 0.55-0.65 -> n = {sel.sum()}, mean pred = {np.nanmean(p[sel]):.3f}, "
          f"won = {y[sel].mean():.3f}, Wilson 95% [{lo:.3f}, {hi:.3f}]")

# how many trades per bin: Wilson half-width when the true frequency is 0.5 or 0.35
print("\nWilson 95% half-width per bin:")
for n_bin in [10, 20, 30, 50, 100, 200, 400]:
    hw = [(ts.wilson_ci(round(f * n_bin), n_bin)[1] - ts.wilson_ci(round(f * n_bin), n_bin)[0]) / 2 for f in (0.5, 0.35)]
    print(f"  n = {n_bin:3d}: ±{hw[0]:.3f} at 50%, ±{hw[1]:.3f} at 35%")

# data cost of calibration: smaller journals
for n in [300, 600]:
    run(n, seed=2)

# --- reliability diagram ---
show = ["Logistic (L2)", "GBM unregularised", "GBM + isotonic"]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
for ax, k in zip(axes, show):
    t = ts.reliability_table(y, preds[k])
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="ідеальна калібровка")
    ax.errorbar(t.p_pred, t.freq, yerr=[t.freq - t.ci_low, t.ci_high - t.freq], fmt="o", capsize=3,
                color="tab:blue", label="частота виграшів, 95% Wilson")
    for _, r in t.iterrows():
        ax.annotate(f"{int(r.n)}", (r.p_pred, r.freq), textcoords="offset points", xytext=(5, -10), fontsize=7, color="0.4")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_title(f"{k}\nBrier = {out.loc[k, 'brier']:.4f}", fontsize=9)
    ax.set_xlabel("прогноз моделі P(win)")
axes[0].set_ylabel("фактична частка виграшів")
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Синтетичний журнал (2000 угод), walk-forward прогнози; сірі числа — n у кошику", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(ATT / "calibration-reliability-diagram.png", dpi=120)
print("saved", ATT / "calibration-reliability-diagram.png")
