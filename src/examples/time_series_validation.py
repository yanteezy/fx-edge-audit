"""Example for vault note `02 Math/Time-Series Validation`.

Synthetic journals with drift (see synthetic_journal.py). On the first 70% of rows ("discovery") we
ESTIMATE the model's skill = Brier(base rate) - Brier(model) two ways: random shuffled 5-fold CV and
walk-forward (expanding window). Then we MEASURE the real skill on the untouched last 30% ("holdout") after
fitting on the whole discovery part. optimism = estimated skill - real skill (> 0: the estimate was too rosy).
Two journal variants: "clean" (one row per trade) and "partials" (each trade logged as 1-3 identical rows,
as when partial exits are recorded separately: overlapping labels). Repeated over 10 synthetic journals.
Also draws a diagram of the splits.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tstats as ts  # noqa: E402
from synthetic_journal import features, make_journal  # noqa: E402

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"
MODELS = {
    "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    "GBM": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=0),
    "GBM-deep": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, min_samples_leaf=2,
                                                       max_leaf_nodes=63, random_state=0),  # unregularised
}
N, HOLDOUT, GAP = 2000, 0.3, 2  # GAP = max extra rows per trade in the "partials" variant
rng = np.random.default_rng(0)

rows = []
for seed in range(10):
    base = make_journal(N, seed=seed)
    for variant in ["clean", "partials"]:
        df = base.loc[base.index.repeat(rng.integers(1, 4, N))].reset_index(drop=True) if variant == "partials" else base
        X, y = features(df).to_numpy(), df["win"].to_numpy()
        cut = int((1 - HOLDOUT) * len(df))
        Xd, yd, Xh, yh = X[:cut], y[:cut], X[cut:], y[cut:]
        kf = KFold(5, shuffle=True, random_state=0)
        b_rand = ts.brier(yd, cross_val_predict(DummyClassifier(strategy="prior"), Xd, yd, cv=kf, method="predict_proba")[:, 1])
        b_wf = ts.brier(yd, ts.walk_forward_predict(ts.BaseRate, Xd, yd, gap=GAP))
        b_hold = ts.brier(yh, np.full(len(yh), yd.mean()))
        for name, mk in MODELS.items():
            s_rand = b_rand - ts.brier(yd, cross_val_predict(mk(), Xd, yd, cv=kf, method="predict_proba")[:, 1])
            s_wf = b_wf - ts.brier(yd, ts.walk_forward_predict(mk, Xd, yd, gap=GAP))
            s_hold = b_hold - ts.brier(yh, mk().fit(Xd, yd).predict_proba(Xh)[:, 1])
            rows.append({"seed": seed, "variant": variant, "model": name, "skill_random_cv": s_rand,
                         "skill_walk_forward": s_wf, "skill_holdout": s_hold})
res = pd.DataFrame(rows)
res["optimism_random"] = res.skill_random_cv - res.skill_holdout
res["optimism_wf"] = res.skill_walk_forward - res.skill_holdout
pd.set_option("display.width", 200)
print("Skill = Brier(base rate) - Brier(model), x1000; mean over 10 synthetic journals (2000 trades each)")
print((res.groupby(["variant", "model"])[["skill_random_cv", "skill_walk_forward", "skill_holdout", "optimism_random", "optimism_wf"]].mean() * 1000).round(2).to_string())
print("\nShare of journals where the estimate was rosier than reality:")
print(res.groupby(["variant", "model"]).agg(random=("optimism_random", lambda s: (s > 0).mean()),
                                            walk_forward=("optimism_wf", lambda s: (s > 0).mean())).to_string())

# gap example: indices of the first split
tr, te = next(iter(TimeSeriesSplit(n_splits=5, gap=5).split(np.zeros(100))))
print(f"\nTimeSeriesSplit(n_splits=5, gap=5) on 100 trades, split 1: train {tr[0]}..{tr[-1]}, test {te[0]}..{te[-1]}")

# --- diagram ---
n = 60
C = {"train": "tab:blue", "test": "tab:orange", "gap": "0.85", "unused": "white", "holdout": "tab:red"}
fig, axes = plt.subplots(3, 1, figsize=(8, 6.4), gridspec_kw={"height_ratios": [5, 5, 1.4]})


def draw(ax, rows_, title):
    for r, row in enumerate(rows_):
        for i, kind in enumerate(row):
            ax.add_patch(plt.Rectangle((i, r), 1, 0.8, color=C[kind], ec="0.5", lw=0.3))
    ax.set_xlim(0, n); ax.set_ylim(len(rows_), -0.2)
    ax.set_yticks(np.arange(len(rows_)) + 0.4, [f"fold {i + 1}" for i in range(len(rows_))], fontsize=8)
    ax.set_title(title, fontsize=10); ax.set_xticks([])


rng = np.random.default_rng(0)
fold_of = rng.permutation(np.arange(n) % 5)
draw(axes[0], [["test" if fold_of[i] == f else "train" for i in range(n)] for f in range(5)],
     "Випадковий K-fold: тест перемішаний з тренуванням — модель «бачить майбутнє»")
wf = []
for tr, te in TimeSeriesSplit(n_splits=5, gap=3).split(np.zeros(n)):
    row = ["unused"] * n
    for i in tr: row[i] = "train"
    for i in range(tr[-1] + 1, te[0]): row[i] = "gap"
    for i in te: row[i] = "test"
    wf.append(row)
draw(axes[1], wf, "Walk-forward (TimeSeriesSplit, gap = 3): тренування лише на минулому")
draw(axes[2], [["train"] * int(0.7 * n) + ["holdout"] * (n - int(0.7 * n))], "Протокол проєкту: перші 70% — пошук, останні 30% — OOS")
axes[2].set_yticks([0.4], ["пошук / OOS"], fontsize=8)
axes[2].set_xlabel("угоди в порядку часу →")
fig.legend(handles=[Patch(color=C[k], label=l) for k, l in
                    [("train", "навчання"), ("test", "перевірка"), ("gap", "gap / embargo"), ("holdout", "OOS (не чіпати)")]],
           loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ATT / "time-series-validation-splits.png", dpi=120)
print("saved", ATT / "time-series-validation-splits.png")
