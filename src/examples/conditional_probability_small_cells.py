"""Example for vault note `02 Math/Conditional Probability and Small Cells`.

SYNTHETIC FX/gold journal (invented, known truth): 300 trades on EURUSD/GBPUSD/USDJPY/GBPJPY/XAUUSD, 5 setups x 3 sessions x 3 volatility regimes
= 45 cells. Shows raw rate vs Wilson CI vs shrunk posterior, `small` flags, fallback to a broader
category, and (over 300 synthetic journals) how much shrinkage reduces the error vs the true P(win).
Run from fx-edge-audit: python src/examples/conditional_probability_small_cells.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tstats

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"
SEED = 7
BY = ["setup", "session", "vol"]
SETUPS, P_SETUP = ["breakout", "pullback", "range_fade", "sweep_rev", "news"], [0.35, 0.25, 0.18, 0.12, 0.10]
INSTRUMENTS = ["EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "XAUUSD"]
SESSIONS, P_SESSION = ["asia", "london", "ny"], [0.2, 0.4, 0.4]
VOLS, P_VOL = ["low", "mid", "high"], [0.3, 0.4, 0.3]
# planted truth on the logit scale: modest setup/session effects, volatility has none
EFF = {"breakout": 0.0, "pullback": 0.25, "range_fade": -0.20, "sweep_rev": 0.0, "news": 0.10, "asia": -0.10, "london": 0.10, "ny": 0.0}
BASE = np.log(0.45 / 0.55)


def true_p(setup, session, scale=1.0):
    return 1 / (1 + np.exp(-(BASE + scale * (EFF[setup] + EFF[session]))))


def make_journal(n, rng, scale=1.0):
    df = pd.DataFrame({"setup": rng.choice(SETUPS, n, p=P_SETUP),
                       "session": rng.choice(SESSIONS, n, p=P_SESSION),
                       "vol": rng.choice(VOLS, n, p=P_VOL)})
    df["true_p"] = [true_p(s, se, scale) for s, se in zip(df.setup, df.session)]
    df["win"] = (rng.random(n) < df.true_p).astype(int)
    df["r"] = np.where(df.win == 1, rng.normal(1.5, 0.5, n).clip(0.1), rng.normal(-1, 0.1, n).clip(None, -0.1))
    df["instrument"] = rng.choice(INSTRUMENTS, n)  # label only, no effect on P(win)
    return df


rng = np.random.default_rng(SEED)
df = make_journal(300, rng)
print(f"journal: n={len(df)}, win rate={df.win.mean():.3f}, mean R={df.r.mean():.3f}")
t = tstats.conditional_table(df, BY, prior_strength=10, min_n=30)
t["true_p"] = [true_p(s, se) for s, se, _ in t.index]
print(f"cells possible={5 * 3 * 3}, non-empty={len(t)}, empty={45 - len(t)}; "
      f"n per cell: min={t.n.min()}, median={t.n.median():.0f}, mean={t.n.mean():.1f}, max={t.n.max()}")
print(f"cells with n<10: {(t.n < 10).sum()}, n<30 (small): {t.small.sum()}, n>=30: {(~t.small).sum()}")

cols = ["n", "wins", "p_raw", "wilson_low", "wilson_high", "p_shrunk", "post_low", "post_high", "small", "true_p"]
ts_ = t.sort_values("p_raw")
print("\nlowest raw rates:\n", ts_[cols].head(4).round(3).to_string())
print("\nhighest raw rates:\n", ts_[cols].tail(4).round(3).to_string())
print("\nlargest cells:\n", t.sort_values("n")[cols].tail(3).round(3).to_string())

print("\nbroader categories:")
for by in [["setup"], ["setup", "session"]]:
    tb = tstats.conditional_table(df, by, prior_strength=10, min_n=30)
    print(f"  by {by}: {len(tb)} cells, n min={tb.n.min()}, small={tb.small.sum()}")
print("\n  by ['setup'] table:\n", tstats.conditional_table(df, ["setup"], prior_strength=10, min_n=30)[
    ["n", "wins", "p_raw", "wilson_low", "wilson_high", "p_shrunk", "small"]].round(3).to_string())

# fallback for the most extreme small cell: go broader until n >= min_n
MIN_N = 30
cell = ts_.index[-1]
print(f"\nfallback for cell {cell} (min_n={MIN_N}):")
for level in [BY, ["setup", "session"], ["setup"]]:
    sub = df
    for col, val in zip(BY, cell):
        if col in level:
            sub = sub[sub[col] == val]
    k, n = int(sub.win.sum()), len(sub)
    lo, hi = tstats.wilson_ci(k, n)
    print(f"  {'x'.join(level):<20} n={n:<4} wins={k:<3} p={k / n:.3f} Wilson=[{lo:.3f}; {hi:.3f}] "
          f"{'USE' if n >= MIN_N else 'too small'}")
    if n >= MIN_N:
        break
else:
    k, n = int(df.win.sum()), len(df)
    lo, hi = tstats.wilson_ci(k, n)
    print(f"  {'all trades':<20} n={n:<4} wins={k:<3} p={k / n:.3f} Wilson=[{lo:.3f}; {hi:.3f}] USE")

# chart: raw vs shrunk vs truth, per cell, by cell size
fig, ax = plt.subplots(figsize=(8, 4.5))
x = t.n.values + rng.uniform(-0.25, 0.25, len(t))  # jitter so equal-n cells don't overlap
ax.vlines(x, t.p_raw, t.p_shrunk, color="lightgray", lw=1)
ax.scatter(x, t.p_raw, facecolors="none", edgecolors="tab:orange", label="raw k/n")
ax.scatter(x, t.p_shrunk, color="tab:blue", s=18, label="shrunk (prior 10 pseudo-trades)")
ax.scatter(x, t.true_p, marker="_", color="black", s=80, label="true P(win) (synthetic)")
ax.axhline(df.win.mean(), color="gray", ls="--", lw=1, label=f"overall rate {df.win.mean():.2f}")
ax.axvline(MIN_N, color="tab:red", ls=":", lw=1, label=f"min_n = {MIN_N}")
ax.set_xlabel("trades in cell (setup x session x volatility)")
ax.set_ylabel("P(win)")
ax.set_title("300 synthetic FX trades split into 45 possible cells: small cells are mostly noise")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(ATT / "conditional-probability-and-small-cells-shrinkage.png", dpi=120)

# repeated synthetic journals: error vs truth by method and by cell size
REPS, STRENGTHS = 200, [5, 10, 20, 40, 80]
for scale, label in [(1.0, "planted effects as above"), (4.0, "effects x4")]:
    recs, spread = [], []
    for _ in range(REPS):
        d = make_journal(300, rng, scale)
        base = tstats.conditional_table(d, BY, r_col=None)
        truth = np.array([true_p(s, se, scale) for s, se, _ in base.index])
        spread.append(truth)
        rec = pd.DataFrame({"n": base.n.values, "raw": np.abs(base.p_raw.values - truth)})
        for s in STRENGTHS:
            post = tstats.conditional_table(d, BY, r_col=None, prior_strength=s)
            rec[f"s{s}"] = np.abs(post.p_shrunk.values - truth)
        recs.append(rec)
    err = pd.concat(recs)
    err["bucket"] = pd.cut(err.n, [0, 9, 19, 1000], labels=["1-9", "10-19", "20+"])
    tr = np.concatenate(spread)
    print(f"\n[{label}: true cell P(win) from {tr.min():.3f} to {tr.max():.3f}] "
          f"mean |estimate - true p| over {REPS} synthetic journals:")
    print(err.groupby("bucket", observed=True)[["raw"] + [f"s{s}" for s in STRENGTHS]].mean().round(3).to_string())
    print("all cells:", err[["raw"] + [f"s{s}" for s in STRENGTHS]].mean().round(3).to_dict())
    print("share of cells by bucket:", err.bucket.value_counts(normalize=True).sort_index().round(3).to_dict())
print("\nsaved", ATT / "conditional-probability-and-small-cells-shrinkage.png")
