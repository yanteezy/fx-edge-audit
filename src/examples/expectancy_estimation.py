"""Example for vault note `02 Math/Expectancy Estimation`.

1) expectancy() with breakevens equals mean R exactly.
2) The same E on n = 20 and n = 200 trades has very different uncertainty.
3) Costs in R shift E down one-for-one and turn small wins / breakevens into losses.
All trades are hypothetical. Run from fx-edge-audit: python src/examples/expectancy_estimation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tstats

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"
SEED = 42

# 20 hypothetical FX/gold trades (EURUSD, GBPJPY, XAUUSD), 1R = 1% of a $10,000 account = $100.
# In R: 9 wins, 10 losses, 1 breakeven
r20 = np.array([2.0, -1, 1.5, -1, 0, 3.0, -1, -1.2, 0.5, -1,
                2.2, -1, 1.0, -0.6, 1.8, -1, 0.3, -1, 2.5, -1])
RISK_USD = 100
print(f"0) in money at 1R = ${RISK_USD}: total P&L = ${r20.sum() * RISK_USD:.0f}, "
      f"mean per trade = ${r20.mean() * RISK_USD:.0f}")
print("   cost in R = round-trip cost in pips / stop in pips:")
for cost_pips, stop_pips in [(1.0, 20), (1.0, 10), (2.5, 10), (1.0, 4)]:
    print(f"     cost {cost_pips} pips, stop {stop_pips} pips -> c = {cost_pips / stop_pips:.2f}R")
e = tstats.expectancy(r20)
print("1) components on 20 trades:", {k: round(float(v), 4) for k, v in e.items()})
print("   mean(R) =", round(r20.mean(), 4), " p*W - q*L =",
      round(e["p_win"] * e["avg_win"] - e["p_loss"] * e["avg_loss"], 4))
assert abs(e["expectancy"] - r20.mean()) < 1e-12

# 2) same distribution, 10x more trades: identical E, p, W, L
r200 = np.tile(r20, 10)
print("\n2) same E, different n (bootstrap 95% CI of mean R, 10 000 resamples)")
dists = {}
for name, r in [("n=20", r20), ("n=200", r200)]:
    est, lo, hi = tstats.bootstrap_ci(r, seed=SEED)
    se = r.std(ddof=1) / np.sqrt(len(r))
    dists[name] = tstats.bootstrap(r, seed=SEED)
    print(f"   {name}: E={est:.3f}  SE={se:.3f}  CI=[{lo:.3f}; {hi:.3f}]  "
          f"P_boot(E<=0)={np.mean(dists[name] <= 0):.4f}")

# 3) costs in R: subtract c from every trade
print("\n3) costs per trade in R")
for c in [0.0, 0.05, 0.10, 0.25, 0.35]:
    en = tstats.expectancy(r20 - c)
    print(f"   c={c:.2f}: E={en['expectancy']:+.3f}  p_win={en['p_win']:.2f}  p_loss={en['p_loss']:.2f}  "
          f"avg_win={en['avg_win']:.3f}  avg_loss={en['avg_loss']:.3f}  PF={en['profit_factor']:.2f}")

fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(-0.8, 1.3, 85)
for name, color in [("n=20", "tab:orange"), ("n=200", "tab:blue")]:
    ax.hist(dists[name], bins=bins, alpha=0.6, color=color, label=f"{name} trades")
ax.axvline(0, color="black", lw=1)
ax.axvline(r20.mean(), color="gray", ls="--", lw=1, label=f"point estimate E = {r20.mean():.2f}R")
ax.set_xlabel("expectancy E, R per trade (bootstrap resamples)")
ax.set_ylabel("count of resamples")
ax.set_title("Same E = 0.25R: how sure are we with 20 vs 200 trades?")
ax.legend()
fig.tight_layout()
fig.savefig(ATT / "expectancy-estimation-n20-vs-n200.png", dpi=120)
print("\nsaved", ATT / "expectancy-estimation-n20-vs-n200.png")
