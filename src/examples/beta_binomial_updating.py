"""Example for vault note `02 Math/Beta-Binomial Updating`.

Same record 12 wins / 20 trades, combined with a weak (10 pseudo-trades) and a strong
(100 pseudo-trades) prior centred on 45% (hypothetical overall win rate of the trader).
Also: the same 60% rate on 200 trades, and a toy Bayes calculation for "does a setup have an edge".
Run from fx-edge-audit: python src/examples/beta_binomial_updating.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import tstats

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"
PRIOR_MEAN, P_BE = 0.45, 0.40  # hypothetical: trader's overall win rate; breakeven win rate
K, N = 12, 20

print(f"data: {K}/{N} = {K / N:.0%};  Wilson 95% = [{tstats.wilson_ci(K, N)[0]:.3f}; {tstats.wilson_ci(K, N)[1]:.3f}]")
flat = tstats.beta_summary(*tstats.beta_update(K, N, 1, 1))
fp = tstats.beta_summary(1, 1)
print(f"flat prior Beta(1,1) CrI=[{fp['ci_low']:.3f}; {fp['ci_high']:.3f}] -> posterior Beta{tstats.beta_update(K, N, 1, 1)}")
print(f"breakeven win rate for target 1.5R (stop 20 pips, target 30 pips) = 1/(1.5+1) = {1 / 2.5:.3f}")
print(f"flat Beta(1,1): post mean={flat['mean']:.3f} CrI=[{flat['ci_low']:.3f}; {flat['ci_high']:.3f}]")

rows = {}
for label, s in [("weak", 10), ("strong", 100)]:
    a, b = tstats.beta_prior(PRIOR_MEAN, s)
    pr = tstats.beta_summary(a, b)
    a1, b1 = tstats.beta_update(K, N, a, b)
    po = tstats.beta_summary(a1, b1)
    rows[label] = (a, b, a1, b1)
    w = N / (N + s)
    print(f"\n{label} prior (strength {s}): Beta({a:.1f}, {b:.1f}), prior CrI=[{pr['ci_low']:.3f}; {pr['ci_high']:.3f}]")
    print(f"   posterior Beta({a1:.1f}, {b1:.1f}): mean={po['mean']:.3f} CrI=[{po['ci_low']:.3f}; {po['ci_high']:.3f}]")
    print(f"   weight of data n/(n+s)={w:.3f};  check {w:.3f}*{K / N} + {1 - w:.3f}*{PRIOR_MEAN} = {w * K / N + (1 - w) * PRIOR_MEAN:.3f}")
    print(f"   P(p > 0.5)={stats.beta.sf(0.5, a1, b1):.3f}  P(p > p_BE={P_BE})={stats.beta.sf(P_BE, a1, b1):.3f}")

print("\nsame 60% on 200 trades (120/200):")
for label, s in [("weak", 10), ("strong", 100)]:
    po = tstats.beta_summary(*tstats.beta_update(120, 200, *tstats.beta_prior(PRIOR_MEAN, s)))
    print(f"   {label}: mean={po['mean']:.3f} CrI=[{po['ci_low']:.3f}; {po['ci_high']:.3f}]")

# toy Bayes for "edge exists" (all inputs hypothetical, for intuition only)
prior_edge, power, false_pos = 0.03, 0.80, 0.05
post_edge = prior_edge * power / (prior_edge * power + (1 - prior_edge) * false_pos)
print(f"\ntoy: P(edge)={prior_edge}, test power={power}, false-positive={false_pos} -> P(edge | test passed)={post_edge:.3f}")

x = np.linspace(0, 1, 501)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (label, s) in zip(axes, [("weak", 10), ("strong", 100)]):
    a, b, a1, b1 = rows[label]
    ax.plot(x, stats.beta.pdf(x, a, b), "--", color="gray", label=f"prior Beta({a:.1f}, {b:.1f})")
    ax.plot(x, stats.beta.pdf(x, K + 1, N - K + 1), ":", color="tab:orange", label="data only (flat prior)")
    ax.plot(x, stats.beta.pdf(x, a1, b1), color="tab:blue", label=f"posterior Beta({a1:.1f}, {b1:.1f})")
    ax.axvline(K / N, color="tab:orange", lw=0.8)
    ax.set_title(f"{label} prior: {s} pseudo-trades at {PRIOR_MEAN:.0%}; data 12/20")
    ax.set_xlabel("win rate p")
    ax.legend(fontsize=8)
axes[0].set_ylabel("probability density")
fig.tight_layout()
fig.savefig(ATT / "beta-binomial-updating-prior-posterior.png", dpi=120)
print("\nsaved", ATT / "beta-binomial-updating-prior-posterior.png")
