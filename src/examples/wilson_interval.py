"""Example for vault note `02 Math/Wilson Interval`.

1) Where the naive (Wald) interval breaks: below 0, above 1, zero width.
2) Wilson width table for observed win rate 30/50/60% at n = 20, 50, 200, 500.
3) Chart: interval width vs n.
4) Coverage of nominal 95% intervals for true p = 0.3 (simulation + exact binomial sum).
Run from fx-edge-audit: python src/examples/wilson_interval.py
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
SEED = 42
Z = stats.norm.ppf(0.975)


def wald(k, n):
    p = k / n
    h = Z * np.sqrt(p * (1 - p) / n)
    return p - h, p + h


print("1) naive (Wald) vs Wilson, 95%")
for k, n in [(0, 10), (1, 10), (19, 20), (20, 20), (12, 20)]:
    wl, wh = wald(k, n)
    lo, hi = tstats.wilson_ci(k, n)
    print(f"   {k:>2}/{n:<3} naive=[{wl:+.3f}; {wh:+.3f}]  wilson=[{lo:.3f}; {hi:.3f}]")

print("\n   breakeven win rate for target 2R (stop 20 pips, target 40 pips): 1 / (2 + 1) =", round(1 / 3, 3))
print("\n2) Wilson 95% interval and width (k = rate * n)")
NS = [20, 50, 200, 500]
for rate in [0.3, 0.5, 0.6]:
    cells = []
    for n in NS:
        k = round(rate * n)
        lo, hi = tstats.wilson_ci(k, n)
        cells.append(f"n={n}: [{lo:.3f}; {hi:.3f}] w={hi - lo:.3f}")
    print(f"   {rate:.0%}: " + " | ".join(cells))

lo30, hi30 = tstats.wilson_ci(15, 30)
print(f"   for min_cell_n: n=30, 50% -> [{lo30:.3f}; {hi30:.3f}] w={hi30 - lo30:.3f}; "
      f"expected wins/losses at WR 20% = {30 * 0.2:.0f}")

ns = np.unique(np.round(np.logspace(1, 3, 60)).astype(int))
fig, ax = plt.subplots(figsize=(7, 4))
for rate, color in [(0.3, "tab:orange"), (0.5, "tab:blue"), (0.6, "tab:green")]:
    w = [np.subtract(*tstats.wilson_ci(round(rate * n), n)[::-1]) for n in ns]
    ax.plot(ns, np.array(w) * 100, color=color, label=f"observed win rate {rate:.0%}")
for n in NS:
    ax.axvline(n, color="gray", lw=0.5, ls=":")
ax.set_xscale("log")
ax.set_xticks(NS + [10, 100, 1000])
ax.set_xticklabels([str(x) for x in NS + [10, 100, 1000]])
ax.set_xlabel("number of trades n (log scale)")
ax.set_ylabel("width of 95% Wilson interval, percentage points")
ax.set_title("Win-rate uncertainty shrinks only like 1/sqrt(n)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ATT / "wilson-interval-width-vs-n.png", dpi=120)

print("\n4) coverage of nominal 95% intervals, true p = 0.3")
rng = np.random.default_rng(SEED)
P, REPS = 0.3, 20_000
for n in [20, 50, 200]:
    ks = rng.binomial(n, P, REPS)
    cov = {}
    for name, f in [("naive", wald), ("wilson", tstats.wilson_ci)]:
        hit = {k: f(k, n)[0] <= P <= f(k, n)[1] for k in range(n + 1)}
        sim = np.mean([hit[k] for k in ks])
        exact = sum(stats.binom.pmf(k, n, P) for k in range(n + 1) if hit[k])
        cov[name] = (sim, exact)
    print(f"   n={n:<3} naive: sim={cov['naive'][0]:.3f} exact={cov['naive'][1]:.3f} | "
          f"wilson: sim={cov['wilson'][0]:.3f} exact={cov['wilson'][1]:.3f}")

# exact coverage over the whole range of true p (n = 20 and 50)
grid = np.linspace(0.02, 0.98, 481)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, n in zip(axes, [20, 50]):
    for name, f, color in [("naive", wald, "tab:red"), ("wilson", tstats.wilson_ci, "tab:blue")]:
        lo, hi = np.array([f(k, n) for k in range(n + 1)]).T
        pmf = stats.binom.pmf(np.arange(n + 1)[None, :], n, grid[:, None])
        c = (pmf * ((lo <= grid[:, None]) & (grid[:, None] <= hi))).sum(axis=1)
        ax.plot(grid, c, color=color, lw=1, label=name)
        mid = (grid >= 0.05) & (grid <= 0.95)
        print(f"   n={n} {name}: min coverage for true p in [0.05, 0.95] = {c[mid].min():.3f} "
              f"at p={grid[mid][c[mid].argmin()]:.2f}; mean = {c[mid].mean():.3f}")
    ax.axhline(0.95, color="black", lw=0.8, ls="--")
    ax.set_title(f"n = {n}: exact coverage of a nominal 95% interval")
    ax.set_xlabel("true win rate p")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
axes[0].set_ylabel("coverage probability")
fig.tight_layout()
fig.savefig(ATT / "wilson-interval-coverage.png", dpi=120)
print("\nsaved", ATT / "wilson-interval-width-vs-n.png", "and wilson-interval-coverage.png")
