"""Example for the vault note `02 Math/Kelly Under Uncertainty`. SYNTHETIC data (see synthetic_r.py).
Run from fx-edge-audit: python src/examples/kelly_under_uncertainty.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import tstats as ts  # noqa: E402
from synthetic_r import synthetic_r  # noqa: E402

ATT = HERE.parents[1] / "docs" / "attachments"


def g(f, r):
    """Mean log growth per trade at risk fraction f."""
    return np.mean(np.log1p(f * r))


# --- 1. the "true" Kelly of the generator ---
big = synthetic_r(1_000_000, seed=999)
f_true = minimize_scalar(lambda f: -g(f, big), bounds=(0, 0.5), method="bounded", options={"xatol": 1e-6}).x
print(f"binary formula p=0.40, b=2: f*={ts.kelly_binary(0.40, 2.0):.4f}")
print(f"true empirical f* (1M synthetic trades) = {f_true:.4f}, g(f*)={g(f_true, big):.5f}")
for c in [0.25, 0.5, 1.0, 1.5, 2.0]:
    print(f"  c={c}: g(c f*)/g(f*)={g(c * f_true, big) / g(f_true, big):.3f}  (theory c(2-c)={c * (2 - c):.3f})")

# --- 2. empirical f* on n = 50 and n = 300, and its bootstrap spread ---
r300 = synthetic_r(300, seed=42)
rec = {}
for n, r in [(50, r300[:50]), (300, r300)]:
    f_hat = ts.kelly_empirical(r)
    q10, dist = ts.kelly_bootstrap(r, quantile=0.10, n_boot=2000, seed=1)
    p10, p50, p90 = np.quantile(dist, [0.1, 0.5, 0.9])
    rec[n] = 0.5 * q10
    print(f"n={n}: kelly_empirical={f_hat:.4f}; bootstrap f*: p10={p10:.4f} p50={p50:.4f} p90={p90:.4f}, "
          f"share f*=0: {np.mean(dist == 0):.3f}; kelly_bootstrap(q=0.10)={q10:.4f}; "
          f"rule 0.5*Q10={0.5 * q10:.4f} (=${0.5 * q10 * 10_000:,.0f} of a $10k account); quarter of point f*={0.25 * f_hat:.4f}")
    print(f"   true growth at f_hat: {g(f_hat, big) / g(f_true, big):.2f} of max; at 0.5*Q10: "
          f"{g(0.5 * q10, big) / g(f_true, big):.2f} of max")

# --- 3. drawdown check of the recommended risk (Monte Carlo, 300 trades) ---
for n, f in rec.items():
    if f > 0:
        out = ts.monte_carlo(r300 if n == 300 else r300[:50], n_trades=300, risk=f, n_paths=10_000, seed=1)
        print(f"n={n}: risk={f:.4f}: P(DD>=20%)={np.mean(out['max_dd'] >= 0.2):.1%}, "
              f"maxDD median={out['max_dd_median']:.1%}")

# --- 3b. drawdown cap f_DD: largest risk with P(maxDD >= 20% over 300 trades) <= 5% ---
grid = np.arange(0.0025, 0.0301, 0.0025)
p_dd = [np.mean(ts.monte_carlo(r300, 300, risk=f, n_paths=10_000, seed=1)["max_dd"] >= 0.2) for f in grid]
f_dd = max(f for f, pr in zip(grid, p_dd) if pr <= 0.05)
print("P(DD>=20%) by risk: " + ", ".join(f"{f:.2%}:{pr:.1%}" for f, pr in zip(grid, p_dd)))
f_final = min(rec[300], f_dd)
print(f"n=300: f_DD={f_dd:.4f}; recommended min(0.5*Q10, f_DD)={f_final:.4f}; "
      f"true growth there = {g(f_final, big) / g(f_true, big):.2f} of max")

# --- 4. growth curve g(f) ---
fs = np.linspace(0, 0.30, 301)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(fs * 100, [g(f, big) * 100 for f in fs], color="k", lw=2, label="«справжня» крива (1 млн синтетичних угод)")
for n, r, c in [(50, r300[:50], "#DD8452"), (300, r300, "#4C72B0")]:
    ax.plot(fs * 100, [g(f, r) * 100 for f in fs], color=c, lw=1.5, ls="--", label=f"оцінка з вибірки n = {n}")
for mult, name in [(1, "Келлі"), (0.5, "½ Келлі"), (0.25, "¼ Келлі")]:
    x = mult * f_true
    ax.axvline(x * 100, color="grey", lw=0.8, ls=":")
    ax.annotate(name, (x * 100, g(x, big) * 100), xytext=(4, -14), textcoords="offset points")
    ax.plot(x * 100, g(x, big) * 100, "ko")
ax.axhline(0, color="red", lw=0.8)
ax.set(title="Темп росту g(f) = середнє ln(1 + f·R) (синтетичні угоди EURUSD 20/40 pips)",
       xlabel="ризик на угоду f, % капіталу", ylabel="g(f), % лог-капіталу за угоду", ylim=(-1.5, 2.2))
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(ATT / "kelly-under-uncertainty-growth-curve.png", dpi=110)
