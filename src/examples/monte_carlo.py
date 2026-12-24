"""Example for the vault note `02 Math/Monte Carlo`. SYNTHETIC data (see synthetic_r.py).
Run from fx-edge-audit: python src/examples/monte_carlo.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import tstats as ts  # noqa: E402
from synthetic_r import synthetic_r  # noqa: E402

ATT = HERE.parents[1] / "docs" / "attachments"
N_TRADES, PATHS = 300, 10_000
ACCOUNT = 10_000  # $ FX account

r300 = synthetic_r(300, seed=42)
r50 = r300[:50]
print(f"sample n=300: E={r300.mean():.3f}R, win rate={np.mean(r300 > 0.5):.3f}")

# --- 1. plain i.i.d. Monte Carlo at three risk levels ---
results = {}
for risk in [0.005, 0.01, 0.02]:
    out = ts.monte_carlo(r300, n_trades=N_TRADES, risk=risk, n_paths=PATHS, seed=1)
    dd = out["max_dd"]
    results[risk] = dd
    q = out["final_q"]
    print(f"risk={risk:.1%}: maxDD median={out['max_dd_median']:.1%}, p95={out['max_dd_p95']:.1%}, "
          f"P(DD>=10%)={np.mean(dd >= 0.10):.1%}, P(DD>=20%)={np.mean(dd >= 0.20):.1%}, "
          f"P(DD>=30%)={np.mean(dd >= 0.30):.1%}; final equity p5=${q['p5'] * ACCOUNT:,.0f} p50=${q['p50'] * ACCOUNT:,.0f} p95=${q['p95'] * ACCOUNT:,.0f}; "
          f"risk per trade at start=${risk * ACCOUNT:,.0f}, maxDD p95 in $ from a $10k peak=${out['max_dd_p95'] * ACCOUNT:,.0f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
for risk, c in zip(results, ["#55A868", "#4C72B0", "#C44E52"]):
    ax.hist(results[risk] * 100, bins=np.arange(0, 61, 1), histtype="step", lw=2, color=c,
            label=f"ризик {risk:.1%} на угоду")
ax.set(title=f"Максимальна просадка за {N_TRADES} угод, {PATHS} шляхів (синтетичні угоди EURUSD 20/40 pips)",
       xlabel="максимальна просадка від піку, %", ylabel="кількість шляхів")
ax.legend()
fig.tight_layout()
fig.savefig(ATT / "monte-carlo-max-drawdown.png", dpi=110)

# --- 2. cross-check with the table in `Risk of Ruin` (exact +2R / -1R, p = 0.40, 1000 trades, DD >= 30%) ---
ideal = np.array([2.0] * 40 + [-1.0] * 60)
for risk, table, table_ruin in [(0.01, "2.9%", "0%"), (0.02, "71.9%", "0.20%")]:
    out = ts.monte_carlo(ideal, n_trades=1000, risk=risk, n_paths=PATHS, ruin_dd=0.30, seed=1)
    out50 = ts.monte_carlo(ideal, n_trades=1000, risk=risk, n_paths=PATHS, ruin_dd=0.50, seed=1)
    print(f"ideal p=0.40 b=2, risk={risk:.0%}, 1000 trades: p_dd(30% from peak)={out['p_dd']:.1%} (table: {table}); "
          f"p_ruin(equity <= 50% of start)={out50['p_ruin']:.2%} (table: {table_ruin})")

# --- 2b. p_dd vs p_ruin on the synthetic journal: drawdown from peak vs loss from the $10k start ---
for risk in [0.005, 0.01, 0.02]:
    out = ts.monte_carlo(r300, n_trades=N_TRADES, risk=risk, n_paths=PATHS, ruin_dd=0.20, seed=1)
    print(f"risk={risk:.1%}, X=20%: p_dd={out['p_dd']:.1%}, p_ruin (equity <= $8,000 at any point)={out['p_ruin']:.1%}")


# --- 3. extension: parameter uncertainty (p_win drawn from a Beta posterior per path) ---
def mc_param_uncertainty(r, n_trades, risk, n_paths=PATHS, seed=1):
    """Like ts.monte_carlo, but each path first draws its own win rate p ~ Beta(1 + k, 1 + n - k)
    (uniform prior, k wins in the sample), then draws wins / non-wins with that p.
    R sizes are resampled from the sample's own win pool and non-win pool."""
    rng = np.random.default_rng(seed)
    wins, other = r[r > 0.5], r[r <= 0.5]
    p = rng.beta(1 + len(wins), 1 + len(other), size=n_paths)
    is_win = rng.random((n_paths, n_trades)) < p[:, None]
    draws = np.where(is_win, rng.choice(wins, (n_paths, n_trades)), rng.choice(other, (n_paths, n_trades)))
    eq = np.cumprod(np.clip(1 + risk * draws, 0, None), axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), eq], axis=1), axis=1)[:, 1:]
    return (1 - eq / peak).max(axis=1), eq[:, -1]


for name, r in [("n=50", r50), ("n=300", r300)]:
    plain = ts.monte_carlo(r, n_trades=N_TRADES, risk=0.01, n_paths=PATHS, seed=1)
    dd_u, final_u = mc_param_uncertainty(r, N_TRADES, 0.01)
    print(f"{name}, risk 1%: plain   P(DD>=20%)={np.mean(plain['max_dd'] >= 0.2):.1%}, "
          f"P(DD>=30%)={np.mean(plain['max_dd'] >= 0.3):.1%}, final p5=${plain['final_q']['p5'] * ACCOUNT:,.0f}, "
          f"p50=${plain['final_q']['p50'] * ACCOUNT:,.0f}")
    print(f"{name}, risk 1%: +Beta p P(DD>=20%)={np.mean(dd_u >= 0.2):.1%}, P(DD>=30%)={np.mean(dd_u >= 0.3):.1%}, "
          f"final p5=${np.quantile(final_u, 0.05) * ACCOUNT:,.0f}, p50=${np.median(final_u) * ACCOUNT:,.0f}, P(final<$10k)={np.mean(final_u < 1):.1%}")

# self-check: with a huge sample the posterior is narrow, so both methods must agree
big = synthetic_r(100_000, seed=5)
truth = ts.monte_carlo(big, N_TRADES, 0.01, PATHS, seed=2)
a = truth["max_dd_median"]
print(f"'truth' (100000 synthetic trades), risk 1%: P(DD>=20%)={np.mean(truth['max_dd'] >= 0.2):.1%}, "
      f"P(DD>=30%)={np.mean(truth['max_dd'] >= 0.3):.1%}, final p5=${truth['final_q']['p5'] * ACCOUNT:,.0f}, "
      f"p50=${truth['final_q']['p50'] * ACCOUNT:,.0f}")
b = np.median(mc_param_uncertainty(big, N_TRADES, 0.01, seed=2)[0])
assert abs(a - b) < 0.005, (a, b)
print(f"self-check (n=100000): median maxDD plain={a:.3%}, with Beta p={b:.3%}")
