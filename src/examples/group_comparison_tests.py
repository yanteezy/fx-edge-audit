"""Example for the vault note `02 Math/Group Comparison Tests`. SYNTHETIC data (see synthetic_r.py).
"EURUSD trades after a loss" vs "after a win": a streaky series where the win rate drops after a loss (tilt-like).
Run from fx-edge-audit: python src/examples/group_comparison_tests.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import tstats as ts  # noqa: E402
from synthetic_r import synthetic_r, synthetic_r_streaky  # noqa: E402

ATT = HERE.parents[1] / "docs" / "attachments"


def split(r):
    """R of trade i grouped by the sign of trade i-1 (scratches |R| < 0.5 are dropped as 'previous')."""
    prev, cur = r[:-1], r[1:]
    return cur[prev < -0.5], cur[prev > 0.5]


def report(name, r):
    a, b = split(r)  # a = after a loss, b = after a win
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    d = (a.mean() - b.mean()) / sd
    perm = ts.permutation_test(a, b, n_perm=10_000, seed=1)
    perm_med = ts.permutation_test(a, b, stat=lambda x, y: np.median(x) - np.median(y), n_perm=10_000, seed=1)
    mw = ts.mann_whitney(a, b)
    table = [[int((a > 0.5).sum()), int((a <= 0.5).sum())], [int((b > 0.5).sum()), int((b <= 0.5).sum())]]
    chi = ts.chi2_test(table)
    _, p_fisher = stats.fisher_exact(table)
    welch = stats.ttest_ind(a, b, equal_var=False)
    print(f"== {name} ==")
    print(f"after loss: n={len(a)}, win rate={np.mean(a > 0.5):.3f}, mean R={a.mean():.3f}; "
          f"after win: n={len(b)}, win rate={np.mean(b > 0.5):.3f}, mean R={b.mean():.3f}")
    print(f"diff mean R={a.mean() - b.mean():.3f}, Cohen d={d:.3f}, n per group for 80% power ~15.7/d^2={15.7 / d ** 2:.0f}")
    print(f"permutation (mean): p={perm['p_value']:.4f}; permutation (median): stat={perm_med['stat']:.3f} "
          f"p={perm_med['p_value']:.4f}; Welch t: p={welch.pvalue:.4f}")
    print(f"Mann-Whitney: U={mw['U']:.0f}, p={mw['p_value']:.4f}, AUC=P(after-loss R > after-win R)={mw['auc']:.3f}")
    print(f"chi2 2x2 {table}: chi2={chi['chi2']:.3f}, p={chi['p_value']:.4f}, min_expected={chi['min_expected']:.1f}; "
          f"Fisher exact p={p_fisher:.4f}")
    return a, b, perm["stat"]


rs = synthetic_r_streaky(300, seed=11, p_after_win=0.50, p_after_loss=0.30)
a, b, t_obs = report("tilt series (p_win 0.50 after win, 0.30 after loss), n=300", rs)
report("i.i.d. series, no effect, n=300", synthetic_r(300, seed=11))

# small cells: first 60 trades only, "after 5+ losses in a row" vs the rest
w = rs > 0.5
loss = rs < -0.5
run = np.zeros(len(rs), int)  # losses in a row ending at trade i
for i in range(len(rs)):
    run[i] = (run[i - 1] + 1 if i else 1) if loss[i] else 0
after5, nxt = run[:59] >= 5, w[1:60]
table = [[int(nxt[after5].sum()), int((~nxt[after5]).sum())], [int(nxt[~after5].sum()), int((~nxt[~after5]).sum())]]
chi = ts.chi2_test(table)
chi_yates = ts.chi2_test(table, correction=True)
print(f"== first 60 trades, after 5+ losses vs rest == table [wins, non-wins]={table}; chi2 (default, no Yates) p={chi['p_value']:.4f}, "
      f"chi2 (correction=True, yates={chi_yates['yates']}) p={chi_yates['p_value']:.4f}, min_expected={chi['min_expected']:.2f}; "
      f"Fisher exact p={stats.fisher_exact(table)[1]:.4f}")

# permutation null distribution plot (same algorithm as ts.permutation_test)
rng = np.random.default_rng(1)
pooled, na = np.concatenate([a, b]), len(a)
null = np.array([(lambda s: s[:na].mean() - s[na:].mean())(rng.permutation(pooled)) for _ in range(10_000)])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(null, bins=60, color="#8C8C8C")
ax.axvline(t_obs, color="#C44E52", lw=2, label=f"спостережена різниця = {t_obs:.3f}R")
ax.axvline(-t_obs, color="#C44E52", lw=1, ls="--", label="дзеркальна (двосторонній тест)")
ax.set(title="Permutation-тест: різниця середнього R «після збитку − після виграшу»\n(синтетичні угоди EURUSD, 10 000 перемішувань міток)",
       xlabel="різниця середніх R при випадкових мітках", ylabel="кількість перемішувань")
ax.legend()
fig.tight_layout()
fig.savefig(ATT / "group-comparison-tests-permutation-null.png", dpi=110)

# power: how often each test finds the effect, groups drawn independently from the two regimes
reps = 1000
print("== power (share of p<0.05 over 1000 synthetic experiments) ==")
for n in [30, 60, 150, 300]:
    hits = np.zeros(3)
    for k in range(reps):
        x = synthetic_r(n, seed=20_000 + k, p_win=0.30)
        y = synthetic_r(n, seed=40_000 + k, p_win=0.50)
        hits += [stats.ttest_ind(x, y, equal_var=False).pvalue < 0.05,
                 ts.mann_whitney(x, y)["p_value"] < 0.05,
                 stats.fisher_exact([[(x > 0.5).sum(), (x <= 0.5).sum()], [(y > 0.5).sum(), (y <= 0.5).sum()]])[1] < 0.05]
    print(f"n={n} per group: Welch t={hits[0] / reps:.2f}, Mann-Whitney={hits[1] / reps:.2f}, Fisher (win counts)={hits[2] / reps:.2f}")
big_a, big_b = synthetic_r(200_000, seed=1, p_win=0.30), synthetic_r(200_000, seed=2, p_win=0.50)
sd = np.sqrt((big_a.var() + big_b.var()) / 2)
d_true = (big_a.mean() - big_b.mean()) / sd
print(f"true effect: diff={big_a.mean() - big_b.mean():.3f}R, d={d_true:.3f}, 15.7/d^2={15.7 / d_true ** 2:.0f} per group")
