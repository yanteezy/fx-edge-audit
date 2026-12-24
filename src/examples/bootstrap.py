"""Example for the vault note `02 Math/Bootstrap`. SYNTHETIC data (see synthetic_r.py).
Run from fx-edge-audit: python src/examples/bootstrap.py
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
from synthetic_r import synthetic_r, synthetic_r_streaky  # noqa: E402

ATT = HERE.parents[1] / "docs" / "attachments"

# --- 1. "truth" of the synthetic generator (1M trades) ---
big = synthetic_r(1_000_000, seed=999)
print(f"true E = {big.mean():.3f}R, true PF = {ts.profit_factor(big):.3f}")

# --- 2. CI for E and PF at n = 50 and n = 300 ---
r300 = synthetic_r(300, seed=42)
samples = {50: r300[:50], 300: r300}
dists = {}
for n, r in samples.items():
    e, elo, ehi = ts.bootstrap_ci(r, np.mean, n_boot=10_000, seed=1)
    pf_dist = ts.bootstrap(r, ts.profit_factor, n_boot=10_000, seed=1)
    pf, plo, phi = ts.bootstrap_ci(r, ts.profit_factor, n_boot=10_000, seed=1)
    e_dist = ts.bootstrap(r, np.mean, n_boot=10_000, seed=1)
    dists[n] = (e_dist, pf_dist, (elo, ehi), (plo, phi))
    wins = (r > 0).sum()
    print(f"n={n}: wins={wins} ({wins / n:.0%}), E={e:.3f} CI95=[{elo:.3f}; {ehi:.3f}], "
          f"P(E_boot<=0)={np.mean(e_dist <= 0):.3f}; PF={pf:.2f} CI95=[{plo:.2f}; {phi:.2f}], "
          f"PF inf resamples={np.mean(~np.isfinite(pf_dist)):.4f}, PF_boot skew: median={np.median(pf_dist):.2f}, "
          f"mean={pf_dist[np.isfinite(pf_dist)].mean():.2f}")

# tiny sample: PF becomes infinite on some resamples
r8 = np.array([2.0, 2.1, -1.0, 1.9, 0.1, 2.0, 1.95, 2.05])
pf8 = ts.bootstrap(r8, ts.profit_factor, n_boot=10_000, seed=1)
print(f"n=8 (one loss): PF={ts.profit_factor(r8):.2f}, share of resamples with PF=inf: {np.mean(np.isinf(pf8)):.3f} "
      f"(theory (7/8)^8 = {(7 / 8) ** 8:.3f}); bootstrap_ci PF={ts.bootstrap_ci(r8, ts.profit_factor, seed=1)[1:]}")
print(f"profit_factor edge cases: no losses={ts.profit_factor([1.0, 2.0])}, all breakeven={ts.profit_factor([0.0, 0.0])}")

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
for j, n in enumerate([50, 300]):
    e_dist, pf_dist, eci, pci = dists[n]
    ax[0, j].hist(e_dist, bins=60, color="#4C72B0")
    ax[0, j].set(title=f"E (середній R), n = {n}", xlabel="E у бутстреп-вибірці, R", ylabel="кількість вибірок")
    pf_f = pf_dist[np.isfinite(pf_dist)]
    ax[1, j].hist(pf_f, bins=60, range=(0, 5), color="#DD8452")
    ax[1, j].set(title=f"Profit factor, n = {n}", xlabel="PF у бутстреп-вибірці (обрізано до 5)", ylabel="кількість вибірок")
    for a, ci in [(ax[0, j], eci), (ax[1, j], pci)]:
        for v in ci:
            a.axvline(v, color="k", ls="--", lw=1)
    ax[0, j].axvline(0, color="red", lw=1)
    ax[1, j].axvline(1, color="red", lw=1)
fig.suptitle("Бутстреп-розподіл E і PF (синтетичні угоди EURUSD, стоп 20 / ціль 40 pips); пунктир — 95% ДІ, червоне — межа «немає переваги»")
fig.tight_layout()
fig.savefig(ATT / "bootstrap-distribution-e-pf.png", dpi=110)

# --- 3. i.i.d. vs moving-block on a streaky series ---
rs = synthetic_r_streaky(300, seed=7, p_after_win=0.60, p_after_loss=0.25)
w = (rs > 0.5).astype(float)
print(f"streaky n=300: win rate={w.mean():.2f}, lag-1 autocorr of win flag={np.corrcoef(w[:-1], w[1:])[0, 1]:.2f}, E={rs.mean():.3f}")
for block in [1, 5, 10, 20]:
    _, lo, hi = ts.bootstrap_ci(rs, np.mean, n_boot=10_000, block=block, seed=1)
    print(f"  block={block:>2}: E CI95=[{lo:.3f}; {hi:.3f}], width={hi - lo:.3f}")
ri = synthetic_r(300, seed=7)
for block in [1, 10]:
    _, lo, hi = ts.bootstrap_ci(ri, np.mean, n_boot=10_000, block=block, seed=1)
    print(f"  i.i.d. series, block={block:>2}: width={hi - lo:.3f}")


# --- 4. when the bootstrap fails: coverage of the 95% percentile CI ---
def coverage(gen, n, true_mean, reps=500):
    hit, width = 0, 0.0
    for k in range(reps):
        x = gen(n, 10_000 + k)
        _, lo, hi = ts.bootstrap_ci(x, np.mean, n_boot=2000, seed=k)
        hit += lo <= true_mean <= hi
        width += hi - lo
    return f"{hit / reps:.3f} (mean CI width {width / reps:.2f}R)"


def lottery(n, seed):  # rare huge winner: -1R with 98%, +60R with 2%; true E = +0.22R
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < 0.02, 60.0, -1.0)


true_e = big.mean()
for n in [10, 50, 300]:
    print(f"coverage, 2R/1R, n={n}: {coverage(synthetic_r, n, true_e)}")
for n in [50, 300]:
    print(f"coverage, lottery (+60R @2%), n={n}: {coverage(lottery, n, 0.22)}; "
          f"P(no +60R in sample)={0.98 ** n:.3f}")
