"""Example for vault note `02 Math/Multiple Comparisons FDR`.

1) One synthetic journal (1000 trades) + 50 pure-noise yes/no features + 19 real candidate features.
   Each feature tested with chi2 (feature x win). Raw p < 0.05 vs BH-FDR vs Bonferroni.
2) 1000 repetitions with noise only: how often at least one false "finding" appears.
3) Worked BH table and a plot of sorted p-values against the BH line.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tstats as ts  # noqa: E402
from synthetic_journal import make_journal  # noqa: E402

ATT = Path(__file__).resolve().parents[2] / "docs/attachments"
Q, N_NOISE, N_TRADES = 0.05, 50, 1000


def p_flag(flag, win):
    flag = np.asarray(flag, bool)
    table = [[np.sum(win[flag] == 1), np.sum(win[flag] == 0)], [np.sum(win[~flag] == 1), np.sum(win[~flag] == 0)]]
    return ts.chi2_test(table)["p_value"]


rng = np.random.default_rng(42)
df = make_journal(N_TRADES, seed=1)
win = df["win"].to_numpy()

# --- 1. one analysis: the whole family of tests that was run ---
real = {f"setup={s}": df.setup == s for s in ["breakout", "pullback", "reversal"]}
real |= {f"session={s}": df.session == s for s in ["asia", "london", "overlap", "ny"]}
real |= {f"group={g}": df.pair_group == g for g in ["majors", "jpy_crosses", "other_crosses", "metals"]}
real |= {"vol=high": df.vol_regime == "high", "prev=loss": df.prev_result == "loss",
         "trades_today>3": df.trades_today > 3, "stop_atr>median": df.stop_atr > df.stop_atr.median(),
         "friday": df.weekday == "Fri", "news<15min": df.news_min < 15,
         "breakout&metals&overlap": (df.setup == "breakout") & (df.pair_group == "metals") & (df.session == "overlap"),
         "first_half": np.arange(N_TRADES) < N_TRADES // 2}
# planted directly: setup, prev, trades_today, friday, news, the interaction, first_half (drift);
# session / group only through the interaction; vol and stop_atr are pure decoys
noise = {f"noise_{i:02d}": rng.random(N_TRADES) < rng.uniform(0.2, 0.5) for i in range(N_NOISE)}
fam = pd.DataFrame({"test": list(real) + list(noise),
                    "kind": ["candidate"] * len(real) + ["noise"] * N_NOISE,
                    "p": [p_flag(v, win) for v in list(real.values()) + list(noise.values())]})
m = len(fam)
fam["reject_bh"], fam["p_adj"] = ts.bh_fdr(fam.p, q=Q)
fam["reject_bonf"] = fam.p < Q / m
print(f"family size m = {m} ({len(real)} candidates + {N_NOISE} noise), n trades = {N_TRADES}")
for kind in ["noise", "candidate"]:
    g = fam[fam.kind == kind]
    print(f"{kind:9s}: raw p<0.05 = {(g.p < Q).sum():2d}, BH = {g.reject_bh.sum():2d}, Bonferroni = {g.reject_bonf.sum():2d}")
print(fam[fam.kind == "noise"].sort_values("p").head(5)[["test", "p", "p_adj"]].round(4).to_string(index=False))

# worked BH table: first 10 sorted p-values
t = fam.sort_values("p").reset_index(drop=True).head(10)
t.insert(0, "rank", np.arange(1, 11))
t["bh_threshold"] = t["rank"] / m * Q
t["bonf_threshold"] = Q / m
print("\nWorked BH table (top 10 of", m, "):")
print(t[["rank", "test", "kind", "p", "bh_threshold", "p_adj", "reject_bh", "reject_bonf"]].to_string(index=False, float_format="%.2e"))

# --- 2. repeat: 50 noise features only, 1000 synthetic journals ---
R = 1000
raw_cnt, any_raw, any_bh, any_bonf = [], 0, 0, 0
for _ in range(R):
    w = (rng.random(N_TRADES) < 0.4).astype(int)
    p = np.array([p_flag(rng.random(N_TRADES) < 0.35, w) for _ in range(N_NOISE)])
    raw_cnt.append((p < Q).sum())
    any_raw += (p < Q).any()
    any_bh += ts.bh_fdr(p, q=Q)[0].any()
    any_bonf += (p < Q / N_NOISE).any()
raw_cnt = np.array(raw_cnt)
print(f"\n{R} noise-only journals x {N_NOISE} tests:")
print(f"  mean raw false findings per journal = {raw_cnt.mean():.2f} (max {raw_cnt.max()})")
print(f"  P(>=1 raw p<0.05) = {any_raw / R:.3f}; theory if independent & exact: 1-0.95^50 = {1 - 0.95 ** 50:.3f}")
print(f"  P(>=1 after BH)  = {any_bh / R:.3f};  P(>=1 after Bonferroni) = {any_bonf / R:.3f}")
print(f"  empirical P(p<0.05) for a single null chi2 test (no Yates) = {raw_cnt.mean() / N_NOISE:.4f}")

# --- 3. figure ---
s = fam.sort_values("p").reset_index(drop=True)
k = np.arange(1, m + 1)
fig, ax = plt.subplots(figsize=(7, 4.2))
for kind, c, mk in [("candidate", "tab:blue", "o"), ("noise", "tab:gray", "x")]:
    sel = s.kind == kind
    ax.scatter(k[sel], s.p[sel], c=c, marker=mk, label=f"{kind} ({sel.sum()})", zorder=3)
ax.plot(k, k / m * Q, "tab:red", label="лінія BH: i/m·q")
ax.axhline(Q, color="k", ls="--", lw=1, label="p = 0.05 (без поправки)")
ax.axhline(Q / m, color="tab:purple", ls=":", lw=1.2, label="Bonferroni: q/m")
ax.set_yscale("log"); ax.set_xlim(0, 25); ax.set_ylim(s.p.min() / 3, 1)
ax.set_xlabel("ранг i (p-значення від меншого до більшого)"); ax.set_ylabel("p-значення (лог. шкала)")
ax.set_title(f"Синтетичний журнал: {m} тестів, перші 25 за рангом")
ax.legend(fontsize=8, loc="lower right"); fig.tight_layout()
fig.savefig(ATT / "multiple-comparisons-fdr-bh-line.png", dpi=120)
print("saved", ATT / "multiple-comparisons-fdr-bh-line.png")
