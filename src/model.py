"""Phase 6 probability model (ADR-007): no-edge prior -> trader Beta-Binomial -> optional cell pooling.

Library used by calc.py and by `python src/model.py validate` (prequential validation, Versions note).
Vault: `06 Model/Model Overview.md`, `06 Model/Versions.md`, decision ADR-007.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tstats as ts  # noqa: E402

MODEL_VERSION = "v2"  # v2 = trader + session-label cell (Versions note)
PRIOR_STRENGTH = 20   # pseudo-trades of "no edge" in front of every trader (ADR-007)
CELL_STRENGTH = 10    # pseudo-trades of the trader estimate in front of every cell (v2)
MIN_CELL_N = 10      # below this a cell estimate is mostly the trader estimate: flagged
DEFAULT_B = 2.0       # target R:R assumed when a trader has < 5 wins
RR_RANGE = (0.6, 1.5)  # rr / b_hist outside this -> "out of data"
KELLY_FRACTION = 0.25
RISK_CAP_PCT = 1.0
JOURNALS = {"trader_a": False, "trader_b": True, "trader_c": False}  # value: conflict_as_loss (ADR-007)

ROOT = Path(__file__).resolve().parents[1]


def rw_p(b: float) -> float:
    """P(reach +b R before -1 R) for a driftless random walk (no edge)."""
    if b <= 0:
        raise ValueError("target R:R must be > 0")
    return 1.0 / (1.0 + b)


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_trades(journal: str) -> pd.DataFrame:
    from analyze_journal import load  # local import: heavy sklearn deps only when data is needed
    return load(journal, JOURNALS[journal])


def fit(r, strength: float = PRIOR_STRENGTH) -> dict:
    """Trader-level fit from an array of R results (chronological). Empty r -> pure no-edge prior."""
    r = np.asarray(r, float)
    wins, nonwins = r[r > 0], r[r <= 0]
    b_hist = float(wins.mean()) if len(wins) >= 5 else DEFAULT_B
    p0 = rw_p(b_hist)
    a, b = ts.beta_update(len(wins), len(r), *ts.beta_prior(p0, strength))
    return {"n": len(r), "wins": len(wins), "b_hist": b_hist, "p0": p0, "a": a, "b": b,
            "p_mean": a / (a + b), "win_r": wins, "nonwin_r": -nonwins}


def estimate(f: dict, rr: float | None = None, cost_r: float = 0.0, n_draws: int = 20_000,
             seed: int = 0) -> dict:
    """P(win), E[R] and recommended risk with uncertainty, for target rr (default: trader's own b)."""
    rng = np.random.default_rng(seed)
    p = rng.beta(f["a"], f["b"], n_draws)
    flags = []
    if rr is None:
        rr_used = f["b_hist"]
        W = (rng.choice(f["win_r"], (n_draws, len(f["win_r"]))).mean(1) if len(f["win_r"]) >= 5
             else np.full(n_draws, rr_used))
    else:
        rr_used = float(rr)
        ratio = rr_used / f["b_hist"]
        if f["n"] and not RR_RANGE[0] <= ratio <= RR_RANGE[1]:
            flags.append(f"rr {rr_used:g} поза даними трейдера (типова ціль {f['b_hist']:.2f}R)")
        p = expit(logit(rw_p(rr_used)) + logit(p) - logit(f["p0"]))  # same skill, different target (hypothesis)
        W = np.full(n_draws, rr_used)
    L = (rng.choice(f["nonwin_r"], (n_draws, len(f["nonwin_r"]))).mean(1) if len(f["nonwin_r"]) >= 5
         else np.ones(n_draws))
    er = p * W - (1 - p) * L - cost_r
    p10 = np.quantile(p, 0.10)
    Wm, Lm = W.mean(), L.mean()
    # exact Kelly for win W-c / loss L+c per unit risked: (pW - qL - c) / ((W - c)(L + c))
    num, den = p10 * Wm - (1 - p10) * Lm - cost_r, (Wm - cost_r) * (Lm + cost_r)
    kelly = num / den if den > 1e-9 else (np.inf if num > 0 else 0.0)  # no recorded losses -> cap
    risk = float(np.clip(KELLY_FRACTION * kelly * 100, 0, RISK_CAP_PCT)) if num > 0 else 0.0
    if 0 < f["n"] < 30:
        flags.append(f"мало угод трейдера (n = {f['n']})")
    return {"model_version": MODEL_VERSION, "n": f["n"], "cell_n": f.get("cell_n"), "rr": rr_used, "cost_r": cost_r,
            "p_win": float(p.mean()), "p_win_ci": tuple(np.quantile(p, [0.025, 0.975])),
            "p0_no_edge": rw_p(rr_used),
            "expected_r": float(er.mean()), "expected_r_ci": tuple(np.quantile(er, [0.025, 0.975])),
            "p_er_positive": float((er > 0).mean()),
            "avg_win_r": float(Wm), "avg_loss_r": float(Lm),
            "kelly_p10": float(kelly) if np.isfinite(kelly) else None, "risk_pct": risk, "flags": flags}


def cell_fit(f_trader: dict, cell_r, strength: float = CELL_STRENGTH) -> dict:
    """v2: a cell (e.g. metals, London) shrunk toward the trader's posterior mean."""
    cell_r = np.asarray(cell_r, float)
    k = int((cell_r > 0).sum())
    a, b = ts.beta_update(k, len(cell_r), *ts.beta_prior(f_trader["p_mean"], strength))
    return {**f_trader, "cell_n": len(cell_r), "cell_wins": k, "a": a, "b": b, "p_mean": a / (a + b)}


# ---------- prequential validation ----------

def prequential(d: pd.DataFrame, warmup: int = 10) -> pd.DataFrame:
    """Predict trade i from trades < i only. Returns per-trade predictions of every model version."""
    rows = []
    r = d["r"].to_numpy()
    t = d["entry_time_utc"]
    for i in range(warmup, len(d)):
        # only trades entered > 60 min earlier count as closed and known (concurrent entries excluded)
        known = (t < t.iloc[i] - pd.Timedelta(minutes=60)).to_numpy()
        past, rp = d[known], r[known]
        f = fit(rp)
        row = {"i": i, "win": int(r[i] > 0), "r": r[i],
               "v0_no_edge": f["p0"],
               "laplace_raw": (f["wins"] + 1) / (len(rp) + 2),
               "v1_trader": f["p_mean"],
               "v1_er": estimate(f, n_draws=2000)["expected_r"]}
        for col in ("pair_group", "session_trader"):
            m = (past[col] == d[col].iloc[i]).to_numpy()
            row[f"v2_{col}"] = cell_fit(f, rp[m])["p_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def validate(seed: int = 42) -> dict:
    models = ["v0_no_edge", "laplace_raw", "v1_trader", "v2_pair_group", "v2_session_trader"]
    preds = []
    for j in JOURNALS:
        p = prequential(load_trades(j))
        p["journal"] = j
        preds.append(p)
    P = pd.concat(preds, ignore_index=True)
    out = {"n_predictions": len(P), "by_journal": {}, "pooled": {}, "diff_vs_v1": {}}
    for j, g in [*P.groupby("journal"), ("pooled", P)]:
        res = {m: {"brier": ts.brier(g["win"], g[m]), "log_loss": log_loss(g["win"], g[m])} for m in models}
        res["n"] = len(g)
        res["win_rate"] = float(g["win"].mean())
        res["v1_mean_pred_er"] = float(g["v1_er"].mean())
        res["realised_mean_r"] = float(g["r"].mean())
        (out["pooled"] if j == "pooled" else out["by_journal"].setdefault(j, {})).update(res)
    rng = np.random.default_rng(seed)
    for m in models:  # paired bootstrap of the per-trade Brier difference (model - v1), pooled
        d = (P[m] - P["win"]) ** 2 - (P["v1_trader"] - P["win"]) ** 2
        bs = rng.choice(d.to_numpy(), (5000, len(d))).mean(1)
        out["diff_vs_v1"][m] = {"mean": float(d.mean()), "ci": list(np.quantile(bs, [0.025, 0.975]))}
    rel = ts.reliability_table(P["win"].to_numpy(), P["v2_session_trader"].to_numpy(), n_bins=10)
    return out, P, rel


def _self_check():
    assert rw_p(1.0) == 0.5 and abs(rw_p(2.0) - 1 / 3) < 1e-12
    unknown = estimate(fit([]), rr=2.0, cost_r=0.05)
    assert abs(unknown["p_win"] - 1 / 3) < 0.02 and abs(unknown["expected_r"] + 0.05) < 0.05
    assert unknown["risk_pct"] == 0.0  # no edge -> no risk
    f = fit([2.0] * 30 + [-1.0] * 20)  # raw 60% vs no-edge 33% -> posterior in between
    assert f["p0"] < f["p_mean"] < 0.6
    same = estimate(f, rr=f["b_hist"], n_draws=4000)
    base = estimate(f, n_draws=4000)
    assert abs(same["p_win"] - base["p_win"]) < 0.01  # transfer to the same target changes nothing
    assert estimate(f, rr=6.0)["flags"]  # far target flagged


if __name__ == "__main__":
    _self_check()
    if sys.argv[1:] == ["validate"]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out, P, rel = validate()
        res = ROOT / "data" / "results" / "model"
        res.mkdir(parents=True, exist_ok=True)
        P.to_csv(res / "prequential.csv", index=False)
        rel.to_csv(res / "reliability_v2.csv", index=False)
        (res / "validation.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=1)
        ax.errorbar(rel["p_pred"], rel["freq"], yerr=[rel["freq"] - rel["ci_low"], rel["ci_high"] - rel["freq"]],
                    fmt="o", color="#2563eb", capsize=3)
        for _, row in rel.iterrows():
            ax.annotate(f"n={int(row['n'])}", (row["p_pred"], row["freq"]), textcoords="offset points",
                        xytext=(6, -10), fontsize=8)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted P(win), model v2 (session cell)", ylabel="Observed win frequency",
               title=f"Reliability, prequential (n={len(P)})")
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(ROOT / "docs" / "attachments" / "model v2 reliability.png",
                    dpi=110)
        print(json.dumps(out, indent=1, default=float))
        print(rel.round(3).to_string())
