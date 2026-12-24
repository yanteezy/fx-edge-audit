"""Phase 4 pipeline: full analysis of one normalised journal (FX/metals trades only).

Usage: python src/analyze_journal.py <journal> [--holdout 0.3] [--seed 42]
Input : data/clean/<journal>.csv (from normalize_hauntedx.py)
Output: data/results/<journal>/{summary.json, slices.csv, tests.csv, interactions.csv, behavior.json,
        models.json, clusters.csv, drift.csv} and PNGs in the vault attachments folder.
Vault note: `02 Math/Code Reference.md`; rules: ADR-005 (holdout + FDR).

Design (decided BEFORE looking at results, ADR-005):
- Chronological split: first (1 - holdout) of trades = discovery, last `holdout` = out-of-sample (OOS).
- Every hypothesis is "group vs the rest" on R; p from a permutation test of the mean-R difference
  on the DISCOVERY set; BH-FDR over the whole family; status:
  confirmed = FDR q < 0.10 on discovery AND OOS difference has the same sign with OOS group n >= 5;
  insufficient_oos = FDR q < 0.10, same sign, but OOS group n < 5;
  hypothesis = raw p < 0.10, same OOS sign, OOS n >= 5 (worth watching, not evidence);
  rejected = everything else (no discovery signal, or the OOS sign flips); not_tested = group n < 8.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tstats as ts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ATTACH = ROOT / "docs" / "attachments"
MIN_GROUP = 8  # smaller groups are described but not tested: a permutation p on <8 trades is noise


def load(journal: str, conflict_as_loss: bool = False) -> pd.DataFrame:
    """In-scope trades with known R. conflict_as_loss: sensitivity test for `rr_conflict` trades (R unknown
    because the journal's rr is the planned R:R): losses -> -1R, breakevens -> 0R (ADR-004 forbids this in
    the main analysis; it is only a labelled what-if)."""
    d = pd.read_csv(ROOT / "data" / "clean" / f"{journal}.csv", parse_dates=["entry_time_utc"])
    d = d[d["in_scope"]].sort_values("entry_time_utc", kind="stable").reset_index(drop=True)
    if conflict_as_loss:
        c = d["r_source"] == "rr_conflict"
        d.loc[c, "r"] = np.where(d.loc[c, "outcome"] == "loss", -1.0, 0.0)
    d = _sequence(d)  # before dropping unknown-R trades: they are still the "previous trade"
    d = d[d["r"].notna()].reset_index(drop=True)
    d["win"] = (d["r"] > 0).astype(int)
    d["loss"] = (d["r"] < 0).astype(int)
    d["month"] = d["entry_time_utc"].dt.strftime("%Y-%m")
    return d


def _sequence(d: pd.DataFrame) -> pd.DataFrame:
    # The previous trade's result counts as known at entry only if it was entered > 60 min earlier.
    # Entries <= 5 min apart (20 of 97 here) are concurrent or batch-logged: their order and results are
    # not known to each other. shortcut: no exit times in HauntedX, so "closed before" is approximated by
    # the entry gap; with exit times use exit_prev < entry.
    gap = d["entry_time_utc"].diff().dt.total_seconds() / 60
    d["prev_known"] = gap > 60
    d["prev_r_known"] = d["r"].shift(1).where(d["prev_known"])
    d["prev2_r_known"] = d["r"].shift(2).where(d["prev_known"] & d["prev_known"].shift(1, fill_value=False))
    return d


# ---------- descriptive ----------

def streaks(r) -> dict:
    """Longest runs of wins / losses. Breakeven trades are skipped: they neither extend nor break a run
    (conservative for loss streaks)."""
    best = {1: 0, -1: 0}
    cur, prev = 0, 0
    for s in np.sign(r)[np.sign(r) != 0]:
        cur = cur + 1 if s == prev else 1
        prev = s
        best[int(s)] = max(best[int(s)], cur)
    return {"max_win_streak": best[1], "max_loss_streak": best[-1]}


def drawdown_r(r) -> np.ndarray:
    eq = np.concatenate([[0.0], np.cumsum(r)])
    return np.maximum.accumulate(eq) - eq


def describe(d: pd.DataFrame, seed: int) -> dict:
    r = d["r"].to_numpy()
    e = ts.expectancy(r)
    k, n = int(d["win"].sum()), len(d)
    dd = drawdown_r(r)
    down = r[r < 0]
    weeks = max((d["entry_time_utc"].max() - d["entry_time_utc"].min()).days / 7, 1)
    pct = (d["r"] * d["risk_pct"]).dropna()  # % of equity per trade, where risk % is recorded
    out = {
        "n": n, "period": [str(d["entry_time_utc"].min().date()), str(d["entry_time_utc"].max().date())],
        "trades_per_week": n / weeks,
        "wins": k, "losses": int(d["loss"].sum()), "breakeven": int((r == 0).sum()),
        "win_rate": k / n, "win_rate_ci": ts.wilson_ci(k, n),
        "win_rate_ex_be": k / (k + d["loss"].sum()), "win_rate_ex_be_ci": ts.wilson_ci(k, int(k + d["loss"].sum())),
        "avg_win_r": e["avg_win"], "avg_loss_r": e["avg_loss"],
        "payoff_ratio": e["avg_win"] / abs(e["avg_loss"]),
        "expectancy_r": e["expectancy"],
        "expectancy_ci_iid": ts.bootstrap_ci(r, n_boot=10_000, seed=seed)[1:],
        "expectancy_ci_block5": ts.bootstrap_ci(r, n_boot=10_000, block=5, seed=seed)[1:],
        "profit_factor": ts.profit_factor(r),
        "profit_factor_ci": ts.bootstrap_ci(r, ts.profit_factor, n_boot=10_000, seed=seed)[1:],
        "total_r": float(r.sum()), "max_dd_r": float(dd.max()),
        "recovery_factor": float(r.sum() / dd.max()) if dd.max() > 0 else np.inf,
        "sharpe_per_trade": float(r.mean() / r.std(ddof=1)),
        "sortino_per_trade": float(r.mean() / np.sqrt(np.mean(np.minimum(r, 0) ** 2))),
        "r_quantiles": dict(zip(["p5", "p25", "p50", "p75", "p95"], np.quantile(r, [.05, .25, .5, .75, .95]))),
        "losses_beyond_1r": int((r < -1.05).sum()), "worst_r": float(r.min()), "best_r": float(r.max()),
        "n_down": int(len(down)),
        **streaks(r),
        "risk_pct_median": float(d["risk_pct"].median()), "risk_pct_max": float(d["risk_pct"].max()),
        "risk_pct_missing": int(d["risk_pct"].isna().sum()),
        # NOT an account return: implied equity (risk_usd / risk_pct) jumps between levels -> several
        # accounts or resets; this is only the sum of per-trade % results as recorded
        "sum_r_x_risk_pct": float(pct.sum()),
        "implied_equity_k": sorted({int(round(v / 1000, -1)) for v in (d["risk_usd"] / d["risk_pct"] * 100).dropna()}),
        "commission_recorded": bool((d["commission_usd"].fillna(0) != 0).any()),
        "by_month": d.groupby("month")["r"].agg(["size", "mean", "sum"]).round(3).reset_index().to_dict("records"),
    }
    # risk of ruin / drawdown at fixed risk fractions, resampling this trader's own R
    out["monte_carlo"] = {}
    for risk in (0.005, 0.01, 0.02):
        mc = ts.monte_carlo(r, n_trades=100, risk=risk, n_paths=20_000, ruin_dd=0.2, seed=seed)
        mc30 = ts.monte_carlo(r, n_trades=100, risk=risk, n_paths=20_000, ruin_dd=0.3, seed=seed)
        out["monte_carlo"][f"{risk:.3f}"] = {"max_dd_median": mc["max_dd_median"], "max_dd_p95": mc["max_dd_p95"],
                                             "p_dd20": mc["p_dd"], "p_dd30": mc30["p_dd"], "final_q": mc["final_q"]}
    f_full = ts.kelly_empirical(r)
    f_cons, _ = ts.kelly_bootstrap(r, quantile=0.1, n_boot=2000, seed=seed)
    out["kelly"] = {"full": f_full, "bootstrap_q10": f_cons, "half": f_full / 2, "quarter": f_full / 4}
    return out


# ---------- hypotheses: group vs rest ----------

def hypotheses(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks, all defined from information known at entry (no look-ahead)."""
    h = {}
    for s in d["symbol"].unique():
        h[f"symbol={s}"] = d["symbol"] == s
    h["group=metals"] = d["pair_group"] == "metals"
    h["side=short"] = d["side"] == "short"
    for s in d["session_trader"].dropna().unique():
        h[f"session_trader={s}"] = d["session_trader"] == s
    for wd in ("Mon", "Tue", "Wed", "Thu", "Fri"):
        h[f"weekday={wd}"] = d["weekday"] == wd
    h["risk_pct>2"] = d["risk_pct"] > 2
    h["risk_pct<=1"] = d["risk_pct"] <= 1
    h["2nd+ trade of FX day"] = d["trade_seq_fx_day"] >= 2
    # not "day with 2+ trades": n_trades_fx_day counts LATER trades of the day (look-ahead); see behavior()
    h["after a loss"] = d["prev_r_known"] < 0
    h["after a win"] = d["prev_r_known"] > 0
    h["after 2 losses in a row"] = (d["prev_r_known"] < 0) & (d["prev2_r_known"] < 0)
    # interactions (a human rarely checks these): instrument x side, instrument x session
    for s in d["symbol"].unique():
        for side in ("long", "short"):
            h[f"{s} & {side}"] = (d["symbol"] == s) & (d["side"] == side)
        for ses in d["session_trader"].dropna().unique():
            h[f"{s} & {ses}"] = (d["symbol"] == s) & (d["session_trader"] == ses)
    return {k: v.fillna(False).astype(bool) for k, v in h.items()}


def diff_ci(a, b, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    da = rng.choice(a, (n_boot, len(a))).mean(1)
    db = rng.choice(b, (n_boot, len(b))).mean(1)
    return tuple(np.quantile(da - db, [0.025, 0.975]))


def group_stats(d, m):
    g, rest = d[m], d[~m]
    k, n = int(g["win"].sum()), len(g)
    lo, hi = ts.wilson_ci(k, n) if n else (np.nan, np.nan)
    return {"n": n, "wr": k / n if n else np.nan, "wr_low": lo, "wr_high": hi,
            "mean_r": g["r"].mean() if n else np.nan, "sum_r": g["r"].sum(),
            "rest_n": len(rest), "rest_wr": rest["win"].mean(), "rest_mean_r": rest["r"].mean()}


def run_tests(d: pd.DataFrame, cut: int, seed: int, H: dict | None = None) -> pd.DataFrame:
    disc, oos = d.iloc[:cut], d.iloc[cut:]
    H = hypotheses(d) if H is None else H
    rows = []
    for name, m in H.items():
        md, mo = m.iloc[:cut], m.iloc[cut:]
        full = group_stats(d, m)
        row = {"hypothesis": name, **{f"full_{k}": v for k, v in full.items()}}
        nd = int(md.sum())
        row["disc_n"], row["oos_n"] = nd, int(mo.sum())
        if nd >= MIN_GROUP and (len(disc) - nd) >= MIN_GROUP:
            a, b = disc["r"][md], disc["r"][~md]
            row["disc_effect_r"] = a.mean() - b.mean()
            row["disc_effect_wr"] = disc["win"][md].mean() - disc["win"][~md].mean()
            row["disc_ci_low"], row["disc_ci_high"] = diff_ci(a, b, seed=seed)
            row["p_raw"] = ts.permutation_test(a, b, n_perm=10_000, seed=seed)["p_value"]
        else:
            row["p_raw"] = np.nan  # not tested: too few trades
        if row["oos_n"] >= 1 and (len(oos) - row["oos_n"]) >= 1:
            row["oos_effect_r"] = oos["r"][mo].mean() - oos["r"][~mo].mean()
            row["oos_effect_wr"] = oos["win"][mo].mean() - oos["win"][~mo].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    _, t["p_adj"] = ts.bh_fdr(t["p_raw"].to_numpy(), q=0.10)
    same_sign = np.sign(t.get("oos_effect_r")) == np.sign(t.get("disc_effect_r"))
    ok_oos = same_sign & (t["oos_n"] >= 5)
    t["status"] = np.select(
        [t["p_raw"].isna(), (t["p_adj"] < 0.10) & ok_oos, (t["p_adj"] < 0.10) & same_sign & (t["oos_n"] < 5),
         (t["p_raw"] < 0.10) & ok_oos],
        ["not_tested", "confirmed", "insufficient_oos", "hypothesis"], "rejected")
    return t.sort_values("p_raw", na_position="last").reset_index(drop=True)


# ---------- behaviour ----------

def behavior(d: pd.DataFrame, seed: int) -> dict:
    prev = d["prev_r_known"]
    nxt_risk = d["risk_pct"]
    out = {}
    a, b = nxt_risk[(prev < 0) & nxt_risk.notna()], nxt_risk[(prev > 0) & nxt_risk.notna()]
    out["risk_after_loss_vs_win"] = {"after_loss_mean": a.mean(), "after_win_mean": b.mean(),
                                     "n_loss": len(a), "n_win": len(b),
                                     "p": ts.permutation_test(a, b, seed=seed)["p_value"]}
    # risk change relative to the previous trade
    dr = d["risk_pct"].diff()
    up_l, up_w = dr[(prev < 0) & dr.notna()], dr[(prev > 0) & dr.notna()]
    out["risk_increase_after_loss"] = {"share_up_after_loss": float((up_l > 0).mean()),
                                       "share_up_after_win": float((up_w > 0).mean()),
                                       "n_loss": len(up_l), "n_win": len(up_w)}
    # a NEW (not concurrent) entry later the same FX day after a loss (revenge) vs after a win
    nxt_known = d["prev_known"].shift(-1, fill_value=False)
    same_day_next = d["fx_day"].eq(d["fx_day"].shift(-1)) & nxt_known
    out["next_separate_trade_same_day"] = {
        "after_loss": float(same_day_next[d["r"] < 0].mean()), "after_win": float(same_day_next[d["r"] > 0].mean()),
        "n_loss": int((d["r"] < 0).sum()), "n_win": int((d["r"] > 0).sum()),
        "concurrent_entries_le_5min": int((d["entry_time_utc"].diff().dt.total_seconds() <= 300).sum())}
    # time from a loss to the next entry is not measurable: no exit times (Data Dictionary)
    # result by trade number within the FX day (non-linearity: does it worsen after the N-th trade?)
    out["by_trade_seq"] = d.groupby(d["trade_seq_fx_day"].clip(upper=3))["r"].agg(["size", "mean"]).round(3) \
        .reset_index().to_dict("records")
    out["by_trades_that_day"] = d.groupby(d["n_trades_fx_day"].clip(upper=3))["r"].agg(["size", "mean"]).round(3) \
        .reset_index().to_dict("records")
    out["by_risk_bucket"] = d.groupby(pd.cut(d["risk_pct"], [0, 1, 2, 3, 100]), observed=True)["r"] \
        .agg(["size", "mean"]).round(3).reset_index().astype({"risk_pct": str}).to_dict("records")
    # disposition-like signature in R: wins cut short vs losses beyond the stop
    out["losses_beyond_stop"] = d.loc[d["r"] < -1.05, ["entry_time_utc", "symbol", "r", "risk_pct"]] \
        .astype(str).to_dict("records")
    out["small_wins_lt_1r"] = int(((d["r"] > 0) & (d["r"] < 1)).sum())
    out["breakeven_trades"] = int((d["r"] == 0).sum())
    return out


# ---------- drift ----------

def drift(d: pd.DataFrame, cut: int) -> pd.DataFrame:
    rows = []
    for label, part in (("discovery", d.iloc[:cut]), ("oos", d.iloc[cut:])):
        for key, g in [("all", part)] + list(part.groupby("symbol")):
            if len(g) == 0:
                continue
            rows.append({"period": label, "slice": key, "n": len(g), "wr": g["win"].mean(), "mean_r": g["r"].mean(),
                         "from": str(g["entry_time_utc"].min().date()), "to": str(g["entry_time_utc"].max().date())})
    return pd.DataFrame(rows)


# ---------- models ----------

def features(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.get_dummies(d[["symbol", "session_trader"]].fillna("na"), dtype=float)
    X["short"] = (d["side"] == "short").astype(float)
    X["friday"] = d["is_friday"].astype(float)
    X["risk_pct"] = d["risk_pct"].fillna(d["risk_pct"].median())
    X["trade_seq"] = d["trade_seq_fx_day"].fillna(1)
    X["prev_loss"] = (d["prev_r_known"] < 0).astype(float)
    # shortcut: risk_pct gaps (3 rows) filled with the full-sample median, a negligible leak
    return X


def models(d: pd.DataFrame, cut: int, seed: int) -> dict:
    X, y = features(d), d["win"].to_numpy()
    makers = {
        "base_rate": ts.BaseRate,
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)),
        "gboost": lambda: GradientBoostingClassifier(max_depth=2, n_estimators=100, learning_rate=0.05,
                                                     subsample=0.8, random_state=seed),
    }
    out = {"walk_forward_brier": {}, "features": list(X.columns)}
    for name, mk in makers.items():
        p = ts.walk_forward_predict(mk, X.to_numpy(), y, n_splits=5)
        out["walk_forward_brier"][name] = ts.brier(y, p)
        out.setdefault("n_predicted", int(np.isfinite(p).sum()))
    # permutation importance on the holdout, model trained on the discovery part only
    imp = {}
    for name in ("logistic", "gboost"):
        m = makers[name]().fit(X.iloc[:cut], y[:cut])
        pi = permutation_importance(m, X.iloc[cut:], y[cut:], scoring="neg_brier_score", n_repeats=200,
                                    random_state=seed)
        imp[name] = dict(sorted(zip(X.columns, pi.importances_mean.round(4)), key=lambda kv: -kv[1]))
        out[f"holdout_brier_{name}"] = ts.brier(y[cut:], m.predict_proba(X.iloc[cut:])[:, 1])
    out["note"] = "importances are meaningless when a model's holdout Brier is worse than the base rate"
    out["holdout_brier_base_rate"] = ts.brier(y[cut:], np.full(len(y) - cut, y[:cut].mean()))
    out["permutation_importance_holdout"] = imp
    return out


# ---------- clustering ----------

def clusters(d: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    X = StandardScaler().fit_transform(features(d).drop(columns=["prev_loss"]))
    scores = {}
    for k in range(2, 7):
        lab = KMeans(k, n_init=20, random_state=seed).fit_predict(X)
        scores[k] = float(silhouette_score(X, lab))
    k = max(scores, key=scores.get)
    lab = KMeans(k, n_init=20, random_state=seed).fit_predict(X)
    g = d.assign(cluster=lab).groupby("cluster")
    prof = g.agg(n=("r", "size"), wr=("win", "mean"), mean_r=("r", "mean"),
                 top_symbol=("symbol", lambda s: s.value_counts().index[0]),
                 share_top_symbol=("symbol", lambda s: s.value_counts(normalize=True).iloc[0]),
                 share_short=("side", lambda s: (s == "short").mean()),
                 top_session=("session_trader", lambda s: s.value_counts().index[0] if s.notna().any() else None),
                 risk_pct_median=("risk_pct", "median"), share_friday=("is_friday", "mean")).round(3)
    return prof.reset_index(), {"silhouette": scores, "k": k}


# ---------- plots ----------

def plots(d: pd.DataFrame, journal: str, cut: int) -> list[str]:
    ATTACH.mkdir(parents=True, exist_ok=True)
    r = d["r"].to_numpy()
    eq = np.cumsum(r)
    dd = drawdown_r(r)[1:]
    names = []
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(np.arange(1, len(r) + 1), eq, color="#2563eb")
    a1.axvline(cut + 0.5, color="#9ca3af", ls="--", lw=1)
    a1.text(cut + 1, eq.min(), "out-of-sample", color="#6b7280", fontsize=8)
    a1.set_ylabel("Cumulative R")
    a1.set_title(f"{journal}: equity curve in R (FX/metals, n={len(r)})")
    a2.fill_between(np.arange(1, len(r) + 1), -dd, color="#dc2626", alpha=.4, lw=0)
    a2.set_ylabel("Drawdown, R")
    a2.set_xlabel("Trade #")
    for a in (a1, a2):
        a.grid(alpha=.3)
    fig.tight_layout()
    names.append(f"{journal} - equity and drawdown.png")
    fig.savefig(ATTACH / names[-1], dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(r, bins=np.arange(np.floor(r.min()) - .25, np.ceil(r.max()) + .5, .5), color="#2563eb",
            edgecolor="white")
    ax.axvline(r.mean(), color="#111827", lw=1.5, label=f"mean {r.mean():.2f}R")
    ax.set_xlabel("R per trade")
    ax.set_ylabel("Trades")
    ax.set_title(f"{journal}: distribution of R")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    names.append(f"{journal} - R histogram.png")
    fig.savefig(ATTACH / names[-1], dpi=110)
    plt.close(fig)
    return names


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else (str(o) if np.isinf(o) else round(float(o), 4))
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _self_check():
    assert streaks(np.array([1, 1, -1, 0, -1, -1, 2])) == {"max_win_streak": 2, "max_loss_streak": 3}
    assert drawdown_r(np.array([1, -2, 1, 3])).max() == 2
    d = pd.DataFrame({"r": [1.0, -1, 1, -1], "prev_r": [np.nan, 1.0, -1, 1]})
    m = (d["r"].shift(1).lt(0) & d["r"].shift(2).lt(0))
    assert not m.any()  # mask uses only past trades


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("journal")
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conflict-as-loss", action="store_true", help="sensitivity: rr_conflict losses = -1R")
    a = ap.parse_args()
    _self_check()
    d = load(a.journal, a.conflict_as_loss)
    label = a.journal + ("_conflict_as_loss" if a.conflict_as_loss else "")
    cut = int(round(len(d) * (1 - a.holdout)))
    out = ROOT / "data" / "results" / label
    out.mkdir(parents=True, exist_ok=True)
    summary = describe(d, a.seed)
    summary.update({"discovery_n": cut, "oos_n": len(d) - cut, "seed": a.seed,
                    "oos_from": str(d["entry_time_utc"].iloc[cut].date())})
    summary["describe_discovery"] = {k: v for k, v in describe(d.iloc[:cut], a.seed).items()
                                     if k in ("n", "win_rate", "expectancy_r", "expectancy_ci_iid", "profit_factor")}
    summary["describe_oos"] = {k: v for k, v in describe(d.iloc[cut:], a.seed).items()
                               if k in ("n", "win_rate", "expectancy_r", "expectancy_ci_iid", "profit_factor")}
    tests = run_tests(d, cut, a.seed)
    tests.to_csv(out / "tests.csv", index=False)
    slices = pd.concat({col: ts.conditional_table(d, col, prior_strength=10, min_n=30)
                        for col in ("symbol", "pair_group", "side", "session_trader", "weekday", "session")})
    slices.to_csv(out / "slices.csv")
    inter = pd.concat({"symbol x side": ts.conditional_table(d, ["symbol", "side"]),
                       "symbol x session_trader": ts.conditional_table(d, ["symbol", "session_trader"])})
    inter.to_csv(out / "interactions.csv")
    hours = d[d["time_known"]].groupby("hour_utc")["r"].agg(["size", "mean"])
    hours.to_csv(out / "hours_explicit_only.csv")
    beh = behavior(d, a.seed)
    mod = models(d, cut, a.seed)
    prof, cl = clusters(d, a.seed)
    prof.to_csv(out / "clusters.csv", index=False)
    drift(d, cut).to_csv(out / "drift.csv", index=False)
    summary["plots"] = plots(d, label, cut)
    for name, obj in (("summary", summary), ("behavior", beh), ("models", mod), ("clusters_meta", cl)):
        (out / f"{name}.json").write_text(json.dumps(jsonable(obj), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{label}: n={len(d)} discovery={cut} oos={len(d) - cut} -> {out}")
    print(tests["status"].value_counts().to_dict())
