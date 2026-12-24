"""Model v4: P(target before stop) from trade FEATURES, trained on all priced trades (step 6, ADR-011).

Usage:
  python src/model_v4.py validate   # compare v0 / v2 (per group) / v3 (pooled) / v4 LR / v4 GBM; fit + save final model
Library: predict(features_dict) -> P(win) with bootstrap CI and per-feature contributions (used by calc.py --features).
The no-edge prior is built in: logit(1/(1+rr)) is an input, so with uninformative features v4 = random walk.
Target: outcome == "win" (target hit before stop); E[R] then = p*rr - (1-p)*L - costs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tstats as ts  # noqa: E402
from model import KELLY_FRACTION, RISK_CAP_PCT, expit, logit  # noqa: E402

OUT = ROOT / "data" / "results" / "model_v4"
NUM = ["logit_p0", "trend_m15", "trend_h1", "ext_ema50_h1", "dist_ema20_m15", "atr_regime_h1", "compression_m15",
       "ret6_m15", "ret20_m15", "dist_day_ext_atr", "day_range_atr", "dist_prev_ext_atr", "asia_range_atr",
       "asia_pos", "min_to_rollover", "min_to_week_close", "stop_atr", "stop_atr_m15", "rr", "target_atr",
       "spread_stop"]
CAT = ["side_long", "with_trend_h1", "pullback", "sweep", "above_prev_high", "below_prev_low", "session_clock",
       "overlap_ldn_ny", "weekday"]  # the rule (entry type) is NOT an input: a screenshot trade has no rule id
PSEUDO = 20  # pseudo-trades of the no-edge prior for v2/v3 shifts (as ADR-007)
N_BOOT = 100


def prep(d: pd.DataFrame) -> pd.DataFrame:
    x = d.rename(columns={c: c[2:] for c in d.columns if c.startswith("f_")}).copy()
    x["logit_p0"] = logit(1 / (1 + x["rr"]))
    for c in CAT:
        x[c] = x[c].astype(str)
    return x


def load() -> pd.DataFrame:
    u = pd.read_parquet(ROOT / "data" / "unified" / "trades.parquet")
    b = prep(u[u["source_type"] == "backtest"])
    b["y"] = (b["outcome"] == "win").astype(int)
    return b.reset_index(drop=True)


def lr_pipe():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    ct = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                                  StandardScaler()), NUM),
                            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])
    return make_pipeline(ct, LogisticRegression(C=0.1, max_iter=2000))


def gbm_fit(x, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = x[NUM + CAT].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, categorical_features="from_dtype",
                                       random_state=42).fit(X, y)
    cats = {c: X[c].cat.categories for c in CAT}

    def pred(z):
        Z = z[NUM + CAT].copy()
        for c in CAT:
            Z[c] = pd.Categorical(Z[c].where(Z[c].isin(cats[c])), categories=cats[c])
        return m.predict_proba(Z)[:, 1]
    return pred


def shift_fit(x, by: str | None):
    """v2 (by=group) / v3 (by=None): logit shift so a group's mean prediction = its shrunk win rate."""
    p0 = expit(x["logit_p0"])
    g = x.groupby(by) if by else [(None, x)]
    out = {}
    for k, d in g:
        mp0 = float(expit(d["logit_p0"]).mean())
        rate = (d["y"].sum() + PSEUDO * mp0) / (len(d) + PSEUDO)
        out[k] = float(logit(rate) - logit(mp0))
    del p0
    return out


def shift_pred(x, shifts, by):
    s = x[by].map(shifts).fillna(0.0) if by else shifts[None]  # unseen group -> no shift = v0
    return expit(x["logit_p0"] + s)


def scores(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"brier": float(ts.brier(y, p)), "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "mean_pred": float(p.mean()), "win_rate": float(np.mean(y)), "n": int(len(y))}


def all_models(tr, te) -> dict:
    lr = lr_pipe().fit(tr[NUM + CAT], tr["y"])
    gb = gbm_fit(tr, tr["y"])
    return {"v0_no_edge": expit(te["logit_p0"]),
            "v2_per_group": shift_pred(te, shift_fit(tr, "group"), "group"),
            "v3_pooled": shift_pred(te, shift_fit(tr, None), None),
            "v4_lr": lr.predict_proba(te[NUM + CAT])[:, 1],
            "v4_gbm": gb(te)}


def validate():
    b = load()
    res = {"time": {}, "logo": {}}
    tr = b[b["split"] == "train"]
    preds = {}
    for part in ("validation", "test"):  # the test part is scored once here (ADR-011)
        te = b[b["split"] == part]
        P = all_models(tr, te)
        res["time"][part] = {k: scores(te["y"], v) for k, v in P.items()}
        preds[part] = (te, P)
    for g in sorted(b["group"].unique()):  # leave one rule out, all periods
        tr_g, te_g = b[b["group"] != g], b[b["group"] == g]
        P = all_models(tr_g, te_g)
        res["logo"][g] = {k: scores(te_g["y"], v) for k, v in P.items()}
    v, g = res["time"]["validation"], "v4_gbm"
    res["chosen"] = g if v[g]["brier"] < v["v4_lr"]["brier"] - 0.001 else "v4_lr"  # rule fixed in ADR-011
    te, P = preds["test"]
    rel = ts.reliability_table(te["y"].to_numpy(), np.asarray(P[res["chosen"]]), n_bins=10)
    return res, rel, b


def fit_final(b: pd.DataFrame, seed: int = 42) -> dict:
    """LR on all priced trades + N_BOOT bootstrap refits (for the CI of a single prediction)."""
    rng = np.random.default_rng(seed)
    X, y = b[NUM + CAT], b["y"]
    main = lr_pipe().fit(X, y)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(b), len(b))
        boots.append(lr_pipe().fit(X.iloc[i], y.iloc[i]))
    loss = b.loc[b["y"] == 0, "r_gross"]
    ref = {c: float(b[c].median()) for c in NUM} | {c: b[c].mode().iat[0] for c in CAT}
    sh = shift_fit(b, None)[None]  # v3: one shift for all priced trades (the conservative partner of v4)
    sh_boot = [shift_fit(b.iloc[rng.integers(0, len(b), len(b))], None)[None] for _ in range(N_BOOT)]
    return {"main": main, "boots": boots, "avg_loss_r": float(-loss.mean()), "ref": ref, "n": int(len(b)),
            "v3_shift": sh, "v3_shift_boot": sh_boot,
            "period": [str(b["entry_time_utc"].min().date()), str(b["entry_time_utc"].max().date())]}


def load_final() -> dict:
    return joblib.load(OUT / "v4_lr.joblib")


def predict(feat: dict, cost_r: float = 0.0, M: dict | None = None) -> dict:
    """P(win), E[R] (with CI) and risk for one trade's features (chart_to_data.py output)."""
    M = M or load_final()
    if feat.get("rr") is None or not np.isfinite(feat["rr"]) or feat["rr"] <= 0:
        raise ValueError("features need rr > 0: entry, stop and target must be known")
    x = prep(pd.DataFrame([{**{c: np.nan for c in NUM + CAT}, **feat}]))
    p = float(M["main"].predict_proba(x[NUM + CAT])[0, 1])
    pb = np.array([m_.predict_proba(x[NUM + CAT])[0, 1] for m_ in M["boots"]])
    rr, L = float(feat["rr"]), M["avg_loss_r"]
    er = lambda q: q * rr - (1 - q) * L - cost_r  # noqa: E731
    p10 = float(np.quantile(pb, 0.10))
    num, den = er(p10), (rr - cost_r) * (L + cost_r)
    risk = float(np.clip(KELLY_FRACTION * num / den * 100, 0, RISK_CAP_PCT)) if num > 0 and den > 0 else 0.0
    contrib = {}
    for c in NUM + CAT:  # noqa: B007  # p(x) - p(x with this feature at its reference value), in percentage points
        if c in ("logit_p0", "rr") or pd.isna(x[c].iat[0]) or x[c].iat[0] == "nan":
            continue
        z = x.copy()
        z[c] = M["ref"][c]
        contrib[c] = 100 * (p - float(M["main"].predict_proba(z[NUM + CAT])[0, 1]))
    ci = tuple(np.quantile(pb, [0.025, 0.975]))
    lp0 = float(x["logit_p0"].iat[0])
    p3, p3b = float(expit(lp0 + M["v3_shift"])), expit(lp0 + np.array(M["v3_shift_boot"]))
    v3 = {"p_win": p3, "p_win_ci": tuple(np.quantile(p3b, [0.025, 0.975])), "expected_r": er(p3)}
    # ADR-011: v4 did not transfer to an unseen entry type (leave-one-rule-out) -> the decision uses the worse of v4/v3
    use = "v4" if er(p) <= er(p3) else "v3"
    return {"model_version": "v4", "decision_model": use, "v3": v3, "n": M["n"], "p_win": p, "p_win_ci": ci, "p0_no_edge": 1 / (1 + rr), "rr": rr,
            "avg_loss_r": L, "cost_r": cost_r, "expected_r": er(p), "expected_r_ci": (er(ci[0]), er(ci[1])),
            "risk_pct": risk, "contrib_pp": dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))}


if __name__ == "__main__":
    if sys.argv[1:] != ["validate"]:
        raise SystemExit(__doc__)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, rel, b = validate()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    rel.to_csv(OUT / "reliability_test.csv", index=False)
    M = fit_final(b)
    joblib.dump(M, OUT / "v4_lr.joblib", compress=3)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=1)
    ax.errorbar(rel["p_pred"], rel["freq"], yerr=[(rel["freq"] - rel["ci_low"]).clip(lower=0), (rel["ci_high"] - rel["freq"]).clip(lower=0)],
                fmt="o", color="#2563eb", capsize=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=f"Predicted P(win), {res['chosen']}", ylabel="Observed win frequency",
           title=f"Reliability on the final test (n={int(rel['n'].sum())})")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "attachments" / "model v4 reliability.png", dpi=110)
    for part, r in res["time"].items():
        print(f"\n== time split, {part}")
        print(pd.DataFrame(r).T.round(4).to_string())
    print("\n== leave-one-rule-out, Brier")
    print(pd.DataFrame({g: {k: v["brier"] for k, v in r.items()} for g, r in res["logo"].items()}).T.round(4).to_string())
    print("\nchosen:", res["chosen"])
    print(rel.round(3).to_string())
