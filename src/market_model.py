"""Market model (ADR-012 step 5, protocol ADR-013): P(up first / down first / none) + move quantiles.

Targets: barrier pairs (X up, Y down, in ATR) x horizon, one LightGBM multiclass model each (classes up/down/none,
long view: same-minute ties count as down). Logistic regression = interpretable baseline model.
Walk-forward on the 3 validation half-years: each fold's model learns on rows whose label + 1-day embargo ends
6 months before the fold, an isotonic calibrator (per class, renormalised) learns on those 6 months, then the fold
is predicted. The final TEST period is not touched here. Train rows are thinned to every 4th M15 bar (on the hour).
Uncertainty: ensemble of 5 members (4 thinning offsets x seeds) -> spread. Contributions: LightGBM TreeSHAP,
converted to percentage points of the calibrated probability by linearising softmax (approximate).
Usage: python src/market_model.py pilot   -> data/results/market_model/pilot/ (+ logs/market_model.log)
       python src/market_model.py all EURUSD,GBPUSD,XAUUSD,GER40 M15   -> data/results/market_model/all_M15/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labels import first_touch  # noqa: E402
from validation import (CLASSES, FOLDS, TEST_START, base_rw, base_uncond, brier, bss_ci, logloss,  # noqa: E402
                        usable_before, week_of)

TARGETS = [(x, y, h) for h in ("4h", "1d") for x, y in ((1, 1), (2, 1), (1, 2), (2, 2))]
QUANTS, RETS = [0.1, 0.25, 0.5, 0.75, 0.9], ["ret_4h", "ret_1d"]
CAL = pd.Timedelta(days=182)
LOG = ROOT / "logs" / "market_model.log"
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=500, colsample_bytree=0.5,
           subsample=0.7, subsample_freq=1, reg_lambda=1.0, n_jobs=12, verbose=-1)


def log(msg: str):
    line = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load(symbols: list[str], tf: str) -> tuple[pd.DataFrame, list[str]]:
    parts = []
    for i, s in enumerate(symbols):
        f = pd.read_parquet(ROOT / "data" / "features" / f"{s}_{tf}.parquet")
        lab = pd.read_parquet(ROOT / "data" / "labels" / f"{s}_{tf}.parquet")
        d = lab.merge(f, on=["time", "close_time"], how="inner")
        d["symbol"], d["sym_code"] = s, i
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    feats = [c for c in d.columns if c not in set(lab.columns) | {"symbol"}]
    d[feats] = d[feats].astype("float32")
    d = d.copy()
    d["week"] = week_of(d["close_time"])
    return d, feats


class Iso:
    """Per-class isotonic calibration, renormalised to sum 1."""

    def fit(self, p, y):
        self.m = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[:, k], (y == k).astype(float))
                  for k in range(3)]
        return self

    def predict(self, p):
        q = np.clip(np.stack([m.predict(p[:, k]) for k, m in enumerate(self.m)], axis=1), 1e-4, None)
        return q / q.sum(axis=1, keepdims=True)


def fit_lgb(X, y, seed=0):
    return lgb.LGBMClassifier(objective="multiclass", random_state=seed, **LGB).fit(X, y)


def fit_lr(X, y):
    # float64 + newton-cholesky: lbfgs on float32 took ~100x longer to converge
    return make_pipeline(FunctionTransformer(np.asarray, kw_args={"dtype": np.float64}), SimpleImputer(strategy="median"),
                         StandardScaler(), LogisticRegression(C=0.1, max_iter=300, solver="newton-cholesky")).fit(X, y)


def ycode(lab: pd.Series) -> np.ndarray:
    return lab.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


def thin(d: pd.DataFrame, offset: int = 0) -> pd.Series:
    return d["close_time"].dt.minute == 15 * offset


def bases(d, lab, ok, start, x, y, h):
    """Per-row baseline probabilities A (unconditional, per symbol) and B (random walk)."""
    pa, pb = np.zeros((len(d), 3)), np.zeros((len(d), 3))
    for s in d["symbol"].unique():
        m = (d["symbol"] == s).to_numpy()
        fa = base_uncond(lab[ok & usable_before(d["close_time"], start, h) & m])
        pa[m], pb[m] = fa, base_rw(x, y, fa[2])
    return pa, pb


def walk_forward(d, feats):
    rows = []
    for x, y, h in TARGETS:
        lab = first_touch(d, x, y, h, "long")
        ok = lab.notna()
        yy = ycode(lab.fillna("none"))
        for k, (a, b) in enumerate(FOLDS):
            t0 = time.time()
            tr = ok & usable_before(d["close_time"], a - CAL, h) & thin(d)
            ca = ok & (d["close_time"] >= a - CAL) & usable_before(d["close_time"], a, h)
            te = (ok & (d["close_time"] >= a) & (d["close_time"] < b) & usable_before(d["close_time"], b, h)).to_numpy()
            X = d[feats]
            g, lr = fit_lgb(X[tr], yy[tr]), fit_lr(X[tr], yy[tr])
            pg = Iso().fit(g.predict_proba(X[ca]), yy[ca]).predict(g.predict_proba(X[te]))
            pl = Iso().fit(lr.predict_proba(X[ca]), yy[ca]).predict(lr.predict_proba(X[te]))
            pa, pb = bases(d, lab, ok, a, x, y, h)
            out = d.loc[te, ["close_time", "symbol", "week", "h1_regime"]].copy()
            out["x"], out["y"], out["h"], out["fold"] = x, y, h, k
            out["yc"] = yy[te]
            for name, p in (("gbm", pg), ("lr", pl), ("A", pa[te]), ("B", pb[te])):
                out[[f"{name}_{c}" for c in CLASSES]] = p
            rows.append(out)
            if k == len(FOLDS) - 1:
                contrib = g.booster_.predict(X[te], pred_contrib=True)[:, :len(feats)]  # class "up" raw-score SHAP
                imp = pd.Series(np.abs(contrib).mean(axis=0), feats).sort_values(ascending=False)
                imp.to_csv(OUTD / f"shap_up_{x}_{y}_{h}.csv", header=["mean_abs_shap"])
            log(f"wf {x}/{y} {h} fold {k}: train {int(tr.sum())} cal {int(ca.sum())} val {int(te.sum())}, {time.time() - t0:.0f}s")
    return pd.concat(rows, ignore_index=True)


def scores(v: pd.DataFrame) -> pd.DataFrame:
    """Per-row Brier for each model/base; 'best' = stronger base per symbol x pair x horizon (lower mean Brier)."""
    ys = pd.Series(np.array(CLASSES)[v["yc"]])
    for name in ("gbm", "lr", "A", "B"):
        p = v[[f"{name}_{c}" for c in CLASSES]].to_numpy()
        v[f"br_{name}"], v[f"ll_{name}"] = brier(p, ys), logloss(p, ys)
    m = v.groupby(["symbol", "x", "y", "h"])[["br_A", "br_B"]].transform("mean")
    v["br_base"] = np.where(m["br_A"] <= m["br_B"], v["br_A"], v["br_B"])
    v["ll_base"] = np.where(m["br_A"] <= m["br_B"], v["ll_A"], v["ll_B"])
    return v


def table(v: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, g in v.groupby(by):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for name in ("gbm", "lr"):
            bss, lo, hi = bss_ci(g[f"br_{name}"].to_numpy(), g["br_base"].to_numpy(), g["week"].to_numpy())
            r |= {f"bss_{name}": bss, f"lo_{name}": lo, f"hi_{name}": hi}
        r |= {"n": len(g), "brier_base": g["br_base"].mean(), "brier_gbm": g["br_gbm"].mean(),
              "ll_skill_gbm": 1 - g["ll_gbm"].mean() / g["ll_base"].mean()}
        out.append(r)
    return pd.DataFrame(out)


def competence(v: pd.DataFrame) -> pd.DataFrame:
    """ADR-013: cell = symbol x regime x horizon; knows = BSS > 0 in each fold and lower 95% CI > 0 (validation only)."""
    t = table(v, ["symbol", "h1_regime", "h"])
    f = table(v, ["symbol", "h1_regime", "h", "fold"]).pivot_table(index=["symbol", "h1_regime", "h"], columns="fold",
                                                                    values="bss_gbm")
    f.columns = [f"bss_fold{c}" for c in f.columns]
    t = t.merge(f.reset_index(), on=["symbol", "h1_regime", "h"])
    t["knows_on_validation"] = (t[[c for c in t if c.startswith("bss_fold")]] > 0).all(axis=1) & (t["lo_gbm"] > 0)
    return t


def direction(v: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Directional skill only: among rows where a barrier WAS hit, P(up first) = p_up / (p_up + p_down)
    vs the stronger base. Separates "which way" from "will it move at all" (time of day, volatility)."""
    w = v[v["yc"] < 2].copy()
    w["yup"] = (w["yc"] == 0).astype(float)
    for n in ("gbm", "lr", "A", "B"):
        w[f"d_{n}"] = (w[f"{n}_up"] / (w[f"{n}_up"] + w[f"{n}_down"]) - w["yup"]) ** 2
    m = w.groupby(["symbol", "x", "y", "h"])[["d_A", "d_B"]].transform("mean")
    w["d_base"] = np.where(m["d_A"] <= m["d_B"], w["d_A"], w["d_B"])
    out = []
    for key, g in w.groupby(by):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for n in ("gbm", "lr"):
            bss, lo, hi = bss_ci(g[f"d_{n}"].to_numpy(), g["d_base"].to_numpy(), g["week"].to_numpy())
            r |= {f"dir_bss_{n}": bss, f"lo_{n}": lo, f"hi_{n}": hi}
        r["n"] = len(g)
        if "fold" not in by:
            folds = [1 - gf["d_gbm"].mean() / gf["d_base"].mean() for _, gf in g.groupby("fold")]
            r |= {f"dir_bss_fold{k}": f for k, f in enumerate(folds)}
            r["knows_direction"] = bool(min(folds) > 0 and r["lo_gbm"] > 0)
        out.append(r)
    return pd.DataFrame(out)


def touch(v: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """'Will any barrier be hit within the horizon' (binary Brier of P(none)) vs base A."""
    yn = (v["yc"] == 2).astype(float)
    g_ = ((v["gbm_none"] - yn) ** 2).to_numpy(); a_ = ((v["A_none"] - yn) ** 2).to_numpy()
    out = []
    for key, idx in v.groupby(by).groups.items():
        i = v.index.get_indexer(idx)
        bss, lo, hi = bss_ci(g_[i], a_[i], v["week"].to_numpy()[i])
        out.append(dict(zip(by, key if isinstance(key, tuple) else (key,))) | {"touch_bss": bss, "lo": lo, "hi": hi, "n": len(i)})
    return pd.DataFrame(out)


def reliability(v: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c in ("up", "down"):
        p, o = v[f"gbm_{c}"], (np.array(CLASSES)[v["yc"]] == c)
        bins = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
        g = pd.DataFrame({"p": p, "o": o, "bin": bins}).groupby("bin", observed=True)
        out.append(pd.DataFrame({"class": c, "pred": g["p"].mean(), "observed": g["o"].mean(), "n": g.size()}))
    return pd.concat(out).reset_index()


def loio(d, feats, symbols):
    """Leave-one-instrument-out: learn on the other symbol(s), predict this one on the validation period."""
    rows = []
    a0, b0 = FOLDS[0][0], FOLDS[-1][1]
    for x, y, h in TARGETS:
        lab = first_touch(d, x, y, h, "long"); ok = lab.notna(); yy = ycode(lab.fillna("none"))
        for s in symbols:
            me = (d["symbol"] == s)
            tr = ok & ~me & usable_before(d["close_time"], a0 - CAL, h) & thin(d)
            ca = ok & ~me & (d["close_time"] >= a0 - CAL) & usable_before(d["close_time"], a0, h)
            te = (ok & me & (d["close_time"] >= a0) & usable_before(d["close_time"], b0, h)).to_numpy()
            g = fit_lgb(d.loc[tr, feats], yy[tr])
            p = Iso().fit(g.predict_proba(d.loc[ca, feats]), yy[ca]).predict(g.predict_proba(d.loc[te, feats]))
            pa, pb = bases(d, lab, ok, a0, x, y, h)
            ys = pd.Series(np.array(CLASSES)[yy[te]])
            bA, bB, bg = brier(pa[te], ys), brier(pb[te], ys), brier(p, ys)
            base = bA if bA.mean() <= bB.mean() else bB
            bss, lo, hi = bss_ci(bg, base, d.loc[te, "week"].to_numpy())
            rows.append({"held_out": s, "x": x, "y": y, "h": h, "n": int(te.sum()), "bss": bss, "lo": lo, "hi": hi})
            log(f"loio {x}/{y} {h} held out {s}: BSS {bss:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return pd.DataFrame(rows)


def pinball(y, q, a):
    e = y - q
    return np.maximum(a * e, (a - 1) * e)


def quantiles(d, feats):
    rows = []
    for r in RETS:
        ok = d[r].notna()
        h = "4h" if r == "ret_4h" else "1d"
        for k, (a, b) in enumerate(FOLDS):
            tr = ok & usable_before(d["close_time"], a, h) & thin(d)
            te = (ok & (d["close_time"] >= a) & (d["close_time"] < b) & usable_before(d["close_time"], b, h)).to_numpy()
            yt = d.loc[te, r].to_numpy()
            pred = {}
            for q in QUANTS:
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, **(LGB | {"n_estimators": 200})).fit(d.loc[tr, feats], d.loc[tr, r])
                pred[q] = m.predict(d.loc[te, feats])
                base = np.zeros(te.sum())
                for s in d["symbol"].unique():
                    ms = (d.loc[te, "symbol"] == s).to_numpy()
                    base[ms] = d.loc[tr & (d["symbol"] == s), r].quantile(q)
                for sym in d["symbol"].unique():
                    ms = (d.loc[te, "symbol"] == sym).to_numpy()
                    rows.append({"ret": r, "fold": k, "symbol": sym, "q": q, "n": int(ms.sum()),
                                 "pinball_model": pinball(yt[ms], pred[q][ms], q).mean(),
                                 "pinball_base": pinball(yt[ms], base[ms], q).mean()})
            inside = (yt >= pred[0.1]) & (yt <= pred[0.9])
            rows.append({"ret": r, "fold": k, "symbol": "all", "q": "cover_10_90", "n": len(yt), "pinball_model": inside.mean()})
            log(f"quantiles {r} fold {k}: 10-90 coverage {inside.mean():.3f}")
    return pd.DataFrame(rows)


def final(d, feats, n_members=5):
    """Ensemble per target for live use: learn before 2025-01-01 (purged), calibrate on 2025 H1. Test untouched."""
    cal0 = TEST_START - CAL
    models = {}
    for x, y, h in TARGETS:
        lab = first_touch(d, x, y, h, "long"); ok = lab.notna(); yy = ycode(lab.fillna("none"))
        ca = ok & (d["close_time"] >= cal0) & usable_before(d["close_time"], TEST_START, h)
        mem = []
        for m in range(n_members):
            tr = ok & usable_before(d["close_time"], cal0, h) & thin(d, m % 4)
            g = fit_lgb(d.loc[tr, feats], yy[tr], seed=m)
            mem.append((g, Iso().fit(g.predict_proba(d.loc[ca, feats]), yy[ca])))
        pa, _ = bases(d, lab, ok, TEST_START, x, y, h)
        models[(x, y, h)] = {"members": mem, "base_A": {s: pa[(d["symbol"] == s).to_numpy()][0].tolist() for s in d["symbol"].unique()}}
        log(f"final {x}/{y} {h}: {n_members} members")
    return models


def predict(models, feats, row: pd.DataFrame) -> dict:
    """Calibrated P(up/down/none) per target: ensemble mean, member range, contributions (pp) to P(up)."""
    out = {}
    X = row[feats]
    for key, m in models.items():
        ps, cons = [], []
        for g, iso in m["members"]:
            raw = g.predict_proba(X)
            p = iso.predict(raw)[0]
            phi = g.booster_.predict(X, pred_contrib=True)[0].reshape(3, len(feats) + 1)[:, :-1]
            psi = phi[0] - (raw[0][:, None] * phi).sum(axis=0)  # d log p_up = dz_up - sum_k p_k dz_k
            base_up = m["base_A"][row["symbol"].iat[0]][0]
            cons.append(psi / psi.sum() * (p[0] - base_up) * 100 if abs(psi.sum()) > 1e-9 else psi * 0)
            ps.append(p)
        ps = np.array(ps)
        c = pd.Series(np.mean(cons, axis=0), feats).sort_values(key=np.abs, ascending=False)
        out[f"{key[0]}/{key[1]} {key[2]}"] = {"p": dict(zip(CLASSES, ps.mean(axis=0).round(3))),
                                             "range_up": [round(ps[:, 0].min(), 3), round(ps[:, 0].max(), 3)],
                                             "base_up": round(m["base_A"][row["symbol"].iat[0]][0], 3),
                                             "top_pp": c.head(6).round(1).to_dict()}
    return out


def _self_check():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([2, 2, 1], 2000)
    y = np.array([rng.choice(3, p=q) for q in p])
    q = Iso().fit(p, y).predict(p)
    assert np.allclose(q.sum(axis=1), 1) and (q > 0).all()
    assert np.isclose(pinball(np.array([1.0]), np.array([0.0]), 0.9)[0], 0.9)


if __name__ == "__main__":
    _self_check()
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    symbols, tf = (["EURUSD", "XAUUSD"], "M15") if mode == "pilot" else (sys.argv[2].split(","), sys.argv[3])
    OUTD = ROOT / "data" / "results" / "market_model" / (mode if mode == "pilot" else f"{mode}_{tf}")
    OUTD.mkdir(parents=True, exist_ok=True)
    d, feats = load(symbols, tf)
    log(f"== {mode}: {symbols} {tf}, {len(d)} rows, {len(feats)} features")
    v = scores(walk_forward(d, feats))
    v.to_parquet(OUTD / "val_predictions.parquet", index=False)
    table(v, ["symbol", "h", "x", "y"]).to_csv(OUTD / "by_target.csv", index=False)
    table(v, ["symbol", "fold"]).to_csv(OUTD / "by_fold.csv", index=False)
    table(v, ["symbol", "h1_regime"]).to_csv(OUTD / "by_regime.csv", index=False)
    table(v, ["symbol"]).to_csv(OUTD / "by_symbol.csv", index=False)
    direction(v, ["symbol", "fold"]).to_csv(OUTD / "direction_by_fold.csv", index=False)
    direction(v, ["symbol"]).to_csv(OUTD / "direction_by_symbol.csv", index=False)
    touch(v, ["symbol", "h", "fold"]).to_csv(OUTD / "touch_by_fold.csv", index=False)
    competence(v).to_csv(OUTD / "competence_map.csv", index=False)
    direction(v, ["symbol", "h1_regime", "h"]).to_csv(OUTD / "competence_direction.csv", index=False)
    direction(v, ["symbol", "h", "x", "y"]).to_csv(OUTD / "direction_by_target.csv", index=False)
    touch(v, ["symbol", "h"]).to_csv(OUTD / "touch_by_horizon.csv", index=False)
    reliability(v).to_csv(OUTD / "reliability.csv", index=False)
    loio(d, feats, symbols).to_csv(OUTD / "loio.csv", index=False)
    quantiles(d, feats).to_csv(OUTD / "quantiles.csv", index=False)
    models = final(d, feats)
    joblib.dump({"models": models, "feats": feats, "symbols": symbols, "tf": tf}, OUTD / "final_models.joblib")
    ex = d[(d["symbol"] == "EURUSD") & (d["time"] == pd.Timestamp("2026-12-07 09:45", tz="UTC"))]
    if len(ex):
        (OUTD / "example_eurusd_2026-12-07.json").write_text(json.dumps(predict(models, feats, ex), indent=1, default=float), encoding="utf-8")
    log("done")
