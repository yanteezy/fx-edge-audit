"""Phase 2: does market context shift first-touch probabilities enough to pay for costs? (no ML)

Every closed H1 bar of EURUSD, GBPUSD, XAUUSD, GER40 (labels from M1, `labels.py`; features `market_features.py`).
Trade at the bar's close, long and short, stop S ATR / target T ATR: (S, T) in COMBOS, horizon 1 day.
  R = T/S if target first, -1 if stop first (same minute -> stop), else time exit clip(side*ret_1d/S, -1, T/S);
  minus round-trip cost (backtest.COST, above the demo p95 spread) and overnight swap from specs.json.
Contexts = 13 features of section 5 of the plan, 5 quantile bins (edges from TRAIN only), singles and pairs.
Periods (ADR-013): TRAIN = label window + 1-day embargo ends before 2024-01-01; VAL = 2024-01-01 .. 2025-07-01
(label must end before the test). TEST (from 2025-07-01) is never loaded here.
Stats per cell: mean R and P(win) with SE clustered by NY week (labels overlap; all symbols of one week = 1 cluster).
Pre-registered rule (written before the first run): a context has an edge if
  train: E[R]net > 0, BH-FDR q = 0.10 over ALL train tests, n >= 300, weeks >= 50;
  val:   E[R]net > 0, Holm-adjusted one-sided p < 0.05 over the train survivors;
  stability: E[R]net > 0 in >= 60% of years (>= 30 rows) and on >= 2 instruments (>= 100 rows).
Usage: run.bat src/context_tables.py  -> data/results/market_context/*.csv, a row in experiments.csv
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import COST  # noqa: E402
from labels import col  # noqa: E402
from validation import EMBARGO, SYMBOLS, TEST_START, TRAIN_END, week_of  # noqa: E402

OUT = ROOT / "data" / "results" / "market_context"
H = 1440  # horizon, minutes
COMBOS = [(1, 1), (1, 1.5), (1, 2), (2, 2), (2, 3)]  # (stop, target) in ATR of H1
FEATURES = {  # name -> plain-language meaning (section 5 of the plan)
    "d1_pos_range20": "де ціна в діапазоні останніх 20 днів (0 = на мінімумі, 1 = на максимумі)",
    "d1_pos_range100": "де ціна в діапазоні останніх 100 днів",
    "h4_pos_range20": "де ціна в діапазоні останніх ~3 днів (20 свічок H4)",
    "d1_streak": "скільки днів поспіль в один бік (+ ріст, − падіння)",
    "d1_ret3_atr": "рух за 3 дні в денних ATR",
    "h1_ret24_atr": "рух за 24 години в ATR H1",
    "d1_slope_ema50": "нахил денного тренду (EMA50)",
    "h4_structure": "структура H4 (+1 вищі максимуми й мінімуми, −1 нижчі)",
    "d1_atr_rank500": "волатильність: перцентиль денного ATR",
    "h1_atr_ratio_5_50": "стиск (<1) чи розширення (>1) волатильності H1",
    "asia_pos": "де ціна відносно азійського діапазону (0 = низ, 1 = верх)",
    "session": "сесія (0 Азія, 1 Лондон, 2 перетин Лондон+NY, 3 NY, 4 пізня)",
    "weekday": "день тижня (0 = понеділок)",
}
DISCRETE = {"h4_structure", "session", "weekday"}


def outcomes(lab: pd.DataFrame, f: pd.DataFrame, specs: dict, symbol: str) -> pd.DataFrame:
    """R after costs and win flag for every (side, stop, target)."""
    sp, a = specs[symbol], lab["atr"].to_numpy()
    out = {}
    for s, t in COMBOS:
        for side in ("long", "short"):
            tw = lab[col("up" if side == "long" else "dn", t)].fillna(np.inf).to_numpy()
            tl = lab[col("dn" if side == "long" else "up", s)].fillna(np.inf).to_numpy()
            tw, tl = np.where(tw <= H, tw, np.inf), np.where(tl <= H, tl, np.inf)
            win, loss = tw < tl, tl <= tw  # tie -> stop (conservative)
            loss &= tl < np.inf
            sgn = 1 if side == "long" else -1
            r_time = np.clip(sgn * lab["ret_1d"].to_numpy() / s, -1, t / s)
            r = np.where(win, t / s, np.where(loss, -1.0, r_time))
            exit_min = np.minimum(np.minimum(tw, tl), H)
            # shortcut: today's swap for all history and one rollover at most (horizon 1 day); upgrade if horizon > 1d
            swap = sp[f"swap_{side}"] * (sp["point"] if sp["swap_mode"] == 1 else 1 / sp["contract_size"])
            roll = exit_min >= f["min_to_rollover"].to_numpy()
            triple = (lab["close_time"] + pd.to_timedelta(f["min_to_rollover"], "m")).dt.tz_convert(
                "America/New_York").dt.day_of_week.to_numpy() == (sp["swap_rollover3days"] - 1) % 7
            k = f"{side}_{s:g}_{t:g}"
            out[f"R_{k}_gross"], out[f"W_{k}_gross"] = r.astype("float32"), win.astype("float32")
            r = r - COST[symbol] / (s * a) + roll * swap * np.where(triple, 3, 1) / (s * a)
            out[f"R_{k}"], out[f"W_{k}"] = r.astype("float32"), win.astype("float32")
    return pd.DataFrame(out, index=lab.index)


def load_all(specs: dict) -> pd.DataFrame:
    parts = []
    for s in SYMBOLS:
        lab = pd.read_parquet(ROOT / "data" / "labels" / f"{s}_H1.parquet")
        lab = lab[lab["close_time"] + pd.Timedelta(minutes=H) < TEST_START]  # test never loaded
        f = pd.read_parquet(ROOT / "data" / "features" / f"{s}_H1.parquet",
                            columns=["time", "min_to_rollover", "min_to_week_close", *FEATURES])
        d = lab.merge(f, on="time", how="inner").dropna(subset=["ret_1d"])
        d = d[d["min_to_week_close"] >= H].reset_index(drop=True)  # the 1-day horizon must end before the weekly close
        d = pd.concat([d, outcomes(d, d, specs, s)], axis=1)
        d["symbol"], d["year"], d["week"] = s, d["close_time"].dt.year, week_of(d["close_time"])
        tr = d["close_time"] + pd.Timedelta(minutes=H) + EMBARGO <= TRAIN_END
        d["period"] = np.where(tr, "train", np.where(d["close_time"] >= TRAIN_END, "val", "gap"))
        parts.append(d[d["period"] != "gap"])
    d = pd.concat(parts, ignore_index=True)
    assert d["close_time"].max() + pd.Timedelta(minutes=H) < TEST_START
    return d


def bin_codes(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Integer bin per feature (edges from train only, NaN -> -1) and a readable label per bin."""
    codes, labels = {}, {}
    tr = d["period"] == "train"
    for name in FEATURES:
        x = d[name]
        if name in DISCRETE:
            c = x.fillna(-1).astype(int)
            labels[name] = {int(v): f"{v:g}" for v in c.unique()}
        elif name == "d1_streak":
            c = x.clip(-3, 3).replace({0: 1}).map({-3: 0, -2: 1, -1: 2, 1: 2, 2: 3, 3: 4}).fillna(-1).astype(int)
            labels[name] = {0: "≤−3", 1: "−2", 2: "±1", 3: "+2", 4: "≥+3", -1: "нема"}
        else:
            edges = np.unique(np.nanquantile(x[tr], [0, .2, .4, .6, .8, 1]))
            edges[0], edges[-1] = -np.inf, np.inf
            c = pd.Series(pd.cut(x, edges, labels=False), index=d.index).fillna(-1).astype(int)
            lab = {i: f"q{i + 1} ({edges[i]:.2f}…{edges[i + 1]:.2f})".replace("-inf", "−∞").replace("inf", "∞")
                   for i in range(len(edges) - 1)}
            labels[name] = {**lab, -1: "нема"}
        codes[name] = c
    return pd.DataFrame(codes), labels


def cell_stats(d: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """Mean and week-clustered SE of each column per cell (keys = code columns)."""
    g = d.groupby([*keys, "week"], sort=False)
    s, n = g[cols].sum(), g.size().rename("n")
    cell = keys if len(keys) > 1 else keys[0]
    N = n.groupby(level=cell).sum()
    G = n.groupby(level=cell).size()
    S = s.groupby(level=cell).sum()
    m = S.div(N, axis=0)
    s2 = (s ** 2).groupby(level=cell).sum()
    sn = s.mul(n, axis=0).groupby(level=cell).sum()
    n2 = (n ** 2).groupby(level=cell).sum()
    ss = s2 - 2 * m * sn + (m ** 2).mul(n2, axis=0)  # sum over weeks of (S_w - n_w * mean)^2
    se = np.sqrt(ss.clip(lower=0).mul(G / (G - 1).clip(lower=1), axis=0)).div(N, axis=0)
    out = pd.concat({"mean": m, "se": se}, axis=1)
    out[("n", "")], out[("weeks", "")] = N, G
    return out


def table(d: pd.DataFrame, codes: pd.DataFrame, base: pd.DataFrame, rcols: list[str]) -> pd.DataFrame:
    """All single and pair contexts x outcomes for one period: long format."""
    wcols = [c.replace("R_", "W_") for c in rcols]
    rows = []
    groups = [[f] for f in FEATURES] + [list(p) for p in itertools.combinations(FEATURES, 2)]
    dd = pd.concat([d[["week", "symbol", *rcols, *wcols]], codes], axis=1)
    sym_n = {}
    for keys in groups:
        st = cell_stats(dd, keys, rcols + wcols)
        cnt = dd.groupby([*keys, "symbol"]).size().unstack(fill_value=0)  # symbol mix of each cell
        mix = cnt.div(cnt.sum(axis=1), axis=0)
        for rc, wc in zip(rcols, wcols):
            b_r = mix @ base.loc[mix.columns, rc]
            b_w = mix @ base.loc[mix.columns, wc]
            idx = st.index if len(keys) > 1 else pd.MultiIndex.from_arrays([st.index])
            df = pd.DataFrame({"context": " × ".join(keys), "outcome": rc[2:],
                               "bins": [tuple(int(v) for v in (i if isinstance(i, tuple) else (i,))) for i in idx],
                               "n": st[("n", "")].to_numpy(), "weeks": st[("weeks", "")].to_numpy(),
                               "er": st[("mean", rc)].to_numpy(), "er_se": st[("se", rc)].to_numpy(),
                               "pwin": st[("mean", wc)].to_numpy(), "pwin_se": st[("se", wc)].to_numpy(),
                               "er_base": b_r.reindex(st.index).to_numpy(), "pwin_base": b_w.reindex(st.index).to_numpy()})
            rows.append(df)
    t = pd.concat(rows, ignore_index=True)
    t = t[t["bins"].map(lambda b: -1 not in b)]  # "no value" bins are not contexts
    t["z"] = t["er"] / t["er_se"].replace(0, np.nan)
    t["p_one"] = norm.sf(t["z"])
    return t


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p (NaN kept)."""
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    o = np.argsort(q)
    adj = q[o] * len(q) / np.arange(1, len(q) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    r = np.empty_like(q); r[o] = np.minimum(adj, 1)
    out[ok] = r
    return out


def holm(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    r = np.empty_like(p); r[o] = np.minimum(adj, 1)
    return r


def stability(d: pd.DataFrame, codes: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    """Share of years and number of instruments with E[R]net > 0 (train + val), for candidate contexts."""
    res = []
    for _, c in cand.iterrows():
        keys = c["context"].split(" × ")
        m = np.logical_and.reduce([codes[k].to_numpy() == b for k, b in zip(keys, c["bins"])])
        x = d.loc[m, ["year", "symbol", "R_" + c["outcome"]]]
        y = x.groupby("year")["R_" + c["outcome"]].agg(["mean", "size"])
        y = y[y["size"] >= 30]
        s = x.groupby("symbol")["R_" + c["outcome"]].agg(["mean", "size"])
        s = s[s["size"] >= 100]
        res.append({"years_pos": int((y["mean"] > 0).sum()), "years": len(y),
                    "symbols_pos": int((s["mean"] > 0).sum()), "symbols": len(s),
                    "by_symbol": json.dumps({k: round(float(v), 3) for k, v in s["mean"].items()})})
    return pd.DataFrame(res, index=cand.index)


def _self_check():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"a": rng.integers(0, 2, 4000), "week": np.arange(4000), "R_x": rng.normal(0.1, 1, 4000)})
    st = cell_stats(d, ["a"], ["R_x"])
    for k in (0, 1):  # one row per cluster -> clustered SE == iid SE (with G/(G-1))
        v = d.loc[d["a"] == k, "R_x"]
        assert abs(st.loc[k, ("se", "R_x")] - v.std(ddof=1) / np.sqrt(len(v))) < 1e-9
        assert abs(st.loc[k, ("mean", "R_x")] - v.mean()) < 1e-12
    assert np.allclose(bh(np.array([0.01, 0.04, 0.03, 0.2])), [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    lab = pd.DataFrame({"atr": [1.0] * 3, "ret_1d": [0.3, 0.3, 0.3], "close_time": pd.Timestamp("2021-01-04 10:00", tz="UTC"),
                        col("up", 1): [10, 50, np.nan], col("dn", 1): [50, 10, np.nan], "min_to_rollover": [9999.0] * 3})
    for k in ("up", "dn"):
        for lv in (1.5, 2, 3):
            lab[col(k, lv)] = np.nan
    sp = {"EURUSD": {"swap_long": 0, "swap_short": 0, "point": 1, "swap_mode": 1, "swap_rollover3days": 3, "contract_size": 1}}
    o = outcomes(lab, lab, sp, "EURUSD")
    c = COST["EURUSD"]
    assert np.allclose(o["R_long_1_1"], [1 - c, -1 - c, 0.3 - c]) and np.allclose(o["R_short_1_1"], [-1 - c, 1 - c, -0.3 - c])
    assert o["W_long_1_1"].tolist() == [1, 0, 0] and np.allclose(o["R_long_2_3"], [0.15 - c / 2] * 3)
    print("self-check ok", flush=True)


if __name__ == "__main__":
    _self_check()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    specs = json.loads((ROOT / "data" / "prices" / "specs.json").read_text(encoding="utf-8"))["symbols"]
    d = load_all(specs)
    rcols = [c for c in d if c.startswith("R_")]  # net and gross (before costs) outcomes
    wcols = [c.replace("R_", "W_") for c in rcols]
    # sanity: a long that hits target first is a win, long and short with the same stop/target can't both win
    assert not (d["W_long_1_1"].astype(bool) & d["W_short_1_1"].astype(bool)).any()
    assert (d.loc[d["W_long_1_2"] == 1, "R_long_1_2"] <= 2).all()
    codes, labels = bin_codes(d)
    tr, va = (d["period"] == "train").to_numpy(), (d["period"] == "val").to_numpy()
    print(f"rows train {tr.sum()} val {va.sum()}", flush=True)

    base_tr = d[tr].groupby("symbol")[rcols + wcols].mean()
    base_va = d[va].groupby("symbol")[rcols + wcols].mean()
    uncond = pd.concat({"train": cell_stats(d[tr].assign(all=0), ["all"], rcols + wcols).iloc[0],
                        "val": cell_stats(d[va].assign(all=0), ["all"], rcols + wcols).iloc[0]}, axis=1)
    uncond.to_csv(OUT / "unconditional.csv")
    base_tr.T.to_csv(OUT / "unconditional_by_symbol_train.csv")

    T = table(d[tr], codes[tr], base_tr, rcols)
    T = T[(T["n"] >= 300) & (T["weeks"] >= 50)].copy()
    net = ~T["outcome"].str.endswith("_gross")
    T.loc[net, "q_bh"] = bh(T.loc[net, "p_one"].to_numpy())  # the rule counts net tests only
    V = table(d[va], codes[va], base_va, rcols)
    M = T.merge(V, on=["context", "outcome", "bins"], suffixes=("", "_val"), how="left")
    M["bin_labels"] = [" × ".join(f"{k}={labels[k][b]}" for k, b in zip(c.split(" × "), bins))
                       for c, bins in zip(M["context"], M["bins"])]
    G = M[M["outcome"].str.endswith("_gross")].copy()
    M = M[~M["outcome"].str.endswith("_gross")].copy()
    surv = M[(M["q_bh"] < 0.10) & (M["er"] > 0)].copy()
    surv["p_holm_val"] = holm(surv["p_one_val"].fillna(1).to_numpy()) if len(surv) else []
    if len(surv):
        surv = surv.join(stability(d, codes, surv))
        surv["edge"] = (surv["er_val"] > 0) & (surv["p_holm_val"] < 0.05) & \
            (surv["years_pos"] >= 0.6 * surv["years"]) & (surv["symbols_pos"] >= 2)
    M.to_parquet(OUT / "cells.parquet", index=False)
    surv.to_csv(OUT / "train_survivors.csv", index=False)

    # how much do contexts move P(win) at all? robust shifts = same sign and |z| > 3 in train AND val
    for p in ("", "_val"):
        M["dp" + p] = M["pwin" + p] - M["pwin_base" + p]
        M["dp_z" + p] = M["dp" + p] / M["pwin_se" + p]
    rob = M[(np.sign(M["dp"]) == np.sign(M["dp_val"])) & (M["dp_z"].abs() > 3) & (M["dp_z_val"].abs() > 3)]
    rob.sort_values("dp_val", key=abs, ascending=False).to_csv(OUT / "robust_pwin_shifts.csv", index=False)
    # best contexts chosen on train: what happened to them on validation (shrinkage)
    top = M.sort_values("z", ascending=False).head(50)
    top.to_csv(OUT / "top50_train_by_z.csv", index=False)
    # before costs: does context move E[R] at all? best 50 on train by z, then the same cells on validation
    G["q_bh"] = bh(G["p_one"].to_numpy())
    gtop = G.sort_values("z", ascending=False).head(50)
    gtop.to_csv(OUT / "top50_train_by_z_gross.csv", index=False)
    G.to_parquet(OUT / "cells_gross.parquet", index=False)

    n_tests = len(M)
    n_edge = int(surv["edge"].sum()) if len(surv) else 0
    summary = (f"tests {n_tests}, train BH survivors {len(surv)}, edge {n_edge}; "
               f"top50 train mean E[R] {top['er'].mean():+.3f} -> val {top['er_val'].mean():+.3f}; "
               f"gross: BH<0.1 on train {int((G['q_bh'] < 0.1).sum())}, top50 {gtop['er'].mean():+.3f} -> val {gtop['er_val'].mean():+.3f}; "
               f"robust P(win) shifts {len(rob)}, max |dP| val {rob['dp_val'].abs().max() if len(rob) else 0:.3f}")
    print(summary, flush=True)
    exp = ROOT / "experiments.csv"
    row = pd.DataFrame([{"utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "phase": "2",
                         "script": "src/context_tables.py", "note": "run 2: bars whose 1-day horizon crosses the weekly close dropped; gross added", "data": "H1 4 symbols, train<2024 / val 2024-01..2025-06",
                         "n_tests": n_tests, "test_period_used": False, "result": summary,
                         "seconds": round(time.time() - t0)}])
    (pd.concat([pd.read_csv(exp), row]) if exp.exists() else row).to_csv(exp, index=False)  # columns may grow
