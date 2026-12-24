"""Step 5: search feature patterns on all priced trades, protocol ADR-010 (fixed before the run).

Usage: python src/patterns.py
Reads data/unified/trades.parquet (backtests = priced trades; journals only described). Writes
data/results/patterns/candidates.csv (every candidate, the stage where it stopped) and survivors.json.
Candidates come from the TRAIN part only; validation = BH-FDR family; final test is looked at once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "results" / "patterns"
NUM = ["trend_m15", "trend_h1", "ext_ema50_h1", "dist_ema20_m15", "atr_regime_h1", "compression_m15", "ret6_m15",
       "ret20_m15", "dist_day_ext_atr", "day_range_atr", "dist_prev_ext_atr", "asia_range_atr", "asia_pos",
       "min_to_rollover", "min_to_week_close", "stop_atr", "stop_atr_m15", "rr", "target_atr", "spread_stop"]
CAT = ["rule", "side_long", "with_trend_h1", "pullback", "sweep", "above_prev_high", "below_prev_low",
       "session_clock", "overlap_ldn_ny", "weekday"]
MIN_TRAIN, MIN_CELL, MIN_VAL, MIN_TEST, Q = 100, 30, 30, 30, 0.10


def load() -> pd.DataFrame:
    u = pd.read_parquet(ROOT / "data" / "unified" / "trades.parquet")
    u = u.rename(columns={c: c[2:] for c in u.columns if c.startswith("f_")})
    u["rule"] = u["group"]
    return u


# a condition is a tuple of (feature, op, value); op in "<=", ">", "=="; NaN never satisfies a comparison
def mask(d: pd.DataFrame, cond) -> pd.Series:
    m = pd.Series(True, index=d.index)
    for f, op, v in cond:
        x = d[f]
        m &= (x <= v) if op == "<=" else (x > v) if op == ">" else (x == v)
    return m.fillna(False).astype(bool)


def label(cond) -> str:
    return " & ".join(f"{f} {op} {v:.3g}" if isinstance(v, float) else f"{f} {op} {v}" for f, op, v in cond)


def single_conditions(train: pd.DataFrame) -> list:
    out = []
    for f in NUM:
        q1, q2 = train[f].quantile([1 / 3, 2 / 3])
        if pd.isna(q1) or q1 == q2:
            continue
        out += [((f, "<=", float(q1)),), ((f, ">", float(q1)), (f, "<=", float(q2))), ((f, ">", float(q2)),)]
    for f in CAT:
        out += [((f, "==", v.item() if hasattr(v, "item") else v),) for v in train[f].dropna().unique()
                if (train[f] == v).sum() >= MIN_TRAIN]
    return out


def tree_conditions(train: pd.DataFrame) -> list:
    from sklearn.tree import DecisionTreeRegressor
    X = pd.get_dummies(train[NUM + CAT].astype({c: "object" for c in CAT}), columns=CAT, dtype=float)
    t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=42).fit(X, train["r_net"])
    tr, names, out = t.tree_, X.columns, []

    def walk(node, path):
        if tr.children_left[node] == -1:
            out.append(tuple(path))
            return
        name, thr = names[tr.feature[node]], float(tr.threshold[node])
        for child, op in ((tr.children_left[node], "<="), (tr.children_right[node], ">")):
            if name in NUM:
                walk(child, path + [(name, op, thr)])
            else:  # one-hot "col_val": <= 0.5 means "not val" -> keep only the positive branch as a condition
                col = next(c for c in CAT if name.startswith(c + "_"))
                val = name[len(col) + 1:]
                try:  # dummies turn 1 / 1.0 into text: back to a plain number for == and json
                    val = int(float(val)) if float(val).is_integer() else float(val)
                except ValueError:
                    pass
                walk(child, path + ([(col, "==", val)] if op == ">" else []))
    walk(0, [])
    return [c for c in out if c]


def t_greater(x) -> float:
    return float(stats.ttest_1samp(x, 0, alternative="greater").pvalue) if len(x) > 2 else 1.0


def repeat_counts(d: pd.DataFrame, by: str) -> int:
    g = d.groupby(by)["r_net"].agg(["size", "mean"])
    return int(((g["size"] >= MIN_CELL) & (g["mean"] > 0)).sum())


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if not n:
        return p
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(adj, 1)
    return out


def evaluate(bt: pd.DataFrame, cands: list) -> pd.DataFrame:
    parts = {s: bt[bt["split"] == s] for s in ("train", "validation", "test")}
    rows, seen = [], set()
    for kind, cond in cands:
        key = label(cond)
        if key in seen:
            continue
        seen.add(key)
        tr = parts["train"][mask(parts["train"], cond)]
        r = {"kind": kind, "pattern": key, "cond": json.dumps(cond), "n_train": len(tr),
             "er_train": tr["r_net"].mean(), "wr_train": tr["win"].mean(), "p_train": t_greater(tr["r_net"]),
             "sym_pos": repeat_counts(tr, "symbol"), "rule_pos": repeat_counts(tr, "rule"),
             "one_rule": any(f == "rule" for f, _, _ in cond)}
        need_sym = 3 if r["one_rule"] else 2
        r["pass_train"] = bool(r["n_train"] >= MIN_TRAIN and r["er_train"] > 0 and r["p_train"] < 0.05
                               and r["sym_pos"] >= need_sym and (r["one_rule"] or r["rule_pos"] >= 2))
        rows.append(r)
    c = pd.DataFrame(rows)
    va = parts["validation"]
    c["n_val"] = c["er_val"] = c["p_val"] = np.nan
    for i in c.index[c["pass_train"]]:
        v = va[mask(va, json.loads(c.at[i, "cond"]))]
        c.loc[i, ["n_val", "er_val", "p_val"]] = [len(v), v["r_net"].mean(), t_greater(v["r_net"])]
    fam = c["pass_train"]
    c["p_val_fdr"] = np.nan
    c.loc[fam, "p_val_fdr"] = bh(c.loc[fam, "p_val"].fillna(1).to_numpy())
    c["pass_val"] = fam & (c["n_val"] >= MIN_VAL) & (c["p_val_fdr"] < Q) & (c["er_val"] > 0)
    te = parts["test"]
    c["n_test"] = c["er_test"] = c["wr_test"] = c["p_test"] = np.nan
    for i in c.index[c["pass_val"]]:  # the final test, looked at once
        t = te[mask(te, json.loads(c.at[i, "cond"]))]
        c.loc[i, ["n_test", "er_test", "wr_test", "p_test"]] = [len(t), t["r_net"].mean(), t["win"].mean(),
                                                                 t_greater(t["r_net"])]
    c["status"] = "rejected"
    c["stage"] = np.where(~c["pass_train"], "train", np.where(~c["pass_val"], "validation", "test"))
    ok = c["pass_val"] & (c["n_test"] >= MIN_TEST) & (c["er_test"] > 0) & (c["p_test"] < 0.05)
    hyp = c["pass_val"] & ~ok & (c["er_test"] > 0)
    c.loc[ok, ["status", "stage"]] = ["confirmed", "passed"]
    c.loc[hyp, ["status", "stage"]] = ["hypothesis", "test_weak"]
    return c


def importance(bt: pd.DataFrame) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    X = bt[NUM + CAT].copy()
    for col in CAT:
        X[col] = X[col].astype("category")
    tr, va = bt["split"] == "train", bt["split"] == "validation"
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, categorical_features="from_dtype",
                                       random_state=42).fit(X[tr], bt.loc[tr, "win"])
    auc = roc_auc_score(bt.loc[va, "win"], m.predict_proba(X[va])[:, 1])
    pi = permutation_importance(m, X[va], bt.loc[va, "win"], scoring="roc_auc", n_repeats=5, random_state=42)
    imp = pd.DataFrame({"feature": X.columns, "auc_drop": pi.importances_mean}).sort_values("auc_drop", ascending=False)
    imp.attrs["auc_val"] = auc
    return imp


def _self_check():
    d = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": ["x", "y", "x"]})
    assert mask(d, (("a", ">", 1.5),)).tolist() == [False, True, False]
    assert mask(d, (("b", "==", "x"), ("a", "<=", 1.0))).tolist() == [True, False, False]
    assert np.allclose(bh(np.array([0.01, 0.04, 0.03])), [0.03, 0.04, 0.04])


if __name__ == "__main__":
    _self_check()
    u = load()
    bt = u[u["source_type"] == "backtest"].copy()
    train = bt[bt["split"] == "train"]
    singles = single_conditions(train)
    cands = [("single", c) for c in singles]
    cands += [("rule_x_single", (("rule", "==", r),) + c) for r in sorted(train["rule"].unique()) for c in singles
              if c[0][0] != "rule"]
    cands += [("tree", c) for c in tree_conditions(train)]
    c = evaluate(bt, cands)
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_csv(OUT / "candidates.csv", index=False)
    imp = importance(bt)
    imp.to_csv(OUT / "importance.csv", index=False)
    surv = c[c["status"] != "rejected"]
    surv.to_json(OUT / "survivors.json", orient="records", indent=1)
    print(f"priced trades {len(bt)} (train {len(train)}), candidates {len(c)}")
    print(c.groupby(["status", "stage"]).size().to_string())
    print("\nGBM win AUC on validation:", round(imp.attrs["auc_val"], 3))
    print(imp.head(10).round(4).to_string(index=False))
    cols = ["pattern", "n_train", "er_train", "n_val", "er_val", "p_val_fdr", "n_test", "er_test", "wr_test", "p_test",
            "status"]
    print("\nPassed train (top 25 by p_val_fdr):")
    print(c[c["pass_train"]].sort_values("p_val_fdr")[cols].head(25).round(3).to_string(index=False))
