"""Market labels for every closed M15 and H1 bar (vault `03 Data/Labels.md`, ADR-012 step 2).

Entry = close of the bar, at its close time. Everything below uses only M1 bars that START at or after that moment.
a) First touch: for each level k (in ATR14 of the bar's own TF, Wilder) the minutes until price first reaches
   entry + k*ATR (t_up_k) and entry - k*ATR (t_dn_k), searched up to 3 days; NaN = not reached.
   Any pair X (up) / Y (down) and horizon H is then derived by `first_touch`. Order inside a bar comes from M1;
   both levels in the same minute -> conservative: counted as the STOP of whichever side you take.
b) Move: return in ATR at 1h, 4h, 1d (close of the last M1 bar ending by then).
Costs: cost_atr = round-trip cost (spread + slippage, conservative, backtest.COST) / ATR, kept separate.
avail_min: minutes of M1 data after the entry (<4320 at the end of the base -> later horizons censored).
Usage: python src/labels.py [SYMBOL ...]   -> data/labels/<SYMBOL>_<TF>.parquet, progress in logs/labels.log
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import COST, SYMBOLS  # noqa: E402
from features import atr, load  # noqa: E402

LEVELS = [0.5, 1, 1.5, 2, 3]
HORIZONS = {"4h": 240, "1d": 1440, "3d": 4320}  # calendar minutes
RET_H = {"1h": 60, "4h": 240, "1d": 1440}
HMAX = 4320
P = 13  # 2**0 + ... + 2**12 = 8191 >= 4320 M1 bars
OUT = ROOT / "data" / "labels"
LOG = ROOT / "logs" / "labels.log"


def col(side: str, k: float) -> str:
    return f"t_{side}_{int(round(k * 100)):03d}"  # t_up_050 = minutes to +0.5 ATR


def sparse(a: np.ndarray, fn) -> list:
    """st[p][j] = fn over a[j : j + 2**p]."""
    st = [a]
    for p in range(1, P):
        h = 1 << (p - 1)
        st.append(fn(st[-1][:-h], st[-1][h:]))
    return st


def first_pass(st: list, start: np.ndarray, end: np.ndarray, level: np.ndarray, up: bool) -> np.ndarray:
    """First index in [start, end] where high >= level (up) / low <= level (down); -1 if none. Binary lifting."""
    pos = start.copy()
    for p in reversed(range(P)):
        ok = np.flatnonzero(pos + (1 << p) - 1 <= end)
        v = st[p][pos[ok]]
        adv = ok[(v < level[ok]) if up else (v > level[ok])]
        pos[adv] += 1 << p
    n = len(st[0])
    cand = np.minimum(pos, n - 1)
    hit = (pos <= end) & ((st[0][cand] >= level) if up else (st[0][cand] <= level))
    return np.where(hit, pos, -1)


def make(symbol: str, tf: str, m1: pd.DataFrame, st_hi: list, st_lo: list) -> pd.DataFrame:
    b = load(symbol, tf)
    b["atr"] = atr(b)
    naive = lambda x: x.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()  # UTC datetime64 for numpy maths
    m1_t = naive(m1["time"])
    first, last_close = m1_t[0], m1_t[-1] + np.timedelta64(1, "m")
    b = b.iloc[100:]  # ATR warm-up
    b = b[(naive(b["close_time"]) >= first) & (naive(b["close_time"]) < last_close)].reset_index(drop=True)
    t0 = naive(b["close_time"])
    e, a = b["close"].to_numpy(), b["atr"].to_numpy()
    start = np.searchsorted(m1_t, t0, "left")
    end = np.searchsorted(m1_t, t0 + np.timedelta64(HMAX, "m"), "left") - 1
    out = pd.DataFrame({"time": b["time"], "close_time": b["close_time"], "entry": e, "atr": a,
                        "cost_atr": COST[symbol] / a,
                        "avail_min": np.minimum((last_close - t0) / np.timedelta64(1, "m"), HMAX)})
    for k in LEVELS:
        for side, st, sgn in (("up", st_hi, 1), ("dn", st_lo, -1)):
            i = first_pass(st, start, end, e + sgn * k * a, side == "up")
            mins = (m1_t[np.maximum(i, 0)] - t0) / np.timedelta64(1, "m") + 1  # touched by the end of that minute
            out[col(side, k)] = np.where(i >= 0, mins, np.nan).astype("float32")
    close = m1["close"].to_numpy()
    for name, h in RET_H.items():
        j = np.searchsorted(m1_t, t0 + np.timedelta64(h, "m"), "left") - 1  # last M1 bar that ends by t0 + h
        r = np.where(j >= start, (close[np.maximum(j, 0)] - e) / a, 0.0)  # no M1 bar yet (market closed) -> no move
        out[f"ret_{name}"] = np.where(out["avail_min"] >= h, r, np.nan).astype("float32")
    return out


def first_touch(d: pd.DataFrame, x: float, y: float, horizon: str, side: str = "long") -> pd.Series:
    """'up' / 'down' / 'none' for barrier +x ATR / -y ATR within the horizon; NaN where the horizon is censored.
    Same minute -> the stop of `side` (long: 'down', short: 'up')."""
    h = HORIZONS[horizon]
    u, dn = d[col("up", x)].fillna(np.inf), d[col("dn", y)].fillna(np.inf)
    u, dn = u.where(u <= h, np.inf), dn.where(dn <= h, np.inf)
    up_first = (u < dn) | ((u == dn) & (u < np.inf) & (side == "short"))
    dn_first = (dn < u) | ((u == dn) & (u < np.inf) & (side == "long"))
    r = pd.Series(np.select([up_first, dn_first], ["up", "down"], "none"), index=d.index, dtype=object)
    return r.where(d["avail_min"] >= h)


def _self_check():
    rng = np.random.default_rng(1)
    n = 6000
    t = pd.date_range("2026-01-05", periods=n, freq="min", tz="UTC").delete(np.arange(3000, 3500))  # a gap
    c = 1 + np.cumsum(rng.normal(0, 1e-4, len(t)))
    hi, lo = c + rng.uniform(0, 1e-4, len(t)), c - rng.uniform(0, 1e-4, len(t))
    st_hi, st_lo = sparse(hi, np.maximum), sparse(lo, np.minimum)
    start = rng.integers(0, len(t) - 10, 300)
    end = np.minimum(start + rng.integers(0, 5000, 300), len(t) - 1)
    lev_u, lev_d = c[start] + rng.uniform(0, 3e-3, 300), c[start] - rng.uniform(0, 3e-3, 300)
    fu, fd = first_pass(st_hi, start, end, lev_u, True), first_pass(st_lo, start, end, lev_d, False)
    for q in range(300):
        nu = next((j for j in range(start[q], end[q] + 1) if hi[j] >= lev_u[q]), -1)
        nd = next((j for j in range(start[q], end[q] + 1) if lo[j] <= lev_d[q]), -1)
        assert (fu[q], fd[q]) == (nu, nd), q
    d = pd.DataFrame({col("up", 1): [5, 5, np.nan, 300], col("dn", 1): [9, 5, np.nan, 10], "avail_min": [4320] * 3 + [100]})
    assert first_touch(d, 1, 1, "4h", "long").tolist()[:3] == ["up", "down", "none"]  # tie -> stop of a long
    assert first_touch(d, 1, 1, "4h", "short").tolist()[1] == "up"  # tie -> stop of a short
    assert pd.isna(first_touch(d, 1, 1, "4h").iloc[3])  # censored horizon


if __name__ == "__main__":
    _self_check()
    OUT.mkdir(parents=True, exist_ok=True); LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as log:
        for s in sys.argv[1:] or SYMBOLS:
            t0 = time.time()
            m1 = load(s, "M1")
            hi, lo = m1["high"].to_numpy(np.float64), m1["low"].to_numpy(np.float64)
            st_hi, st_lo = sparse(hi, np.maximum), sparse(lo, np.minimum)
            for tf in ("M15", "H1"):
                d = make(s, tf, m1, st_hi, st_lo)
                d.to_parquet(OUT / f"{s}_{tf}.parquet", index=False)
                msg = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} {s} {tf}: {len(d)} bars {d['time'].min():%Y-%m-%d} -> {d['time'].max():%Y-%m-%d}, {time.time() - t0:.0f}s"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
            del st_hi, st_lo
