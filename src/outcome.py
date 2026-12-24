"""Trade outcome from price history: walk OHLC bars from entry until stop or target is hit.

Library for unify.py, backtests (src/rules/) and chart_to_data.py. Prices: data/prices/ (vault `Unified Trades`).
Conservative rules (a bar only gives high/low, not the path inside it):
- a bar that touches both stop and target counts as a stop (`ambiguous` flag);
- the entry bar is checked too (the fill happens inside it);
- no hit before `max_bars` / end of data -> exit at the last close, outcome `timeout`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def resolve(bars: pd.DataFrame, entry_time, side: str, entry: float, stop: float, target: float,
            cost_r: float = 0.0, max_bars: int | None = None) -> dict:
    """bars: time-sorted, columns time (UTC), open, high, low, close. Returns outcome, r_gross/r_net, mae/mfe in R."""
    sgn = {"long": 1, "short": -1}[side]
    risk = (entry - stop) * sgn
    if risk <= 0:
        raise ValueError("stop must be on the losing side of entry")
    if (target - entry) * sgn <= 0:
        raise ValueError("target must be on the winning side of entry")
    t = pd.Timestamp(entry_time)
    i0 = int(bars["time"].searchsorted(t, side="right")) - 1  # bar that contains the entry time
    if i0 < 0:
        raise ValueError("entry time is before the first bar")
    b = bars.iloc[i0: None if max_bars is None else i0 + max_bars]
    hi, lo = b["high"].to_numpy(), b["low"].to_numpy()
    fav = (hi - entry) if sgn > 0 else (entry - lo)   # best move in our favour per bar
    adv = (entry - lo) if sgn > 0 else (hi - entry)   # worst move against us per bar
    hit_stop = adv >= risk
    hit_tgt = fav >= (target - entry) * sgn
    first = np.flatnonzero(hit_stop | hit_tgt)
    if len(first):
        k = first[0]
        ambiguous = bool(hit_stop[k] and hit_tgt[k])
        outcome = "loss" if hit_stop[k] else "win"
        exit_price = stop if outcome == "loss" else target
    else:
        k, ambiguous, outcome, exit_price = len(b) - 1, False, "timeout", float(b["close"].iloc[-1])
    r = (exit_price - entry) * sgn / risk
    seen = slice(0, k + 1)
    return {"outcome": outcome, "exit_time": b["time"].iloc[k], "exit_price": exit_price, "r_gross": r,
            "r_net": r - cost_r, "mae_r": -float(adv[seen].max()) / risk, "mfe_r": float(fav[seen].max()) / risk,
            "bars_held": k + 1, "ambiguous": ambiguous}


def _self_check():
    t = pd.date_range("2026-01-05 08:00", periods=6, freq="1min", tz="UTC")
    bars = pd.DataFrame({"time": t, "open": [1.1000] * 6,
                         "high": [1.1002, 1.1005, 1.1012, 1.1021, 1.1000, 1.1000],
                         "low": [1.0998, 1.0996, 1.1001, 1.1010, 1.0990, 1.0990], "close": [1.1000] * 6})
    w = resolve(bars, t[0], "long", 1.1000, 1.0990, 1.1020, cost_r=0.1)
    assert w["outcome"] == "win" and abs(w["r_gross"] - 2) < 1e-9 and abs(w["r_net"] - 1.9) < 1e-9 and w["bars_held"] == 4
    assert abs(w["mae_r"] + 0.4) < 1e-9 and abs(w["mfe_r"] - 2.1) < 1e-9
    s = resolve(bars, t[0], "short", 1.1000, 1.1010, 1.0980)
    assert s["outcome"] == "loss" and s["r_gross"] == -1 and s["bars_held"] == 3
    both = pd.DataFrame({"time": t[:1], "open": [1.1], "high": [1.1015], "low": [1.0985], "close": [1.1]})
    a = resolve(both, t[0], "long", 1.1000, 1.0990, 1.1010)
    assert a["outcome"] == "loss" and a["ambiguous"]                   # both touched -> stop (conservative)
    o = resolve(bars.iloc[:2], t[0], "long", 1.1000, 1.0980, 1.1050)
    assert o["outcome"] == "timeout" and abs(o["r_gross"]) < 1e-9


if __name__ == "__main__":
    _self_check()
    print("outcome.py self-check ok")
