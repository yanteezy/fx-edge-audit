"""Sweep of the previous day's high/low and close back inside (vault: Liquidity Sweep and Smart Money Concepts).

07:00-16:00 London, M15: high > previous FX-day high and close < it -> short at the close; low < previous low and
close > it -> long. Stop = the bar's extreme + 0.1 ATR(M15, 14). Target = 2R. First signal per side per day. Timeout 10 h.
"""
import pandas as pd

from .common import first_per, london

RULE, NOTE = "pdh_sweep", "Liquidity Sweep and Smart Money Concepts"


def signals(px) -> pd.DataFrame:
    m, d = px.m15, px.d1
    prev = d[["fx_day", "high", "low"]].copy()
    prev["fx_day"] = prev["fx_day"].shift(-1)  # day D's row carries day D-1's high/low
    prev = prev.dropna().rename(columns={"high": "ph", "low": "pl"}).set_index("fx_day")
    lt = london(m["time"])
    lmin = lt.dt.hour * 60 + lt.dt.minute
    w = m[(lmin >= 7 * 60) & (lmin < 16 * 60)].join(prev, on="fx_day", how="inner")
    sh = w[(w["high"] > w["ph"]) & (w["close"] < w["ph"])]
    lg = w[(w["low"] < w["pl"]) & (w["close"] > w["pl"])]
    out = []
    for side, x in (("short", sh), ("long", lg)):
        s = 1 if side == "long" else -1
        stop = x["low"] - 0.1 * x["atr"] if s > 0 else x["high"] + 0.1 * x["atr"]
        risk = (x["close"] - stop).abs()
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"], "stop": stop,
                                 "target": x["close"] + s * 2 * risk, "day": x["fx_day"]}))
    sig = first_per(pd.concat(out), ["day", "side"])
    return sig.drop(columns="day").assign(max_bars=600)
