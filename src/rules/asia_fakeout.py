"""Fade a false break of the Asia range (vault: Breakout and Fakeout — «хибний пробій»).

07:00-11:00 London, M15: the bar's high goes above the Asia high (00:00-07:00 London) and it closes back inside the
range -> short at the close (mirror for the low). Stop = highest high since 07:00 + 0.1 ATR(M15). Target = 2R.
First signal per side per day. Timeout 10 h.
"""
import pandas as pd

from .common import first_per, london

RULE, NOTE = "asia_fakeout", "Breakout and Fakeout"


def signals(px) -> pd.DataFrame:
    m = px.m15
    lt = london(m["time"])
    m = m.assign(ldate=lt.dt.date, lmin=lt.dt.hour * 60 + lt.dt.minute)
    asia = m[m["lmin"] < 7 * 60].groupby("ldate").agg(ah=("high", "max"), al=("low", "min"), n=("high", "size"))
    asia = asia[asia["n"] >= 16]
    w = m[(m["lmin"] >= 7 * 60) & (m["lmin"] < 11 * 60)].join(asia, on="ldate", how="inner").copy()
    w["hi_since"] = w.groupby("ldate")["high"].cummax()
    w["lo_since"] = w.groupby("ldate")["low"].cummin()
    inside = (w["close"] < w["ah"]) & (w["close"] > w["al"])
    sh, lg = w[inside & (w["high"] > w["ah"])], w[inside & (w["low"] < w["al"])]
    out = []
    for side, x in (("short", sh), ("long", lg)):
        s = 1 if side == "long" else -1
        stop = x["lo_since"] - 0.1 * x["atr"] if s > 0 else x["hi_since"] + 0.1 * x["atr"]
        risk = (x["close"] - stop).abs()
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"], "stop": stop,
                                 "target": x["close"] + s * 2 * risk, "day": x["ldate"]}))
    return first_per(pd.concat(out), ["day", "side"]).drop(columns="day").assign(max_bars=600)
