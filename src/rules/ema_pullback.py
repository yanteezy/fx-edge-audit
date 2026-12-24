"""Pullback to EMA20 in an H1 trend (vault: Pullback and Retest, Momentum Continuation).

H1 bar closes 07:00-20:00 UTC. Uptrend: EMA50 above its value 10 bars ago and close > EMA50. Pullback: the bar's low
touches EMA20 and it closes above EMA20 -> long at the close (mirror for shorts). Stop = 1.5 ATR(H1, 14), target = 2R.
First signal per side per day. Timeout 5 days.
"""
import pandas as pd

from .common import first_per

RULE, NOTE = "ema_pullback", "Pullback and Retest"


def signals(px) -> pd.DataFrame:
    h = px.h1
    hr = h["close_time"].dt.hour
    w = h[(hr >= 7) & (hr <= 20)]
    up = (w["ema50"] > h["ema50"].shift(10).loc[w.index]) & (w["close"] > w["ema50"])
    dn = (w["ema50"] < h["ema50"].shift(10).loc[w.index]) & (w["close"] < w["ema50"])
    lg = w[up & (w["low"] <= w["ema20"]) & (w["close"] > w["ema20"])]
    sh = w[dn & (w["high"] >= w["ema20"]) & (w["close"] < w["ema20"])]
    out = []
    for side, x in (("long", lg), ("short", sh)):
        s = 1 if side == "long" else -1
        risk = 1.5 * x["atr"]
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"],
                                 "stop": x["close"] - s * risk, "target": x["close"] + s * 2 * risk,
                                 "day": x["close_time"].dt.date}))
    sig = first_per(pd.concat(out), ["day", "side"])
    return sig.drop(columns="day").assign(max_bars=5 * 1440)
