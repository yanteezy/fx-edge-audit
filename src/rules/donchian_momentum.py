"""Momentum: H1 close above the 20-bar high in a rising EMA50 (vault: Momentum Continuation, Breakout and Fakeout).

H1 bar closes 07:00-20:00 UTC: close > highest high of the previous 20 bars and EMA50 above its value 10 bars ago ->
long (mirror for shorts). Stop = 2 ATR(H1). Target = 2R. First signal per side per day. Timeout 5 days.
"""
import pandas as pd

from .common import first_per

RULE, NOTE = "donchian_momentum", "Momentum Continuation"


def signals(px) -> pd.DataFrame:
    h = px.h1
    hr = h["close_time"].dt.hour
    hours = (hr >= 7) & (hr <= 20)
    rising, falling = h["ema50"] > h["ema50"].shift(10), h["ema50"] < h["ema50"].shift(10)
    lg = hours & rising & (h["close"] > h["high"].shift().rolling(20).max())
    sh = hours & falling & (h["close"] < h["low"].shift().rolling(20).min())
    out = []
    for side, mask in (("long", lg), ("short", sh)):
        x = h[mask]
        s = 1 if side == "long" else -1
        risk = 2 * x["atr"]
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"],
                                 "stop": x["close"] - s * risk, "target": x["close"] + s * 2 * risk,
                                 "day": x["close_time"].dt.date}))
    return first_per(pd.concat(out), ["day", "side"]).drop(columns="day").assign(max_bars=5 * 1440)
