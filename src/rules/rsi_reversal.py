"""RSI(14) contrarian on H1 (vault: Indicator-Based Entries — «< 30 купівля, > 70 продаж», Range Mean Reversion).

RSI (Wilder) crosses back up through 30 -> long; back down through 70 -> short, at the H1 close, 07:00-20:00 UTC.
Stop = 1.5 ATR(H1). Target = 2R. First signal per side per day. Timeout 5 days.
"""
import pandas as pd

from .common import first_per


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    l_ = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / l_)


RULE, NOTE = "rsi_reversal", "Indicator-Based Entries"


def signals(px) -> pd.DataFrame:
    h = px.h1
    r = rsi(h["close"])
    hr = h["close_time"].dt.hour
    hours = (hr >= 7) & (hr <= 20)
    lg = hours & (r.shift() < 30) & (r >= 30)
    sh = hours & (r.shift() > 70) & (r <= 70)
    out = []
    for side, mask in (("long", lg), ("short", sh)):
        x = h[mask]
        s = 1 if side == "long" else -1
        risk = 1.5 * x["atr"]
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"],
                                 "stop": x["close"] - s * risk, "target": x["close"] + s * 2 * risk,
                                 "day": x["close_time"].dt.date}))
    return first_per(pd.concat(out), ["day", "side"]).drop(columns="day").assign(max_bars=5 * 1440)


assert abs(rsi(pd.Series([1.0, 2.0] * 20)).iloc[-1] - 50) < 5  # alternating moves -> RSI near 50
