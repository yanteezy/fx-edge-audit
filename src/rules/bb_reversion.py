"""Bollinger-band mean reversion in the quiet Asia session (vault: Range Mean Reversion, Indicator-Based Entries).

00:00-06:00 London, M15, bands SMA20 ± 2σ20: previous close below the lower band and this close back above it -> long
(mirror for the upper band). Stop = lowest low of the last 3 bars - 0.3 ATR(M15). Target = SMA20 at entry
(signals with target < 0.5R are skipped). Time stop 4 h (exit before the London open, vault: Time Stop).
"""
import pandas as pd

from .common import first_per, london

RULE, NOTE = "bb_reversion", "Range Mean Reversion"


def signals(px) -> pd.DataFrame:
    m = px.m15
    sma, sd = m["close"].rolling(20).mean(), m["close"].rolling(20).std()
    lo, up = sma - 2 * sd, sma + 2 * sd
    lt = london(m["time"])
    hours = lt.dt.hour < 6
    lg = hours & (m["close"].shift() < lo.shift()) & (m["close"] > lo)
    sh = hours & (m["close"].shift() > up.shift()) & (m["close"] < up)
    out = []
    for side, mask in (("long", lg), ("short", sh)):
        x = m[mask]
        s = 1 if side == "long" else -1
        stop = (m["low"].rolling(3).min() - 0.3 * m["atr"])[mask] if s > 0 else \
            (m["high"].rolling(3).max() + 0.3 * m["atr"])[mask]
        risk = (x["close"] - stop).abs()
        tgt = sma[mask]
        ok = (s * (tgt - x["close"]) >= 0.5 * risk) & (risk > 0)
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"], "stop": stop,
                                 "target": tgt, "day": lt[mask].dt.date})[ok])
    return first_per(pd.concat(out), ["day", "side"]).drop(columns="day").assign(max_bars=240)
