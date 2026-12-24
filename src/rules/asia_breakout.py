"""Asia range breakout at the London open (vault: Breakout and Fakeout, FX Sessions and Kill Zones).

Asia range = M15 bars 00:00-07:00 London time. First M15 close outside the range between 07:00 and 11:00 London ->
enter at that close in the breakout direction. Stop = range midpoint. Target = 2R. Timeout 10 h.
"""
import pandas as pd

from .common import first_per, london

RULE, NOTE = "asia_breakout", "Breakout and Fakeout"


def signals(px) -> pd.DataFrame:
    m = px.m15
    lt = london(m["time"])
    m = m.assign(ldate=lt.dt.date, lmin=lt.dt.hour * 60 + lt.dt.minute)
    asia = m[m["lmin"] < 7 * 60].groupby("ldate").agg(ah=("high", "max"), al=("low", "min"), n=("high", "size"))
    asia = asia[asia["n"] >= 16]
    w = m[(m["lmin"] >= 7 * 60) & (m["lmin"] < 11 * 60)].join(asia, on="ldate", how="inner")
    up, dn = w[w["close"] > w["ah"]], w[w["close"] < w["al"]]
    out = []
    for side, x in (("long", up), ("short", dn)):
        mid = (x["ah"] + x["al"]) / 2
        risk = (x["close"] - mid).abs()
        s = 1 if side == "long" else -1
        out.append(pd.DataFrame({"entry_time": x["close_time"], "side": side, "entry": x["close"], "stop": mid,
                                 "target": x["close"] + s * 2 * risk, "day": x["ldate"]}))
    sig = first_per(pd.concat(out), ["day"])  # first breakout of the day, either side
    return sig.drop(columns="day").assign(max_bars=600)
