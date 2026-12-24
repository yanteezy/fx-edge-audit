"""Trade features from price history, using ONLY bars closed before the entry (vault `03 Data/Feature Dictionary.md`).

Library for backtests (src/rules/), chart_to_data.py and journal trades with an explicit time.
    px = Prices("EURUSD"); f = features(px, entry_time, "short", entry=1.0961, stop=1.0978, target=1.0931)
Context TFs are fixed for every trade: M15 (entry context) and H1 (trend/volatility), D1 for the previous day.
Without entry/stop/target (journal trades) the last M15 close stands in for the entry; stop/target features are NaN.
Signs: every directional feature is multiplied by +1 for long, -1 for short, so "> 0" always means "in the trade's favour".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from normalize_hauntedx import fx_day, minutes_to_rollover, session  # noqa: E402

TF_MIN = {"M1": 1, "M5": 5, "M15": 15, "H1": 60, "D1": 1440}


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()  # Wilder


def load(symbol: str, tf: str) -> pd.DataFrame:
    d = pd.read_parquet(ROOT / "data" / "prices" / symbol / f"{tf}.parquet",
                        columns=["time", "open", "high", "low", "close", "spread"])
    d["close_time"] = d["time"] + pd.Timedelta(minutes=TF_MIN[tf]) if tf != "D1" else d["time"] + pd.Timedelta(days=1)
    return d.reset_index(drop=True)


class Prices:
    """All bars of one symbol with causal indicators precomputed (each row uses only that bar and earlier ones)."""

    def __init__(self, symbol: str, m1: bool = False):
        self.symbol = symbol
        self.m15, self.h1, self.d1 = load(symbol, "M15"), load(symbol, "H1"), load(symbol, "D1")
        self.m1 = load(symbol, "M1") if m1 else None
        for d in (self.m15, self.h1):
            d["atr"] = atr(d)
            d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
            d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
        self.h1["atr_med500"] = self.h1["atr"].rolling(500, min_periods=100).median()
        self.m15["fx_day"] = (self.m15["time"].dt.tz_convert("America/New_York") + pd.Timedelta(hours=7)).dt.date
        self.d1["fx_day"] = (self.d1["time"].dt.tz_convert("America/New_York") + pd.Timedelta(hours=7)).dt.date

    @staticmethod
    def last_closed(d: pd.DataFrame, t) -> int:
        """Index of the last bar whose close_time <= t (-1 if none)."""
        return int(d["close_time"].searchsorted(t, side="right")) - 1


def features(px: Prices, entry_time, side: str, entry: float | None = None, stop: float | None = None,
             target: float | None = None) -> dict:
    t = pd.Timestamp(entry_time)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    s = {"long": 1, "short": -1}[side]
    m, h = px.m15, px.h1
    i, j = px.last_closed(m, t), px.last_closed(h, t)
    if i < 60 or j < 60:
        raise ValueError(f"not enough history before {t}")
    if t - m["close_time"].iat[i] > pd.Timedelta(hours=4):
        raise ValueError(f"no bars within 4h before {t} (market closed?)")
    a15, a60 = m["atr"].iat[i], h["atr"].iat[j]
    e = float(m["close"].iat[i]) if entry is None else float(entry)
    f = {"price_entry_proxy": entry is None, "side_long": int(s > 0), "atr_m15": a15, "atr_h1": a60}

    # trend: EMA50 slope over 10 bars in ATR, price vs EMA50, signed by side
    f["trend_m15"] = s * (m["ema50"].iat[i] - m["ema50"].iat[i - 10]) / a15
    f["trend_h1"] = s * (h["ema50"].iat[j] - h["ema50"].iat[j - 10]) / a60
    f["with_trend_h1"] = int(f["trend_h1"] > 0)
    f["ext_ema50_h1"] = s * (e - h["ema50"].iat[j]) / a60
    f["dist_ema20_m15"] = s * (e - m["ema20"].iat[i]) / a15

    # volatility
    f["atr_regime_h1"] = a60 / h["atr_med500"].iat[j] if h["atr_med500"].iat[j] > 0 else np.nan
    f["compression_m15"] = (m["high"].iloc[i - 4:i + 1].max() - m["low"].iloc[i - 4:i + 1].min()) / (5 * a15)

    # momentum (M15): move over 6 and 20 bars in ATR; pullback = trend up over 20 bars, last 3 bars against
    c = m["close"]
    f["ret6_m15"] = s * (c.iat[i] - c.iat[i - 6]) / a15
    f["ret20_m15"] = s * (c.iat[i] - c.iat[i - 20]) / a15
    f["pullback"] = int(f["ret20_m15"] > 1 and s * (c.iat[i] - c.iat[i - 3]) < 0)

    # location: today (FX day) so far, previous FX day, Asia range; distances in ATR(H1), + = room in trade direction
    day = m["fx_day"].iat[i]
    k0 = int(m["fx_day"].searchsorted(day, side="left")) if m["fx_day"].is_monotonic_increasing else \
        int(np.flatnonzero((m["fx_day"] == day).to_numpy())[0])
    today = m.iloc[k0:i + 1]
    hi, lo = today["high"].max(), today["low"].min()
    f["dist_day_ext_atr"] = ((hi - e) if s > 0 else (e - lo)) / a60  # distance to today's extreme ahead of the trade
    f["day_range_atr"] = (hi - lo) / a60
    dpos = int(px.d1["fx_day"].searchsorted(day, side="left")) - 1  # previous completed FX day
    if dpos >= 0:
        ph, pl = px.d1["high"].iat[dpos], px.d1["low"].iat[dpos]
        f["dist_prev_ext_atr"] = ((ph - e) if s > 0 else (e - pl)) / a60
        f["above_prev_high"], f["below_prev_low"] = int(e > ph), int(e < pl)
    # Asia range: 00:00-07:00 London time of the entry's London date, only if the entry is after 07:00 London
    tl = t.tz_convert("Europe/London")
    a0 = pd.Timestamp(tl.date(), tz="Europe/London").tz_convert("UTC")
    a1 = a0 + pd.Timedelta(hours=7)
    asia = m[(m["time"] >= a0) & (m["close_time"] <= a1)]
    if t >= a1 and len(asia) >= 16:
        ah, al = asia["high"].max(), asia["low"].min()
        f["asia_range_atr"] = (ah - al) / a60
        f["asia_pos"] = (e - al) / (ah - al) if ah > al else np.nan  # 0 = Asia low, 1 = Asia high, outside = beyond

    # sweep: in the last 10 M15 bars price broke the 20-bar extreme AGAINST the trade and the last close is back inside
    lvl_win = slice(i - 29, i - 9)
    if s < 0:
        lvl = m["high"].iloc[lvl_win].max()
        f["sweep"] = int(m["high"].iloc[i - 9:i + 1].max() > lvl and c.iat[i] < lvl)
    else:
        lvl = m["low"].iloc[lvl_win].min()
        f["sweep"] = int(m["low"].iloc[i - 9:i + 1].min() < lvl and c.iat[i] > lvl)

    # time (clock, not trader labels)
    f["session_clock"] = session(t.to_pydatetime())
    f["overlap_ldn_ny"] = int(f["session_clock"] == "overlap_ldn_ny")
    f["weekday"] = pd.Timestamp(fx_day(t.to_pydatetime())).day_name()[:3]
    f["min_to_rollover"] = minutes_to_rollover(t.to_pydatetime())
    ny = t.tz_convert("America/New_York")
    fri = (ny + pd.Timedelta(days=(4 - ny.weekday()) % 7)).normalize() + pd.Timedelta(hours=17)
    f["min_to_week_close"] = int((fri - ny).total_seconds() // 60) if fri > ny else 0
    f["news_min"] = np.nan  # no permitted economic-calendar source yet (Feature Dictionary)

    # trade geometry
    if stop is not None:
        risk = s * (e - stop)
        if risk <= 0:
            raise ValueError("stop on the wrong side of entry")
        f["stop_atr"] = risk / a60
        f["stop_atr_m15"] = risk / a15
        f["spread_stop"] = m["spread"].iat[i] * _point(px.symbol) / risk  # demo-feed spread / stop
    if stop is not None and target is not None:
        f["rr"] = s * (target - e) / risk
        f["target_atr"] = s * (target - e) / a60
    return f


def _point(symbol: str) -> float:
    return 1e-5 if symbol in ("EURUSD", "GBPUSD") else 0.01  # XAUUSD and DE40: 0.01 (specs.json)


def _self_check():
    n = 3000
    t = pd.date_range("2026-01-05 00:00", periods=n, freq="15min", tz="UTC")
    up = 1.1 + np.arange(n) * 1e-5  # steady uptrend
    m = pd.DataFrame({"time": t, "open": up, "high": up + 5e-5, "low": up - 5e-5, "close": up, "spread": 1})
    px = Prices.__new__(Prices)
    px.symbol = "EURUSD"
    px.m15 = m.assign(close_time=t + pd.Timedelta(minutes=15))
    h = m.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                "spread": "max"}).dropna().reset_index()
    px.h1 = h.assign(close_time=h["time"] + pd.Timedelta(hours=1))
    d = m.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                                              "close": "last"}).dropna().reset_index()
    px.d1 = d.assign(close_time=d["time"] + pd.Timedelta(days=1))
    for x in (px.m15, px.h1):
        x["atr"], x["ema20"] = atr(x), x["close"].ewm(span=20, adjust=False).mean()
        x["ema50"] = x["close"].ewm(span=50, adjust=False).mean()
    px.h1["atr_med500"] = px.h1["atr"].rolling(500, min_periods=100).median()
    for x in (px.m15, px.d1):
        x["fx_day"] = (x["time"].dt.tz_convert("America/New_York") + pd.Timedelta(hours=7)).dt.date
    te = t[2500] + pd.Timedelta(minutes=15)
    L = features(px, te, "long", entry=up[2500], stop=up[2500] - 0.001, target=up[2500] + 0.002)
    S = features(px, te, "short")
    assert L["trend_h1"] > 0 and S["trend_h1"] < 0 and L["with_trend_h1"] == 1 and S["with_trend_h1"] == 0
    assert abs(L["rr"] - 2) < 1e-9 and L["stop_atr"] > 0 and S["price_entry_proxy"] and "rr" not in S
    # no look-ahead: changing a bar AFTER the entry must not change the features
    px.m15.loc[2501:, ["high", "close"]] += 0.05
    assert features(px, te, "long", entry=up[2500], stop=up[2500] - 0.001, target=up[2500] + 0.002) == L


if __name__ == "__main__":
    _self_check()
    print("features.py self-check ok")
