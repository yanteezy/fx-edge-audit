"""Market features for every closed M15 / H1 bar (ADR-012 step 3, vault `03 Data/Market Feature Dictionary.md`).

Causal: a row uses only bars whose close_time <= the bar's close_time (the entry moment of `labels.py`).
Blocks of the same ~50 indicators on M15, H1, H4 (built from H1) and D1 are joined by "last closed bar"
(merge_asof backward on close_time), plus location, time and inter-market features. All formulas are standard
definitions written here (no external indicators). ATR = Wilder 14 of the block's own TF; distances are in that ATR.
Usage: python src/market_features.py   -> data/features/<SYMBOL>_<TF>.parquet (+ logs/features.log)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import SYMBOLS  # noqa: E402
from features import atr  # noqa: E402

OUT = ROOT / "data" / "features"
LOG = ROOT / "logs" / "features.log"
TFS = {"M15": 15, "H1": 60, "D1": 1440}
ROUND_STEP = {"EURUSD": 0.005, "GBPUSD": 0.005, "XAUUSD": 10.0, "GER40": 100.0}  # "00 / 50" levels
NY, LDN = "America/New_York", "Europe/London"


def load_bars(symbol: str, tf: str, until=None) -> pd.DataFrame:
    if tf == "H4":
        return h4_from_h1(load_bars(symbol, "H1", until))
    d = pd.read_parquet(ROOT / "data" / "prices" / symbol / f"{tf}.parquet",
                        columns=["time", "open", "high", "low", "close", "tick_volume"])
    d["time"] = d["time"].astype("datetime64[ns, UTC]")
    d["close_time"] = d["time"] + pd.Timedelta(minutes=TFS[tf])
    d["tick_volume"] = d["tick_volume"].astype(float)
    if until is not None:
        d = d[d["close_time"] <= until]
    return d.reset_index(drop=True)


def server_naive(t: pd.Series) -> pd.Series:
    """Broker server clock (New York + 7 h) as naive time: its midnight is the FX day / week boundary."""
    return t.dt.tz_convert(NY).dt.tz_localize(None) + pd.Timedelta(hours=7)


def h4_from_h1(h1: pd.DataFrame) -> pd.DataFrame:
    """H4 bars on the server-midnight grid (00, 04, ... server = 17:00, 21:00, ... New York)."""
    key = server_naive(h1["time"]).dt.floor("4h")
    g = h1.groupby(key.to_numpy(), sort=True)
    d = pd.DataFrame({"time": g["time"].first(), "open": g["open"].first(), "high": g["high"].max(),
                      "low": g["low"].min(), "close": g["close"].last(), "tick_volume": g["tick_volume"].sum()})
    start = (pd.Series(d.index) - pd.Timedelta(hours=7)).dt.tz_localize(NY, ambiguous=True, nonexistent="shift_forward")
    d["close_time"] = (start.dt.tz_convert("UTC") + pd.Timedelta(hours=4)).to_numpy()
    return d.reset_index(drop=True)


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False).mean()


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    ch = c.diff()
    up, dn = wilder(ch.clip(lower=0), n), wilder((-ch).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def adx(d: pd.DataFrame, n: int = 14):
    up, dn = d["high"].diff(), -d["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), d.index)
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    atr_n = wilder(tr, n)
    pdi, mdi = 100 * wilder(pdm, n) / atr_n, 100 * wilder(mdm, n) / atr_n
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx, n), pdi, mdi


def streak(sign: pd.Series) -> pd.Series:
    """Signed count of consecutive bars with the same direction (+3 = third up bar in a row)."""
    grp = (sign != sign.shift()).cumsum()
    return sign * (sign.groupby(grp).cumcount() + 1)


def swings(h: pd.Series, l: pd.Series, k: int = 2):
    """Fractal swing high/low: extreme of 2k+1 bars, known only k bars later (shifted by k)."""
    win = 2 * k + 1
    sh = h.where(h.rolling(win, center=True).max().eq(h) & h.rolling(win, center=True).count().eq(win)).shift(k)
    sl = l.where(l.rolling(win, center=True).min().eq(l) & l.rolling(win, center=True).count().eq(win)).shift(k)
    out = []
    for s in (sh, sl):
        last = s.ffill()
        prev = s.dropna().shift(1).reindex(s.index).ffill()
        out += [last, prev]
    return out  # last_hi, prev_hi, last_lo, prev_lo


def tf_block(d: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    a = atr(d)
    f = {"atr_pct": a / c * 100, "atr_rank500": a.rolling(500, min_periods=100).rank(pct=True),
         "atr_ratio_5_50": atr(d, 5) / atr(d, 50), "range_atr": (h - l) / a,
         "range10_atr": (h.rolling(10).max() - l.rolling(10).min()) / a}
    ema = {n: c.ewm(span=n, adjust=False).mean() for n in (20, 50, 200)}
    for n, e in ema.items():
        f[f"dist_ema{n}"] = (c - e) / a
        f[f"slope_ema{n}"] = (e - e.shift(10)) / a
    f["ema_stack"] = np.select([(ema[20] > ema[50]) & (ema[50] > ema[200]),
                                (ema[20] < ema[50]) & (ema[50] < ema[200])], [1, -1], 0)
    for n in (20, 100):
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        f[f"pos_range{n}"] = (c - ll) / (hh - ll).replace(0, np.nan)
    ph, pl = h.shift(1).rolling(20).max(), l.shift(1).rolling(20).min()
    f["breakout20"] = np.select([c > ph, c < pl], [1, -1], 0)
    f["sweep20"] = np.select([(h > ph) & (c < ph), (l < pl) & (c > pl)], [-1, 1], 0)
    last_hi, prev_hi, last_lo, prev_lo = swings(h, l)
    f["dist_swing_hi"], f["dist_swing_lo"] = (last_hi - c) / a, (c - last_lo) / a
    hh_, hl_ = (last_hi > prev_hi), (last_lo > prev_lo)
    f["higher_high"], f["higher_low"] = hh_.astype(float), hl_.astype(float)
    f["structure"] = np.select([hh_ & hl_, ~hh_ & ~hl_], [1, -1], 0)
    f["rsi14"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist_atr"] = (macd - macd.ewm(span=9, adjust=False).mean()) / a
    f["adx14"], f["di_plus"], f["di_minus"] = adx(d)
    f["di_diff"] = f["di_plus"] - f["di_minus"]
    for n in (1, 3, 6, 12, 24):
        f[f"ret{n}_atr"] = (c - c.shift(n)) / a
    f["streak"] = streak(np.sign(c - o))
    rng = (h - l).replace(0, np.nan)
    body = c - o
    f["body_frac"] = body / rng
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["body_atr"] = body / a
    po, pc = o.shift(), c.shift()
    f["engulfing"] = np.select([(c > o) & (pc < po) & (c >= po) & (o <= pc),
                                (c < o) & (pc > po) & (c <= po) & (o >= pc)], [1, -1], 0)
    small = body.abs() <= (h - l) / 3
    f["pin_bar"] = np.select([small & (f["lower_wick"] >= 0.6) & (f["upper_wick"] <= 0.15),
                              small & (f["upper_wick"] >= 0.6) & (f["lower_wick"] <= 0.15)], [1, -1], 0)
    f["doji"] = (body.abs() <= 0.1 * (h - l)).astype(int)
    f["inside_bar"] = ((h < h.shift()) & (l > l.shift())).astype(int)
    f["regime"] = np.select([f["atr_rank500"] >= 0.8, f["adx14"] >= 25], [2, 1], 0)  # 2 high vol, 1 trend, 0 flat
    out = pd.DataFrame(f, index=d.index)
    out.insert(0, "close_time", d["close_time"])
    return out


def location(d: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Price location on the base TF bars, in base ATR."""
    h, l, c = d["high"], d["low"], d["close"]
    a = atr(d)
    srv = server_naive(d["time"])
    day = srv.dt.normalize()
    week = (day - pd.to_timedelta(day.dt.day_of_week, unit="D"))  # server Monday 00:00 = Sunday 17:00 NY
    f = {}
    dh, dl = h.groupby(day).cummax(), l.groupby(day).cummin()
    f["dist_day_hi"], f["dist_day_lo"], f["day_range_atr"] = (dh - c) / a, (c - dl) / a, (dh - dl) / a
    agg = pd.DataFrame({"hi": h.groupby(day).max(), "lo": l.groupby(day).min()}).shift(1)
    pdh, pdl = day.map(agg["hi"]), day.map(agg["lo"])
    f["dist_pdh"], f["dist_pdl"] = (pdh - c) / a, (c - pdl) / a
    f["above_pdh"], f["below_pdl"] = (c > pdh).astype(int), (c < pdl).astype(int)
    wh, wl = h.groupby(week).cummax(), l.groupby(week).cummin()
    f["dist_week_hi"], f["dist_week_lo"] = (wh - c) / a, (c - wl) / a
    wagg = pd.DataFrame({"hi": h.groupby(week).max(), "lo": l.groupby(week).min()}).shift(1)
    f["dist_prev_week_hi"], f["dist_prev_week_lo"] = (week.map(wagg["hi"]) - c) / a, (c - week.map(wagg["lo"])) / a
    lt = d["time"].dt.tz_convert(LDN)
    ldate = lt.dt.tz_localize(None).dt.normalize()
    asia = lt.dt.hour < 7
    ah = h.where(asia).groupby(ldate).cummax().groupby(ldate).ffill()
    al = l.where(asia).groupby(ldate).cummin().groupby(ldate).ffill()
    f["asia_range_atr"] = (ah - al) / a
    f["asia_pos"] = (c - al) / (ah - al).replace(0, np.nan)
    f["asia_done"] = (~asia).astype(int)
    tp, v = (h + l + c) / 3, d["tick_volume"].clip(lower=1)
    vwap = (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum()
    f["dist_vwap"] = (c - vwap) / a
    step = ROUND_STEP[symbol]
    f["dist_round"] = (c - (c / step).round() * step) / a
    f["dist_round_abs"] = f["dist_round"].abs()
    return pd.DataFrame(f, index=d.index)


HOLIDAYS = set(USFederalHolidayCalendar().holidays("2000-01-01", "2030-12-31").date)


def time_features(ct: pd.Series) -> pd.DataFrame:
    """At the bar's close time (the entry moment)."""
    lt, nt = ct.dt.tz_convert(LDN), ct.dt.tz_convert(NY)
    lh, nh = lt.dt.hour + lt.dt.minute / 60, nt.dt.hour + nt.dt.minute / 60
    f = {"hour_london": lh, "weekday": lt.dt.day_of_week}
    ldn_open, ny_open = (lh >= 8) & (lh < 16.5), (nh >= 8) & (nh < 17)
    f["overlap_ldn_ny"] = (ldn_open & ny_open).astype(int)
    f["session"] = np.select([lh < 7, ldn_open & ny_open, (lh >= 7) & (lh < 16.5), ny_open], [0, 2, 1, 3], 4)  # 4 = late
    srv = server_naive(ct)
    f["min_to_rollover"] = (srv.dt.normalize() + pd.Timedelta(days=1) - srv).dt.total_seconds() / 60
    f["min_to_rollover"] = f["min_to_rollover"].where(f["min_to_rollover"] < 1440, 0)
    days_to_sat = (5 - srv.dt.day_of_week) % 7  # server Saturday 00:00 = Friday 17:00 NY
    f["min_to_week_close"] = (srv.dt.normalize() + pd.to_timedelta(days_to_sat, unit="D") - srv).dt.total_seconds() / 60
    nd = nt.dt.date
    md = nt.dt.month * 100 + nt.dt.day
    f["holiday"] = (nd.isin(HOLIDAYS) | md.isin([1224, 1225, 1226, 1231, 101])).astype(int)
    f["holiday_next_day"] = ((nt + pd.Timedelta(days=1)).dt.date.isin(HOLIDAYS)
                             | md.isin([1223, 1224, 1225, 1230, 1231])).astype(int)
    return pd.DataFrame(f, index=ct.index)


def asof(base_ct: pd.Series, other: pd.DataFrame, prefix: str, tol=None) -> pd.DataFrame:
    """Last row of `other` with close_time <= base close_time (optionally not older than tol)."""
    left = pd.DataFrame({"close_time": base_ct.to_numpy()})
    o = other.add_prefix(prefix).rename(columns={prefix + "close_time": "close_time"})
    m = pd.merge_asof(left, o.sort_values("close_time"), on="close_time", direction="backward", tolerance=tol)
    return m.drop(columns="close_time").set_index(base_ct.index)


def intermarket(tf: str, until=None) -> pd.DataFrame:
    """On one time grid of the TF: each instrument's ret6/ret24/EMA50 slope, a USD proxy, gold vs USD correlation."""
    cols = {}
    for s in SYMBOLS:
        d = load_bars(s, tf, until)
        b = tf_block(d)
        cols[s] = pd.DataFrame({"ret6_atr": b["ret6_atr"].to_numpy(), "ret24_atr": b["ret24_atr"].to_numpy(),
                                "slope_ema50": b["slope_ema50"].to_numpy(), "close": d["close"].to_numpy()},
                               index=d["close_time"])
    grid = pd.concat({s: v for s, v in cols.items()}, axis=1)  # outer join on close_time
    out = pd.DataFrame(index=grid.index)
    for s in SYMBOLS:
        for k in ("ret6_atr", "ret24_atr", "slope_ema50"):
            out[f"{s}_{k}"] = grid[(s, k)]
    fx = grid[[("EURUSD", "close"), ("GBPUSD", "close")]].ffill()
    r1 = np.log(fx).diff()
    usd = -r1.mean(axis=1) * 100  # % move of USD against EUR and GBP (DXY proxy: only these majors are in scope)
    for n in (6, 24):
        out[f"usd_ret{n}_pct"] = -np.log(fx).diff(n).mean(axis=1) * 100
    gold = np.log(grid[("XAUUSD", "close")].ffill()).diff() * 100
    out["gold_usd_corr100"] = gold.rolling(100, min_periods=50).corr(usd)
    return out.reset_index(names="close_time")


def build(symbol: str, tf: str, inter: pd.DataFrame, until=None) -> pd.DataFrame:
    base = load_bars(symbol, tf, until)
    ct = base["close_time"]
    parts = [base[["time", "close_time"]], location(base, symbol), time_features(ct)]
    for t in ("M15", "H1", "H4", "D1"):
        blk = tf_block(load_bars(symbol, t, until))
        parts.append(asof(ct, blk, t.lower() + "_"))
    x = asof(ct, inter, "x_", tol=pd.Timedelta(minutes=TFS[tf]))
    x = x.drop(columns=[c for c in x if c.startswith(f"x_{symbol}_")])
    parts.append(x)
    return pd.concat(parts, axis=1)


def _self_check():
    """No look-ahead: features of bars closed by T are identical when all data after T is removed."""
    cut = pd.Timestamp("2025-03-12 10:00", tz="UTC")
    full = build("EURUSD", "M15", intermarket("M15"))
    part = build("EURUSD", "M15", intermarket("M15", cut), cut)
    f = full[full["close_time"] <= cut].reset_index(drop=True)
    assert len(f) == len(part)
    num = f.columns.drop(["time", "close_time"])
    a, b = f[num].to_numpy(float), part[num].to_numpy(float)
    bad = [c for i, c in enumerate(num) if not np.allclose(a[-5000:, i], b[-5000:, i], equal_nan=True, rtol=1e-9)]
    assert not bad, f"look-ahead in {bad}"
    # RSI against a plain loop (Wilder)
    d = load_bars("EURUSD", "M15")[:3000]
    ch = d["close"].diff().to_numpy()
    g, l_ = max(ch[1], 0), max(-ch[1], 0)
    for x in ch[2:]:
        g, l_ = g + (max(x, 0) - g) / 14, l_ + (max(-x, 0) - l_) / 14
    assert abs((100 - 100 / (1 + g / l_)) - rsi(d["close"]).iat[-1]) < 1e-6
    t = pd.Series(pd.to_datetime(["2026-12-07 13:30", "2026-12-04 21:45"], utc=True))
    tf_ = time_features(t)
    assert tf_["overlap_ldn_ny"].tolist() == [1, 0] and tf_["min_to_week_close"].iat[1] == 15


if __name__ == "__main__":
    _self_check()
    print("self-check ok (no look-ahead, RSI, time)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as log:
        for tf in ("M15", "H1"):
            inter = intermarket(tf)
            for s in SYMBOLS:
                t0 = time.time()
                d = build(s, tf, inter)
                d.to_parquet(OUT / f"{s}_{tf}.parquet", index=False)
                msg = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} {s} {tf}: {len(d)} rows x {d.shape[1] - 2} features, {time.time() - t0:.0f}s"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
