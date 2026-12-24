"""Quality report for data/prices/<SYMBOL>/<TF>.parquet -> data/prices/quality.json + printed table.

Usage: python src/price_quality.py     (vault note `03 Data/Price Data.md`)
Checks: date range, duplicates, OHLC consistency, weekend bars, gaps inside the trading week, outlier bars.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRICES = ROOT / "data" / "prices"
STEP = {"M1": 1, "M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}


def in_week(t: pd.Series) -> pd.Series:
    """FX week: Sun 17:00 -> Fri 17:00 New York."""
    ny = t.dt.tz_convert("America/New_York")
    wd, h = ny.dt.day_of_week, ny.dt.hour
    return ~((wd == 5) | ((wd == 4) & (h >= 17)) | ((wd == 6) & (h < 17)))


def check(d: pd.DataFrame, tf: str) -> dict:
    t = d["time"]
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    bad_ohlc = (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l) | (l <= 0)
    rng = h - l
    med = np.median(rng[rng > 0]) if (rng > 0).any() else np.nan
    ret = np.abs(np.diff(np.log(c), prepend=np.log(c[0])))
    out = {"bars": len(d), "from": str(t.min()), "to": str(t.max()), "duplicates": int(t.duplicated().sum()),
           "bad_ohlc": int(bad_ohlc.sum()), "zero_range_bars": int((rng == 0).sum()),
           "outlier_bars": int((rng > 20 * med).sum()),
           "max_close_jump_pct": round(float(ret.max() * 100), 2)}
    if tf != "D1":
        out["weekend_bars"] = int((~in_week(t)).sum())
        gap = t.diff().dt.total_seconds().div(60)
        inside = in_week(t) & in_week(t - pd.Timedelta(minutes=STEP[tf]))
        big = (gap > max(60, 6 * STEP[tf])) & inside & (gap < 3 * 1440)  # not a weekend, not a multi-day holiday
        out["gaps_in_week"] = int(big.sum())
        out["largest_gap_in_week_min"] = float(gap[big].max()) if big.any() else 0.0
    if "spread" in d:
        out["spread_points_median"] = float(d["spread"].median())
        out["spread_points_p95"] = float(d["spread"].quantile(0.95))
    return out


def _self_check():
    t = pd.Series(pd.to_datetime(["2026-12-04 21:59", "2026-12-05 12:00", "2026-12-06 22:00"], utc=True))
    assert in_week(t).tolist() == [True, False, True]  # Fri before 17:00 NY, Saturday, Sunday open


if __name__ == "__main__":
    _self_check()
    rep = {}
    for f in sorted(PRICES.glob("*/*.parquet")):
        rep.setdefault(f.parent.name, {})[f.stem] = check(pd.read_parquet(f), f.stem)
    (PRICES / "quality.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    rows = [{"symbol": s, "tf": tf, **v} for s, tfs in rep.items() for tf, v in tfs.items()]
    print(pd.DataFrame(rows).to_string(index=False))
