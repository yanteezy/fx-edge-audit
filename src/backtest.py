"""Backtest rules (src/rules/) on the MT5 price base -> data/backtests/<rule>.parquet, one row per signal.

Usage: python src/backtest.py [rule ...]        (default: all pilot rules)
Each signal: outcome on M1 bars after entry (src/outcome.py, conservative: a bar touching stop and target = stop),
costs per instrument below, features at entry (src/features.py), time split for pattern search (step 5).
Prints results for the TRAIN period only: validation/test stay unseen until step 5 (ADR-005).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import Prices, features  # noqa: E402
from outcome import resolve  # noqa: E402

SYMBOLS = ["EURUSD", "GBPUSD", "XAUUSD", "GER40"]
RULES = ["asia_breakout", "pdh_sweep", "ema_pullback", "asia_fakeout", "bb_reversion", "donchian_momentum", "rsi_reversal"]
# Round-trip spread + slippage in price units. Думка: ≈ p95 of the demo-feed spread (03 Data/Price Data) — the demo
# feed is narrower than a retail broker, so p95 stands in for a typical broker spread plus slippage. No commission.
COST = {"EURUSD": 0.00012, "GBPUSD": 0.00018, "XAUUSD": 0.35, "GER40": 2.0}
START = pd.Timestamp("2020-01-06", tz="UTC")       # M1 history starts 2020-01-02
SPLIT = [("train", "2024-01-01"), ("validation", "2025-07-01"), ("test", None)]


def split_of(t: pd.Series) -> pd.Series:
    out = pd.Series("test", index=t.index)
    for name, end in reversed(SPLIT[:-1]):
        out[t < pd.Timestamp(end, tz="UTC")] = name
    return out


def run_rule(rule: str, px_by_symbol: dict) -> pd.DataFrame:
    mod = importlib.import_module(f"rules.{rule}")
    rows = []
    for sym, px in px_by_symbol.items():
        sig = mod.signals(px)
        sig = sig[(sig["entry_time"] >= START) & (sig["entry_time"] < px.m1["time"].iat[-1])]
        for s in sig.itertuples(index=False):
            risk = abs(s.entry - s.stop)
            if risk <= 0:
                continue
            o = resolve(px.m1, s.entry_time, s.side, s.entry, s.stop, s.target, cost_r=COST[sym] / risk,
                        max_bars=s.max_bars)
            try:
                f = features(px, s.entry_time, s.side, s.entry, s.stop, s.target)
            except ValueError:
                continue
            rows.append({"source_type": "backtest", "group": rule, "symbol": sym, "side": s.side,
                         "entry_time_utc": s.entry_time, "entry": s.entry, "stop": s.stop, "target": s.target,
                         "exit": o["exit_price"], "exit_time_utc": o["exit_time"], "outcome": o["outcome"],
                         "r_gross": o["r_gross"], "r_net": o["r_net"], "cost_r": COST[sym] / risk,
                         "mae_r": o["mae_r"], "mfe_r": o["mfe_r"], "ambiguous": o["ambiguous"],
                         "duration_min": o["bars_held"], **{f"f_{k}": v for k, v in f.items()}})
    d = pd.DataFrame(rows)
    d["split"] = split_of(d["entry_time_utc"])
    d["win"] = (d["r_net"] > 0).astype(int)
    d.insert(2, "trade_id", [f"{rule}-{sym}-{t:%Y%m%d%H%M}-{sd}" for sym, t, sd in
                             zip(d["symbol"], d["entry_time_utc"], d["side"])])
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("symbol")
    s = pd.DataFrame({"n": g.size(), "win": g["win"].mean(), "r_gross": g["r_gross"].mean(), "r_net": g["r_net"].mean(),
                      "cost_r": g["cost_r"].median(), "timeouts": g["outcome"].apply(lambda o: (o == "timeout").mean())})
    s.loc["ALL"] = [len(d), d["win"].mean(), d["r_gross"].mean(), d["r_net"].mean(), d["cost_r"].median(),
                    (d["outcome"] == "timeout").mean()]
    return s.round(3)


def _self_check():
    t = pd.Series(pd.to_datetime(["2023-12-31", "2024-01-01", "2025-06-30", "2025-07-01"], utc=True))
    assert split_of(t).tolist() == ["train", "validation", "validation", "test"]


if __name__ == "__main__":
    _self_check()
    rules = sys.argv[1:] or RULES
    px = {s: Prices(s, m1=True) for s in SYMBOLS}
    out = ROOT / "data" / "backtests"
    out.mkdir(parents=True, exist_ok=True)
    for r in rules:
        d = run_rule(r, px)
        d.to_parquet(out / f"{r}.parquet", index=False)
        tr = d[d["split"] == "train"]
        print(f"\n== {r}: {len(d)} signals (train {len(tr)}, validation/test hidden) -> {out / (r + '.parquet')}")
        print(summary(tr).to_string())
