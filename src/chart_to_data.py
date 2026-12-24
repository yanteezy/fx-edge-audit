"""Screenshot readings -> real candles from the price base -> features (step 4 of «Знання з усіх угод»).

Claude reads the screenshot (instrument, TF, time, Long/Short tool prices, the header OHLC of a candle) and passes the
readings here; candles are NOT digitised from pixels. The script checks that the screenshot's candle matches the
price base (different feeds differ by a few points), then computes features (src/features.py) at the entry time.

Usage:
  python src/chart_to_data.py --symbol OANDA:EURUSD --tf 1h --time "2026-11-27 09:00" --side short \
      --entry 1.09612 --stop 1.09776 --target 1.09313 --ohlc 1.09643 1.09674 1.09558 1.09612 [--outcome] [--out f.json]
--time: UTC open time of the candle whose OHLC is given (the entry is at that candle's close unless --entry-time).
--outcome: also resolve the trade on M1 after entry (only for replays / reviews: hides nothing from a live decision).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import TF_MIN, Prices, features, load  # noqa: E402
from normalize_hauntedx import canon_symbol  # noqa: E402
from outcome import resolve  # noqa: E402

TV_TF = {"1": "M1", "1m": "M1", "5": "M5", "5m": "M5", "15": "M15", "15m": "M15", "60": "H1", "1h": "H1",
         "h1": "H1", "d": "D1", "1d": "D1", "d1": "D1", "m1": "M1", "m5": "M5", "m15": "M15"}


def symbol_of(s: str) -> str:
    return canon_symbol(s.split(":")[-1])  # "OANDA:EURUSD" -> EURUSD, "DE40" -> GER40


def check_candle(symbol: str, tf: str, t: pd.Timestamp, ohlc) -> dict:
    """Compare the screenshot candle with the base candle that opens at t."""
    d = load(symbol, tf)
    k = int(d["time"].searchsorted(t))
    if k >= len(d) or d["time"].iat[k] != t:
        return {"found": False, "note": f"no {tf} candle opening at {t} in the base"}
    base = d.loc[k, ["open", "high", "low", "close"]].astype(float).to_numpy()
    diff = np.abs(base - np.asarray(ohlc, float))
    rng = float(d["high"].iat[k] - d["low"].iat[k]) or 1e-9
    ok = bool(diff.max() <= max(0.1 * rng, 3 * (1e-5 if symbol in ("EURUSD", "GBPUSD") else 0.01) * 10))
    return {"found": True, "base_ohlc": base.round(6).tolist(), "max_diff": float(diff.max()),
            "max_diff_share_of_range": float(diff.max() / rng), "match": ok}


def run(a) -> dict:
    sym, tf = symbol_of(a.symbol), TV_TF.get(a.tf.lower(), a.tf.upper())
    t = pd.Timestamp(a.time, tz="UTC")
    entry_time = pd.Timestamp(a.entry_time, tz="UTC") if a.entry_time else t + pd.Timedelta(minutes=TF_MIN[tf])
    out = {"readings": {"symbol": sym, "tf": tf, "candle_open_utc": str(t), "entry_time_utc": str(entry_time),
                        "side": a.side, "entry": a.entry, "stop": a.stop, "target": a.target,
                        "source": "read from screenshot by Claude"}}
    if a.ohlc:
        out["candle_check"] = check_candle(sym, tf, t, a.ohlc)
    px = Prices(sym, m1=a.outcome)
    f = features(px, entry_time, a.side, a.entry, a.stop, a.target)
    out["features"] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                           int(v) if isinstance(v, (np.integer, np.bool_)) else v) for k, v in f.items()}
    if a.outcome and a.stop is not None and a.target is not None:
        r = resolve(px.m1, entry_time, a.side, a.entry, a.stop, a.target, max_bars=5 * 1440)
        out["outcome_m1"] = {k: (str(v) if isinstance(v, pd.Timestamp) else
                                 round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v) for k, v in r.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--tf", required=True)
    ap.add_argument("--time", required=True, help="UTC open time of the candle (YYYY-MM-DD HH:MM)")
    ap.add_argument("--entry-time", help="UTC entry time if not the close of --time candle")
    ap.add_argument("--side", required=True, choices=["long", "short"])
    ap.add_argument("--entry", type=float)
    ap.add_argument("--stop", type=float)
    ap.add_argument("--target", type=float)
    ap.add_argument("--ohlc", type=float, nargs=4, metavar=("O", "H", "L", "C"))
    ap.add_argument("--outcome", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = run(a)
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    assert symbol_of("OANDA:EURUSD") == "EURUSD" and symbol_of("PEPPERSTONE:DE40") == "GER40"
    main()
