"""One table of all analysed trades -> data/unified/trades.parquet (vault `03 Data/Unified Trades.md`).

Usage: python src/unify.py
Sources: journals in data/clean/ (FX/metals + GER40, ADR-003/ADR-009) and backtests in data/backtests/ (src/backtest.py).
Journal trades have no prices: price fields stay empty. Journals with an explicit entry time get market-context
features (f_*, the last M15 close stands in for the entry, `f_price_entry_proxy`); stop/target features stay empty.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "unified" / "trades.parquet"
COLS = ["source_type", "group", "trade_id", "symbol", "side", "entry_time_utc", "time_quality", "entry", "stop",
        "target", "exit", "outcome", "r_gross", "r_net", "r_source", "mae_r", "mfe_r", "duration_min",
        "session_label", "risk_pct", "has_prices", "price_check", "cost_note"]


def journals() -> pd.DataFrame:
    parts = []
    for f in sorted((ROOT / "data" / "clean").glob("*.csv")):
        d = pd.read_csv(f, parse_dates=["entry_time_utc"])
        d = d[d["in_scope"]]
        parts.append(pd.DataFrame({
            "source_type": "journal", "group": d["journal"], "trade_id": d["trade_id"], "symbol": d["symbol"],
            "side": d["side"], "entry_time_utc": d["entry_time_utc"], "time_quality": d["time_quality"],
            "entry": d["entry_price"], "stop": d["stop_price"], "target": d["target_price"], "exit": d["exit_price"],
            "outcome": d["outcome"], "r_gross": d["r"], "r_net": np.nan, "r_source": d["r_source"],
            "mae_r": d["mae_r"], "mfe_r": d["mfe_r"], "duration_min": np.nan,
            "session_label": d["session_trader"], "risk_pct": d["risk_pct"],
            "has_prices": d["entry_price"].notna() & d["stop_price"].notna(),
            "price_check": "no_prices", "cost_note": "journal records no costs: r_net unknown",
        }))
    return pd.concat(parts, ignore_index=True)[COLS]


def journal_features(u: pd.DataFrame) -> pd.DataFrame:
    from features import Prices, features  # local: needs the price base
    rows, cache = {}, {}
    for i, r in u[(u["time_quality"] == "explicit")].iterrows():
        try:
            px = cache.setdefault(r["symbol"], Prices(r["symbol"]))
            rows[i] = {f"f_{k}": v for k, v in features(px, r["entry_time_utc"], r["side"]).items()}
        except (ValueError, FileNotFoundError):
            continue
    return u.join(pd.DataFrame.from_dict(rows, orient="index"))


def backtests() -> pd.DataFrame:
    parts = [pd.read_parquet(f) for f in sorted((ROOT / "data" / "backtests").glob("*.parquet"))]
    if not parts:
        return pd.DataFrame()
    b = pd.concat(parts, ignore_index=True)
    return b.assign(time_quality="explicit", r_source="price_m1", session_label=None, risk_pct=np.nan,
                    has_prices=True, price_check="resolved_on_m1", cost_note="spread+slippage ≈ demo p95, no commission")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    j = journal_features(journals())
    b = backtests()
    u = pd.concat([j, b], ignore_index=True) if len(b) else j
    u = u.sort_values(["entry_time_utc", "group"], kind="stable").reset_index(drop=True)
    assert u["trade_id"].is_unique and u["side"].isin(["long", "short"]).all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    u.to_parquet(OUT, index=False)
    g = u.groupby(["source_type", "group"])
    print(pd.DataFrame({"n": g.size(), "r_known": g["r_gross"].count(), "with_prices": g["has_prices"].sum(),
                        "explicit_time": g["time_quality"].apply(lambda s: (s == "explicit").sum()),
                        "from": g["entry_time_utc"].min().dt.date, "to": g["entry_time_utc"].max().dt.date}).to_string())
    print(u["symbol"].value_counts().to_dict(), "->", OUT)
