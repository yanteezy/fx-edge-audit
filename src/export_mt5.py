"""Export price history from a running MT5 terminal -> data/prices/<SYMBOL>/<TF>.parquet (UTC).

READ-ONLY. The terminal is reached only through the whitelist `api` below: initialize/shutdown, terminal and
account *info*, symbol info and rates. No trading call (order sending/checking, positions, orders, history
deals) is imported or referenced; `_self_check` fails if one appears in this file.
Stored bars are never changed: a run only prepends older bars and appends new CLOSED bars (`merge` asserts it).
Usage (Python <= 3.14 venv, MetaTrader5 has no 3.15 wheel):
    .venv/Scripts/python src/export_mt5.py probe      # symbol names, server, time offset
    .venv/Scripts/python src/export_mt5.py export     # history from FROM, all symbols x timeframes + specs.json
    .venv/Scripts/python src/update_prices.py         # daily: new closed bars only
    .venv/Scripts/python src/export_mt5.py swaps      # refresh swap fields in specs.json only
Vault note: `03 Data/Price Data.md`.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import MetaTrader5 as _mt5

READ_ONLY = ["initialize", "shutdown", "last_error", "terminal_info", "account_info", "version",
             "symbols_get", "symbol_info", "symbol_info_tick", "symbol_select", "copy_rates_range",
             "TIMEFRAME_M1", "TIMEFRAME_M5", "TIMEFRAME_M15", "TIMEFRAME_H1", "TIMEFRAME_D1"]
api = SimpleNamespace(**{n: getattr(_mt5, n) for n in READ_ONLY})
del _mt5  # nothing outside the whitelist is reachable from here on

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "prices"
WANTED = ["EURUSD", "GBPUSD", "XAUUSD", "GER40"]  # instruments in scope of the market model (ADR-012)
BROKER_NAME = {"GER40": "DE40"}  # MetaQuotes-Demo: "Germany 40 Index"
TFS = {"M1": api.TIMEFRAME_M1, "M5": api.TIMEFRAME_M5, "M15": api.TIMEFRAME_M15, "H1": api.TIMEFRAME_H1,
       "D1": api.TIMEFRAME_D1}  # H4 is built from H1 (same server-midnight grid), not downloaded
TF_LEN = {"M1": timedelta(minutes=1), "M5": timedelta(minutes=5), "M15": timedelta(minutes=15),
          "H1": timedelta(hours=1), "D1": timedelta(days=1)}
CHUNK = {"M1": 31, "M5": 92, "M15": 366, "H1": 3660, "D1": 36600}  # days per request
UTC = timezone.utc
FROM = {"M1": datetime(2020, 1, 1, tzinfo=UTC), "M5": datetime(2018, 1, 1, tzinfo=UTC),
        "M15": datetime(2018, 1, 1, tzinfo=UTC), "H1": datetime(2010, 1, 1, tzinfo=UTC),
        "D1": datetime(2010, 1, 1, tzinfo=UTC)}  # user (2026-12-09): the years already exported are enough


def _self_check():
    banned = ["order" + "_send", "order" + "_check", "positions" + "_", "orders" + "_", "history" + "_deals",
              "history" + "_orders", "order" + "_calc"]
    src = Path(__file__).read_text(encoding="utf-8")
    assert not any(b in src for b in banned), "trading call referenced: export must stay read-only"
    wk = to_utc(pd.Series([pd.Timestamp("2026-12-07").value // 10**9, pd.Timestamp("2026-07-06").value // 10**9]))
    assert [str(x) for x in wk] == ["2026-12-06 22:00:00+00:00", "2026-07-05 21:00:00+00:00"]  # week opens, winter/summer
    t = pd.to_datetime(["2026-12-07 08:45", "2026-12-07 09:00", "2026-12-07 09:15", "2026-12-07 09:30"], utc=True)
    old, fresh = pd.DataFrame({"time": t[1:2], "x": [1]}), pd.DataFrame({"time": t, "x": [0, 9, 2, 3]})
    d, n_old, n_new = merge(old, fresh, "M15", pd.Timestamp("2026-12-07 09:40", tz="UTC"))
    assert d["x"].tolist() == [0, 1, 2] and (n_old, n_new) == (1, 1)  # stored bar kept, forming 09:30 bar skipped
    d, _, _ = merge(None, fresh, "M15", pd.Timestamp("2026-12-07 09:40", tz="UTC"))
    assert d["x"].tolist() == [0, 9, 2]


def match_symbols() -> dict:
    """Wanted name -> broker name (exact, else name with a suffix/prefix, shortest wins)."""
    names = [s.name for s in api.symbols_get() or []]
    out = {}
    for w in WANTED:
        if BROKER_NAME.get(w) in names:
            out[w] = BROKER_NAME[w]
            continue
        cands = [n for n in names if n == w] or sorted((n for n in names if re.fullmatch(rf"\W?{w}[\W\w]{{0,6}}", n)), key=len)
        out[w] = cands[0] if cands else None
    return out


def to_utc(server_seconds) -> pd.Series:
    """Server clock = New York time + 7 h (UTC+2 winter / UTC+3 summer, switching with US DST).
    Verified on EURUSD H1 2020-2026: every week opens at 00:00 server time in both seasons (Price Data note).
    DST switches fall on Sunday 02:00 New York, when FX is closed, so no bar is ambiguous."""
    ny = pd.to_datetime(server_seconds, unit="s") - pd.Timedelta(hours=7)
    return ny.dt.tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC")


def fetch(sym: str, tf: str, since: datetime) -> pd.DataFrame:
    """Backwards in chunks from now until `since` or 3 empty chunks in a row (start of the broker's history)."""
    parts, empty, end = [], 0, datetime.now(UTC) + timedelta(days=1)
    while empty < 3 and end > since:
        start = max(end - timedelta(days=CHUNK[tf]), since)
        r = api.copy_rates_range(sym, TFS[tf], start, end)
        if r is not None and len(r) > 1:
            parts.append(pd.DataFrame(r)); empty = 0
        else:
            empty += 1
        end = start
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts)
    d["time"] = to_utc(d["time"])
    return d.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def merge(old: pd.DataFrame | None, fresh: pd.DataFrame, tf: str, now: pd.Timestamp):
    """Stored rows + older bars before them + new bars after them that are already closed."""
    closed = fresh[fresh["time"] + TF_LEN[tf] <= now]
    if old is None:
        return closed.reset_index(drop=True), 0, len(closed)
    older = closed[closed["time"] < old["time"].min()][old.columns]
    newer = closed[closed["time"] > old["time"].max()][old.columns]
    d = pd.concat([older, old, newer], ignore_index=True)
    assert d.iloc[len(older):len(older) + len(old)].reset_index(drop=True).equals(old.reset_index(drop=True))
    assert d["time"].is_monotonic_increasing and d["time"].is_unique  # stored rows are never changed
    return d, len(older), len(newer)


def sync(w: str, b: str, tf: str, full: bool) -> None:
    """full: history from FROM[tf] (backfill + append); else only bars since the last stored one."""
    f = OUT / w / f"{tf}.parquet"
    old = pd.read_parquet(f) if f.exists() else None
    if old is None and not full:
        print(w, tf, "no file: run export first", flush=True); return
    since = FROM[tf] if full else old["time"].max().to_pydatetime() - timedelta(days=3)  # overlap: server-clock offset
    fresh = fetch(b, tf, since)
    if fresh.empty:
        print(w, tf, "nothing returned", api.last_error(), flush=True); return
    d, n_old, n_new = merge(old, fresh, tf, pd.Timestamp.now(tz="UTC"))
    if n_old + n_new == 0:
        print(w, tf, "up to date", d["time"].max(), flush=True); return
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    d.to_parquet(tmp, index=False)
    tmp.replace(f)
    print(w, tf, f"older +{n_old}, newer +{n_new}, now {len(d)} bars {d['time'].min()} -> {d['time'].max()}", flush=True)


def swaps(s) -> dict:
    """Overnight swap as the terminal shows it today (swap_mode 1 = points per lot); triple day 3 = Wednesday."""
    return {"swap_long": s.swap_long, "swap_short": s.swap_short, "swap_mode": s.swap_mode,
            "swap_rollover3days": s.swap_rollover3days, "swaps_read_utc": datetime.now(UTC).isoformat()}


def spread_stats(w: str, point: float) -> dict:
    """Bar spread from M15 (points and price units): all history, last 365 days, median by year."""
    f = OUT / w / "M15.parquet"
    if not f.exists():
        return {}
    d = pd.read_parquet(f, columns=["time", "spread"])
    last = d[d["time"] > d["time"].max() - pd.Timedelta(days=365)]["spread"]
    q = lambda s, p: round(float(s.quantile(p)), 1)
    return {"spread_points_median_all": q(d["spread"], .5), "spread_points_p95_all": q(d["spread"], .95),
            "spread_points_median_365d": q(last, .5), "spread_points_p95_365d": q(last, .95),
            "spread_price_p95_365d": round(q(last, .95) * point, 10),
            "spread_points_median_by_year": {int(y): float(s.median()) for y, s in d.groupby(d["time"].dt.year)["spread"]}}


def connect() -> dict:
    _self_check()
    if not api.initialize():
        sys.exit(f"MT5 initialize failed: {api.last_error()}")
    sym = match_symbols()
    for b in sym.values():
        if b:
            api.symbol_select(b, True)  # adds to Market Watch so history can be requested; not a trade
    return sym


if __name__ == "__main__":
    sym = connect()
    try:
        acc, term = api.account_info(), api.terminal_info()
        info = {"company": acc.company, "server": acc.server, "terminal": term.name, "build": api.version()[1],
                "maxbars": term.maxbars}
        print(json.dumps({**info, "server_clock": "New York + 7h", "symbols": sym}, indent=1), flush=True)
        if sys.argv[1:] == ["export"]:
            specs = {"source": info, "server_clock": "New York + 7h (UTC+2 winter, UTC+3 summer)",
                     "exported_utc": datetime.now(UTC).isoformat(),
                     "spread_note": "MT5 bar spread on the demo feed, points; costs use the 365-day p95", "symbols": {}}
            for w, b in sym.items():
                if not b:
                    print(w, "not found at broker", flush=True); continue
                for tf in TFS:
                    sync(w, b, tf, full=True)
                s = api.symbol_info(b)
                specs["symbols"][w] = {"broker_name": b, "point": s.point, "digits": s.digits,
                                       "contract_size": s.trade_contract_size, "tick_size": s.trade_tick_size,
                                       "tick_value": s.trade_tick_value, "spread_now_points": s.spread,
                                       "currency_profit": s.currency_profit, **swaps(s), **spread_stats(w, s.point)}
            (OUT / "specs.json").write_text(json.dumps(specs, indent=1, default=str), encoding="utf-8")
        elif sys.argv[1:] == ["swaps"]:  # refresh swaps only, every other field of specs.json kept
            specs = json.loads((OUT / "specs.json").read_text(encoding="utf-8"))
            for w, b in sym.items():
                if b and w in specs["symbols"]:
                    specs["symbols"][w].update(swaps(api.symbol_info(b)))
            (OUT / "specs.json").write_text(json.dumps(specs, indent=1, default=str), encoding="utf-8")
    finally:
        api.shutdown()
