"""Normalise a HauntedX public journal (raw API JSON) into the project schema.

Usage: python src/normalize_hauntedx.py <journal> <raw_dir>
  e.g. python src/normalize_hauntedx.py trader_a data/raw/trader_a/sample
Output: data/clean/<journal>.csv: ALL trades, with `in_scope` (FX/metals per ADR-003, GER40 per ADR-009) and
`exclude_reason`; analysis filters on in_scope. Schema: vault note `03 Data/Data Dictionary.md`.
Raw files are only read, never modified.
"""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fxutils as fx  # noqa: E402

CCY = {"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"}
METALS = {"XAU", "XAG", "XPT", "XPD"}
ALIASES = {"XAG": "XAGUSD", "XAU": "XAUUSD", "GOLD": "XAUUSD", "SILVER": "XAGUSD",
           "US100": "NAS100", "US30": "DJ30", "US500": "SPX500",
           "DE40": "GER40", "DAX": "GER40", "DAX40": "GER40", "GER30": "GER40", "DE30": "GER40"}
# Local working hours per centre (vault: FX Sessions and Kill Zones); DST handled by zoneinfo.
CENTRES = {"sydney": ("Australia/Sydney", 7, 16), "tokyo": ("Asia/Tokyo", 9, 18),
           "london": ("Europe/London", 8, 17), "ny": ("America/New_York", 8, 17)}
NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


def canon_symbol(s: str) -> str:
    s = s.upper().replace("/", "").strip()
    return ALIASES.get(s, s)


def in_scope(sym: str) -> bool:
    if sym in fx.INDICES:  # ADR-009
        return True
    if len(sym) != 6:
        return False
    base, quote = sym[:3], sym[3:]
    return (base in CCY and quote in CCY and base != quote) or (base in METALS and quote == "USD")


def is_open(centre: str, t_utc: datetime) -> bool:
    tz, start, end = CENTRES[centre]
    local = t_utc.astimezone(ZoneInfo(tz))
    return local.weekday() < 5 and start <= local.hour < end


def session(t_utc: datetime) -> str:
    o = {c: is_open(c, t_utc) for c in CENTRES}
    if o["london"] and o["ny"]:
        return "overlap_ldn_ny"
    if o["tokyo"] and o["london"]:
        return "overlap_tokyo_ldn"
    for c in ("london", "ny", "tokyo", "sydney"):
        if o[c]:
            return c
    return "off"


def fx_day(t_utc: datetime):
    """FX trading day: rolls at 17:00 New York (a trade at 18:00 NY Monday belongs to Tuesday)."""
    return (t_utc.astimezone(NY) + timedelta(hours=7)).date()


def minutes_to_rollover(t_utc: datetime) -> int:
    ny = t_utc.astimezone(NY)
    roll = ny.replace(hour=17, minute=0, second=0, microsecond=0)
    if ny >= roll:
        roll += timedelta(days=1)
    return int((roll - ny).total_seconds() // 60)


def num(v):
    return np.nan if v in (None, "") else float(v)


def text(h):
    return None if not h else html.unescape(re.sub(r"<[^>]+>", " ", h)).strip() or None


def load_raw(raw_dir: Path) -> tuple[list, dict]:
    """(items, session names) from public-API files or from a full journal export (export/data/export.json)."""
    exp = raw_dir / "export" / "data" / "export.json"
    if exp.exists():  # full export: same trade objects, side tables keyed by trade id (ADR-006 source)
        j = json.loads(exp.read_text(encoding="utf-8-sig"))
        tags = j.get("tradeTags") or {}
        items = [{"trade": {**t, "tagIds": [g["tagId"] if isinstance(g, dict) else g for g in tags.get(t["id"], [])]},
                  "allocations": j["tradeAllocations"].get(t["id"], []),
                  "imageCount": len(j["tradeImages"].get(t["id"], []))}
                 for t in j["trades"] if not t["deletedAt"]]
        return items, {s["id"]: s["name"] for s in j["library"].get("sessions", [])}
    items = json.loads((raw_dir / "trades.json").read_text(encoding="utf-8"))["items"]
    sessions = {s["id"]: s["name"] for s in
                json.loads((raw_dir / "library_sessions.json").read_text(encoding="utf-8"))["items"]}
    return items, sessions


def normalise(journal: str, raw_dir: Path) -> pd.DataFrame:
    items, sessions = load_raw(raw_dir)
    rows = []
    for it in items:
        t = it["trade"]
        sym = canon_symbol(t["symbol"])
        ok = in_scope(sym)
        entry = datetime.fromisoformat(t["entryAt"].replace("Z", "+00:00")).astimezone(UTC)
        pnl, risk, rr = num(t["pnlAmount"]), num(t["riskUsd"]), num(t["rr"])
        outcome = {"profit": "win", "loss": "loss", "be": "be"}[t["outcome"]]
        if not np.isnan(pnl) and not np.isnan(risk) and risk > 0:
            r, r_src = pnl / risk, "pnl/risk"
        elif not np.isnan(rr) and ((outcome == "loss" and rr > 0) or (outcome == "be" and abs(rr) > 0.1)):
            # some traders store the PLANNED reward:risk here; a loss can't be +3R, so R is unknown
            r, r_src = np.nan, "rr_conflict"
        elif not np.isnan(rr):
            r, r_src = rr, "rr_field"
        elif outcome == "be":
            r, r_src = 0.0, "be_outcome"
        else:
            r, r_src = np.nan, "missing"
        created = datetime.fromisoformat(t["createdAt"].replace("Z", "+00:00"))
        # shortcut: exactly 12:00:00 = "time not recorded" (a default seen in trader_b); an entry within
        # 5 min of record creation = the form's "now", i.e. logging time, usually after the exit (a closed
        # trade with its result is saved at once). Both rules are heuristics: see SIT-003.
        if entry.hour == 12 and entry.minute == 0 and entry.second == 0:
            time_quality = "placeholder"
        elif abs((created - entry).total_seconds()) < 300:
            time_quality = "likely_log_time"
        else:
            time_quality = "explicit"
        time_known = time_quality == "explicit"
        rows.append({
            "journal": journal, "trade_id": t["id"],
            "entry_time_utc": entry, "exit_time_utc": pd.NaT,
            "symbol_raw": t["symbol"], "symbol": sym,
            "pair_group": fx.pair_group(sym) if ok else None,
            "in_scope": ok, "exclude_reason": None if ok else "market out of scope (ADR-003, ADR-009)",
            "side": t["side"], "outcome": outcome, "time_quality": time_quality, "time_known": time_known,
            "created_at_utc": created, "is_be": bool(t["isBreakEven"]) or outcome == "be",
            "r": r, "r_source": r_src, "rr_field": rr,
            "rr_mismatch": bool(not np.isnan(rr) and r_src == "pnl/risk" and abs(rr - r) > 0.1),
            "pnl_usd": pnl, "risk_usd": risk, "risk_pct": num(t["riskPctOverride"]),
            "n_allocations": len(it["allocations"]),
            "commission_usd": sum(num(a["commission"]) for a in it["allocations"]) if it["allocations"] else np.nan,
            "entry_price": np.nan, "exit_price": np.nan, "stop_price": np.nan, "target_price": np.nan,
            "lots": np.nan, "pips": np.nan, "spread_pips": np.nan, "swap_usd": np.nan,
            "mae_r": np.nan, "mfe_r": np.nan, "timeframe": t["entryTimeframe"],
            "setup": t["modelId"], "tags": ";".join(t["tagIds"] or []) or None,
            "session_trader": sessions.get(t["sessionId"]),
            "session": session(entry) if time_known else None, "fx_day": fx_day(entry),
            "weekday": fx_day(entry).strftime("%a"),  # weekday of the FX day
            "hour_utc": entry.hour if time_known else np.nan,
            "is_friday": fx_day(entry).weekday() == 4,
            "min_to_rollover": minutes_to_rollover(entry) if time_known else np.nan,
            "follow_plan": t["followPlan"], "best_trade": t["bestTrade"],
            "notes": text(t["notesHtml"]), "links": " ".join(l["url"] for l in (t["links"] or [])) or None,
            "image_count": it.get("imageCount", 0),
        })
    df = pd.DataFrame(rows).sort_values("entry_time_utc", kind="stable").reset_index(drop=True)
    df["is_overlap"] = df["session"].str.startswith("overlap").astype("boolean")
    # win: realised R > 0 when R is known, otherwise the trader's label (be counts as not a win)
    df["win"] = np.where(df.r.notna(), df.r > 0, df.outcome == "win").astype(int)
    # Sequence features are computed within in-scope trades only: excluded markets are not part of the analysis.
    s = df[df.in_scope].copy()
    s["trade_seq_fx_day"] = s.groupby("fx_day").cumcount() + 1
    s["n_trades_fx_day"] = s.groupby("fx_day")["trade_id"].transform("size")
    s["prev_r"] = s["r"].shift(1)
    s["min_since_prev_entry"] = (s["entry_time_utc"].diff().dt.total_seconds() / 60).where(
        s["time_known"] & s["time_known"].shift(1, fill_value=False))
    return df.join(s[["trade_seq_fx_day", "n_trades_fx_day", "prev_r", "min_since_prev_entry"]])


def _self_check():
    u = lambda s: datetime.fromisoformat(s).replace(tzinfo=UTC)
    assert session(u("2026-07-15T13:30")) == "overlap_ldn_ny"   # summer: London till 16:00 UTC, NY from 12:00
    assert session(u("2026-12-15T12:30")) == "london"           # winter: NY opens 13:00 UTC
    assert session(u("2026-12-15T02:00")) == "tokyo"
    assert session(u("2026-12-19T12:00")) == "off"              # Saturday
    assert fx_day(u("2026-12-14T22:30")).isoformat() == "2026-12-15"  # after 17:00 NY -> next FX day
    assert minutes_to_rollover(u("2026-12-15T21:30")) == 30
    assert in_scope("EURUSD") and in_scope("GBPJPY") and in_scope("XAGUSD") and in_scope("GER40")
    assert not in_scope("NAS100") and canon_symbol("DE40") == "GER40"
    assert canon_symbol("XAG") == "XAGUSD"


if __name__ == "__main__":
    _self_check()
    journal, raw_dir = sys.argv[1], Path(sys.argv[2])
    out = Path(__file__).resolve().parents[1] / "data" / "clean" / f"{journal}.csv"
    df = normalise(journal, raw_dir)
    df.to_csv(out, index=False)
    sc = df[df.in_scope]
    print(f"{journal}: {len(df)} trades, in scope {len(sc)}, excluded {len(df) - len(sc)} "
          f"({df[~df.in_scope].symbol.value_counts().to_dict()})")
    print(f"  r missing: {sc.r.isna().sum()}, r_source: {sc.r_source.value_counts().to_dict()}, "
          f"rr_mismatch: {int(sc.rr_mismatch.sum())}, time_quality: {sc.time_quality.value_counts().to_dict()}")
    print(f"  -> {out}")
