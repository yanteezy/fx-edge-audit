"""Worked numbers for the vault folder `01 Foundations/Market Specifics/`.

All prices are ILLUSTRATIVE round numbers (not market data). Every number quoted in those notes
comes from this script. Run: python src/examples/market_specifics_examples.py
"""
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fxutils as fx  # noqa: E402

PX = {"EURUSD": 1.0850, "GBPUSD": 1.2700, "USDJPY": 150.00, "USDCHF": 0.8800,
      "GBPJPY": 190.50, "XAUUSD": 2500.00, "XAGUSD": 30.00}
# ESMA retail leverage caps (Annex I of the 2018 decision): 30:1 if both currencies are in
# {USD, EUR, JPY, GBP, CAD, CHF}; 20:1 other FX pairs and gold; 10:1 other commodities (silver).
ESMA_MAJOR = {"USD", "EUR", "JPY", "GBP", "CAD", "CHF"}


def esma_leverage(symbol):
    base, quote = fx.split(symbol)
    if base == "XAU":
        return 20
    if base in fx.METALS:
        return 10
    return 30 if {base, quote} <= ESMA_MAJOR else 20


def notional_usd(symbol, lots):
    sp = fx.spec(symbol)
    units = sp["contract_size"] * lots              # in base currency (or oz for metals)
    return fx.convert(units * PX[symbol], sp["quote"], "USD", PX)


def currency_exposure(positions):
    """positions: list of (symbol, direction +1 long / -1 short, risk_R). Long base = +R on base, -R on quote."""
    out = {}
    for sym, d, r in positions:
        base, quote = fx.split(sym)
        out[base] = out.get(base, 0) + d * r
        out[quote] = out.get(quote, 0) - d * r
    return out


def session_flags(ts_utc):
    """Business hours 08:00-17:00 local (Tokyo 09-18) in each centre; DST via IANA zones."""
    def open_(tz, start=8, end=17):
        h = ts_utc.astimezone(ZoneInfo(tz)).hour
        return ts_utc.astimezone(ZoneInfo(tz)).weekday() < 5 and start <= h < end
    f = {"sydney": open_("Australia/Sydney"), "tokyo": open_("Asia/Tokyo", 9, 18),
         "london": open_("Europe/London"), "ny": open_("America/New_York")}
    f["overlap_ldn_ny"] = f["london"] and f["ny"]
    ny = ts_utc.astimezone(ZoneInfo("America/New_York"))
    roll = ny.replace(hour=17, minute=0, second=0, microsecond=0)
    f["min_to_rollover"] = round(((roll - ny) % timedelta(days=1)).total_seconds() / 60)
    return f


def dst_starts_ends(year, tz):
    z, out, prev = ZoneInfo(tz), [], None
    d = date(year, 1, 1)
    while d.year == year:
        off = datetime(d.year, d.month, d.day, 12, tzinfo=z).utcoffset()
        if prev is not None and off != prev:
            out.append(d.isoformat())
        prev, d = off, d + timedelta(days=1)
    return out


def main():
    print("== 1. Pip value, 1 lot, USD account ==")
    for s in ("EURUSD", "USDJPY", "GBPJPY", "XAUUSD", "XAGUSD"):
        print(f"{s}: pip {fx.spec(s)['pip_size']}, contract {fx.spec(s)['contract_size']}, "
              f"pip value ${fx.pip_value(s, 1, 'USD', PX):.2f}")
    print(f"EURUSD, EUR account: EUR {fx.pip_value('EURUSD', 1, 'EUR', PX):.2f} per pip per lot")

    print("\n== 2. Position size (equity $10,000, risk 1%) + ESMA margin ==")
    for s, stop in (("EURUSD", 20), ("USDJPY", 25), ("GBPJPY", 40), ("XAUUSD", 50)):
        ps = fx.position_size(s, 10_000, 1.0, stop, "USD", PX)
        n = notional_usd(s, ps["lots"])
        lev = esma_leverage(s)
        print(f"{s}: stop {stop} pips -> {ps['lots']} lot (raw {ps['raw_lots']:.4f}), "
              f"risk ${ps['actual_risk_money']:.2f}; notional ${n:,.2f}; ESMA {lev}:1 -> margin ${n / lev:,.2f}")
    for s in ("AUDUSD", "EURGBP", "XAGUSD"):
        print(f"ESMA cap {s}: {esma_leverage(s)}:1")

    print("\n== 3. Margin level / 50% close-out (EURUSD 0.5 lot, equity $10,000) ==")
    used = notional_usd("EURUSD", 0.5) / 30
    print(f"used margin ${used:,.2f}; margin level {100 * 10_000 / used:.0f}%; "
          f"close-out when equity < ${used / 2:,.2f}, i.e. after a loss of ${10_000 - used / 2:,.2f} "
          f"= {(10_000 - used / 2) / fx.pip_value('EURUSD', 0.5):.0f} pips")
    max_lots = 10_000 * 30 / notional_usd("EURUSD", 1.0)
    used_hi = notional_usd("EURUSD", 2.5) / 30
    print(f"max lots at 30:1 = {max_lots:.2f}; over-levered 2.5 lots -> margin ${used_hi:,.2f}, "
          f"margin level {100 * 10_000 / used_hi:.0f}%, close-out after "
          f"{(10_000 - used_hi / 2) / fx.pip_value('EURUSD', 2.5):.0f} pips adverse")

    print("\n== 4. Costs in R (spread, commission $7/lot round turn, slippage, swap) ==")
    cases = [("EURUSD", 10, 0.2, 7, 0.2, -7, 0), ("EURUSD", 50, 0.2, 7, 0.2, -7, 3),
             ("XAUUSD", 10, 3, 7, 1, -25, 0), ("XAUUSD", 50, 3, 7, 1, -25, 3),
             ("XAUUSD", 300, 3, 7, 1, -25, 3)]
    for s, stop, spr, com, slip, swap, nights in cases:
        c = fx.costs_in_r(s, stop, spr, com, swap, nights, slip, "USD", PX)
        print(f"{s} stop {stop}: " + ", ".join(f"{k} {v:.3f}" for k, v in c.items()))
    c = fx.costs_in_r("EURUSD", 10, 3.0, 7, 0, 0, 0.2, "USD", PX)
    print(f"EURUSD stop 10, rollover spread 3.0 pips: total_r {c['total_r']:.3f}")

    print("\n== 5. Weekend gap in R ==")
    entry, stop_pips, sunday_open = 1.0850, 20, 1.0815
    gap_loss = fx.pips_between("EURUSD", entry, sunday_open)
    print(f"long {entry}, stop {stop_pips} pips, Sunday open {sunday_open}: loss {gap_loss:.0f} pips = "
          f"{gap_loss / stop_pips:.2f}R (planned 1R)")

    print("\n== 6. Net currency exposure ==")
    pos = [("EURUSD", +1, 1.0), ("GBPUSD", +1, 1.0), ("USDCHF", -1, 1.0)]
    ex = currency_exposure(pos)
    print(ex)
    assert ex == {"EUR": 1.0, "USD": -3.0, "GBP": 1.0, "CHF": 1.0}
    pos2 = [("EURUSD", +1, 1.0), ("EURJPY", -1, 0.5), ("XAUUSD", +1, 1.0)]
    print(currency_exposure(pos2))

    print("\n== 7. Gold/silver ratio, stop in ATR ==")
    print(f"GSR = {PX['XAUUSD'] / PX['XAGUSD']:.1f}")
    print(f"stop_dist_atr: EURUSD stop 15 pips / ATR(14,H1) 10 pips = {15 / 10:.2f}; "
          f"XAUUSD stop 50 pips / ATR(14,H1) 120 pips = {50 / 120:.2f}")

    print("\n== 8. DST switch dates and session flags ==")
    for y in (2026, 2027):
        for tz in ("America/New_York", "Europe/London", "Australia/Sydney"):
            print(y, tz, dst_starts_ends(y, tz))
    for ts in ("2026-03-16T13:15", "2026-04-16T13:15", "2026-01-15T22:10", "2026-07-15T21:10"):
        t = datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)
        print(ts, "UTC ->", session_flags(t))
    t = datetime(2026, 3, 16, 13, 15, tzinfo=timezone.utc)
    assert session_flags(t)["overlap_ldn_ny"]  # US already on EDT, UK still GMT
    for ts in ("2026-01-15", "2026-07-15"):
        ny17 = datetime.fromisoformat(ts + "T17:00").replace(tzinfo=ZoneInfo("America/New_York"))
        print(ts, "17:00 New York =", ny17.astimezone(timezone.utc).strftime("%H:%M UTC"))
    for ts, h, m, tz in (("2026-01-15", 8, 30, "America/New_York"), ("2026-07-15", 8, 30, "America/New_York"),
                         ("2026-01-15", 14, 0, "America/New_York"), ("2026-07-15", 14, 0, "America/New_York"),
                         ("2026-01-15", 14, 15, "Europe/Berlin"), ("2026-07-15", 14, 15, "Europe/Berlin"),
                         ("2026-01-15", 12, 0, "Europe/London"), ("2026-07-15", 12, 0, "Europe/London")):
        local = datetime.fromisoformat(ts).replace(hour=h, minute=m, tzinfo=ZoneInfo(tz))
        print(f"{ts} {h:02d}:{m:02d} {tz} = {local.astimezone(timezone.utc):%H:%M} UTC")


if __name__ == "__main__":
    main()
