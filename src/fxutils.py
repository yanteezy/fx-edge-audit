"""FX, precious-metals and GER40 helpers: pips, lots, pip value, position size, costs in R.

Symbols are 6-letter codes BASEQUOTE (EURUSD, USDJPY, XAUUSD). Prices of other pairs needed for
currency conversion are passed as `rates = {"GBPUSD": 1.27, "USDJPY": 150.0, ...}`.
Metal pip/contract sizes differ between brokers: the defaults below are typical values, pass
`pip_size=` / `contract_size=` to match your broker's specification.
Vault note: `02 Math/Code Reference.md`.
"""
from __future__ import annotations

import math

FX_CONTRACT = 100_000
# Typical retail specs (verify with the broker): gold 100 oz with a "pip" of 0.1 USD,
# silver 5000 oz with a pip of 0.01 USD, platinum/palladium 100 oz with a pip of 0.1 USD.
METALS = {"XAU": (100, 0.1), "XAG": (5000, 0.01), "XPT": (100, 0.1), "XPD": (100, 0.1)}
# Index CFDs in scope (ADR-009): quote currency, contract (money per point per lot), "pip" = 1 index point.
# GER40 matches the MT5 MetaQuotes-Demo DE40 spec (contract_size 1, EUR); brokers differ, pass contract_size=.
INDICES = {"GER40": ("EUR", 1.0, 1.0)}
MAJORS = {"EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"}


def split(symbol: str) -> tuple[str, str]:
    s = symbol.upper().replace("/", "")
    if s in INDICES:
        return s, INDICES[s][0]
    if len(s) != 6:
        raise ValueError(f"expected a 6-letter symbol like EURUSD, got {symbol!r}")
    return s[:3], s[3:]


def spec(symbol: str, pip_size: float | None = None, contract_size: float | None = None) -> dict:
    base, quote = split(symbol)
    if base in METALS:
        c, p = METALS[base]
    elif base in INDICES:
        c, p = INDICES[base][1:]
    else:
        c, p = FX_CONTRACT, 0.01 if quote == "JPY" else 0.0001
    c = c if contract_size is None else contract_size
    p = p if pip_size is None else pip_size
    if c <= 0 or p <= 0:
        raise ValueError("pip_size and contract_size must be > 0")
    return {"base": base, "quote": quote, "contract_size": c, "pip_size": p}


def pair_group(symbol: str) -> str:
    base, quote = split(symbol)
    s = base + quote
    if base in INDICES:
        return "indices"
    if base in METALS:
        return "metals"
    if s in MAJORS:
        return "majors"
    return "jpy_crosses" if quote == "JPY" else "other_crosses"


def pips_between(symbol: str, price_a: float, price_b: float, **spec_kw) -> float:
    return round(abs(price_a - price_b) / spec(symbol, **spec_kw)["pip_size"], 6)  # drop float noise


def convert(amount: float, from_ccy: str, to_ccy: str, rates: dict | None = None) -> float:
    """Convert via a direct pair, its inverse, or a cross through USD."""
    if from_ccy == to_ccy:
        return amount
    rates = {k.upper().replace("/", ""): v for k, v in (rates or {}).items()}
    if from_ccy + to_ccy in rates:
        return amount * rates[from_ccy + to_ccy]
    if to_ccy + from_ccy in rates:
        return amount / rates[to_ccy + from_ccy]
    if "USD" not in (from_ccy, to_ccy):
        return convert(convert(amount, from_ccy, "USD", rates), "USD", to_ccy, rates)
    raise KeyError(f"need a rate for {from_ccy}{to_ccy} or {to_ccy}{from_ccy}")


def pip_value(symbol: str, lots: float = 1.0, account_ccy: str = "USD", rates: dict | None = None,
              price: float | None = None, **spec_kw) -> float:
    """Money value of a 1-pip move for `lots`, in the account currency.
    `price` (the symbol's own price) is used when the account currency is the base currency."""
    sp = spec(symbol, **spec_kw)
    in_quote = sp["pip_size"] * sp["contract_size"] * lots
    rates = dict(rates or {})
    if price is not None:
        rates.setdefault(sp["base"] + sp["quote"], price)
    return convert(in_quote, sp["quote"], account_ccy, rates)


def position_size(symbol: str, equity: float, risk_pct: float, stop_pips: float, account_ccy: str = "USD",
                  rates: dict | None = None, price: float | None = None, lot_step: float = 0.01,
                  min_lot: float = 0.01, **spec_kw) -> dict:
    """Lots so that hitting the stop loses `risk_pct` % of equity, rounded DOWN to `lot_step`
    (never risk more than planned). lots = 0 when even `min_lot` would exceed the risk budget."""
    if stop_pips <= 0:
        raise ValueError("stop_pips must be > 0: no stop, no position size")
    risk_money = equity * risk_pct / 100
    per_lot = stop_pips * pip_value(symbol, 1.0, account_ccy, rates, price, **spec_kw)
    raw = risk_money / per_lot
    lots = math.floor(raw / lot_step + 1e-9) * lot_step
    lots = round(lots, 8) if lots >= min_lot else 0.0
    return {"lots": lots, "raw_lots": raw, "risk_money": risk_money,
            "actual_risk_money": lots * per_lot, "actual_risk_pct": 100 * lots * per_lot / equity}


def costs_in_r(symbol: str, stop_pips: float, spread_pips: float = 0.0, commission_per_lot: float = 0.0,
               swap_per_lot_night: float = 0.0, nights: int = 0, slippage_pips: float = 0.0,
               account_ccy: str = "USD", rates: dict | None = None, price: float | None = None,
               **spec_kw) -> dict:
    """Trading costs as a fraction of 1 R (initial risk). Lot size cancels out, so this is per trade.
    commission_per_lot: round-turn, account currency. swap_per_lot_night: as the broker quotes it,
    + = credited, - = charged (so a positive swap reduces the cost). All results are costs: > 0 hurts."""
    if stop_pips <= 0:
        raise ValueError("stop_pips must be > 0")
    money = commission_per_lot or (swap_per_lot_night and nights)
    r_money = stop_pips * pip_value(symbol, 1.0, account_ccy, rates, price, **spec_kw) if money else 1.0  # 1 R per lot
    out = {"spread_r": spread_pips / stop_pips, "slippage_r": slippage_pips / stop_pips,
           "commission_r": commission_per_lot / r_money, "swap_r": -swap_per_lot_night * nights / r_money}
    out["total_r"] = sum(out.values())
    return out
