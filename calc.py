"""Trade-setup calculator (Phase 6, model v2). Research tool, not financial advice.

Examples:
  python calc.py --trader trader_a
  python calc.py --trader trader_b --session London --rr 2
  python calc.py --trader unknown --rr 2 --symbol EURUSD --stop-pips 20 --spread-pips 1 --commission-per-lot 7
  python calc.py --trader trader_a --json
  python calc.py --features trade.json --cost-r 0.06      # model v4: features from src/chart_to_data.py
Output: P(win) with 95% interval, expected R with interval, recommended max risk (1/4 Kelly at the 10th
percentile of P(win), capped at 1%), and flags. Vault note: `06 Model/Calculator.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import fxutils as fx  # noqa: E402
import model as m  # noqa: E402


def positive(s):
    v = float(s)
    if v <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return v


def nonneg(s):
    v = float(s)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def run(trader: str, rr=None, session=None, cost_r=0.0, seed=0) -> dict:
    flags = []
    if trader == "unknown":
        if session:
            raise SystemExit("--session needs a known trader: an unknown trader has no session history")
        f = m.fit([])
        flags.append("невідомий трейдер: апріорна оцінка «немає переваги» (Academic Priors)")
    else:
        d = m.load_trades(trader)
        f = m.fit(d["r"].to_numpy())
        if session:
            known = sorted(d["session_trader"].dropna().unique())
            if session not in known:
                raise SystemExit(f"session must be one of {known}")
            cell = d.loc[d["session_trader"] == session, "r"].to_numpy()
            f = m.cell_fit(f, cell)
            if len(cell) < m.MIN_CELL_N:
                flags.append(f"мало угод у комірці «{session}» (n = {len(cell)} < {m.MIN_CELL_N}): "
                             "оцінка ненадійна — брати гірший з рядків комірки й трейдера загалом")
    est = m.estimate(f, rr=rr, cost_r=cost_r, seed=seed)
    est["flags"] = flags + est["flags"]
    est["model_version"] = "v0" if trader == "unknown" else "v2" if session else "v1"  # see Versions note
    est.update({"trader": trader, "session": session})
    return est


def fmt(e: dict) -> str:
    lo, hi = e["p_win_ci"]
    elo, ehi = e["expected_r_ci"]
    n_eff = e["cell_n"] if e["cell_n"] is not None else e["n"]
    conf = ("низька" if n_eff < 30 or (hi - lo) > 0.25 or e["flags"]
            else "середня" if (hi - lo) > 0.12 else "висока")
    return "\n".join([
        f"Модель: {e['model_version']} · трейдер: {e['trader']}" + (f" · сесія: {e['session']}" if e["session"] else ""),
        f"P(win): {e['p_win']:.2f} (95% ДІ: {lo:.2f}–{hi:.2f}), n = {e['n']}"
        + (f" (у комірці {e['cell_n']})" if e["cell_n"] is not None else "")
        + f"; без переваги було б {e['p0_no_edge']:.2f}",
        f"Ціль / збиток: +{e['avg_win_r']:.2f}R / −{e['avg_loss_r']:.2f}R · витрати {e['cost_r']:.3f}R",
        f"Очікуваний результат: {e['expected_r']:+.2f} R (ДІ: {elo:+.2f}…{ehi:+.2f})"
        + (f"; P(E[R] > 0) = {e['p_er_positive']:.0%}" if e["n"] else " — лише ширина апріорної оцінки, не доказ"),
        f"Рекомендований макс. ризик: {e['risk_pct']:.2f}% депозиту (¼ Келлі на 10-му перцентилі P(win), ≤ 1%)",
        f"Впевненість: {conf}",
        "Позначки: " + ("; ".join(e["flags"]) if e["flags"] else "немає"),
    ])


def fmt_v4(e: dict) -> str:
    lo, hi = e["p_win_ci"]
    elo, ehi = e["expected_r_ci"]
    v3 = e["v3"]
    pc = "; ".join(f"{k} {v:+.1f} в.п." for k, v in list(e["contrib_pp"].items())[:6]) or "—"
    return "\n".join([
        f"Модель: v4 (ознаки, {e['n']} угод з цінами) · для висновку: {e['decision_model']} (гірша з v4/v3, ADR-011)",
        f"P(win) v4: {e['p_win']:.2f} (95% ДІ: {lo:.2f}–{hi:.2f}); v3 (усі угоди, без ознак): {v3['p_win']:.2f} "
        f"({v3['p_win_ci'][0]:.2f}–{v3['p_win_ci'][1]:.2f}); без переваги було б {e['p0_no_edge']:.2f}",
        f"Ціль / збиток: +{e['rr']:.2f}R / −{e['avg_loss_r']:.2f}R · витрати {e['cost_r']:.3f}R",
        f"Очікуваний результат v4: {e['expected_r']:+.2f} R (ДІ: {elo:+.2f}…{ehi:+.2f}); v3: {v3['expected_r']:+.2f} R",
        f"Ризик: {e['risk_pct']:.2f}% — підтвердженої закономірності за ознаками немає → «немає перевіреної переваги»",
        f"Внесок ознак у P(win): {pc}",
        "Підтверджені закономірності: немає (05 Patterns/All trades, ADR-010)",
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trader", choices=[*m.JOURNALS, "unknown"])
    ap.add_argument("--features", help="JSON from src/chart_to_data.py (model v4)")
    ap.add_argument("--rr", type=positive, help="target reward:risk (default: the trader's average win)")
    ap.add_argument("--session", help="trader's session label, e.g. London (model v2 cell)")
    ap.add_argument("--cost-r", type=nonneg, help="total costs in R; or give --symbol and --stop-pips")
    ap.add_argument("--symbol")
    ap.add_argument("--stop-pips", type=float)
    ap.add_argument("--spread-pips", type=float, default=0.0)
    ap.add_argument("--commission-per-lot", type=float, default=0.0)
    ap.add_argument("--slippage-pips", type=float, default=0.0)
    ap.add_argument("--price", type=float, help="symbol price, needed for pip value of USDxxx pairs")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not (a.trader or a.features):
        ap.error("give --trader or --features")
    if a.symbol and a.cost_r is not None:
        ap.error("give either --cost-r or --symbol/--stop-pips, not both")
    if a.symbol and a.stop_pips is None:
        ap.error("--symbol needs --stop-pips to convert spread/commission into R")
    cost = a.cost_r or 0.0
    if a.symbol:
        cost = fx.costs_in_r(a.symbol, a.stop_pips, spread_pips=a.spread_pips, slippage_pips=a.slippage_pips,
                             commission_per_lot=a.commission_per_lot, price=a.price)["total_r"]
    if a.features:
        import model_v4
        j = json.loads(Path(a.features).read_text(encoding="utf-8"))
        e = model_v4.predict(j.get("features", j), cost_r=cost)
        # no confirmed feature pattern (ADR-010) = no verified edge -> risk 0 (Decision Protocol, table «Як вибрати висновок»)
        e["risk_pct"] = 0.0
        print(json.dumps(e, ensure_ascii=False, indent=1, default=float) if a.json else fmt_v4(e))
        raise SystemExit(0)
    e = run(a.trader, a.rr, a.session, cost)
    print(json.dumps(e, ensure_ascii=False, indent=1, default=float) if a.json else fmt(e))
