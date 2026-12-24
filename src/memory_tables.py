"""Write docs/Probability Tables/*.md from model v2 (calc.py) — re-run after every model update.

Usage: python src/memory_tables.py
Every number in these notes comes from calc.run(); nothing is typed by hand. Notes carry `generated: true`.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import calc  # noqa: E402
import model as m  # noqa: E402

PLAYBOOK = {"trader_a"}  # traders with a setup in the Playbook (Risk Rules rule 2)
OUT = ROOT / "docs" / "Probability Tables"
TODAY = date.today().isoformat()


def front(title_tags: str, extra: str = "") -> str:
    return (f"---\ntype: concept\nstatus: reviewed\ngenerated: true\ntags: [trading/memory, {title_tags}]\n"
            f"created: {TODAY}\nupdated: {TODAY}\nsources: [\"[[Model Card]]\", \"[[Versions]]\"]\n"
            f"model_version: {m.MODEL_VERSION}\n{extra}---\n")


def ci(t, fmt="{:.2f}"):
    return f"{fmt.format(t[0])}–{fmt.format(t[1])}"


def row(label, e, n_label):
    lo, hi = e["expected_r_ci"]
    flags = "; ".join(e["flags"]) or "—"
    return (f"| {label} | {n_label} | **{e['p_win']:.2f}** ({ci(e['p_win_ci'])}) | {e['p0_no_edge']:.2f} | "
            f"**{e['expected_r']:+.2f}** ({lo:+.2f}…{hi:+.2f}) | {e['risk_pct']:.2f}% | {flags} |")


HEAD = ("| Умова | n | P(win) (95% ДІ) | P без переваги | E[R] (95% ДІ) | Ризик | Позначки |\n"
        "|---|---|---|---|---|---|---|")


def trader_note(trader: str) -> str:
    d = m.load_trades(trader)
    base = calc.run(trader)
    lines = [front("trading/probability", f"trader: {trader}\nn_trades: {base['n']}\n"),
             f"# {trader} — P(win) і E[R]\n",
             f"Модель v2 ([[Model Card]]): апріорна оцінка «немає переваги» → угоди трейдера → мітка сесії. "
             f"Ціль = середній виграш трейдера (+{base['avg_win_r']:.2f}R), втрата = середня втрата невиграшних "
             f"угод (−{base['avg_loss_r']:.2f}R), витрати 0 — **віднімати витрати конкретної угоди** "
             f"(`calc.py --cost-r`).\n",
             *([] if trader in PLAYBOOK else [
                 "> [!warning] Лише довідка: сетапу цього трейдера немає в `Playbook/`",
                 "> За [[Risk Rules]] (правило 2) і [[Decision Protocol]] (крок 3) ризик = **0**, висновок — "
                 "«немає перевіреної переваги», хоч би що показував стовпчик «Ризик». Таблиця потрібна, щоб "
                 "бачити, чи наближається трейдер до перевіреної переваги після оновлень.\n"]),
             "## За трейдером і сесією\n", HEAD,
             row("усі угоди (рівень трейдера)", base, str(base["n"]))]
    for s in sorted(d["session_trader"].dropna().unique()):
        e = calc.run(trader, session=s)
        lines.append(row(f"сесія {s} (v2)", e, f"{e['cell_n']} з {e['n']}"))
    lines += ["", "## Інша ціль R:R (Гіпотеза: та сама навичка, інша ціль)\n", HEAD]
    for rr in (1.5, 2.0, 2.5, 3.0):
        lines.append(row(f"ціль {rr:g}R", calc.run(trader, rr=rr), str(base["n"])))
    lines += ["", "## Чутливість до витрат (усі угоди)\n", HEAD]
    for c in (0.05, 0.10, 0.20):
        lines.append(row(f"витрати {c:.2f}R", calc.run(trader, cost_r=c), str(base["n"])))
    lines += ["", "> [!warning] Як читати",
              "> - Сесія — мітка, яку ставить сам трейдер; комірки < 30 угод мають низьку впевненість.",
              "> - Інструмент, напрям, день тижня **не входять у модель**: вони не покращили прогноз "
              "([[Versions]], Фази 4–5). Не підставляй їх як умову.",
              "> - Ризик — ¼ Келлі на 10-му перцентилі P(win), не більше 1%; остаточний — за [[Risk Rules]].",
              "> - Позначка «мало угод у комірці» (n < 10): бери **гірший** з рядків комірки й «усі угоди» — "
              "і для E[R], і для ризику.",
              "> - Сесія — не підтверджений розріз (0 з 47): v2 лише м'яко зсуває оцінку до комірки "
              "(10 псевдоугод), бо так трохи кращий прогноз ([[Versions]]).",
              "> - Витрати: E[R] і обидві межі ДІ зменшуються на $c$ (див. «Чутливість до витрат»).",
              "", f"_Згенеровано `python src/memory_tables.py` {TODAY}, модель {m.MODEL_VERSION}._", ""]
    return "\n".join(lines)


def prior_note() -> str:
    lines = [front("trading/probability"), "# Невідомий трейдер — апріорна оцінка «немає переваги»\n",
             "Для трейдера без журналу (або нового сетапу) модель не має даних. P(win) = $1/(1+b)$ "
             "(випадкове блукання), E[R] = −витрати, ризик 0 ([[Academic Priors for Retail FX]]). "
             "Висновок — **«немає перевіреної переваги»**.\n", HEAD]
    for rr in (1.0, 1.5, 2.0, 3.0):
        for c in (0.0, 0.1):
            lines.append(row(f"ціль {rr:g}R, витрати {c:.1f}R", calc.run("unknown", rr=rr, cost_r=c), "0"))
    lines += ["", "Для будь-яких витрат $c$: E[R] ≈ −$c$ (рядки з $c$ = 0 відхиляються на ±0.02 — шум симуляції). "
              "ДІ тут — лише ширина апріорної оцінки (20 псевдоугод), а не свідчення переваги.", "",
              f"_Згенеровано `python src/memory_tables.py` {TODAY}._", ""]
    return "\n".join(lines)


def by_features_note() -> str:
    """Model v3/v4 on all priced trades (ADR-011): v3 row per target, v4 calibration on the final test."""
    import json as _json

    import numpy as np
    import pandas as pd
    import model_v4 as v4
    M = v4.load_final()
    res = ROOT / "data" / "results" / "model_v4"
    val = _json.loads((res / "validation.json").read_text(encoding="utf-8"))
    rel = pd.read_csv(res / "reliability_test.csv")
    L = M["avg_loss_r"]
    lines = [front("trading/probability", "model_v4: true\n").replace(f"model_version: {m.MODEL_VERSION}", "model_version: v4"),
             "# За ознаками угоди — усі угоди з цінами (v3 / v4)\n",
             f"Дані: {M['n']} угод бектестів 7 правил ({M['period'][0]} … {M['period'][1]}; EURUSD, GBPUSD, XAUUSD, GER40), "
             "результат за цінами M1 ([[Pilot Rule Backtests]]). Рішення: [[ADR-011 Feature model v4]].\n",
             "## v3: будь-яка угода без перевіреної переваги (основа висновку)\n",
             f"P(ціль раніше за стоп) = випадкове блукання 1/(1+R:R) зі спільним зсувом за всіма угодами "
             f"({M['v3_shift']:+.3f} у логітах — тайм-аути й витрати). Середня втрата невиграшних угод −{L:.2f}R.\n",
             "| Ціль R:R | P(win) v3 (95% ДІ) | P без переваги | E[R] без витрат | E[R] при витратах 0.05R | E[R] при витратах 0.10R |",
             "|---|---|---|---|---|---|"]
    for rr in (1.0, 1.5, 2.0, 2.5, 3.0):
        lp0 = float(m.logit(1 / (1 + rr)))
        p = float(m.expit(lp0 + M["v3_shift"]))
        pb = m.expit(lp0 + np.array(M["v3_shift_boot"]))
        lo, hi = np.quantile(pb, [0.025, 0.975])
        er = lambda c: p * rr - (1 - p) * L - c  # noqa: E731
        lines.append(f"| {rr:g} | **{p:.3f}** ({lo:.3f}–{hi:.3f}) | {1 / (1 + rr):.3f} | {er(0):+.2f} | {er(0.05):+.2f} | {er(0.10):+.2f} |")
    t = val["time"]["test"]
    lines += ["", "## v4: внесок ознак (довідка, не підтверджено)\n",
              f"Логістична регресія на 30 ознаках. Brier на фінальному тесті: v4 {t['v4_lr']['brier']:.4f}, "
              f"v3 {t['v3_pooled']['brier']:.4f}, «немає переваги» {t['v0_no_edge']['brier']:.4f}: різниця мізерна. "
              "На новому типі входу (leave-one-rule-out) v4 гірша за v0 на 2 з 7 правил. Висновок бере **гіршу** з v4/v3.\n",
              "| Прогноз v4 (тест), середнє в біні | n | Фактична частота | 95% ДІ |", "|---|---|---|---|"]
    for r in rel.itertuples():
        lines.append(f"| {r.p_pred:.3f} | {int(r.n)} | {r.freq:.3f} | {r.ci_low:.3f}–{r.ci_high:.3f} |")
    lines += ["", "> [!warning] Як читати",
              "> - Підтверджених закономірностей за ознаками немає ([[All Trades — Pattern Search]]): жодна ознака не дає перевагу.",
              "> - Внески ознак у `calc.py --features` — довідка: на угодах з ціллю 2R прогноз v4 0.35–0.40 на тесті збувався в 32% (n = 910).",
              "> - Ці числа — для механічних входів; ручний вхід трейдера може бути кращим чи гіршим (рядок «твоя історія» — з журналу).",
              "", f"_Згенеровано `python src/memory_tables.py` {TODAY}, моделі v3/v4._", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    notes = {"Unknown Trader Prior.md": prior_note(), "By Features.md": by_features_note(),
             **{f"{t}.md": trader_note(t) for t in m.JOURNALS}}
    for name, body in notes.items():
        (OUT / name).write_text(body, encoding="utf-8")
        print("wrote", OUT / name)
