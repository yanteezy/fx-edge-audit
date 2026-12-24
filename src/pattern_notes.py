"""Write one vault note per tested hypothesis (05 Patterns/<journal>/) from analyze_journal.py results.

Usage: python src/pattern_notes.py <journal> <prefix> [results_label]    e.g. trader_a TA
  results_label: a variant folder, e.g. trader_b_conflict_as_loss (sensitivity run)
Reads data/results/<journal>/tests.csv; overwrites only the notes it generated (frontmatter `generated: true`).
Not-tested groups (n < 8 on discovery) get no note: they are listed in the journal's Slices analysis note.
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ROOT / "docs" / "05 Patterns"

# Why it could work / why it could be an illusion, per hypothesis family (first matching regex wins).
EXPLAIN = [
    (r"^symbol=|^group=", "Метод трейдера може краще пасувати до поведінки інструмента (трендовість, реакція на "
     "рівні, ліквідність); метали рухаються ширше, і ціль у 2R досягається частіше.",
     "Кілька десятків угод за 5 місяців — це один ринковий режим; частка угод на інструменті залежить від того, "
     "що трейдер тоді торгував, а не від переваги."),
    (r"^side=", "Напрям може збігатися з домінантним трендом періоду (сильний долар / слабкий євро, фунт), "
     "тому шорти частіше доходять до цілі.", "Це властивість ринку за ці 5 місяців, а не трейдера: в інший режим "
     "перевага напрямку зникне або перевернеться."),
    (r"^session_trader=", "Ліквідність і волатильність різних сесій різні; сетап може працювати на відкритті "
     "Лондона чи Нью-Йорка й не працювати в тонкій Азії.", "Мітку сесії трейдер ставить сам, і вона погано "
     "збігається з часом входу (SIT-003); малі групи."),
    (r"^weekday=", "Різна поведінка ринку в дні тижня (п'ятничне закриття позицій, новини в середу).",
     "Ефекти днів тижня — класична знахідка через множинні порівняння; на 10–30 угодах на день це майже "
     "напевно шум."),
    (r"^risk_pct", "Більший ризик може означати вищу впевненість у сетапі (кращі угоди) або, навпаки, "
     "емоційне рішення (гірші угоди).", "Ризик у % записано не скрізь, а розмір змінювався з ростом рахунку; "
     "зв'язок може йти через період, а не через розмір."),
    (r"trade of FX day|day with", "Друга і наступні угоди дня можуть бути догоном (гірше) або продовженням "
     "вдалої ідеї (краще).", "Час входу часто = час запису (SIT-003), тож порядок угод у дні неточний; "
     "«день з 2+ угодами» частково відомий лише після закриття дня."),
    (r"^after", "Після збитку трейдер може ставати обережнішим і вибірковішим (краще) або мститися ринку "
     "(гірше); після виграшу — надмірна впевненість.", "Послідовність угод залежить від неточного часу запису; "
     "ефект «після» на кількох десятках угод легко виникає випадково."),
    (r" & ", "Взаємодія: інструмент може працювати лише в певному напрямку чи сесії.",
     "Взаємодії ділять і так малу вибірку на ще менші частини; з багатьох комбінацій якась завжди виглядатиме "
     "сильною."),
]

STATUS_TEXT = {
    "confirmed": "пройшло FDR на навчальній частині і має той самий знак ефекту на відкладених даних",
    "hypothesis": "сирий p < 0.10 і той самий знак на відкладених даних, але FDR не пройдено — лише спостерігати",
    "insufficient_oos": "пройшло FDR, але на відкладених даних замало угод групи (< 5) для перевірки",
    "rejected": "доказів немає: на навчальній частині p ≥ 0.10 або на відкладених даних ефект змінив знак. "
                "Це не доказ, що ефекту немає, — даних замало, щоб його побачити",
}


def slug(s: str) -> str:
    s = s.replace("<=", " le ").replace(">", " gt ").replace("=", " ").replace("&", "and").replace("+", "plus")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\- ]", "", s)).strip()


def f(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}" if nd else str(x)


def note(row: pd.Series, journal: str, prefix: str, today: str, variant: str = "") -> tuple[str, str]:
    h = row["hypothesis"]
    why, alt = next((w, a) for pat, w, a in EXPLAIN if re.search(pat, h))
    title = f"{prefix} {slug(h)}"
    p = lambda v: "—" if np.isnan(v) else f"{v:.3f}"
    sign = "краще" if row["disc_effect_r"] > 0 else "гірше"
    statement = (f"{journal}: угоди «{h}» дають у середньому на {abs(row['disc_effect_r']):.2f}R {sign}, "
                 f"ніж решта (навчальна частина, n = {int(row['disc_n'])}).")
    fm = {
        "type": "pattern", "status": row["status"], "generated": "true", "tags": "[trading/pattern]",
        "created": today, "updated": today, "sources": "[]", "journals": f"[{journal}]",
        "statement": f'"{statement}"', "n": int(row["full_n"]),
        "effect_wr": round(float(row["disc_effect_wr"]), 3), "effect_r": round(float(row["disc_effect_r"]), 3),
        "ci_low": round(float(row["disc_ci_low"]), 3), "ci_high": round(float(row["disc_ci_high"]), 3),
        "p_raw": round(float(row["p_raw"]), 4), "p_adj": round(float(row["p_adj"]), 4),
        "oos_n": int(row["oos_n"]),
        "oos_effect_r": None if np.isnan(row["oos_effect_r"]) else round(float(row["oos_effect_r"]), 3),
        "oos_passed": bool(row["status"] == "confirmed"),
        "script": "fx-edge-audit/src/analyze_journal.py",
    }
    fm_txt = "\n".join(f"{k}: {'' if v is None else v}" for k, v in fm.items())
    body = f"""---
{fm_txt}
---
# {title}

> [!important] Формулювання
> {statement}

{variant}**Статус: `{row['status']}`** — {STATUS_TEXT[row['status']]}. Правила: [[ADR-005 Analysis protocol holdout and FDR]].

## Вибірка й ефект (усі {int(row['full_n'] + row['full_rest_n'])} угод, описово)
| | n | Win rate (95% Вілсон) | Expectancy (R) |
|---|---|---|---|
| Група | {int(row['full_n'])} | {row['full_wr']:.0%} ({row['full_wr_low']:.0%}–{row['full_wr_high']:.0%}) | {row['full_mean_r']:.2f} |
| Решта | {int(row['full_rest_n'])} | {row['full_rest_wr']:.0%} | {row['full_rest_mean_r']:.2f} |

## Перевірка (навчальна частина → відкладені дані)
| | n групи | Ефект, R (група − решта) | 95% ДІ ефекту (bootstrap) | p (перестановки) | p (FDR) |
|---|---|---|---|---|---|
| Навчальна (перші 70%) | {int(row['disc_n'])} | {f(row['disc_effect_r'])} | {f(row['disc_ci_low'])} … {f(row['disc_ci_high'])} | {p(row['p_raw'])} | {p(row['p_adj'])} |
| Відкладена (останні 30%) | {int(row['oos_n'])} | {f(row['oos_effect_r'])} | — | — | — |

Різниця win rate на навчальній частині: {row['disc_effect_wr']:+.0%}.

## Можливе пояснення
Гіпотеза. {why}

## Альтернативне пояснення
{alt}

> [!warning] Обмеження
> Один трейдер, {int(row['full_n'] + row['full_rest_n'])} угод; ціни, стоп і час виходу в джерелі відсутні ([[Data Dictionary]]). Аналіз: [[{journal} — Summary]].
"""
    return slug(title), body


if __name__ == "__main__":
    journal, prefix = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else journal
    variant = "" if label == journal else (
        f"> [!warning] Варіант аналізу `{label}`" + chr(10) +
        "> Угоди з невідомим R (`rr_conflict`, [[ADR-004 Journal data cleaning rules]]) прийнято за −1R "
        "(збиток) / 0R (беззбиток). Мітка виграшу відома для всіх угод; припущено лише розмір збитку." + chr(10) * 2)
    t = pd.read_csv(ROOT / "data" / "results" / label / "tests.csv")
    out = PATTERNS / journal
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.md"):  # regenerate: remove only notes this script wrote
        if "generated: true" in old.read_text(encoding="utf-8")[:400]:
            old.unlink()
    today = date.today().isoformat()
    tested = t[t["status"] != "not_tested"]
    for _, row in tested.iterrows():
        name, body = note(row, journal, prefix, today, variant)
        (out / f"{name}.md").write_text(body, encoding="utf-8")
    print(f"{len(tested)} pattern notes -> {out}; statuses {tested['status'].value_counts().to_dict()}")
