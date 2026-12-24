"""Writes vault `03 Data/Market Feature Dictionary.md` from DOC + an example row (EURUSD M15 bar 2026-12-07 09:45 UTC).
Usage: python src/feature_dictionary.py"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from market_features import atr, load_bars  # noqa: E402

VAULT = Path(__file__).resolve().parents[1] / "docs/03 Data/Market Feature Dictionary.md"
EX_SYM, EX_TF, EX_T = "EURUSD", "M15", "2026-12-07 09:45"
# name -> (group, formula in plain words, parameters)
BLOCK = {
    "atr_pct": ("волатильність", "ATR / close × 100", "ATR Вайлдера 14"),
    "atr_rank500": ("волатильність", "перцентиль поточного ATR серед останніх 500 свічок (0–1)", "500, мін. 100"),
    "atr_ratio_5_50": ("волатильність", "ATR5 / ATR50: <1 стиск, >1 розширення", "5, 50"),
    "range_atr": ("волатильність", "(high − low) / ATR", ""),
    "range10_atr": ("волатильність", "(макс. high − мін. low за 10 свічок) / ATR", "10"),
    "regime": ("волатильність", "2 = висока волатильність (atr_rank500 ≥ 0.8), 1 = тренд (ADX ≥ 25), 0 = флет", "0.8, 25"),
    "dist_ema20": ("тренд", "(close − EMA20) / ATR", "EMA: α = 2/(n+1)"),
    "dist_ema50": ("тренд", "(close − EMA50) / ATR", ""), "dist_ema200": ("тренд", "(close − EMA200) / ATR", ""),
    "slope_ema20": ("тренд", "(EMA20 − EMA20 10 свічок тому) / ATR", "10"),
    "slope_ema50": ("тренд", "(EMA50 − EMA50 10 свічок тому) / ATR", "10"),
    "slope_ema200": ("тренд", "(EMA200 − EMA200 10 свічок тому) / ATR", "10"),
    "ema_stack": ("тренд", "+1 якщо EMA20 > EMA50 > EMA200, −1 якщо навпаки, інакше 0", ""),
    "pos_range20": ("структура", "(close − мін. low) / (макс. high − мін. low) за 20 свічок", "20"),
    "pos_range100": ("структура", "те саме за 100 свічок", "100"),
    "breakout20": ("структура", "+1 close вище макс. high попередніх 20 свічок, −1 нижче мін. low", "20"),
    "sweep20": ("структура", "−1 high пробив макс. 20 свічок, але close повернувся нижче (зняття максимумів); +1 дзеркально", "20"),
    "dist_swing_hi": ("структура", "(останній підтверджений свінг-максимум − close) / ATR", "фрактал 2+2 свічки, відомий через 2 свічки"),
    "dist_swing_lo": ("структура", "(close − останній свінг-мінімум) / ATR", "фрактал 2+2"),
    "higher_high": ("структура", "1 якщо останній свінг-максимум вищий за попередній", ""),
    "higher_low": ("структура", "1 якщо останній свінг-мінімум вищий за попередній", ""),
    "structure": ("структура", "+1 HH і HL, −1 LH і LL, 0 змішано", ""),
    "rsi14": ("імпульс", "RSI Вайлдера: 100 − 100/(1 + сер. ріст / сер. падіння)", "14"),
    "macd_hist_atr": ("імпульс", "(MACD − сигнальна) / ATR; MACD = EMA12 − EMA26, сигнальна = EMA9 від MACD", "12, 26, 9"),
    "adx14": ("імпульс", "ADX Вайлдера (сила тренду 0–100)", "14"),
    "di_plus": ("імпульс", "+DI = 100 × згладж. +DM / згладж. TR", "14"),
    "di_minus": ("імпульс", "−DI = 100 × згладж. −DM / згладж. TR", "14"),
    "di_diff": ("імпульс", "+DI − −DI", ""),
    "ret1_atr": ("імпульс", "(close − close 1 свічку тому) / ATR", ""), "ret3_atr": ("імпульс", "те саме за 3 свічки", ""),
    "ret6_atr": ("імпульс", "те саме за 6 свічок", ""), "ret12_atr": ("імпульс", "те саме за 12 свічок", ""),
    "ret24_atr": ("імпульс", "те саме за 24 свічки", ""),
    "streak": ("імпульс", "серія свічок одного кольору зі знаком (+3 = третя зелена поспіль)", ""),
    "body_frac": ("свічка", "(close − open) / (high − low)", ""),
    "upper_wick": ("свічка", "(high − max(open, close)) / (high − low)", ""),
    "lower_wick": ("свічка", "(min(open, close) − low) / (high − low)", ""),
    "body_atr": ("свічка", "(close − open) / ATR", ""),
    "engulfing": ("свічка", "+1 бичаче поглинання (зелене тіло покриває попереднє червоне), −1 ведмеже", ""),
    "pin_bar": ("свічка", "+1 тіло ≤ 1/3 діапазону, нижня тінь ≥ 60%, верхня ≤ 15%; −1 дзеркально", "1/3, 0.6, 0.15"),
    "doji": ("свічка", "1 якщо |тіло| ≤ 10% діапазону", "0.1"),
    "inside_bar": ("свічка", "1 якщо high < попереднього high і low > попереднього low", ""),
}
OTHER = {
    "dist_day_hi": ("локація", "(макс. дня до цієї свічки − close) / ATR; день FX з 17:00 NY", ""),
    "dist_day_lo": ("локація", "(close − мін. дня) / ATR", ""), "day_range_atr": ("локація", "діапазон дня до цієї свічки / ATR", ""),
    "dist_pdh": ("локація", "(PDH − close) / ATR; PDH = максимум попереднього дня FX", ""),
    "dist_pdl": ("локація", "(close − PDL) / ATR", ""), "above_pdh": ("локація", "1 якщо close > PDH", ""),
    "below_pdl": ("локація", "1 якщо close < PDL", ""),
    "dist_week_hi": ("локація", "(макс. тижня до цієї свічки − close) / ATR", ""), "dist_week_lo": ("локація", "(close − мін. тижня) / ATR", ""),
    "dist_prev_week_hi": ("локація", "(макс. попереднього тижня − close) / ATR", ""),
    "dist_prev_week_lo": ("локація", "(close − мін. попереднього тижня) / ATR", ""),
    "asia_range_atr": ("локація", "діапазон Азії (00–07 Лондон) на цю хвилину / ATR", "00–07 London"),
    "asia_pos": ("локація", "(close − мін. Азії) / діапазон Азії; >1 вище, <0 нижче", ""),
    "asia_done": ("локація", "1 якщо Азію вже завершено (після 07:00 Лондон)", ""),
    "dist_vwap": ("локація", "(close − VWAP дня) / ATR; VWAP = Σ(типова ціна × тіковий обсяг) / Σ обсяг з 17:00 NY", "tick_volume"),
    "dist_round": ("локація", "(close − найближчий круглий рівень) / ATR", "EURUSD/GBPUSD 0.0050, XAUUSD 10, GER40 100"),
    "dist_round_abs": ("локація", "|dist_round|", ""),
    "hour_london": ("час", "година закриття свічки за Лондоном (дробова)", ""), "weekday": ("час", "день тижня, 0 = понеділок", ""),
    "overlap_ldn_ny": ("час", "1 якщо відкриті і Лондон (08–16:30), і Нью-Йорк (08–17 NY)", ""),
    "session": ("час", "0 Азія (<07 Лондон), 1 Лондон, 2 перетин, 3 Нью-Йорк, 4 пізній вечір", ""),
    "min_to_rollover": ("час", "хвилин до 17:00 NY (ролловер)", ""), "min_to_week_close": ("час", "хвилин до п'ятниці 17:00 NY", ""),
    "holiday": ("час", "1 у федеральне свято США, 24–26.12, 31.12, 1.01", "USFederalHolidayCalendar"),
    "holiday_next_day": ("час", "1 якщо завтра свято", ""),
    "usd_ret6_pct": ("міжринкові", "рух USD проти EUR і GBP за 6 свічок, % (замінник DXY: в охопленні лише ці мажори)", "6"),
    "usd_ret24_pct": ("міжринкові", "те саме за 24 свічки", "24"),
    "gold_usd_corr100": ("міжринкові", "кореляція 1-свічкових змін XAUUSD і USD-проксі за 100 свічок", "100"),
}
for s in ("EURUSD", "GBPUSD", "XAUUSD", "GER40"):
    for k, w in (("ret6_atr", "рух за 6 свічок у власному ATR"), ("ret24_atr", "рух за 24 свічки"), ("slope_ema50", "нахил EMA50")):
        OTHER[f"{s}_{k}"] = ("міжринкові", f"{s}: {w} у той самий момент (немає для самого інструмента)", "")


def main():
    d = pd.read_parquet(ROOT / "data" / "features" / f"{EX_SYM}_{EX_TF}.parquet")
    row = d[d["time"] == pd.Timestamp(EX_T, tz="UTC")].iloc[0]
    fmt = lambda v: "—" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) and not float(v).is_integer() else f"{v:.0f}")
    b = load_bars(EX_SYM, EX_TF); b["atr"] = atr(b)
    r = b[b["time"] == pd.Timestamp(EX_T, tz="UTC")].iloc[0]
    n_feat = d.shape[1] - 2
    lines = ["---", "type: concept", "status: draft", "tags: [trading/data]", "created: 2026-12-09", "updated: 2026-12-09",
             'sources: ["[[ADR-012 Transition to market model]]", "[[Labels]]", "[[Price Data]]"]', "---",
             "# Ознаки моделі ринку (словник)", "",
             f"Код: `fx-edge-audit/src/market_features.py` → `data/features/<SYMBOL>_<TF>.parquet`. Нотатку згенеровано `src/feature_dictionary.py`. **{n_feat} ознак** на кожну закриту свічку M15 і H1.",
             "Старі ознаки угод (v4) описано в [[Feature Dictionary]]. Вони лишаються як історія.", "",
             "## Правила (Факт)",
             "- **Тільки минуле.** Ознака свічки використовує лише свічки з часом закриття не пізніше за закриття цієї свічки, тобто за момент «входу» в [[Labels]]. Самоперевірка: ознаки, пораховані на всій базі й на базі, обрізаній на 2025-03-12 10:00, збігаються для 5 000 свічок перед обрізанням. Якби якась ознака заглядала вперед, результати б розійшлися.",
             f"- **Мультитаймфрейм.** Блок із {len(BLOCK)} ознак (таблиця 1) рахується на M15, H1, H4 і D1 і має префікс `m15_`, `h1_`, `h4_`, `d1_`. Береться остання закрита свічка кожного ТФ. H4 будується з H1 за сіткою від півночі сервера (17:00 NY). D1 — день FX.",
             "- **Відстані** вимірюються в ATR того ТФ, до якого належить ознака. ATR — Вайлдера, 14. Усі формули стандартні й написані в Python, без зовнішніх індикаторів.",
             "- **Новини:** ознак поки немає, бо немає дозволеного джерела календаря ([[ADR-006 Data source policy]]).",
             "- **Міжринкові ознаки:** серед інструментів в охопленні є тільки EURUSD і GBPUSD, тому проксі DXY рахується лише з них. Значення порожнє, якщо інший ринок у цей момент закритий (GER40 вночі).", "",
             f"## Приклад: {EX_SYM} {EX_TF}, свічка {EX_T}–10:00 UTC",
             f"Open {r['open']:.5f}, high {r['high']:.5f}, low {r['low']:.5f}, close {r['close']:.5f}, ATR14 = {r['atr']:.6f}.", ""]
    day = b[(b["time"] >= pd.Timestamp("2026-12-03 22:00", tz="UTC")) & (b["time"] < pd.Timestamp("2026-12-04 22:00", tz="UTC"))]
    pdh = day["high"].max()
    lines += ["**Ручний розрахунок двох ознак:**",
              f"- `m15_range_atr` = (high − low) / ATR = ({r['high']:.5f} − {r['low']:.5f}) / {r['atr']:.6f} = **{(r['high'] - r['low']) / r['atr']:.3f}**. У таблиці: {fmt(row['m15_range_atr'])}.",
              f"- `dist_pdh`: попередній день FX — п'ятниця 04.12 (з 03.12 22:00 до 04.12 22:00 UTC), його максимум {pdh:.5f}. (PDH − close) / ATR = ({pdh:.5f} − {r['close']:.5f}) / {r['atr']:.6f} = **{(pdh - r['close']) / r['atr']:.3f}**. У таблиці: {fmt(row['dist_pdh'])}.", ""]
    lines += ["## 1. Блок одного таймфрейму (×4: m15_, h1_, h4_, d1_)", "| Ознака | Група | Формула | Параметри | Приклад m15 / h1 / h4 / d1 |", "|---|---|---|---|---|"]
    for k, (g, f, p) in BLOCK.items():
        ex = " / ".join(fmt(row[f"{t}_{k}"]) for t in ("m15", "h1", "h4", "d1"))
        lines.append(f"| `{k}` | {g} | {f} | {p} | {ex} |")
    lines += ["", "## 2. Локація, час, міжринкові", "| Ознака | Група | Формула | Параметри | Приклад |", "|---|---|---|---|---|"]
    for k, (g, f, p) in OTHER.items():
        key = k if k in row.index else f"x_{k}"
        lines.append(f"| `{key}` | {g} | {f} | {p} | {fmt(row[key]) if key in row.index else '—'} |")
    documented = {f"{t}_{k}" for t in ("m15", "h1", "h4", "d1") for k in BLOCK} | set(OTHER) | {f"x_{k}" for k in OTHER} | {"time", "close_time"}
    missing = [c for c in d.columns if c not in documented]
    assert not missing, f"undocumented features: {missing}"
    VAULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {VAULT.name}: {n_feat} features documented")


if __name__ == "__main__":
    main()
