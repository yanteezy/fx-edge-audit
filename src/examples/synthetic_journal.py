"""Synthetic FX / precious-metals trade journal with a KNOWN true P(win), shared by the 02 Math
example scripts (multiple_comparisons_fdr, probability_models, time_series_validation, calibration).

Everything here is invented (synthetic). Planted truth, on the logit scale:
  base -0.35
  setup:        breakout 0, pullback +0.30, reversal -0.25
  INTERACTION   breakout on metals (XAUUSD/XAGUSD) in the London-NY overlap: +1.20;
                breakout on metals outside the overlap: -0.40; breakout on FX: 0
  DRIFT         pullback edge: +0.80 for the first half of the journal, then fades linearly to -0.40
  news:         entry < 15 min before a high-impact release (NFP/CPI/FOMC): -0.50
  Friday:       -0.25
  trades_today: -0.12 per trade above 3 (overtrading)
  prev_result == loss: -0.20 (tilt)
  decoys (no effect): vol_regime, stop_atr, instrument inside its pair group, weekday other than Friday
Win pays +1.5 R, loss costs -1 R. Pip/lot sizing lives in src/fxutils.py, not here.
Run this file to print a summary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SETUPS = ["breakout", "pullback", "reversal"]
SESSIONS = ["asia", "london", "overlap", "ny"]  # overlap = London-NY overlap
INSTRUMENTS = {  # symbol: (pair_group, share of trades)
    "EURUSD": ("majors", 0.14), "GBPUSD": ("majors", 0.10), "USDJPY": ("majors", 0.08), "USDCHF": ("majors", 0.03),
    "AUDUSD": ("majors", 0.04), "USDCAD": ("majors", 0.03), "NZDUSD": ("majors", 0.02),
    "EURJPY": ("jpy_crosses", 0.07), "GBPJPY": ("jpy_crosses", 0.07), "EURGBP": ("other_crosses", 0.04),
    "XAUUSD": ("metals", 0.30), "XAGUSD": ("metals", 0.08)}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def make_journal(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / max(n - 1, 1)  # 0 → 1, chronological position
    syms = list(INSTRUMENTS)
    instrument = rng.choice(syms, n, p=[INSTRUMENTS[s][1] for s in syms])
    group = np.array([INSTRUMENTS[s][0] for s in instrument])
    setup = rng.choice(SETUPS, n, p=[0.45, 0.33, 0.22])
    session = rng.choice(SESSIONS, n, p=[0.15, 0.30, 0.30, 0.25])
    weekday = rng.choice(WEEKDAYS, n)
    news_min = np.round(np.minimum(rng.exponential(240, n), 2880))  # minutes to next high-impact release
    high_vol = rng.random(n) < 0.4
    stop_atr = np.round(rng.lognormal(0, 0.35, n), 2)
    trades_today = rng.integers(1, 9, n)

    metals, overlap, brk = group == "metals", session == "overlap", setup == "breakout"
    pull_edge = np.where(t < 0.5, 0.80, 0.80 - 2.40 * (t - 0.5))  # +0.8 → -0.4
    logit = (-0.35 + np.where(setup == "pullback", 0.30 + pull_edge, 0) + np.where(setup == "reversal", -0.25, 0)
             + np.where(brk & metals, np.where(overlap, 1.20, -0.40), 0)
             - 0.50 * (news_min < 15) - 0.25 * (weekday == "Fri")
             - 0.12 * np.clip(trades_today - 3, 0, None))
    win = np.zeros(n, int)
    prev = np.empty(n, object)
    true_p = np.zeros(n)
    for i in range(n):  # prev_result depends on the realised previous trade
        prev[i] = "none" if i == 0 else ("win" if win[i - 1] else "loss")
        true_p[i] = 1 / (1 + np.exp(-(logit[i] - 0.20 * (prev[i] == "loss"))))
        win[i] = rng.random() < true_p[i]
    return pd.DataFrame({
        "time": pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 365, n)), "D"),
        "instrument": instrument, "pair_group": group, "setup": setup, "session": session, "weekday": weekday,
        "news_min": news_min, "vol_regime": np.where(high_vol, "high", "low"), "stop_atr": stop_atr,
        "trades_today": trades_today, "prev_result": prev,
        "true_p": true_p, "win": win, "r": np.where(win == 1, 1.5, -1.0)})


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Main effects only (no interaction, no time) — what an analyst would build first."""
    X = pd.get_dummies(df[["setup", "session", "pair_group", "vol_regime", "weekday"]], drop_first=True, dtype=float)
    X["prev_loss"] = (df["prev_result"] == "loss").astype(float)  # first trade ("none") counts as not-a-loss
    X["news_min"] = df["news_min"].clip(upper=600)
    X["stop_atr"] = df["stop_atr"]
    X["trades_today"] = df["trades_today"]
    return X


if __name__ == "__main__":
    df = make_journal()
    pd.set_option("display.width", 200)
    print(df.head().to_string())
    print("n =", len(df), " win rate =", round(df.win.mean(), 3), " mean R =", round(df.r.mean(), 3))
    brk = df[df.setup == "breakout"]
    print(brk.groupby([brk.pair_group == "metals", brk.session == "overlap"])
          .agg(n=("win", "size"), wr=("win", "mean"), true_p=("true_p", "mean")).rename_axis(["metals", "overlap"]).round(3))
    half = np.where(np.arange(len(df)) < len(df) // 2, "1st", "2nd")
    print(df[df.setup == "pullback"].groupby(half[df.setup == "pullback"]).win.mean().round(3))
