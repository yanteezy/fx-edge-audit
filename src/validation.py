"""Validation protocol of the market model (ADR-013): time split, purging/embargo, baselines, metrics.

Split (same calendar for every instrument): train < 2024-01-01 <= validation < 2025-07-01 <= test (looked at ONCE).
Validation is scored walk-forward in 3 half-year folds; each fold's model sees only rows whose label window
(close_time + horizon) plus a 1-day embargo ends before the fold starts (purging: labels overlap up to 3 days).
Baselines per instrument x TF x (X, Y, horizon): A = unconditional class frequencies on the data before the fold,
B = random walk: P(up first) = Y/(X+Y) * (1 - p_none), P(down first) = X/(X+Y) * (1 - p_none), p_none from A.
Metrics: 3-class Brier (lower = better), log loss, Brier skill score vs the stronger baseline, 95% CI by weekly
block bootstrap (rows of one week are resampled together because their labels overlap).
Usage: python src/validation.py   -> data/results/market_baselines.csv (baselines on the validation folds)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labels import HORIZONS, LEVELS, first_touch  # noqa: E402

TRAIN_END = pd.Timestamp("2024-01-01", tz="UTC")
TEST_START = pd.Timestamp("2025-07-01", tz="UTC")
FOLDS = [(pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
         for a, b in (("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"), ("2025-01-01", "2025-07-01"))]
EMBARGO = pd.Timedelta(days=1)
CLASSES = ["up", "down", "none"]
SYMBOLS = ["EURUSD", "GBPUSD", "XAUUSD", "GER40"]


def period(close_time: pd.Series) -> pd.Series:
    return pd.Series(np.select([close_time < TRAIN_END, close_time < TEST_START], ["train", "val"], "test"),
                     index=close_time.index)


def usable_before(close_time: pd.Series, start: pd.Timestamp, horizon: str) -> pd.Series:
    """Rows a model may learn from when predicting from `start` on: label window + embargo ends before start."""
    return close_time + pd.Timedelta(minutes=HORIZONS[horizon]) + EMBARGO <= start


def onehot(y: pd.Series) -> np.ndarray:
    return np.stack([(y == c).to_numpy(float) for c in CLASSES], axis=1)


def brier(p: np.ndarray, y: pd.Series) -> np.ndarray:
    """Per-row 3-class Brier score (0 = perfect; always 1/3 each gives 0.667 for any outcome)."""
    return ((p - onehot(y)) ** 2).sum(axis=1)


def logloss(p: np.ndarray, y: pd.Series) -> np.ndarray:
    return -np.log(np.clip((p * onehot(y)).sum(axis=1), 1e-6, 1))


def base_uncond(y_train: pd.Series) -> np.ndarray:
    return np.array([(y_train == c).mean() for c in CLASSES])


def base_rw(x: float, y: float, p_none: float) -> np.ndarray:
    return np.array([y / (x + y) * (1 - p_none), x / (x + y) * (1 - p_none), p_none])


def block_ci(values: np.ndarray, week: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling whole weeks."""
    df = pd.DataFrame({"v": values, "w": week}).groupby("w")["v"].agg(["sum", "count"])
    s, c = df["sum"].to_numpy(), df["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n_boot, len(s)))
    means = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bss_ci(b_model: np.ndarray, b_base: np.ndarray, week: np.ndarray) -> tuple[float, float, float]:
    """Brier skill score = 1 - Brier(model)/Brier(base) with a weekly block-bootstrap CI."""
    bss = 1 - b_model.mean() / b_base.mean()
    lo, hi = block_ci(b_base - b_model, week)
    return float(bss), lo / b_base.mean(), hi / b_base.mean()


def week_of(t: pd.Series) -> np.ndarray:
    return t.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.to_period("W-SAT").astype(str).to_numpy()


def baselines_on_validation(d: pd.DataFrame, x: float, y: float, h: str) -> dict:
    """Both baselines scored on the 3 walk-forward folds; A is re-estimated before each fold (purged)."""
    lab = first_touch(d, x, y, h, "long")
    ok = lab.notna()
    bA, bB, wk = [], [], []
    for a, b in FOLDS:
        tr = ok & usable_before(d["close_time"], a, h)
        te = ok & (d["close_time"] >= a) & (d["close_time"] < b) & usable_before(d["close_time"], b, h)  # fold rows whose label ends inside it
        pa = base_uncond(lab[tr])
        n = int(te.sum())
        bA.append(brier(np.tile(pa, (n, 1)), lab[te])); bB.append(brier(np.tile(base_rw(x, y, pa[2]), (n, 1)), lab[te]))
        wk.append(week_of(d.loc[te, "close_time"]))
    bA, bB, wk = np.concatenate(bA), np.concatenate(bB), np.concatenate(wk)
    bss, lo, hi = bss_ci(bA, bB, wk)
    return {"n_val": len(bA), "brier_uncond": bA.mean(), "brier_rw": bB.mean(), "bss_uncond_vs_rw": bss,
            "ci_lo": lo, "ci_hi": hi}


def _self_check():
    y = pd.Series(["up", "down", "none"])
    assert np.allclose(brier(np.full((3, 3), 1 / 3), y), 2 / 3)
    assert np.allclose(brier(onehot(y), y), 0)
    assert np.allclose(base_rw(2, 1, 0.1), [0.3, 0.6, 0.1])
    t = pd.Series(pd.to_datetime(["2023-12-27 00:00", "2023-12-30 00:15"], utc=True))
    assert usable_before(t, TRAIN_END, "1d").tolist() == [True, False]  # 2023-12-30 + 1d label + 1d embargo > 2024-01-01
    lo, hi = block_ci(np.r_[np.zeros(50), np.ones(50)], np.repeat(np.arange(10), 10))
    assert 0 <= lo < 0.5 < hi <= 1


if __name__ == "__main__":
    _self_check()
    rows = []
    for s in SYMBOLS:
        for tf in ("M15", "H1"):
            d = pd.read_parquet(ROOT / "data" / "labels" / f"{s}_{tf}.parquet")
            for h in HORIZONS:
                for x in LEVELS:
                    for y in LEVELS:
                        rows.append({"symbol": s, "tf": tf, "horizon": h, "x": x, "y": y, **baselines_on_validation(d, x, y, h)})
            print(s, tf, "done", flush=True)
    out = pd.DataFrame(rows)
    (ROOT / "data" / "results").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "data" / "results" / "market_baselines.csv", index=False)
    print(out.groupby(["tf", "horizon"])[["brier_uncond", "brier_rw", "bss_uncond_vs_rw"]].mean().round(4).to_string())
    print("share of cells where unconditional beats RW with CI > 0:", round(((out["ci_lo"] > 0)).mean(), 3),
          "| RW beats unconditional (CI < 0):", round((out["ci_hi"] < 0).mean(), 3))
