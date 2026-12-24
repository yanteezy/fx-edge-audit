"""Test chart-screenshot features (blind labels) against trade results, same protocol as ADR-005.

Usage: python src/screen_features.py <journal>        e.g. trader_c
Labels: data/labels/<journal>_screens.csv (trade_id + feature columns; see vault `Screenshot Protocol`).
Writes data/results/<journal>_screens/tests.csv. Labels were made on screenshots cropped at entry.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_journal import ROOT, load, run_tests  # noqa: E402

FEATURES = ["entry", "trend", "with_trend", "location", "level_type", "sweep"]  # "marks" dropped: labelers used different definitions


def masks(d: pd.DataFrame) -> dict:
    return {f"{c}={v}": d[c] == v for c in FEATURES for v in sorted(d[c].dropna().unique()) if v != "unclear"}


if __name__ == "__main__":
    journal = sys.argv[1]
    lab = pd.read_csv(ROOT / "data" / "labels" / f"{journal}_screens.csv")
    d = load(journal)
    n0 = len(d)
    d = d.merge(lab, on="trade_id", how="left", validate="one_to_one")
    assert len(d) == n0 and d["entry"].notna().all(), "every trade needs a label row"
    cut = int(round(len(d) * 0.7))
    t = run_tests(d, cut, seed=42, H=masks(d))
    out = ROOT / "data" / "results" / f"{journal}_screens"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "tests.csv", index=False)
    cols = ["hypothesis", "full_n", "full_wr", "full_mean_r", "full_rest_mean_r", "disc_n", "disc_effect_r",
            "p_raw", "p_adj", "oos_n", "oos_effect_r", "status"]
    print(t[cols].round(3).to_string())
    print(t["status"].value_counts().to_dict())
