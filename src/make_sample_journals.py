"""SYNTHETIC trade journals trader_a / trader_b / trader_c, so the journal scripts run without private data.

Every trade is random and invented: P(win) = 1 / (1 + target), i.e. no edge by construction. trader_b records the
planned reward:risk instead of the result on some losses, to exercise the `rr_conflict` branch.
Usage: python src/make_sample_journals.py   -> data/raw/<trader>/sample/*.json, then data/clean/<trader>.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from normalize_hauntedx import normalise

ROOT = Path(__file__).resolve().parents[1]
TRADERS = {"trader_a": (120, 2.0), "trader_b": (100, 1.5), "trader_c": (60, 2.5)}  # trades, target R
SYMBOLS = ["EURUSD", "GBPUSD", "XAUUSD", "GER40", "NAS100"]  # NAS100 is out of scope: exercises the filter
SESSIONS = {"s1": ("Asia", 2), "s2": ("London", 9), "s3": ("New York", 15)}  # id: (label, UTC hour)


def make(trader: str, n: int, target: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-02", periods=150, tz="UTC")
    items = []
    for i, day in enumerate(sorted(rng.choice(len(days), n))):
        sid = str(rng.choice(list(SESSIONS)))
        entry = days[day] + pd.Timedelta(hours=SESSIONS[sid][1], minutes=int(rng.integers(1, 180)))
        outcome = "be" if rng.random() < 0.08 else "profit" if rng.random() < 1 / (1 + target) else "loss"
        r = {"be": 0.0, "loss": -1.0, "profit": round(float(target * rng.uniform(0.7, 1.3)), 2)}[outcome]
        planned = trader == "trader_b" and outcome == "loss" and rng.random() < 0.3
        items.append({"trade": {
            "id": f"{trader}-{i:04d}", "symbol": str(rng.choice(SYMBOLS, p=[.3, .2, .3, .15, .05])),
            "side": str(rng.choice(["long", "short"])), "outcome": outcome, "isBreakEven": outcome == "be",
            "entryAt": entry.isoformat(), "createdAt": (entry + pd.Timedelta(hours=6)).isoformat(),
            "pnlAmount": None if planned else r * 100, "riskUsd": None if planned else 100,
            "rr": target if planned else r, "riskPctOverride": 1, "entryTimeframe": None, "modelId": None,
            "tagIds": [], "sessionId": sid, "followPlan": True, "bestTrade": False, "notesHtml": None, "links": []},
            "allocations": [], "imageCount": 0})
    return items


if __name__ == "__main__":
    for seed, (trader, (n, target)) in enumerate(TRADERS.items()):
        raw = ROOT / "data" / "raw" / trader / "sample"
        raw.mkdir(parents=True, exist_ok=True)
        (ROOT / "data" / "clean").mkdir(parents=True, exist_ok=True)
        files = {"trades": make(trader, n, target, seed),
                 "library_sessions": [{"id": k, "name": v[0]} for k, v in SESSIONS.items()]}
        for name, items in files.items():
            (raw / f"{name}.json").write_text(json.dumps({"items": items}, indent=1), encoding="utf-8")
        d = normalise(trader, raw)
        assert d["r"].notna().sum() > 40 and d["session_trader"].notna().all()
        d.to_csv(ROOT / "data" / "clean" / f"{trader}.csv", index=False)
        print(f"{trader}: {len(d)} synthetic trades")
