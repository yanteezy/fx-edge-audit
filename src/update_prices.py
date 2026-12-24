"""Daily price update: append new CLOSED bars after the last stored one, all symbols x timeframes.

READ-ONLY: uses the whitelisted MT5 api of export_mt5 (no trading calls). The MT5 terminal must be running.
Usage: .venv/Scripts/python src/update_prices.py      (log: logs/update_prices.log)
"""
from __future__ import annotations

import contextlib
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import export_mt5 as mt  # noqa: E402

LOG = mt.ROOT / "logs" / "update_prices.log"

if __name__ == "__main__":
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        print("==", datetime.now(timezone.utc).isoformat(), flush=True)
        sym = mt.connect()
        try:
            for w, b in sym.items():
                for tf in mt.TFS:
                    if b:
                        mt.sync(w, b, tf, full=False)
        finally:
            mt.api.shutdown()
    print(LOG.read_text(encoding="utf-8").rsplit("== ", 1)[-1])
