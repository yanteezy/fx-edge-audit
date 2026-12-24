# fx-edge-audit

A research toolkit that asks one question: **does market context, or a trader's record, give an edge in FX and gold after costs?** It turns price history and trade journals into probabilities with confidence intervals, and it is built to reject edges that do not hold up on unseen data.

This is research code, not a trading bot and not financial advice. It never places orders.

## What it does

- **Journal analysis**: normalises exported trade journals, then tests hypotheses with a chronological holdout and false-discovery-rate control.
- **Trade calculator** (`calc.py`): P(win) with a 95% interval, expected R after costs, and a capped fractional-Kelly risk limit, starting from a "no edge" prior.
- **Price export**: read-only export of bars from a running MetaTrader 5 terminal. Only whitelisted read functions are reachable.
- **Market labels**: for every closed M15 and H1 bar, which ATR barrier price touches first, resolved on M1 bars.
- **Market features**: 205 causal features, with a self-check that fails if a feature looks ahead.
- **Context tables** (`src/context_tables.py`): trades every H1 bar both ways, grouped by context, with week-clustered errors and a decision rule written before the run.
- **Market model** (`src/market_model.py`): LightGBM with isotonic calibration, scored by purged walk-forward validation.
- **Seven mechanical rules** (`src/rules/`) with a backtester.

## Result so far

Negative. On the author's price data (EURUSD, GBPUSD, XAUUSD and GER40; demo-server feed) none of 17,370 context tests gave a positive expected result after costs under the pre-set rule. The market model could predict whether price reaches a level better than the baseline, but had almost no skill at predicting direction. The final test period (from 2025-07-01) has not been used for the market model or the context tables.

These figures need price data that is not in this repository, so they cannot be reproduced from a fresh clone alone.

## Stack

Python 3.14, pandas, NumPy, SciPy, statsmodels, scikit-learn, LightGBM, PyArrow, matplotlib, MetaTrader5.

## Structure

| Path | Contents |
|---|---|
| `calc.py` | command-line trade calculator |
| `src/` | data, feature, label, model and analysis scripts |
| `src/rules/` | mechanical entry rules for the backtester |
| `src/examples/` | worked statistics examples on synthetic data |
| `tests/` | tests for the statistics, FX and model code |
| `data/raw`, `data/clean` | **synthetic** sample journals |
| `docs/` | output folder for generated notes and charts |

## Install

Windows is required, because the `MetaTrader5` package only ships Windows wheels.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

`requirements.lock.txt` lists the exact versions used in development.

## Environment variables

None. The code uses no API keys. The price export connects to the MetaTrader 5 terminal that is already open and logged in.

## Run

These work from a fresh clone:

```powershell
.\run.bat calc.py --trader trader_a
.\run.bat calc.py --trader unknown --rr 2 --symbol EURUSD --stop-pips 20 --spread-pips 1
.\run.bat src\analyze_journal.py trader_a
.\run.bat src\model.py validate
```

The sample journals are random and have no edge by construction. Rebuild them with `.\run.bat src\make_sample_journals.py`.

The market pipeline needs an open MetaTrader 5 terminal. Run it in this order:

```powershell
.\run.bat src\export_mt5.py export
.\run.bat src\labels.py
.\run.bat src\market_features.py
.\run.bat src\context_tables.py
.\run.bat src\market_model.py pilot
```

## Tests

```powershell
.\run.bat tests\test_fxutils.py
.\run.bat tests\test_model.py
.\run.bat tests\test_tstats.py
```

Many scripts in `src/` also run a self-check when started.

## Known limitations

- Price data, trained models and real journals are not included. `calc.py --features` and `src/memory_tables.py` need a trained model from `src/model_v4.py`.
- Costs are conservative constants and today's demo-server swaps are applied to all history.
- News events are not among the features.
- Program output and generated notes are partly in Ukrainian.
- Comments refer to `ADR-xxx` records and "vault" notes. These are private research notes and are not included.
- `src/examples/calibration.py` stops while drawing its chart with the pinned matplotlib version.

## Screenshots

_To be added._

## License

MIT, see [LICENSE](LICENSE).
