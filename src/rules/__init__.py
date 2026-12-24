"""Mechanical rules for backtests: each module has RULE (id), NOTE (vault source), signals(px) -> DataFrame.

signals() returns columns entry_time (UTC, = close of the signal bar), side, entry, stop, target, max_bars (M1 bars
until timeout). Signals use only bars closed at entry_time. Parameters are fixed from the vault notes, never tuned.
"""
