"""Synthetic R-multiple series shared by the Phase 2 example scripts (02 Math notes).

SYNTHETIC data, not a real journal: "1R stop / 2R target" style trades, framed as
EURUSD with a 20-pip stop and a 40-pip target (1% risk of a $10,000 account = $100 = 0.5 lot).
- win (prob p_win): +2R target with small noise (sd 0.1R)
- scratch (prob p_scratch): closed early, uniform in [-0.3R, +0.3R]
- loss (rest): -1R stop plus slippage |N(0, 0.05)|
True E = 0.40*2 - 0.55*(1 + 0.05*sqrt(2/pi)) = +0.228R with the defaults.
"""
import numpy as np


def _outcomes(rng, n):
    return (2.0 + rng.normal(0, 0.1, n),            # win
            rng.uniform(-0.3, 0.3, n),              # scratch
            -1.0 - np.abs(rng.normal(0, 0.05, n)))  # loss


def synthetic_r(n, seed=42, p_win=0.40, p_scratch=0.05):
    """Independent (i.i.d.) trades."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    win, scratch, loss = _outcomes(rng, n)
    return np.where(u < p_win, win, np.where(u < p_win + p_scratch, scratch, loss))


def synthetic_r_streaky(n, seed=42, p_after_win=0.50, p_after_loss=0.30, p_scratch=0.05):
    """Dependent trades: the win probability depends on the previous trade (streaks / tilt).
    A scratch counts as 'not a win' for the next trade."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    win, scratch, loss = _outcomes(rng, n)
    r = np.empty(n)
    prev_win = True
    for i in range(n):
        p = p_after_win if prev_win else p_after_loss
        r[i] = win[i] if u[i] < p else scratch[i] if u[i] < p + p_scratch else loss[i]
        prev_win = r[i] > 0.5  # scratches are < 0.3R, so only real wins count
    return r
