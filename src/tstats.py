"""Trading statistics toolkit for the fx-edge-audit project (Phase 2).

All trade-level inputs are R-multiples (result / initial risk), one value per trade,
in chronological order. Every random function takes a `seed` for reproducibility.
Vault notes: `02 Math/`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.multitest import multipletests

# ---------- 1. Expectancy ----------

def expectancy(r) -> dict:
    """E[R] and its components. Breakeven trades (R == 0) count in n but in neither wins nor losses,
    so E = p*avg_win - q*avg_loss, with p + q <= 1, equals mean(R) exactly."""
    r = np.asarray(r, float)
    if len(r) == 0:
        raise ValueError("expectancy of an empty trade list is undefined")
    wins, losses = r[r > 0], r[r < 0]
    n = len(r)
    p, q = len(wins) / n, len(losses) / n
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = -losses.mean() if len(losses) else 0.0
    return {"n": n, "p_win": p, "p_loss": q, "avg_win": avg_win, "avg_loss": avg_loss,
            "expectancy": p * avg_win - q * avg_loss, "profit_factor": profit_factor(r)}


def profit_factor(r) -> float:
    r = np.asarray(r, float)
    loss, gain = -r[r < 0].sum(), r[r > 0].sum()
    if loss == 0:
        return np.nan if gain == 0 else np.inf  # no losses: PF unbounded; no trades with P&L: undefined
    return gain / loss

# ---------- 2. Wilson interval ----------

def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))

# ---------- 3. Beta-Binomial updating ----------

def beta_prior(mean: float, strength: float) -> tuple[float, float]:
    """Prior Beta(a, b) worth `strength` pseudo-trades centred on `mean`.
    mean is kept half a pseudo-trade away from 0 and 1 so a and b stay > 0 (an all-wins sample
    would otherwise give a degenerate prior)."""
    eps = 0.5 / strength
    mean = min(max(mean, eps), 1 - eps)
    return mean * strength, (1 - mean) * strength


def beta_update(k: int, n: int, a: float = 1.0, b: float = 1.0) -> tuple[float, float]:
    return a + k, b + n - k


def beta_summary(a: float, b: float, conf: float = 0.95) -> dict:
    lo, hi = stats.beta.ppf([(1 - conf) / 2, (1 + conf) / 2], a, b)
    return {"mean": a / (a + b), "ci_low": lo, "ci_high": hi, "a": a, "b": b}

# ---------- 4. Conditional probabilities with small cells ----------

def conditional_table(df: pd.DataFrame, by, win_col: str = "win", r_col: str | None = "r",
                      prior_strength: float = 10.0, min_n: int = 30, conf: float = 0.95) -> pd.DataFrame:
    """P(win | by) per cell: raw rate, Wilson CI, and a Beta posterior shrunk toward the overall rate
    with `prior_strength` pseudo-trades. Cells with n < min_n are flagged `small`."""
    overall = df[win_col].mean()
    a0, b0 = beta_prior(overall, prior_strength)
    rows = []
    for key, g in df.groupby(by, observed=True):
        k, n = int(g[win_col].sum()), len(g)
        lo, hi = wilson_ci(k, n, conf)
        post = beta_summary(*beta_update(k, n, a0, b0), conf)
        row = {"n": n, "wins": k, "p_raw": k / n, "wilson_low": lo, "wilson_high": hi,
               "p_shrunk": post["mean"], "post_low": post["ci_low"], "post_high": post["ci_high"],
               "small": n < min_n}
        if r_col:
            row["mean_r"] = g[r_col].mean()
        rows.append(pd.Series(row, name=key))
    return pd.DataFrame(rows)

# ---------- 5. Bootstrap ----------

def bootstrap(x, stat=np.mean, n_boot: int = 10_000, block: int = 1, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of stat(x). block > 1 uses the moving-block bootstrap to keep
    serial dependence (streaks) inside blocks."""
    x = np.asarray(x)
    n = len(x)
    block = min(block, n)
    rng = np.random.default_rng(seed)
    if block <= 1:
        idx = rng.integers(0, n, size=(n_boot, n))
    else:
        n_blocks = -(-n // block)
        starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return np.array([stat(x[i]) for i in idx])


def bootstrap_ci(x, stat=np.mean, conf: float = 0.95, **kw) -> tuple[float, float, float]:
    """(point estimate, low, high), percentile method.
    inf values (profit factor on resamples without losses) are kept: if more than (1-conf)/2 of the
    resamples are inf, the upper bound is inf, which honestly means "the data can't bound it".
    NaN resamples are dropped."""
    dist = bootstrap(x, stat, **kw)
    dist = dist[~np.isnan(dist)]
    lo, hi = np.quantile(dist, [(1 - conf) / 2, (1 + conf) / 2], method="inverted_cdf")
    return stat(np.asarray(x)), lo, hi

# ---------- 6. Monte Carlo ----------

def monte_carlo(r, n_trades: int, risk: float = 0.01, n_paths: int = 10_000,
                ruin_dd: float = 0.5, seed: int = 0) -> dict:
    """Resample R-multiples into equity paths, compounding `risk` (fraction of equity) per trade.
    Returns max-drawdown samples, p_dd = P(drawdown from a running peak >= ruin_dd at any point),
    p_ruin = P(equity falls to <= 1 - ruin_dd of the STARTING balance at any point), final-equity quantiles."""
    r = np.asarray(r, float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(r, size=(n_paths, n_trades), replace=True)
    growth = np.clip(1 + risk * draws, 0, None)  # a single trade can't lose more than the account
    eq = np.cumprod(growth, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), eq], axis=1), axis=1)[:, 1:]
    dd = 1 - eq / peak
    max_dd = dd.max(axis=1)
    return {"max_dd": max_dd, "p_dd": float((max_dd >= ruin_dd).mean()),
            "p_ruin": float((eq.min(axis=1) <= 1 - ruin_dd).mean()),
            "max_dd_median": float(np.median(max_dd)), "max_dd_p95": float(np.quantile(max_dd, 0.95)),
            "final_q": dict(zip(["p5", "p50", "p95"], np.quantile(eq[:, -1], [0.05, 0.5, 0.95])))}

# ---------- 7. Kelly ----------

def kelly_binary(p: float, b: float) -> float:
    """f* = p - (1-p)/b for a bet that wins b R with probability p and loses 1 R otherwise."""
    return p - (1 - p) / b


def kelly_empirical(r, f_max: float = 1.0, steps: int = 2001) -> float:
    """f maximising mean log(1 + f*R) over a grid (risk fraction per 1 R). 0 if no positive edge.
    A sample without losses returns f_max: the log-growth has no maximum, and such a sample is too
    small or too lucky to size from; treat the result as 'unknown', not as 'bet f_max'."""
    r = np.asarray(r, float)
    worst = -r.min() if r.min() < 0 else 0
    upper = min(f_max, 1 / worst - 1e-9) if worst > 0 else f_max
    grid = np.linspace(0, upper, steps)
    g = np.log1p(np.outer(grid, r)).mean(axis=1)
    return float(grid[np.argmax(g)])


def kelly_bootstrap(r, quantile: float = 0.1, **kw) -> tuple[float, np.ndarray]:
    """Conservative Kelly: the `quantile` of the bootstrap distribution of empirical f*."""
    dist = bootstrap(r, kelly_empirical, **{"n_boot": 2000, **kw})
    return float(np.quantile(dist, quantile)), dist

# ---------- 8. Group comparison tests ----------

def permutation_test(a, b, stat=lambda x, y: np.mean(x) - np.mean(y), n_perm: int = 10_000,
                     seed: int = 0) -> dict:
    """Two-sided permutation test of stat(a, b). p = (1 + #|T_perm| >= |T|) / (1 + n_perm)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, na = np.concatenate([a, b]), len(a)
    t = stat(a, b)
    rng = np.random.default_rng(seed)
    perm = np.array([stat(s[:na], s[na:]) for s in (rng.permutation(pooled) for _ in range(n_perm))])
    p = (1 + np.sum(np.abs(perm) >= abs(t) - 1e-12)) / (1 + n_perm)
    return {"stat": t, "p_value": float(p)}


def mann_whitney(a, b) -> dict:
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"U": float(u), "p_value": float(p), "auc": float(u / (len(a) * len(b)))}


def chi2_test(table, correction: bool = False) -> dict:
    """Chi-square test of independence on a contingency table (e.g. setup x win/loss).
    All-zero rows/columns are dropped. Yates continuity correction (2x2 only) is OFF by default and
    reported. `min_expected` < 5 means the test is unreliable: use scipy.stats.fisher_exact for 2x2."""
    t = np.asarray(table, float)
    t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return {"chi2": np.nan, "p_value": np.nan, "dof": 0, "min_expected": np.nan, "yates": False}
    chi2, p, dof, expected = stats.chi2_contingency(t, correction=correction)
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof),
            "min_expected": float(expected.min()), "yates": bool(correction and t.shape == (2, 2))}

# ---------- 9. Multiple comparisons ----------

def bh_fdr(p_values, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg: (reject mask, adjusted p-values). NaN p-values (tests that could not run)
    are left out of the family and get reject=False, p_adj=NaN."""
    p = np.asarray(p_values, float)
    ok = ~np.isnan(p)
    reject, p_adj = np.zeros(len(p), bool), np.full(len(p), np.nan)
    if ok.any():
        reject[ok], p_adj[ok], _, _ = multipletests(p[ok], alpha=q, method="fdr_bh")
    return reject, p_adj

# ---------- 10-11. Probability models with walk-forward validation ----------

def walk_forward_predict(make_model, X, y, n_splits: int = 5, gap: int = 0) -> np.ndarray:
    """Out-of-sample P(win) for each trade: train only on earlier trades (expanding window).
    Trades in the first training block get NaN. X, y must be in chronological order.
    shortcut: `gap` counts rows, not time, so it can't purge trades that overlap in time;
    purge by entry/exit timestamps before calling if trades overlap (Phase 6)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    pred = np.full(len(y), np.nan)
    for train, test in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(X):
        model = make_model()
        if len(np.unique(y[train])) < 2:  # degenerate block: fall back to base rate
            pred[test] = y[train].mean()
            continue
        model.fit(X[train], y[train])
        pred[test] = model.predict_proba(X[test])[:, 1]
    return pred


class BaseRate:
    """Baseline model: predicts the training win rate for everyone."""
    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])

# ---------- 12. Calibration ----------

def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = ~np.isnan(p)
    return float(np.mean((p[m] - y[m]) ** 2))


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Per probability bin: mean predicted p, observed win frequency, n, Wilson CI of the frequency."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = ~np.isnan(p)
    y, p = y[m], p[m]
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in np.unique(bins):
        sel = bins == b
        k, n = int(y[sel].sum()), int(sel.sum())
        lo, hi = wilson_ci(k, n)
        rows.append({"bin": b, "p_pred": p[sel].mean(), "freq": k / n, "n": n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
