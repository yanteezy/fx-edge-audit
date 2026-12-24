"""Self-checks for src/tstats.py. Run: python tests/test_tstats.py (or pytest)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tstats as ts  # noqa: E402


def test_expectancy_equals_mean_with_breakevens():
    r = [2, -1, 0, -1, 3, 0.5]
    e = ts.expectancy(r)
    assert abs(e["expectancy"] - np.mean(r)) < 1e-12
    assert abs(e["profit_factor"] - 5.5 / 2) < 1e-12


def test_wilson_matches_statsmodels():
    for k, n in [(0, 10), (5, 10), (12, 20), (30, 50), (110, 200)]:
        lo, hi = ts.wilson_ci(k, n)
        slo, shi = proportion_confint(k, n, method="wilson")
        assert abs(lo - slo) < 1e-9 and abs(hi - shi) < 1e-9


def test_edge_cases_raise_or_stay_finite():
    for bad in [lambda: ts.wilson_ci(12, 10), lambda: ts.expectancy([])]:
        try:
            bad()
            raise AssertionError("must raise")
        except ValueError:
            pass
    t = ts.conditional_table(pd.DataFrame({"s": list("ab"), "win": [1, 1], "r": 1.0}), "s")
    assert np.isfinite(t[["post_low", "post_high"]].to_numpy()).all()


def test_bootstrap_pf_keeps_inf_and_small_blocks():
    r8 = [2, 2, 2, 2, 2, 2, 2, -1]  # one loss: ~34% of resamples have no loss -> PF = inf
    _, lo, hi = ts.bootstrap_ci(r8, ts.profit_factor, n_boot=2000, seed=1)
    assert np.isinf(hi) and np.isfinite(lo)
    assert np.isnan(ts.profit_factor([0, 0]))
    assert len(ts.bootstrap([1.0, -1.0, 2.0], block=5, n_boot=10)) == 10


def test_beta_update():
    assert ts.beta_update(7, 10, 1, 1) == (8, 4)
    s = ts.beta_summary(8, 4)
    assert abs(s["mean"] - 8 / 12) < 1e-12 and s["ci_low"] < s["mean"] < s["ci_high"]


def test_conditional_table_shrinks_small_cells():
    df = pd.DataFrame({"setup": ["a"] * 5 + ["b"] * 200,
                       "win": [1] * 5 + [1] * 80 + [0] * 120, "r": 0.0})
    t = ts.conditional_table(df, "setup", prior_strength=10, min_n=30)
    assert t.loc["a", "small"] and not t.loc["b", "small"]
    assert t.loc["a", "p_raw"] == 1.0 and t.loc["a", "p_shrunk"] < 0.8  # 5/5 pulled toward 0.41


def test_bootstrap_ci_covers_mean():
    x = np.random.default_rng(1).normal(0.2, 1, 2000)
    est, lo, hi = ts.bootstrap_ci(x, n_boot=2000, seed=2)
    assert lo < 0.2 < hi and lo < est < hi
    _, lo_b, hi_b = ts.bootstrap_ci(x, n_boot=500, block=10, seed=2)
    assert lo_b < 0.2 < hi_b


def test_monte_carlo_all_losses():
    out = ts.monte_carlo([-1.0], n_trades=10, risk=0.01, n_paths=5)
    assert np.allclose(out["max_dd"], 1 - 0.99 ** 10)
    # up 2x then down 60% from the peak: drawdown 60%, but equity never below 0.5 of the start
    up_down = ts.monte_carlo([1.0], n_trades=1, risk=1.0, n_paths=1, ruin_dd=0.5)
    assert up_down["p_ruin"] == 0.0


def test_kelly():
    assert abs(ts.kelly_binary(0.5, 1.5) - 1 / 6) < 1e-12
    rng = np.random.default_rng(3)
    r = np.where(rng.random(20000) < 0.5, 1.5, -1.0)
    assert abs(ts.kelly_empirical(r) - ts.kelly_binary((r > 0).mean(), 1.5)) < 0.01
    assert ts.kelly_empirical([-1, -1, 0.5]) == 0.0


def test_permutation_and_mann_whitney():
    rng = np.random.default_rng(4)
    a, b = rng.normal(0, 1, 200), rng.normal(0, 1, 200)
    assert ts.permutation_test(a, b, n_perm=2000)["p_value"] > 0.05
    assert ts.permutation_test(a + 0.5, b, n_perm=2000)["p_value"] < 0.01
    assert ts.mann_whitney(a + 0.5, b)["p_value"] < 0.01


def test_chi2_reports_small_expected():
    assert ts.chi2_test([[2, 1], [1, 3]])["min_expected"] < 5
    assert not ts.chi2_test([[20, 10], [10, 30]])["yates"]
    assert np.isnan(ts.chi2_test([[5, 0], [7, 0]])["p_value"])  # zero column dropped -> no test


def test_bh_fdr():
    reject, p_adj = ts.bh_fdr([0.01, 0.04, 0.03, 0.005], q=0.05)
    assert reject.all()
    assert np.allclose(p_adj, [0.02, 0.04, 0.04, 0.02])
    reject, p_adj = ts.bh_fdr([0.01, np.nan, 0.03, 0.2])
    assert list(reject) == [True, False, True, False] and np.isnan(p_adj[1])
    assert np.allclose(p_adj[[0, 2, 3]], [0.03, 0.045, 0.2])


def test_walk_forward_has_no_lookahead():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(600, 2))
    y = (X[:, 0] + rng.normal(size=600) > 0).astype(int)
    p = ts.walk_forward_predict(lambda: LogisticRegression(), X, y, n_splits=5)
    assert np.isnan(p[:100]).all() and not np.isnan(p[100:]).any()
    p0 = ts.walk_forward_predict(ts.BaseRate, X, y, n_splits=5)
    assert ts.brier(y, p) < ts.brier(y, p0)  # informative feature beats the base rate


def test_reliability_on_calibrated_data():
    rng = np.random.default_rng(6)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(int)
    t = ts.reliability_table(y, p)
    assert (abs(t["freq"] - t["p_pred"]) < 0.03).all()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
