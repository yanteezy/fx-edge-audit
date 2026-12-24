"""Self-checks for src/model.py and calc.py. Run: python tests/test_model.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calc  # noqa: E402
import model as m  # noqa: E402


def test_model_self_check():
    m._self_check()


def test_cell_shrinks_toward_trader():
    f = m.fit([2.0] * 30 + [-1.0] * 20)
    c = m.cell_fit(f, [2.0, 2.0, 2.0])  # 3/3 wins in a tiny cell
    assert f["p_mean"] < c["p_mean"] < 0.85


def test_kelly_risk_capped_and_nonnegative():
    strong = m.estimate(m.fit([3.0] * 80 + [-1.0] * 20))
    assert strong["risk_pct"] == m.RISK_CAP_PCT
    weak = m.estimate(m.fit([1.0] * 10 + [-1.0] * 40))
    assert weak["risk_pct"] == 0.0 and weak["expected_r"] < 0


def test_kelly_no_recorded_losses_is_finite_json():
    e = m.estimate(m.fit([2.0] * 20 + [0.0] * 10), n_draws=2000)  # all non-wins are breakevens: L = 0
    assert e["risk_pct"] == m.RISK_CAP_PCT and e["kelly_p10"] is None


def test_calc_unknown_trader_costs_reduce_er():
    free = calc.run("unknown", rr=2.0)
    costly = calc.run("unknown", rr=2.0, cost_r=0.1)
    assert costly["expected_r"] < free["expected_r"] and costly["risk_pct"] == 0.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
