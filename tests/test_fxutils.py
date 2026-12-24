"""Self-checks for src/fxutils.py. Run: python tests/test_fxutils.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fxutils as fx  # noqa: E402


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def test_pip_sizes_and_groups():
    assert fx.spec("EURUSD")["pip_size"] == 0.0001
    assert fx.spec("USDJPY")["pip_size"] == 0.01 and fx.spec("GBPJPY")["pip_size"] == 0.01
    assert fx.spec("XAUUSD", pip_size=0.01)["pip_size"] == 0.01  # broker-specific override
    assert [fx.pair_group(s) for s in ("EURUSD", "GBPJPY", "EURGBP", "XAUUSD")] == \
        ["majors", "jpy_crosses", "other_crosses", "metals"]
    assert close(fx.pips_between("EURUSD", 1.0850, 1.0830), 20)
    assert close(fx.pips_between("USDJPY", 150.25, 150.00), 25)
    assert fx.pips_between("EURUSD", 1.0850, 1.0830) == 20.0
    try:
        fx.spec("XAUUSD", pip_size=0)
        raise AssertionError("pip_size=0 must raise")
    except ValueError:
        pass


def test_pip_values():
    assert close(fx.pip_value("EURUSD"), 10.0)                          # quote = account
    assert close(fx.pip_value("USDJPY", price=150.0), 1000 / 150)       # quote JPY -> USD via own price
    assert close(fx.pip_value("EURGBP", rates={"GBPUSD": 1.25}), 12.5)  # cross: GBP -> USD
    assert close(fx.pip_value("EURJPY", rates={"USDJPY": 160.0}), 1000 / 160)
    assert close(fx.pip_value("XAUUSD"), 10.0)                          # 100 oz x 0.1
    assert close(fx.pip_value("EURUSD", account_ccy="EUR", price=1.25), 8.0)
    assert close(fx.pip_value("AUDNZD", account_ccy="EUR", rates={"NZDUSD": 0.6, "EURUSD": 1.2}), 5.0)


def test_position_size_user_example():
    # EURUSD, stop 20 pips, risk 1% of $10,000 -> 0.5 lot
    ps = fx.position_size("EURUSD", 10_000, 1.0, 20)
    assert close(ps["lots"], 0.5) and close(ps["actual_risk_money"], 100)


def test_position_size_rounds_down_and_min_lot():
    ps = fx.position_size("USDJPY", 10_000, 1.0, 33, price=150.0)  # raw 0.4545 lot
    assert close(ps["lots"], 0.45) and ps["actual_risk_money"] <= 100 + 1e-9
    ps = fx.position_size("GBPJPY", 10_000, 0.5, 37, rates={"USDJPY": 150.0})  # raw 0.2027
    assert close(ps["lots"], 0.20)
    assert fx.position_size("EURUSD", 500, 0.5, 50)["lots"] == 0.0  # $2.5 budget < 0.01 lot x 50 pips
    try:
        fx.position_size("EURUSD", 10_000, 1, 0)
        raise AssertionError("zero stop must raise")
    except ValueError:
        pass


def test_costs_in_r():
    # EURUSD 20-pip stop: 1R per lot = $200. Spread 1 pip = 0.05R, $7 commission = 0.035R,
    # 2 nights at -$6 swap = $12 = 0.06R.
    c = fx.costs_in_r("EURUSD", 20, spread_pips=1, commission_per_lot=7, swap_per_lot_night=-6, nights=2)
    assert close(c["spread_r"], 0.05) and close(c["commission_r"], 0.035) and close(c["swap_r"], 0.06)
    assert close(c["total_r"], 0.145)
    credit = fx.costs_in_r("EURUSD", 20, swap_per_lot_night=3, nights=1)
    assert credit["swap_r"] < 0  # a credited swap is a negative cost


def test_convert_errors_without_rate():
    try:
        fx.convert(1, "EUR", "JPY", {"EURUSD": 1.1})
        raise AssertionError("missing USDJPY must raise")
    except KeyError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")


def test_ger40_index_spec():  # ADR-009
    assert fx.spec("GER40")["pip_size"] == 1.0 and fx.pair_group("GER40") == "indices"
    assert fx.costs_in_r("GER40", 30, spread_pips=1.5)["total_r"] == 0.05  # spread-only: no EUR rate needed
    assert abs(fx.pip_value("GER40", 2, "USD", {"EURUSD": 1.1}) - 2.2) < 1e-9
