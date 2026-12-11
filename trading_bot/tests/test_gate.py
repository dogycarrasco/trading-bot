import unittest

from backtest.gate import evaluate


def _baseline(median=2.0, worst=-5.0, data_hash="abc"):
    return {
        "params": {"min_votes": 3, "pt_factor": 5.0, "sl_factor": 5.0,
                   "max_hold_days": 63, "trailing_trigger": 0.10,
                   "trailing_drop": -0.05},
        "data_hash": data_hash,
        "report": {"n": 6, "median_pct": median, "worst_pct": worst,
                   "_median_raw": median, "_worst_raw": worst},
    }


class GateTests(unittest.TestCase):
    def test_pass_with_bear_and_baseline(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0,
             "_median_raw": 5.0, "_worst_raw": -4.0},
            bear_windows=[{"from": "2022-06", "to": "2022-11", "net_total_pct": -3.0}],
            data_hash="abc",
            require_data_hash=True,
            require_raw=True,
            baseline=_baseline(),
        )
        self.assertTrue(r["passed"])
        self.assertEqual(r["status"], "improved")

    def test_promotion_requires_raw_values(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0},
            bear_windows=[{}],
            data_hash="abc",
            require_data_hash=True,
            require_raw=True,
            baseline=_baseline(),
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "invalid_evidence")
        self.assertTrue(any("crudos" in x for x in r["reasons"]))

    def test_fail_closed_without_baseline(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0,
             "_median_raw": 5.0, "_worst_raw": -4.0},
            bear_windows=[{}],
            data_hash="abc",
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "invalid_evidence")
        self.assertTrue(any("baseline" in x for x in r["reasons"]))

    def test_fail_closed_on_data_hash_mismatch(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0,
             "_median_raw": 5.0, "_worst_raw": -4.0},
            bear_windows=[{}],
            data_hash="abc",
            baseline=_baseline(data_hash="otro"),
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "invalid_evidence")
        self.assertTrue(any("data_hash" in x for x in r["reasons"]))

    def test_reject_worse_tail(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -6.0,
             "_median_raw": 5.0, "_worst_raw": -6.0},
            bear_windows=[{}],
            baseline=_baseline(worst=-5.0),
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "no_improvement")
        self.assertTrue(any("cola" in x for x in r["reasons"]))

    def test_reject_median_below_zero(self):
        r = evaluate(
            {"n": 6, "median_pct": 0.0, "worst_pct": -1.0,
             "_median_raw": 0.0, "_worst_raw": -1.0},
            bear_windows=[{}],
            baseline=_baseline(),
        )
        self.assertFalse(r["passed"])

    def test_reject_median_without_epsilon_margin(self):
        r = evaluate(
            {"n": 6, "median_pct": 2.2, "worst_pct": -4.0,
             "_median_raw": 2.2, "_worst_raw": -4.0},
            bear_windows=[{}],
            baseline=_baseline(median=2.0),
        )
        self.assertFalse(r["passed"])
        self.assertTrue(any("supera baseline" in x for x in r["reasons"]))

    def test_reject_windows(self):
        r = evaluate(
            {"n": 3, "median_pct": 5.0, "worst_pct": -1.0,
             "_median_raw": 5.0, "_worst_raw": -1.0},
            bear_windows=[{}],
            baseline=_baseline(),
        )
        self.assertFalse(r["passed"])

    def test_insufficient_regime(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0,
             "_median_raw": 5.0, "_worst_raw": -4.0},
            bear_windows=[],
            baseline=_baseline(),
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "insufficient_regime")

    def test_rounded_value_does_not_hide_a_fail(self):
        # worst redondeado -5.0 pero crudo -5.004 regresa la cola del baseline.
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -5.0, "_worst_raw": -5.004,
             "_median_raw": 5.0},
            bear_windows=[{}],
            baseline=_baseline(worst=-5.0),
        )
        self.assertFalse(r["passed"])
        self.assertTrue(any("cola" in x for x in r["reasons"]))

    def test_requires_data_hash(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0,
             "_median_raw": 5.0, "_worst_raw": -4.0},
            bear_windows=[{}],
            data_hash=None,
            require_data_hash=True,
            baseline=_baseline(),
        )
        self.assertFalse(r["passed"])
        self.assertTrue(any("data_hash" in x for x in r["reasons"]))


if __name__ == "__main__":
    unittest.main()
