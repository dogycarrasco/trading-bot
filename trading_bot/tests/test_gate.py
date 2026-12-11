import unittest

from backtest.gate import evaluate


class GateTests(unittest.TestCase):
    def test_pass_with_bear(self):
        r = evaluate(
            {"n": 6, "median_pct": 5.0, "worst_pct": -4.0,
             "_median_raw": 5.0, "_worst_raw": -4.0},
            bear_windows=[{"from": "2022-06", "to": "2022-11", "net_total_pct": -3.0}],
            data_hash="abc",
            require_data_hash=True,
            require_raw=True,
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
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "invalid_evidence")
        self.assertTrue(any("crudos" in x for x in r["reasons"]))

    def test_rounded_value_cannot_pass_with_require_raw(self):
        r = evaluate(
            {"n": 6, "median_pct": 1.0, "worst_pct": -5.0,
             "_median_raw": 1.0, "_worst_raw": -5.003},
            bear_windows=[{}],
            require_raw=True,
        )
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "no_improvement")

    def test_reject_worst(self):
        r = evaluate({"n": 6, "median_pct": 5.0, "worst_pct": -6.0}, bear_windows=[{}])
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "no_improvement")
        self.assertTrue(any("peor ventana" in x for x in r["reasons"]))

    def test_reject_median(self):
        r = evaluate({"n": 6, "median_pct": 0.0, "worst_pct": -1.0}, bear_windows=[{}])
        self.assertFalse(r["passed"])

    def test_reject_windows(self):
        r = evaluate({"n": 3, "median_pct": 5.0, "worst_pct": -1.0}, bear_windows=[{}])
        self.assertFalse(r["passed"])

    def test_insufficient_regime(self):
        r = evaluate({"n": 6, "median_pct": 5.0, "worst_pct": -4.0}, bear_windows=[])
        self.assertFalse(r["passed"])
        self.assertEqual(r["status"], "insufficient_regime")

    def test_rounded_value_does_not_hide_a_fail(self):
        r = evaluate(
            {"n": 6, "median_pct": 1.0, "worst_pct": -5.0, "_worst_raw": -5.004},
            bear_windows=[{}],
        )
        self.assertFalse(r["passed"])
        self.assertTrue(any("peor ventana" in x for x in r["reasons"]))

    def test_requires_data_hash(self):
        r = evaluate({"n": 6, "median_pct": 5.0, "worst_pct": -4.0}, bear_windows=[{}],
                     data_hash=None, require_data_hash=True)
        self.assertFalse(r["passed"])
        self.assertTrue(any("data_hash" in x for x in r["reasons"]))


if __name__ == "__main__":
    unittest.main()
