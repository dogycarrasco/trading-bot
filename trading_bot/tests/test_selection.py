import unittest

from backtest.live_engine_backtest import select_best


def _trial(min_votes, median, worst, tag=None, pt=3.0, sl=3.0, hold=21,
           raw_median=None, raw_worst=None):
    return {
        "params": {"min_votes": min_votes, "tag": tag,
                   "pt_factor": pt, "sl_factor": sl, "max_hold_days": hold},
        "train": {"n": 6, "median_pct": median, "worst_pct": worst,
                  "_median_raw": median if raw_median is None else raw_median,
                  "_worst_raw": worst if raw_worst is None else raw_worst},
        "test": {"n": 6, "median_pct": 1.0, "worst_pct": -1.0},
    }


class SelectionTests(unittest.TestCase):
    def test_prefers_robust_worst_over_high_median(self):
        greedy = _trial(2, median=20.0, worst=-9.0)
        robust = _trial(3, median=8.0, worst=-1.0)
        best, policy = select_best([greedy, robust])
        self.assertEqual(best["params"]["min_votes"], 3)
        self.assertEqual(policy["status"], "selected")
        self.assertEqual(policy["eligible"], 1)

    def test_excludes_low_conviction(self):
        low = _trial(2, median=30.0, worst=0.5)
        ok = _trial(3, median=5.0, worst=-2.0)
        best, _ = select_best([low, ok])
        self.assertEqual(best["params"]["min_votes"], 3)

    def test_excludes_negative_train_worst(self):
        risky = _trial(3, median=30.0, worst=-6.0)
        ok = _trial(3, median=5.0, worst=-4.0)
        best, _ = select_best([risky, ok])
        self.assertEqual(best["train"]["worst_pct"], -4.0)

    def test_no_selection_when_nothing_eligible(self):
        only = _trial(2, median=-1.0, worst=-9.0)
        best, policy = select_best([only])
        self.assertIsNone(best)
        self.assertEqual(policy["status"], "no_improvement")
        self.assertEqual(policy["eligible"], 0)
        self.assertFalse(policy.get("fallback", False))

    def test_raw_worst_wins_over_rounded(self):
        # -4.9 redondeado, -5.2 real: el valor crudo manda.
        hidden_fail = _trial(3, median=10.0, worst=-4.9, raw_worst=-5.2)
        ok = _trial(3, median=2.0, worst=-2.0)
        best, policy = select_best([hidden_fail, ok])
        self.assertEqual(best["train"]["worst_pct"], -2.0)
        self.assertEqual(policy["eligible"], 1)

    def test_tie_break_is_deterministic(self):
        a = _trial(3, median=5.0, worst=-1.0, pt=8.0)
        b = _trial(3, median=5.0, worst=-1.0, pt=3.0)
        best, _ = select_best([a, b])
        self.assertEqual(best["params"]["pt_factor"], 3.0)


if __name__ == "__main__":
    unittest.main()
