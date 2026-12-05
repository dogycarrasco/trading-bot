import unittest

from backtest.live_engine_backtest import select_best


def _trial(min_votes, median, worst, tag=None):
    return {
        "params": {"min_votes": min_votes, "tag": tag},
        "train": {"n": 6, "median_pct": median, "worst_pct": worst,
                  "_median_raw": median, "_worst_raw": worst},
        "test": {"n": 6, "median_pct": 1.0, "worst_pct": -1.0},
    }


class SelectionTests(unittest.TestCase):
    def test_prefers_robust_worst_over_high_median(self):
        greedy = _trial(2, median=20.0, worst=-9.0)
        robust = _trial(3, median=8.0, worst=-1.0)
        best, policy = select_best([greedy, robust])
        self.assertEqual(best["params"]["min_votes"], 3)
        self.assertFalse(policy["fallback"])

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

    def test_fallback_when_nothing_eligible(self):
        only = _trial(2, median=-1.0, worst=-9.0)
        best, policy = select_best([only])
        self.assertTrue(policy["fallback"])
        self.assertEqual(best["params"]["min_votes"], 2)


if __name__ == "__main__":
    unittest.main()
