import unittest

import numpy as np
import pandas as pd

from features.signal_engine import RegimeSignal, SentimentSignal


class SentimentObservabilityTests(unittest.TestCase):
    def _signal(self, df):
        sig = SentimentSignal()
        sig.fg_df = df
        return sig

    def test_neutral_vote_reports_reason_and_last_date(self):
        idx = pd.to_datetime(["2026-11-26", "2026-11-28"])
        sig = self._signal(pd.DataFrame({"value": [30.0, 33.0]}, index=idx))
        out = sig.evaluate("2026-12-01")
        self.assertEqual(out["vote"], 0)
        self.assertEqual(out["confidence"], 0.3)
        self.assertEqual(out["reason"], "fg=33")
        self.assertEqual(out["as_of"], "2026-11-28")

    def test_as_of_does_not_use_future_rows(self):
        idx = pd.to_datetime(["2026-11-26", "2026-11-28"])
        sig = self._signal(pd.DataFrame({"value": [30.0, 75.0]}, index=idx))
        out = sig.evaluate("2026-11-27")
        self.assertEqual(out["vote"], 0)
        self.assertEqual(out["reason"], "fg=30")
        self.assertEqual(out["as_of"], "2026-11-26")

    def test_votes_unchanged_for_bullish_and_bearish_fg(self):
        idx = pd.to_datetime(["2026-11-28"])
        self.assertEqual(
            self._signal(pd.DataFrame({"value": [75.0]}, index=idx)).evaluate("2026-12-01")["vote"], 1
        )
        self.assertEqual(
            self._signal(pd.DataFrame({"value": [20.0]}, index=idx)).evaluate("2026-12-01")["vote"], -1
        )

    def test_missing_file_like_frame_is_explicit(self):
        out = self._signal(pd.DataFrame()).evaluate("2026-12-01")
        self.assertEqual(out, {"vote": 0, "confidence": 0, "reason": "no_fg_data", "as_of": None})

    def test_date_before_first_row_is_explicit(self):
        idx = pd.to_datetime(["2026-11-28"])
        out = self._signal(pd.DataFrame({"value": [33.0]}, index=idx)).evaluate("2026-01-01")
        self.assertEqual(out, {"vote": 0, "confidence": 0, "reason": "no_fg_at_date", "as_of": None})

    def test_missing_value_column_keeps_as_of(self):
        idx = pd.to_datetime(["2026-11-28"])
        out = self._signal(pd.DataFrame({"other": [1.0]}, index=idx)).evaluate("2026-12-01")
        self.assertEqual(out["reason"], "no_fg_col")
        self.assertEqual(out["as_of"], "2026-11-28")
        self.assertEqual(out["vote"], 0)


class RegimeObservabilityTests(unittest.TestCase):
    def _signal(self, features_df, spy_df):
        sig = RegimeSignal()
        sig.features_df = features_df
        sig.spy_df = spy_df
        return sig

    def _features(self, dates):
        return pd.DataFrame(
            {"vix": [18.0], "fed_funds": [4.0], "yield_spread": [0.5], "fear_greed": [50.0]},
            index=pd.to_datetime(dates),
        )

    def _spy(self, periods, end="2026-12-01"):
        idx = pd.bdate_range(end=end, periods=periods)
        return pd.DataFrame({"close": np.linspace(100, 120, periods)}, index=idx)

    def test_valid_vote_reports_as_of_and_reason(self):
        sig = self._signal(self._features(["2026-11-30"]), self._spy(250))
        out = sig.evaluate("2026-12-01")
        self.assertIn(out["vote"], (-1, 0, 1))
        self.assertTrue(out["reason"].startswith("score="))
        self.assertEqual(out["as_of"], "2026-11-30")

    def test_missing_macro_data(self):
        out = self._signal(pd.DataFrame(), pd.DataFrame()).evaluate("2026-12-01")
        self.assertEqual(out, {"vote": 0, "confidence": 0, "reason": "no_macro_data", "as_of": None})

    def test_no_macro_at_date(self):
        sig = self._signal(self._features(["2026-11-30"]), pd.DataFrame())
        out = sig.evaluate("2026-11-01")
        self.assertEqual(out, {"vote": 0, "confidence": 0, "reason": "no_macro_at_date", "as_of": None})

    def test_short_spy_history_keeps_macro_as_of(self):
        sig = self._signal(self._features(["2026-11-30"]), self._spy(10))
        out = sig.evaluate("2026-12-01")
        self.assertEqual(out, {"vote": 0, "confidence": 0, "reason": "no_spy_history", "as_of": "2026-11-30"})


if __name__ == "__main__":
    unittest.main()
