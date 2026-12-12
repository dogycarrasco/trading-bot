import os
import unittest

import numpy as np
import pandas as pd

from features.mean_reversion import enabled_from_env, rebound_series, rebound_vote


def _df(closes, volumes=None):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    close = pd.Series(closes, index=idx, dtype=float)
    vol = pd.Series(volumes if volumes is not None else [1_000_000.0] * len(closes), index=idx, dtype=float)
    return pd.DataFrame({
        "open": close, "high": close * 1.005, "low": close * 0.995,
        "close": close, "volume": vol,
    }, index=idx)


class ReboundLayerTests(unittest.TestCase):
    def test_calm_market_votes_zero(self):
        closes = list(np.linspace(90, 110, 260))
        out = rebound_series(_df(closes), None)
        self.assertEqual(int(out.sum()), 0)

    def test_oversold_bounce_with_capitulation_votes_one(self):
        closes = [100.0] * 257 + [99.0, 96.0, 97.5]
        vols = [1_000_000.0] * 259 + [4_000_000.0]
        out = rebound_series(_df(closes, vols), pd.Series(0, index=pd.bdate_range("2024-01-01", periods=260)))
        self.assertEqual(int(out.iloc[-1]), 1)

    def test_layer_is_off_by_default(self):
        os.environ.pop("REBOUND_LAYER", None)
        self.assertFalse(enabled_from_env())
        os.environ["REBOUND_LAYER"] = "1"
        self.assertTrue(enabled_from_env())
        os.environ.pop("REBOUND_LAYER", None)

    def test_scalar_vote_requires_history(self):
        df = _df([100.0] * 50)
        self.assertEqual(rebound_vote(df, 0)["vote"], 0)


if __name__ == "__main__":
    unittest.main()
