"""Guardas de la decision 2026-12-11: 11 core (USO fuera) + min_votes=3.

Si alguien vuelve a duplicar el umbral o el universo, estos tests fallan.
"""
import unittest

import pandas as pd

from backtest import live_engine_backtest as leb
from backtest.parity import check_signals
from features import config, signal_engine, universe


class ConfigSourceTests(unittest.TestCase):
    def test_one_min_votes_source(self):
        self.assertEqual(config.MIN_VOTES_TO_BUY, 3)
        self.assertEqual(signal_engine.MultiSignalEngine().min_votes, 3)

    def test_universe_live_is_derived_not_hardcoded(self):
        from_yaml = {s for s, _, _ in universe.live_universe()}
        self.assertEqual(set(leb.UNIVERSE_LIVE), from_yaml)
        self.assertEqual(set(leb.live_universe_symbols()), from_yaml)
        self.assertEqual(len(from_yaml), 11)

    def test_promote_cannot_go_below_approved_threshold(self):
        from backtest.promote import build_live

        base = {"pt_factor": 5.0, "sl_factor": 5.0, "max_hold_days": 63,
                "trailing_trigger": 0.10, "trailing_drop": -0.05}
        with self.assertRaises(ValueError):
            build_live({"params": dict(base, min_votes=2)})
        live = build_live({"params": dict(base, min_votes=3)})
        self.assertEqual(live["params"]["min_votes"], 3)


class ParityLegacyTests(unittest.TestCase):
    def _series(self, value):
        idx = pd.date_range("2024-01-01", periods=10, freq="D")
        return pd.Series([value] * 10, index=idx)

    def _state(self, buys):
        return {"history": [{"action": "BUY", "symbol": s, "date": "2024-01-10",
                             "total_votes": v} for s, v in buys]}

    def test_symbol_outside_live_universe_is_legacy_not_failure(self):
        daily = {"SPY": pd.DataFrame({"close": self._series(100.0)})}
        macro = {"regime": self._series(0), "sentiment": self._series(0)}
        rows = check_signals(self._state([("CIBR", 3)]), daily, macro,
                             {"CIBR": self._series(1), "SPY": self._series(1)},
                             {"CIBR": self._series(1), "SPY": self._series(1)},
                             min_votes=3, live_symbols={"SPY"})
        self.assertTrue(rows[0]["legacy"])
        self.assertIsNone(rows[0]["match"])

    def test_trade_bought_with_old_threshold_is_legacy(self):
        daily = {"SPY": pd.DataFrame({"close": self._series(100.0)})}
        macro = {"regime": self._series(0), "sentiment": self._series(0)}
        rows = check_signals(self._state([("SPY", 2)]), daily, macro,
                             {"SPY": self._series(1)}, {"SPY": self._series(1)},
                             min_votes=3, live_symbols={"SPY"})
        self.assertTrue(rows[0]["legacy"])
        self.assertIsNone(rows[0]["match"])

    def test_current_threshold_is_compared(self):
        daily = {"SPY": pd.DataFrame({"close": self._series(100.0)})}
        macro = {"regime": self._series(1), "sentiment": self._series(1)}
        rows = check_signals(self._state([("SPY", 4)]), daily, macro,
                             {"SPY": self._series(1)}, {"SPY": self._series(1)},
                             min_votes=3, live_symbols={"SPY"})
        self.assertTrue(rows[0]["match"])


if __name__ == "__main__":
    unittest.main()
