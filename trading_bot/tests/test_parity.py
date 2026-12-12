import unittest

import numpy as np
import pandas as pd

from backtest.live_engine_backtest import compute_atr_series
from backtest.parity import _asof_prev_bar, _factor, _rel_diff, check_barriers
from features.triple_barrier import compute_barriers


class ParityHelperTests(unittest.TestCase):
    def test_prev_bar_has_no_lookahead(self):
        s = pd.Series([1.0, 2.0], index=[pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")])
        self.assertEqual(_asof_prev_bar(s, pd.Timestamp("2026-12-02 11:46")), 1.0)
        self.assertEqual(_asof_prev_bar(s, pd.Timestamp("2026-12-03 01:00")), 2.0)

    def test_factor_and_rel_diff(self):
        self.assertEqual(_factor(100.0, 110.0, 2.0), 5.0)
        self.assertAlmostEqual(_rel_diff(101.0, 100.0), 0.01)


class BarrierParityTests(unittest.TestCase):
    def _daily(self, n=300):
        idx = pd.bdate_range("2024-01-01", periods=n)
        close = pd.Series(np.linspace(80, 120, n), index=idx)
        df = pd.DataFrame({
            "open": close, "high": close + 1.0, "low": close - 1.0,
            "close": close, "volume": 1_000_000.0,
        }, index=idx)
        return {"AAA": df}

    def test_stored_barriers_match_recompute(self):
        daily = self._daily()
        atr_all = compute_atr_series(daily)
        atr = atr_all["AAA"]
        entry_idx = daily["AAA"].index[250]
        atr_entry = float(atr.loc[entry_idx])
        entry_price = float(daily["AAA"].loc[entry_idx, "close"])
        stored = compute_barriers(entry_price, atr_entry, pt_factor=5.0, sl_factor=5.0,
                                  max_hold_days=63)
        # El bot guarda la posicion al dia siguiente de la barra usada para ATR.
        entry_date = daily["AAA"].index[251]
        state = {"positions": {"AAA": {
            "entry_price": entry_price, "entry_date": str(entry_date),
            "barriers": stored,
        }}}
        rows = check_barriers(state, daily, atr_all)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["match"], rows[0])
        self.assertLess(rows[0]["tp_rel_diff"], 0.02)


if __name__ == "__main__":
    unittest.main()
