import os
import sys

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("trading_bot"))
from backtest.validate import build_windows

def test_walk_forward_windows():
    # 61 meses -> holdout 48, train 24, test 6, step 6 => 4 ventanas no solapadas
    assert len(build_windows(61)) == 4
    # 121 meses (10 anios) -> 12 ventanas
    assert len(build_windows(121)) == 12

def test_windows_do_not_overlap():
    wins = build_windows(121)
    for (a1, b1), (a2, b2) in zip(wins, wins[1:]):
        assert b1 <= a2

if __name__ == "__main__":
    test_walk_forward_windows()
    test_windows_do_not_overlap()
    print("OK")
