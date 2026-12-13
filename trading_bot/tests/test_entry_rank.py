import unittest

from features.entry_rank import rank_opportunities, rank_by_momentum


class TestEntryRank(unittest.TestCase):
    def test_more_votes_first(self):
        opps = [
            {"symbol": "AAA", "total": 2, "strength": 9.0},
            {"symbol": "BBB", "total": 3, "strength": 0.1},
        ]
        self.assertEqual([o["symbol"] for o in rank_opportunities(opps)], ["BBB", "AAA"])

    def test_tie_broken_by_strength_not_file_order(self):
        # El orden de entrada imita el universe.yaml: los core primero.
        opps = [
            {"symbol": "SPY", "total": 2, "strength": 0.1},
            {"symbol": "CIBR", "total": 2, "strength": 1.7},
            {"symbol": "INDA", "total": 2, "strength": 0.9},
        ]
        self.assertEqual(
            [o["symbol"] for o in rank_opportunities(opps)], ["CIBR", "INDA", "SPY"]
        )

    def test_fully_deterministic_with_equal_strength(self):
        opps = [
            {"symbol": "XBI", "total": 2, "strength": 1.0},
            {"symbol": "IBB", "total": 2, "strength": 1.0},
        ]
        first = [o["symbol"] for o in rank_opportunities(opps)]
        second = [o["symbol"] for o in rank_opportunities(list(reversed(opps)))]
        self.assertEqual(first, second)
        self.assertEqual(first, ["IBB", "XBI"])

    def test_missing_strength_does_not_crash(self):
        opps = [{"symbol": "AAA", "total": 2}, {"symbol": "BBB", "total": 2, "strength": 0.5}]
        self.assertEqual([o["symbol"] for o in rank_opportunities(opps)], ["BBB", "AAA"])


class TestRankByMomentum(unittest.TestCase):
    def test_higher_momentum_first(self):
        opps = [
            {"symbol": "AAA", "total": 2, "momentum": 0.5},
            {"symbol": "BBB", "total": 2, "momentum": 2.1},
            {"symbol": "CCC", "total": 2, "momentum": -1.0},
        ]
        self.assertEqual(
            [o["symbol"] for o in rank_by_momentum(opps)], ["BBB", "AAA", "CCC"]
        )

    def test_missing_momentum_goes_last(self):
        opps = [
            {"symbol": "AAA", "total": 3, "momentum": 0.1},
            {"symbol": "BBB", "total": 4, "momentum": None},
            {"symbol": "CCC", "total": 2, "momentum": -0.2},
        ]
        # BBB (sin momentum) va al final aunque tenga mas votos.
        self.assertEqual(
            [o["symbol"] for o in rank_by_momentum(opps)], ["AAA", "CCC", "BBB"]
        )

    def test_tie_broken_by_votes_then_symbol(self):
        opps = [
            {"symbol": "AAA", "total": 2, "momentum": 1.0},
            {"symbol": "BBB", "total": 4, "momentum": 1.0},
        ]
        self.assertEqual(
            [o["symbol"] for o in rank_by_momentum(opps)], ["BBB", "AAA"]
        )


if __name__ == "__main__":
    unittest.main()
