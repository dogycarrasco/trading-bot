import unittest

from features.sizing import (
    BASE_POSITION_SIZE,
    MARGIN_HI,
    MARGIN_LO,
    margin_mult,
    position_size_pct,
)


class TestSizing(unittest.TestCase):
    def test_margin_scales_with_votes(self):
        # 2 votos (minimo) -> piso; 5 votos -> tope; lineal entre medio.
        self.assertAlmostEqual(margin_mult(2), MARGIN_LO)
        self.assertAlmostEqual(margin_mult(5), MARGIN_HI)
        self.assertAlmostEqual(margin_mult(4), (4 - 2) / 3)
        # Fuera de rango se recorta, no revienta.
        self.assertEqual(margin_mult(0), MARGIN_LO)
        self.assertEqual(margin_mult(99), MARGIN_HI)

    def test_size_is_product_of_multipliers(self):
        # Con todo en 1.0 queda la base. Con un margen de 5 votos (=1.0) y
        # rsi_size 0.4 debe valer base*0.4.
        self.assertAlmostEqual(position_size_pct(), BASE_POSITION_SIZE)
        self.assertAlmostEqual(
            position_size_pct(rsi_size=0.4, margin=1.0), BASE_POSITION_SIZE * 0.4
        )

    def test_backtest_neutral_is_not_equal_weight(self):
        # Un replay neutral (multiplicadores adaptativos en 1.0) ya NO asume
        # 1/N. Con 2 votos el tamano es base*piso, no 0.2.
        neutral = position_size_pct(margin=margin_mult(2))
        self.assertAlmostEqual(neutral, BASE_POSITION_SIZE * MARGIN_LO)
        self.assertNotAlmostEqual(neutral, 1.0 / 5)


if __name__ == "__main__":
    unittest.main()
