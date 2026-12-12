"""Constantes de decision compartidas por el bot, el replay y la paridad.

Una sola fuente: si el bot cambia el umbral de votos, el backtest y
`backtest/parity.py` no pueden quedarse con el valor viejo y dar un falso
verde. Cualquier modulo que necesite el umbral lo importa de aqui.
"""

# Veto macro del motor de 4 capas.
# 3 = exige al menos una capa macro (regimen o sentimiento) ademas de
# trend + setup. Decision 2026-12-11 (walk-forward 12 core): la peor ventana
# pasa de -2.55% a -1.14% a cambio de -0.16pp de mediana.
MIN_VOTES_TO_BUY = 3
