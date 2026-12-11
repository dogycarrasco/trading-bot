"""Tamano de posicion: una sola formula para el bot live y el backtest.

Antes el bot aplicaba una cadena de multiplicadores
(base 0.33 * circuit breaker * RSI * weekly * monthly * margen * vol) y el
replay asumia 1/MAX_POSITIONS de equity para todos. El optimizador media un
sistema distinto del que corria en vivo. Este modulo fija la formula y deja
claro que es live-only.

Regla: el tamano es el producto de
    base * size_mult * rsi_size * weekly_mult * monthly_mult * margin * vol_scaling

- Deterministas (se pueden replayar): base, rsi_size (RSI/EMA/VWAP del activo)
  y margin (fuerza de la senal en votos).
- Live-only (estado adaptativo que el replay neutraliza a 1.0):
  circuit breaker, weekly/monthly size y vol targeting. Igual que finBERT:
  no se inventan, se documentan.
"""

# Parametros de tamano que el bot live usa. Son el unico sitio donde viven.
BASE_POSITION_SIZE = 0.33
MAX_POSITIONS = 5

# Margen de conviccion: con 2 votos (el minimo) se compra un tercio del tamano
# base; con 5 votos se compra el tamano completo. Entre medio, lineal.
MARGIN_LO = 0.33
MARGIN_HI = 1.0
MARGIN_BASE_VOTES = 2
MARGIN_SPAN = 3


def margin_mult(total_votes, lo=MARGIN_LO, hi=MARGIN_HI,
                base_votes=MARGIN_BASE_VOTES, span=MARGIN_SPAN):
    """Escala el tamano con la conviccion (numero de votos de la senal)."""
    total = int(total_votes)
    return max(lo, min(hi, (total - base_votes) / span))


def position_size_pct(base=BASE_POSITION_SIZE, *, size_mult=1.0, rsi_size=1.0,
                      weekly_mult=1.0, monthly_mult=1.0, margin=1.0,
                      vol_scaling=1.0):
    """Fraccion de capital por posicion. Todos los multiplicadores valen 1.0
    por defecto, asi que un replay que no modela el estado adaptativo queda en
    el tamano base por la fuerza de la senal, no en 1/N."""
    return (base * size_mult * rsi_size * weekly_mult * monthly_mult
            * margin * vol_scaling)
