# Universo: como se elige y como se agrega un ETF

## El problema que arregla

Hasta diciembre 2026 el bot escaneaba `UNIVERSE_ALPACA + EXPANDED_UNIVERSE`,
pero el loader de Alpaca tenia un mapa fijo de 12 ETFs. Todo simbolo fuera de
ese mapa devolvia vacio y se saltaba **sin error**. Resultado: el paper solo
miraba SPY, QQQ, 9 sectores, GLD y USO. BOTZ, ICLN, XBI, SLV y EEM eran codigo
muerto.

## Fuente unica

`trading_bot/universe.yaml`. Lo leen:

- `bot/main.py` (que escanea)
- `scripts/download_history.py` (historia larga para backtest)
- `scripts/refresh_universe.py` (descubrimiento)
- el paso `Download data` del workflow

## Filtros

| Filtro | Valor | Por que |
|---|---|---|
| ADV 20d | >= USD 20M | poder salir sin mover el precio |
| Historia | >= 250 barras | una IPO no se opera el dia 1 |
| Cluster | max 2 posiciones | 5 ETFs de IA no son diversificacion |
| Apalancados/inversos | excluidos | riesgo de ruina, no de tema |

Si un simbolo no pasa, queda en **observacion**: se descarga y se mide, no se
opera. Se ve en el log como `observacion (historia 120<250)`.

## Clusters

`tech`, `health`, `energy`, `materials`, `metals`, `clean`, `defense`,
`industrials`, `intl`, `rates`, `credit`, `realestate`, `consumer`, `staples`,
`financials`, `utilities`, `broad_us`, `crypto_etf`.

`max_positions_per_cluster: 2`. Con 5 posiciones maximas, esto obliga a que el
portafolio no sea una apuesta unica disfrazada.

## Agregar un ETF

1. Correr `python -m scripts.refresh_universe` y mirar
   `data/external/universe_candidates.json`.
2. Verificar que el tema no sea una moda de 3 meses y que el fondo tenga
   al menos 1 anio.
3. Agregarlo a `universe.yaml` con `cluster` correcto.
4. El proximo ciclo lo descarga y lo escanea. Si tiene < 250 barras, queda en
   observacion automaticamente.

## Lo que NO esta validado

El universo ampliado de 51 simbolos **no paso el gate**. Desde el 2026-12-11 el
bot opera solo el **nucleo de 12 ETFs** (`live_universe()`); los 39 tematicos
siguen descargandose para investigacion, pero no se operan ni se validan como
universo live. Un resultado positivo en el paper ampliado no se promueve sin
backtest del universo nuevo.
