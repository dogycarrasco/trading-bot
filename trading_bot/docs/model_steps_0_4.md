# Plan de mejora del modelo, pasos 0-4

Implementado sobre `origin/main` (53416df) en la rama `feat/model-steps`.
Ningun cambio se aplico al modelo live: `results/live_config.json` no existe.

## Paso 0 - Observabilidad del ciclo semanal

`backtest/live_engine_backtest.py` ahora escribe en `results/optimized_config.json`:

- `generated_at` (UTC, ISO)
- `run.started_at`, `run.git_sha`, `run.run_id`, `run.trigger`, `run.workflow`
- `data_hash`, `data_end`
- `selection_policy` (regla usada y cuantos combos calificaron)
- `gate` (resultado y razones)
- alias `timestamp` para lectores viejos

`.github/workflows/auto-mejora.yml`:

- corre los tests antes de descargar datos
- imprime y publica el resumen en `GITHUB_STEP_SUMMARY`
- sube `optimized_config.json`, `live_config.json`, `parity_report.json` y `rebound_ab.json` como artefactos
- commitea la evidencia semanal solo si el `run_id` coincide con la corrida actual
- publica con hasta 5 reintentos de rebase/push

## Paso 1 - Seleccion robusta (maximin)

Antes:

```python
best = max(scored, key=lambda t: (train.median_pct, train.worst_pct))
```

Eso eligio `min_votes=2, pt=3, sl=5`, con OOS `mediana 1.96%` y `peor -11.48%`.

Ahora (`select_best`):

1. solo combos con `min_votes >= 3` (piso de conviccion)
2. solo combos con `train.worst_pct >= -5`
3. entre esos, maximizar `train.worst_pct`; desempate por `train.median_pct`

Resultado (10 anos, 54 combos, 14 elegibles):

| metrica | antes | ahora |
|---|---|---|
| OOS mediana | 1.96% | 2.82% |
| OOS peor ventana | -11.48% | -5.003% |
| ventanas OOS negativas | 2/6 | 3/6 |

La cola mejora 6.48 pp, pero el valor real es **-5.003%**: el gate lo rechaza
por 0.003 pp. Ese es el comportamiento correcto. Se detecto y corrigio un bug
del gate que usaba cifras redondeadas (`-5.003` se publicaba como `-5.0` y
habria pasado). El gate ahora usa `_worst_raw` / `_median_raw`.

## Paso 2 - Un solo gate

`backtest/gate.py` concentra los umbrales:

- `n >= 4` ventanas OOS
- `median_pct > 0`
- `worst_pct >= -5` (valor sin redondear)
- `data_hash` presente
- al menos una ventana OOS en regimen bajista

Lo usan `live_engine_backtest.py`, `promote.py` y el workflow. `promote.py` ya
no confia en `status`: re-evalua la evidencia completa y exige `generated_at`.
Tests: `tests/test_gate.py`.

Estado actual: `status = no_improvement`, `promote` rechaza y no escribe
`live_config.json`.

## Paso 3 - Paridad backtest-live

Nuevo `backtest/parity.py` (comando `python -m backtest.parity`). Compara el
estado real `live_state_v8.json` contra el motor de replay usando el universo
de `universe.yaml` (core + thematic) y `data/tv_cache` sobre `data/hist`,
sin look-ahead (usa la barra anterior a la operacion).

Resultado con las 5 posiciones live:

- senales: **5/5** compras reproducidas (`min_votes`, votos y decision)
- barriers: **5/5**, diferencia maxima tp/sl **0.18%**
- valores: 4/5 dentro de 2%; CIBR difiere 8.29%
- `data.cache_end = 2026-12-02`, `live_data_as_of = 2026-12-04`
  (`staleness_days = 2`)

La diferencia de CIBR no es un bug del motor: yfinance confirma 110.74 el
2026-12-03 y 111.47 el 2026-12-04; el CSV local termina el 12-02 en 102.22.
El bot live tenia razon. La brecha real es de frescura de datos del backtest.

## Paso 4 - Capa de rebote/funnel (default OFF)

Nuevo `features/mean_reversion.py`. Vota +1 solo si se cumplen las cinco
condiciones: sobreventa (RSI2 <= 10 o RSI14 < 35), giro al alza, tendencia de
fondo (precio > EMA200 o regimen macro >= 0), volumen >= 1.2x media 20 y sin
minimos nuevos. Nunca vota -1.

- `MultiSignalEngine(rebound_layer=...)` o `REBOUND_LAYER=1` para activarla.
- Por defecto `rebound=0`: la decision de 4 capas no cambia.
- `backtest/ab_rebound.py` corre el A/B de 10 anos.

A/B (`results/rebound_ab.json`):

| params | modo | OOS mediana | OOS peor | max DD | total 10y |
|---|---|---|---|---|---|
| live actual | off | 7.34% | -9.67% | -24.29% | 169.40% |
| live actual | on | 7.34% | -9.67% | -24.29% | 157.91% |
| robusto | off | 2.82% | -5.00% | -16.93% | 122.76% |
| robusto | on | 2.82% | -5.21% | -16.97% | 124.34% |

Activacion: 0.239% de los dias-simbolo. No mejora el OOS y empeora levemente
el peor caso con los parametros robustos. **Se queda apagada.**

## Comandos

```bash
cd trading_bot
python -m unittest discover -s tests -q
python -m backtest.live_engine_backtest
python -m backtest.gate --check results/optimized_config.json
python -m backtest.promote --dry
python -m backtest.parity --json results/parity_report.json
python -m backtest.ab_rebound --json results/rebound_ab.json
```
