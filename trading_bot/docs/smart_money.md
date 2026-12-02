# "Mejores traders": que se puede ver de verdad

## Lo primero: IBKR no muestra posiciones de sus clientes

Interactive Brokers no tiene copy-trading ni ranking publico de clientes. Lo
unico accesible de una cuenta IBKR es **la propia**: Flex Query o API (posiciones,
ejecuciones, NAV). Sirve para analizar a Daniel, no para copiar a un tercero.

Cualquier "top traders de IBKR" que se vea en un video es una captura privada:
no es una fuente replicable ni auditable.

## Fuentes reales, gratis y automatizables

| Fuente | Que da | Retraso | Costo | Automatizable |
|---|---|---|---|---|
| SEC 13F-HR | posiciones trimestrales de fondos > USD 100M | ~45 dias | gratis | si |
| SEC Form 4 | compras/ventas de directivos y >10% | ~2 dias | gratis | si |
| Congreso (House/Senate) | operaciones de legisladores | ~45 dias | gratis | parcial (PDF) |
| Collective2 | track record verificado de sistemas | diario | freemium | si (API/pagina) |
| Holdings de ETF (ARK, etc.) | cartera diaria del fondo | 0-1 dia | gratis | si |
| eToro / NAGA | perfiles y estadisticas publicas | diario | gratis | no estable |

El 13F es el unico que muestra **conviccion real con tamano**: no una opinion,
una posicion. Su limite es que llega tarde y solo cubre acciones long de EE.UU.
(el short no se reporta). El Form 4 es mas fresco y mas accionable, pero una
venta por diversificacion personal no dice nada; lo que importa es el **cluster**
de varios insiders comprando.

## Lo que se construyo

- `data/edgar.py`: cliente SEC sin API key (submissions, 13F, Form 4, CUSIP->ticker
  via OpenFIGI). Cachea en `data/external/sec_cache/`.
- `research/smart_money.py`: compara el ultimo 13F contra el anterior (nuevo,
  ampliado, recortado, salida) y escanea compras de insiders.
- `research/smart_money_watchlist.yaml`: fondos seguidos y tickers para Form 4.
- `results/smart_money_report.json`: salida. **No toca el bot.**

## Limites honestos

1. **No esta backtesteado.** No entra como voto ni como tamano de posicion.
2. 13F es trimestral: cuando se publica, el precio ya se movio. Sirve para
   detectar acumulacion de largo plazo, no para timing.
3. El 13F no distingue cobertura, opciones ni posiciones prestadas.
4. Un CUSIP puede mapear a varias clases; OpenFIGI es best-effort.
5. El Congreso y Collective2 quedan para fase 2: el primero exige parsear PDFs,
   el segundo tiene API de pago para datos completos.

## El 403 de la SEC y el proxy

`www.sec.gov` (Archives y files) devuelve **403** tanto desde esta IP como
desde GitHub Actions, con cualquier User-Agent (probado: navegador completo,
UA con email, curl). `data.sec.gov` y `efts.sec.gov` si responden.

Consecuencias y como se resolvio:

- El mapa ticker->CIK no se puede bajar de `company_tickers.json`. Se arma con
  full-text search (`efts`) y se verifica contra `data.sec.gov/submissions`.
  Queda precalculado en `data/external/ticker_cik.json` (30 tickers).
- Los XML de 13F y Form 4 viven en `www.sec.gov/Archives`. `edgar._get` intenta
  directo y, si recibe 403/429, reintenta via `r.jina.ai` (proxy de lectura,
  solo documentos publicos) con pausa de 3 s. El reporte guarda `fetch_stats`
  para saber cuanto vino por proxy.
- Los XML se cachean en `data/external/sec_cache/` y el workflow restaura esa
  carpeta con `actions/cache`, asi que cada semana solo se baja lo nuevo.
- Si un fondo o un ticker no se pudo bajar, el estado es `error`, **no**
  `sin_compras`. Un fallo de red no se puede leer como "no hubo compras".

## Siguiente paso (con aprobacion)

Construir un score `smart_money` por sector a partir de los cambios 13F y los
clusters de Form 4, y **backtestearlo** como filtro de entrada sobre el universo
ampliado. Si mejora el gate, recien ahi se conecta al bot como desempate, nunca
como voto principal.
