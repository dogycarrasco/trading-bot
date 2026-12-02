"""Verifica que el universo operativo sea realmente operable en Alpaca.

El universo se arma con yfinance (ADV/historia) pero se ejecuta en Alpaca.
Este script cruza cada simbolo de universe.yaml (core + thematic) contra el
endpoint de assets de Alpaca y reporta:

  - tradeable: Alpaca lo acepta (asset_class us_equity, activo, tradable).
  - barras: profundidad de historia diaria que Alpaca devuelve (feed iex,
    adjustment all), para ver si pasa el min_bars_trade.

No toca el estado del bot ni hace pedidos. Salida pensada para el log de CI.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import alpaca_loader  # noqa: E402
from features import universe  # noqa: E402


def main():
    entries = universe.entries(("core", "thematic"))
    symbols = [e["symbol"] for e in entries]
    ta = alpaca_loader.alpaca_tradable(symbols)

    ok = [s for s in symbols if ta.get(s) is True]
    bad = [s for s in symbols if ta.get(s) is False]
    unknown = [s for s in symbols if s not in ta]

    print(f"=== Alpaca tradeability: {len(symbols)} simbolos ===")
    print(f"TRADEABLE ({len(ok)}): {', '.join(sorted(ok))}")
    if bad:
        print(f"NO_TRADEABLE ({len(bad)}): {', '.join(sorted(bad))}")
    else:
        print("NO_TRADEABLE (0): -")
    if unknown:
        print(f"SIN_VERIFICAR ({len(unknown)}): {', '.join(sorted(unknown))}")

    # Diagnostico: por que las barras pueden venir vacias.
    print("\n=== Diagnostico bars SPY ===")
    import requests as _rq
    variants = [
        ("original(sin adj)", {"timeframe": "1Day", "limit": 500, "feed": "iex", "sort": "asc"}),
        ("sin feed", {"timeframe": "1Day", "limit": 500, "sort": "asc"}),
        ("adj=raw", {"timeframe": "1Day", "limit": 500, "feed": "iex", "adjustment": "raw", "sort": "asc"}),
        ("adj=all", {"timeframe": "1Day", "limit": 500, "feed": "iex", "adjustment": "all", "sort": "asc"}),
        ("limit=100 adj=all", {"timeframe": "1Day", "limit": 100, "feed": "iex", "adjustment": "all", "sort": "asc"}),
    ]
    for label, p in variants:
        try:
            r = _rq.get(f"{alpaca_loader.DATA_URL}/SPY/bars",
                        auth=alpaca_loader.AUTH, params=p, timeout=20)
            body = r.text[:200].replace("\n", " ")
            print(f"  {label}: HTTP {r.status_code} {body}")
        except Exception as e:
            print(f"  {label}: ERROR {e}")

    # Profundidad de historia en Alpaca (solo los tradeable), para el min_bars.
    print("\n=== Barras diarias en Alpaca (feed iex, adjustment all) ===")
    for s in sorted(ok):
        df = alpaca_loader.fetch_alpaca_bars(s, limit=500)
        if df.empty:
            print(f"  {s:<6} sin barras")
        else:
            print(f"  {s:<6} {len(df)} barras  ultima {df.index[-1].date()}")

    # Resumen accionable
    problem = [s for s in symbols if ta.get(s) is False]
    unverified = [s for s in symbols if s not in ta]
    print("\n=== RESUMEN ===")
    if unverified:
        print(f"Sin verificar ({len(unverified)}): {', '.join(sorted(unverified))} "
              f"(sin keys de Alpaca o fallo de red). No se puede confirmar.")
    elif not problem:
        print("Todo el universo core+thematic es tradeable en Alpaca.")
    else:
        print(f"Atencion: {len(problem)} simbolos NO tradeables en Alpaca: "
              f"{', '.join(sorted(problem))}")


if __name__ == "__main__":
    main()
