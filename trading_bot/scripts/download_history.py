"""
Descarga historia larga (default 10y) para el universo del backtest.

Guarda CSV por simbolo en data/hist/{SYM}.csv. Esa carpeta es la fuente
para el validador walk-forward; no la toca el job semanal (que refresca
data/tv_cache con 5y).

Uso:
    python -m scripts.download_history            # 10y
    python -m scripts.download_history --years 12
"""
import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features.universe import backtest_universe  # noqa: E402

HIST_DIR = os.path.join(ROOT, "data", "hist")

# Yahoo no usa el sufijo de exchange; los cripto van como BTC-USD.
# VIX no esta en UNIVERSE_V8 pero el validador lo necesita para el regimen.
EXTRA = [("VIX", "^VIX", "CBOE Volatility Index")]

YF_MAP = {
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "SOLUSD": "SOL-USD",
    "BNBUSD": "BNB-USD",
    "XRPUSD": "XRP-USD",
    "ADAUSD": "ADA-USD",
}


def yf_symbol(sym):
    return YF_MAP.get(sym, sym)


def download(years=10, retries=3):
    import yfinance as yf

    os.makedirs(HIST_DIR, exist_ok=True)
    items = [(sym, yf_symbol(sym)) for sym, _, _ in backtest_universe()]
    items += [(name, yf_sym) for name, yf_sym, _ in EXTRA]
    ok, failed = 0, []
    last_dates = {}
    for sym, ysym in items:
        path = os.path.join(HIST_DIR, f"{sym}.csv")
        got = False
        for attempt in range(retries):
            try:
                df = yf.download(ysym, period=f"{years}y", interval="1d",
                                 progress=False, auto_adjust=True)
                if df is None or df.empty:
                    raise RuntimeError("vacio")
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.columns = [str(c).lower() for c in df.columns]
                df = df.dropna(subset=["close"])
                if len(df) < 250:
                    raise RuntimeError(f"pocas filas ({len(df)})")
                df.index.name = "date"
                df.to_csv(path)
                last_dates[sym] = df.index.max()
                print(f"  {sym:<8} {len(df):>5} filas  {df.index.min().date()} -> {df.index.max().date()}")
                ok += 1
                got = True
                break
            except Exception as e:
                wait = 2 ** attempt * 3
                print(f"  {sym:<8} intento {attempt + 1} fallo: {e} (espera {wait}s)")
                time.sleep(wait)
        if not got:
            failed.append(sym)

    # Frescura: un simbolo que se quedo una semana atras rompe la mascara por
    # fold sin avisar. Se compara contra la barra mas reciente del lote.
    if last_dates:
        newest = max(last_dates.values())
        stale = [s for s, d in last_dates.items() if newest - d > pd.Timedelta(days=7)]
        if stale:
            print(f"\n[FRESCURA] atrasados > 7 dias: {stale}")
            failed.extend(s for s in stale if s not in failed)

    print(f"\nDescargados {ok}/{len(items)}. Fallidos: {failed or 'ninguno'}")
    return ok, failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--allow-missing", action="store_true",
                    help="sale 0 aunque falten simbolos (por defecto falla en rojo)")
    args = ap.parse_args()
    _, failed = download(args.years)
    if failed and not args.allow_missing:
        raise SystemExit(f"descarga incompleta: {failed}")
    raise SystemExit(0)
