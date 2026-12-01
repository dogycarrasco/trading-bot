"""
Descarga el Fear & Greed Index (CNN) y lo deja en data/external/fear_greed.csv.

La capa sentiment del bot live (features/signal_engine.py) lee ese archivo; si
no existe, la capa vota 0 siempre. CNN no publica CSV bulk, pero su endpoint
publico de grafico devuelve ~1 anio de valores diarios, suficiente para el bot.

Formato de salida compatibles con los dos lectores:
  - live:  pd.read_csv(path) -> columnas date,value
  - macro: pd.read_csv(path, index_col=0) -> indice date, columna value

Uso:
    python -m scripts.fetch_fear_greed
"""
import os
import sys

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EXT = os.path.join(ROOT, "data", "external")
PATH = os.path.join(EXT, "fear_greed.csv")

URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/122.0.0.0 Safari/537.36"),
    "Accept": "application/json",
    "Referer": "https://edition.cnn.com/",
}

MIN_ROWS = 60          # no pisar un archivo bueno con una respuesta parcial
MAX_STALE_DAYS = 7     # ultima observacion aceptable


def fetch():
    r = requests.get(URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    payload = r.json()
    hist = payload.get("fear_and_greed_historical") or {}
    points = hist.get("data") or []
    if not points:
        raise ValueError("respuesta sin fear_and_greed_historical.data")
    df = pd.DataFrame([{"date": p["x"], "value": float(p["y"])} for p in points])
    df["date"] = pd.to_datetime(df["date"], unit="ms").dt.tz_localize(None).dt.normalize()
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    rating = (payload.get("fear_and_greed") or {}).get("rating", "?")
    return df, rating


def merge(new):
    if os.path.exists(PATH):
        try:
            old = pd.read_csv(PATH)
            if {"date", "value"} <= set(old.columns):
                old["date"] = pd.to_datetime(old["date"]).dt.normalize()
                new = pd.concat([old[["date", "value"]], new], ignore_index=True)
                new = new.sort_values("date").drop_duplicates("date", keep="last")
        except Exception as e:
            print(f"  aviso: no se pudo leer {PATH} ({e}); se reescribe")
    return new.reset_index(drop=True)


def main():
    os.makedirs(EXT, exist_ok=True)
    df, rating = fetch()
    if len(df) < MIN_ROWS:
        print(f"  FALLO: solo {len(df)} filas (< {MIN_ROWS}); se conserva el archivo previo")
        return 1
    old_last = None
    if os.path.exists(PATH):
        try:
            old_last = pd.to_datetime(pd.read_csv(PATH)["date"]).max()
        except Exception:
            old_last = None
    df = merge(df)
    last = df["date"].max()
    stale = (pd.Timestamp.now(tz="UTC").tz_localize(None) - last).days
    if stale > MAX_STALE_DAYS:
        print(f"  FALLO: dato mas nuevo es {last.date()} ({stale}d); se conserva el previo")
        return 1
    if old_last is not None and last < old_last:
        print(f"  FALLO: respuesta mas vieja ({last.date()}) que el archivo ({old_last.date()})")
        return 1
    tmp = PATH + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, PATH)
    print(f"  fear_greed {len(df)} filas  {df['date'].min().date()} -> {last.date()}  "
          f"ultimo={df['value'].iloc[-1]:.1f} ({rating})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
