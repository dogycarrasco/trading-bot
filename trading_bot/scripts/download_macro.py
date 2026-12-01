"""
Descarga la historia macro que le falta al backtest fiel del bot live.

load_macro_features() lee data/external/fred_{SID}.csv (columna "value",
indice fecha) y data/external/fear_greed.csv. FRED se baja gratis via
fredgraph.csv (sin API key). fear_greed lo baja scripts/fetch_fear_greed.py
desde el endpoint publico del grafico de CNN.

Uso:
    python -m scripts.download_macro
"""
import os
import sys

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EXT = os.path.join(ROOT, "data", "external")

FRED = [
    ("FEDFUNDS", "Fed Funds target"),
    ("DGS10", "10y treasury"),
    ("DGS2", "2y treasury"),
    ("T10Y2Y", "10y-2y spread"),
]
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def download():
    os.makedirs(EXT, exist_ok=True)
    for sid, desc in FRED:
        path = os.path.join(EXT, f"fred_{sid}.csv")
        try:
            r = requests.get(URL.format(sid=sid), timeout=30)
            r.raise_for_status()
            df = pd.read_csv(pd.io.common.StringIO(r.text))
            # fredgraph.csv: observation_date,<SID>
            date_col = df.columns[0]
            val_col = df.columns[1]
            out = df[[date_col, val_col]].rename(
                columns={date_col: "date", val_col: "value"})
            out["date"] = pd.to_datetime(out["date"])
            out = out.dropna(subset=["value"]).set_index("date").sort_index()
            out.to_csv(path)
            print(f"  {sid:<8} {len(out):>5} filas  {out.index.min().date()} -> {out.index.max().date()}  ({desc})")
        except Exception as e:
            print(f"  {sid:<8} FALLO: {e}")


if __name__ == "__main__":
    download()
