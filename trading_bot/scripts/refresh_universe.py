"""Descubre ETFs nuevos (IA, robotica, espacio, litio, uranio, defensa...)
y los deja como CANDIDATOS, sin tocar el universo operativo.

Por que existe: el universo se eligio a mano y quedo congelado. Una estrategia
que solo mira 12 ETFs clasicos no puede pescar el tema del momento. Esto mira
el listado oficial de ETFs de NASDAQ Trader y mide liquidez real con yfinance.

Salida: data/external/universe_candidates.json
  - no opera nada por si solo
  - Daniel decide que entra a universe.yaml

Uso:
    python -m scripts.refresh_universe
    python -m scripts.refresh_universe --min-adv 50 --limit 300
"""
import argparse
import csv
import io
import json
import os
import re
import sys
from datetime import date, datetime, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features.universe import entries, constraints  # noqa: E402

OUT_PATH = os.path.join(ROOT, "data", "external", "universe_candidates.json")
LIST_URLS = [
    "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; trading-bot research)"}

# Temas que interesan. Se busca en el nombre del fondo, no en el simbolo.
THEMES = re.compile(
    r"\b(ai|artificial intelligence|machine learning|robot|automation|cyber|"
    r"quantum|space|satellite|drone|clean energy|solar|wind|hydrogen|"
    r"lithium|battery|uranium|nuclear|rare earth|copper|mining|"
    r"biotech|genomic|gene|obesity|health(tech|care innovation)|"
    r"semiconductor|chip|cloud|software|fintech|payments|"
    r"blockchain|bitcoin|crypto|digital asset|"
    r"defen[cs]e|aerospace|infrastructure|water|agricultur|"
    r"electric vehicle|ev\b|autonomous|gaming|metaverse|"
    r"india|china|brazil|emerging)\b",
    re.I,
)
# Apalancados e inversos: se excluyen por riesgo, no por tema.
# Ojo: "\bultra\b" no atrapa "UltraShort" (no hay frontera entre las palabras),
# por eso van las variantes pegadas.
EXCLUDE = re.compile(
    r"\b(2x|3x|2\.5x|-1x|-2x|-3x|ultra|ultra\s*short|ultrapro|inverse|"
    r"short|bear|bull|daily target|leveraged|etn)\b",
    re.I,
)

# Etiqueta para agrupar el reporte. No filtra: solo ordena.
TAGS = [
    ("crypto", r"bitcoin|crypto|digital asset|blockchain|ether|ethereum"),
    ("semis", r"semiconductor|\bchip"),
    ("ia_software", r"\bai\b|artificial intelligence|machine learning|software|cloud|cyber|quantum"),
    ("defensa", r"defen[cs]e|aerospace|drone|space|satellite"),
    ("salud", r"biotech|genomic|gene|obesity|health|pharma"),
    ("energia_limpia", r"clean energy|solar|wind|hydrogen|uranium|nuclear|battery|lithium"),
    ("materiales", r"copper|rare earth|mining|metals|steel|gold|silver"),
    ("emergentes", r"emerging|china|india|brazil|asia|latam"),
    ("consumo", r"consumer|retail|gaming|travel|airline|jets"),
    ("infra", r"infrastructure|water|agricultur|robotic|autonomous|electric vehicle"),
]


def tag_of(name):
    for tag, pattern in TAGS:
        if re.search(pattern, name, re.I):
            return tag
    return "otros"


def fetch_listing():
    rows = []
    for url in LIST_URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=45)
            r.raise_for_status()
            text = r.text.split("File Creation Time")[0]
            rows += list(csv.DictReader(io.StringIO(text), delimiter="|"))
        except Exception as e:
            print(f"  WARN listado {url}: {e}")
    out = []
    seen = set()
    for r in rows:
        sym = (r.get("ACT Symbol") or r.get("Symbol") or "").strip().upper()
        name = (r.get("Security Name") or "").strip()
        if not sym or sym in seen:
            continue
        if (r.get("ETF") or "").strip() != "Y" or (r.get("Test Issue") or "").strip() != "N":
            continue
        if not THEMES.search(name) or EXCLUDE.search(name):
            continue
        seen.add(sym)
        out.append({"symbol": sym, "name": name, "tema": tag_of(name),
                    "exchange": (r.get("Exchange") or "").strip()})
    return out


def screen(cands, min_adv_musd, chunk=40):
    import pandas as pd
    import yfinance as yf

    good = []
    for i in range(0, len(cands), chunk):
        batch = cands[i:i + chunk]
        syms = [c["symbol"] for c in batch]
        try:
            data = yf.download(syms, period="1y", interval="1d", progress=False,
                               auto_adjust=True, group_by="ticker", threads=True)
        except Exception as e:
            print(f"  WARN batch {i}: {e}")
            continue
        for c in batch:
            s = c["symbol"]
            try:
                df = data[s].dropna(subset=["Close"])
            except Exception:
                continue
            if len(df) < 120 or float(df["Close"].iloc[-1]) < 5:
                continue
            adv = float((df["Close"] * df["Volume"]).tail(20).mean()) / 1e6
            if adv < min_adv_musd:
                continue
            good.append({**c, "bars": int(len(df)), "price": round(float(df["Close"].iloc[-1]), 2),
                         "adv20_musd": round(adv, 1)})
        print(f"  ... {min(i + chunk, len(cands))}/{len(cands)} revisados, {len(good)} pasan")
    return sorted(good, key=lambda x: -x["adv20_musd"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-adv", type=float, default=None, help="USD millones/dia")
    ap.add_argument("--limit", type=int, default=250, help="max candidatos a descargar")
    args = ap.parse_args()

    cfg_adv = float(constraints().get("min_avg_dollar_volume_usd", 20_000_000)) / 1e6
    min_adv = args.min_adv if args.min_adv is not None else cfg_adv

    print("1) Listado oficial NASDAQ Trader")
    cands = fetch_listing()
    print(f"   {len(cands)} ETFs tematicos, sin apalancados")

    known = {e["symbol"] for e in entries(("core", "thematic", "crypto"))}
    cands = [c for c in cands if c["symbol"] not in known][:args.limit]
    print(f"   {len(cands)} no estan en universe.yaml")

    print(f"2) Liquidez real (ADV20 >= ${min_adv:.0f}M, 1 anio de historia)")
    good = screen(cands, min_adv)

    payload = {
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "nasdaqtrader.com SymDir (ETF=Y) + yfinance 1y",
        "filters": {"min_adv20_musd": min_adv, "min_bars": 120, "min_price": 5,
                    "exclude": "leveraged/inverse/ETN", "themes": THEMES.pattern[:120]},
        "universe_symbols": sorted(known),
        "count": len(good),
        "candidates": good,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n{len(good)} candidatos -> {OUT_PATH}")
    por_tema = {}
    for c in good:
        por_tema.setdefault(c.get("tema", "otros"), []).append(c)
    for tema in sorted(por_tema, key=lambda t: -max(x["adv20_musd"] for x in por_tema[t])):
        print(f"  [{tema}]")
        for c in por_tema[tema][:6]:
            print(f"    {c['symbol']:<6} ${c['adv20_musd']:>7.1f}M/dia  {c['name'][:58]}")
    return payload


if __name__ == "__main__":
    main()
