"""Cruce de dinero informado: 13F de fondos + Form 4 de insiders.

Que responde:
  - Que compraron los fondos que siguen los buenos (13F, lag ~45 dias).
  - Que insiders compraron de verdad (Form 4 codigo P, lag ~2 dias).

Que NO hace:
  - No opera. Escribe results/smart_money_report.json para revisar.
  - No usa "traders de IBKR": IBKR no publica posiciones de clientes.

Uso:
    python -m research.smart_money
    python -m research.smart_money --tickers AAPL,MSFT,NVDA
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import edgar  # noqa: E402

WATCHLIST_PATH = os.path.join(ROOT, "research", "smart_money_watchlist.yaml")
REPORT_PATH = os.path.join(ROOT, "results", "smart_money_report.json")
MIN_POSITION_USD = 5_000_000


def load_watchlist(path=None):
    path = path or WATCHLIST_PATH
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("funds", []), cfg.get("insider_tickers", [])


def aggregate(holdings):
    """Suma filas por CUSIP (un fondo puede reportar varios managers)."""
    agg = {}
    for h in holdings:
        cusip = h.get("cusip") or h.get("issuer")
        if not cusip:
            continue
        cur = agg.setdefault(cusip, {"issuer": h.get("issuer", ""), "shares": 0.0,
                                     "value_usd": 0.0, "title": h.get("title", "")})
        cur["shares"] += h.get("shares", 0.0)
        cur["value_usd"] += h.get("value_usd", 0.0)
    return agg


def diff_positions(prev, curr, min_value=MIN_POSITION_USD):
    """Clasifica por acciones (el precio no debe simular compras)."""
    out = {"new": [], "added": [], "trimmed": [], "exited": []}
    for cusip, c in curr.items():
        p = prev.get(cusip)
        if c["value_usd"] < min_value:
            continue
        if not p or p["shares"] <= 0:
            out["new"].append({**c, "cusip": cusip})
        elif c["shares"] > p["shares"] * 1.05:
            out["added"].append({**c, "cusip": cusip,
                                 "shares_delta": c["shares"] - p["shares"]})
    for cusip, p in prev.items():
        if p["value_usd"] < min_value:
            continue
        c = curr.get(cusip)
        if not c or c["shares"] <= 0:
            out["exited"].append({**p, "cusip": cusip})
        elif c["shares"] < p["shares"] * 0.95:
            out["trimmed"].append({**c, "cusip": cusip,
                                   "shares_delta": c["shares"] - p["shares"]})
    for key in out:
        out[key].sort(key=lambda x: -x["value_usd"])
    return out


def last_two_13f(cik):
    filings = [f for f in edgar.recent_filings(cik, "13F", limit=12)
               if f["form"] == "13F-HR"]
    if not filings:
        return None, [], []
    latest = filings[0]
    curr = _holdings_for(cik, latest)
    prev = []
    if len(filings) > 1:
        prev = _holdings_for(cik, filings[1])
    return latest, curr, prev


def _holdings_for(cik, filing):
    intentos = fallos = 0
    for name in edgar.filing_files(cik, filing["accession"]):
        low = name.lower()
        if not low.endswith(".xml") or low.startswith("xsl") or low == "primary_doc.xml":
            continue
        intentos += 1
        try:
            holdings = edgar.parse_13f(edgar.filing_document(cik, filing["accession"], name))
        except Exception:
            fallos += 1
            continue
        if holdings:
            return holdings
    if intentos and fallos == intentos:
        raise RuntimeError(f"no se pudo bajar el infotable 13F de {filing['accession']}")
    return []


def analyze_fund(fund):
    cik = fund["cik"]
    filing, curr, prev = last_two_13f(cik)
    if not filing or not curr:
        return {"name": fund.get("name", cik), "cik": cik, "status": "sin_13f"}
    changes = diff_positions(aggregate(prev), aggregate(curr)) if prev else \
        {"new": [], "added": [], "trimmed": [], "exited": []}
    total = sum(h["value_usd"] for h in curr)
    return {
        "name": fund.get("name", cik),
        "cik": cik,
        "status": "ok",
        "weight": fund.get("weight", 1),
        "filing_date": filing["filing_date"],
        "report_date": filing["report_date"],
        "total_usd": round(total, 0),
        "n_positions": len(aggregate(curr)),
        "new": changes["new"][:10],
        "added": changes["added"][:10],
        "trimmed": changes["trimmed"][:5],
        "exited": changes["exited"][:5],
    }


def conviction(funds):
    """Cuenta cuantos fondos compran el mismo CUSIP (nuevo o ampliado)."""
    tally = {}
    for f in funds:
        if f.get("status") != "ok" or f.get("weight", 1) <= 0:
            continue
        for kind in ("new", "added"):
            for pos in f.get(kind, []):
                cusip = pos["cusip"]
                cur = tally.setdefault(cusip, {"cusip": cusip, "issuer": pos["issuer"],
                                               "funds": [], "value_usd": 0.0})
                if f["name"] not in cur["funds"]:
                    cur["funds"].append(f["name"])
                cur["value_usd"] += pos["value_usd"]
    ranked = sorted(tally.values(), key=lambda x: (-len(x["funds"]), -x["value_usd"]))
    for r in ranked:
        r["value_usd"] = round(r["value_usd"], 0)
    return ranked[:25]


def insider_scan(tickers, days=30):
    tmap = edgar.ticker_map(tickers)
    out = []
    for ticker in tickers:
        cik = tmap.get(ticker.upper())
        if not cik:
            out.append({"symbol": ticker, "status": "sin_cik"})
            continue
        try:
            rows = edgar.form4_for_issuer(cik, days=days)
        except Exception as e:
            out.append({"symbol": ticker, "status": f"error: {e}"})
            continue
        buys = [r for r in rows if r["code"] == "P" and r["shares"] > 0]
        if not buys:
            out.append({"symbol": ticker, "status": "sin_compras", "n_transacciones": len(rows)})
            continue
        insiders = sorted({b["insider"] for b in buys})
        out.append({
            "symbol": ticker,
            "status": "compras",
            "n_compras": len(buys),
            "n_insiders": len(insiders),
            "insiders": insiders[:8],
            "usd": round(sum(b["shares"] * b["price"] for b in buys), 0),
            "ultima": max(b["date"] for b in buys),
            "cluster": len(insiders) >= 2,
        })
    return out


def run(tickers=None, days=30, enrich=True, write=True):
    funds_cfg, default_tickers = load_watchlist()
    funds = []
    for fund in funds_cfg:
        try:
            funds.append(analyze_fund(fund))
        except Exception as e:
            funds.append({"name": fund.get("name", "?"), "cik": fund.get("cik"),
                          "status": f"error: {e}"})
    top = conviction(funds)
    if enrich and top:
        try:
            mapping = edgar.openfigi_tickers([t["cusip"] for t in top])
            for t in top:
                t["ticker"] = mapping.get(t["cusip"])
        except Exception:
            pass
    try:
        insiders = insider_scan(tickers or default_tickers, days=days)
    except Exception as e:
        # Un fallo en Form 4 no debe tirar el 13F que ya se calculo.
        insiders = [{"symbol": "*", "status": f"error: {e}"}]
    report = {
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": ["SEC EDGAR 13F-HR", "SEC EDGAR Form 4", "OpenFIGI (CUSIP->ticker)"],
        "lags": {"13F": "~45 dias, trimestral", "Form4": "~2 dias"},
        "funds": funds,
        "conviction": top,
        "insiders": insiders,
        "fetch_stats": dict(edgar.STATS),
        "nota": ("13F muestra posiciones de fondos, no de 'traders de IBKR'. "
                 "Ninguna senal de este reporte esta backtesteada ni entra al bot."),
    }
    if write:
        os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="", help="lista separada por comas")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--no-enrich", action="store_true")
    args = ap.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or None
    rep = run(tickers=tickers, days=args.days, enrich=not args.no_enrich)
    ok = [f for f in rep["funds"] if f.get("status") == "ok"]
    print(f"Fondos OK {len(ok)}/{len(rep['funds'])}")
    print("\nConviccion (fondos comprando lo mismo):")
    for c in rep["conviction"][:12]:
        print(f"  {c.get('ticker') or '?':<6} {len(c['funds'])} fondos  "
              f"${c['value_usd']/1e6:>8.0f}M  {c['issuer'][:40]}")
    print("\nInsiders:")
    for i in rep["insiders"]:
        if i["status"] == "compras":
            print(f"  {i['symbol']:<6} {i['n_insiders']} insiders  ${i['usd']/1e6:.2f}M"
                  f"{'  CLUSTER' if i['cluster'] else ''}")
    print(f"\nReporte: {REPORT_PATH}")


if __name__ == "__main__":
    main()
