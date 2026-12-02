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
    """Suma filas por (CUSIP, put_call): una opcion no es la accion comun.

    Un fondo puede reportar varios managers; tambien puede tener la accion y
    puts/calls sobre la misma. Mezclarlos inflaba total_usd y generaba
    "new buy" falsos.
    """
    agg = {}
    for h in holdings:
        cusip = h.get("cusip") or h.get("issuer")
        if not cusip:
            continue
        put_call = h.get("put_call") or None
        key = (cusip, put_call)
        cur = agg.setdefault(key, {"issuer": h.get("issuer", ""), "cusip": cusip,
                                   "shares": 0.0, "value_usd": 0.0,
                                   "title": h.get("title", ""), "put_call": put_call})
        cur["shares"] += h.get("shares", 0.0)
        cur["value_usd"] += h.get("value_usd", 0.0)
    return agg


def stock_holdings(agg):
    """Solo acciones comunes (put_call=None): la base de la conviccion."""
    return {k[0]: v for k, v in agg.items() if v.get("put_call") is None}


def diff_positions(prev, curr, min_value=MIN_POSITION_USD):
    """Clasifica por peso en cartera, no por acciones.

    Comparar acciones rompe con splits (un 10:1 parece "+900%" falso). El peso
    (valor / total del fondo) es inmune a splits y a la inflacion del precio.
    """
    out = {"new": [], "added": [], "trimmed": [], "exited": []}
    prev_total = sum(h["value_usd"] for h in prev.values()) or 1.0
    curr_total = sum(h["value_usd"] for h in curr.values()) or 1.0
    for cusip, c in curr.items():
        if c["value_usd"] < min_value:
            continue
        p = prev.get(cusip)
        cw = c["value_usd"] / curr_total
        if not p or p["shares"] <= 0:
            out["new"].append({**c, "cusip": cusip})
        else:
            pw = p["value_usd"] / prev_total
            if cw > pw * 1.20 and (cw - pw) > 0.001:
                out["added"].append({**c, "cusip": cusip, "weight_delta": cw - pw})
    for cusip, p in prev.items():
        if p["value_usd"] < min_value:
            continue
        c = curr.get(cusip)
        pw = p["value_usd"] / prev_total
        if not c or c["shares"] <= 0:
            out["exited"].append({**p, "cusip": cusip})
        else:
            cw = c["value_usd"] / curr_total
            if cw < pw * 0.80 and (pw - cw) > 0.001:
                out["trimmed"].append({**c, "cusip": cusip, "weight_delta": cw - pw})
    for key in out:
        out[key].sort(key=lambda x: -x["value_usd"])
    return out


def _deduped_13f(cik):
    """13F-HR y 13F-HR/A, uno por periodo: la enmienda reemplaza al original.

    Sin esto, si el ultimo trimestre se enmendo lees el original (sin corregir)
    o comparas periodos no consecutivos cuando un 13F-NT se mete en el medio.
    """
    filings = [f for f in edgar.recent_filings(cik, "13F", limit=24)
               if f["form"] in ("13F-HR", "13F-HR/A")]
    by_period = {}
    for f in filings:
        period = f["report_date"]
        cur = by_period.get(period)
        if cur is None or f["filing_date"] > cur["filing_date"]:
            by_period[period] = f
    return sorted(by_period.values(), key=lambda x: x["filing_date"], reverse=True)


def last_two_13f(cik):
    filings = _deduped_13f(cik)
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
            holdings = edgar.parse_13f(
                edgar.filing_document(cik, filing["accession"], name),
                legacy=filing["report_date"] < "2023-01-03")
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
    stock = stock_holdings(aggregate(curr))
    changes = diff_positions(stock_holdings(aggregate(prev)), stock) if prev else \
        {"new": [], "added": [], "trimmed": [], "exited": []}
    total = sum(h["value_usd"] for h in stock.values())
    n_options = len(aggregate(curr)) - len(stock)
    return {
        "name": fund.get("name", cik),
        "cik": cik,
        "status": "ok",
        "weight": fund.get("weight", 1),
        "filing_date": filing["filing_date"],
        "report_date": filing["report_date"],
        "total_usd": round(total, 0),
        "n_positions": len(stock),
        "n_options": n_options,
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
