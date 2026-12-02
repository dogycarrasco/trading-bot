"""SEC EDGAR sin API key: 13F de fondos y Form 4 de insiders.

Por que esto y no "seguir traders de IBKR": Interactive Brokers no publica
las posiciones de sus clientes ni tiene copy-trading. Lo que si es publico,
gratis y verificable son los formularios de la SEC:

  - 13F-HR: posiciones trimestrales de fondos con > USD 100M. Lag ~45 dias.
  - Form 4: compras/ventas de insiders (directivos y >10%). Lag ~2 dias.

Ambos llegan como XML. Este modulo los baja, los cachea y los convierte en
dicts. No decide nada: eso es research/smart_money.py.

Nota: SEC bloquea IPs que no mandan User-Agent identificable. Se puede
configurar con SEC_USER_AGENT (nombre + email de contacto).
"""
import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "data", "external", "sec_cache")
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{name}"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "trading-bot research dogycarrasco@users.noreply.github.com",
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}
_last_request = [0.0]


def _get(url, timeout=30):
    """GET con rate limit SEC (10 req/s) y cache en disco por URL."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:20]
    path = os.path.join(CACHE_DIR, key)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    wait = 0.15 - (time.time() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    _last_request[0] = time.time()
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} en {url}")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "wb") as f:
        f.write(r.content)
    return r.content


def _json(url):
    return json.loads(_get(url).decode("utf-8"))


def _local(tag):
    return tag.split("}")[-1]


def _child(elem, name):
    for c in list(elem):
        if _local(c.tag) == name:
            return c
    return None


def _text(elem, *path):
    cur = elem
    for name in path:
        if cur is None:
            return ""
        cur = _child(cur, name)
    if cur is None or cur.text is None:
        return ""
    return cur.text.strip()


def _num(value):
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def cik_padded(cik):
    return str(int(cik)).zfill(10)


def submissions(cik):
    return _json(SUBMISSIONS_URL.format(cik=cik_padded(cik)))


def recent_filings(cik, form_prefix="13F", limit=10, exact=None):
    """Filas de filings recientes cuyo form empieza con `form_prefix`.

    `exact` evita falsos positivos como "424B2" al buscar Form 4.
    """
    data = submissions(cik)
    recent = (data.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    out = []
    for i, form in enumerate(forms):
        if exact is not None:
            if form not in exact:
                continue
        elif not str(form).startswith(form_prefix):
            continue
        out.append({
            "form": form,
            "filing_date": recent["filingDate"][i],
            "report_date": recent["reportDate"][i],
            "accession": recent["accessionNumber"][i],
            "primary_document": recent["primaryDocument"][i],
        })
        if len(out) >= limit:
            break
    return out


def filing_files(cik, accession):
    acc = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/index.json"
    data = _json(url)
    return [item["name"] for item in data.get("directory", {}).get("item", [])]


def filing_document(cik, accession, name):
    acc = accession.replace("-", "")
    url = ARCHIVE.format(cik=int(cik), acc=acc, name=name)
    return _get(url)


def parse_13f(xml_bytes):
    """Holdings de un infotable 13F.

    Desde el 3-ene-2023 la SEC exige el valor en dolares enteros, no en miles.
    Multiplicar por 1000 (practica vieja) inflaba todo por mil.
    """
    root = ET.fromstring(xml_bytes)
    holdings = []
    for node in root.iter():
        if _local(node.tag) != "infoTable":
            continue
        amount = _child(node, "shrsOrPrnAmt")
        holdings.append({
            "issuer": _text(node, "nameOfIssuer"),
            "title": _text(node, "titleOfClass"),
            "cusip": _text(node, "cusip"),
            "value_usd": _num(_text(node, "value")),
            "shares": _num(_text(amount, "sshPrnamt")) if amount is not None else 0.0,
            "put_call": _text(node, "putCall") or None,
        })
    return holdings


def latest_13f(cik):
    """(filing, holdings). Salta enmiendas 13F-HR/A y 13F-NT."""
    for filing in recent_filings(cik, "13F", limit=12):
        if filing["form"] != "13F-HR":
            continue
        names = filing_files(cik, filing["accession"])
        for name in names:
            if not name.lower().endswith(".xml") or name == "primary_doc.xml":
                continue
            try:
                holdings = parse_13f(filing_document(cik, filing["accession"], name))
            except Exception:
                continue
            if holdings:
                return filing, holdings
    return None, []


def parse_form4(xml_bytes):
    """Transacciones no derivadas de un Form 4 (codigo P=compra, S=venta)."""
    root = ET.fromstring(xml_bytes)
    issuer_symbol = ""
    owner_name = ""
    owner_title = ""
    for node in root.iter():
        if _local(node.tag) == "issuer":
            issuer_symbol = _text(node, "issuerTradingSymbol") or issuer_symbol
        if _local(node.tag) == "reportingOwnerId":
            owner_name = _text(node, "rptOwnerName") or owner_name
        if _local(node.tag) == "relationship":
            owner_title = _text(node, "officerTitle") or owner_title
    rows = []
    for node in root.iter():
        if _local(node.tag) != "nonDerivativeTransaction":
            continue
        coding = _child(node, "transactionCoding")
        amounts = _child(node, "transactionAmounts")
        price = _child(amounts, "transactionPricePerShare") if amounts is not None else None
        rows.append({
            "symbol": issuer_symbol,
            "insider": owner_name,
            "title": owner_title,
            "code": _text(coding, "transactionCode"),
            "date": _text(node, "transactionDate", "value"),
            "shares": _num(_text(amounts, "transactionShares", "value")) if amounts is not None else 0.0,
            "price": _num(_text(price, "value")) if price is not None else 0.0,
            "acquired_disposed": _text(amounts, "transactionAcquiredDisposedCode", "value") if amounts is not None else "",
        })
    return rows


def _form4_document_name(cik, filing):
    """El `primaryDocument` de un Form 4 suele ser la vista XSL, no el XML."""
    try:
        names = filing_files(cik, filing["accession"])
    except Exception:
        names = []
    for name in names:
        low = name.lower()
        if low.endswith(".xml") and not low.startswith("xsl") and low != "primary_doc.xml":
            return name
    primary = filing["primary_document"]
    return primary.split("/")[-1]


def form4_for_issuer(cik, days=30):
    """Compras (P) y ventas (S) de insiders del emisor en los ultimos `days`."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
    out = []
    for filing in recent_filings(cik, "4", limit=60, exact=("4", "4/A")):
        if filing["filing_date"] < since:
            break
        if filing["form"] not in ("4", "4/A"):
            continue
        try:
            name = _form4_document_name(cik, filing)
            xml = filing_document(cik, filing["accession"], name)
            rows = parse_form4(xml)
        except Exception:
            continue
        for row in rows:
            row["filed"] = filing["filing_date"]
            out.append(row)
    return out


def ticker_map(refresh_days=7):
    """{TICKER: cik}. Cachea company_tickers.json una semana."""
    path = os.path.join(CACHE_DIR, "company_tickers.json")
    try:
        age = datetime.now().timestamp() - os.path.getmtime(path)
        if age < refresh_days * 86400:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            return {v["ticker"].upper(): v["cik_str"] for v in raw.values()}
    except OSError:
        pass
    raw = _json(TICKERS_URL)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(raw, f)
    return {v["ticker"].upper(): v["cik_str"] for v in raw.values()}


def openfigi_tickers(cusips, batch=10):
    """CUSIP -> ticker via OpenFIGI (gratis, sin key, best-effort)."""
    out = {}
    cusips = [c for c in cusips if c]
    for i in range(0, len(cusips), batch):
        chunk = cusips[i:i + batch]
        try:
            r = requests.post(
                "https://api.openfigi.com/v3/mapping",
                json=[{"idType": "ID_CUSIP", "idValue": c} for c in chunk],
                headers={"Content-Type": "application/json"},
                timeout=20,
            )
            if r.status_code != 200:
                continue
            for cusip, item in zip(chunk, r.json()):
                data = (item or {}).get("data") or []
                if data:
                    out[cusip] = data[0].get("ticker")
        except Exception:
            continue
        time.sleep(0.3)
    return out
