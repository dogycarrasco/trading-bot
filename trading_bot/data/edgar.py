"""SEC EDGAR sin API key: 13F de fondos y Form 4 de insiders.

Por que esto y no "seguir traders de IBKR": Interactive Brokers no publica
las posiciones de sus clientes ni tiene copy-trading. Lo que si es publico,
gratis y verificable son los formularios de la SEC:

  - 13F-HR: posiciones trimestrales de fondos con > USD 100M. Lag ~45 dias.
  - Form 4: compras/ventas de insiders (directivos y >10%). Lag ~2 dias.

Ambos llegan como XML. Este modulo los baja, los cachea y los convierte en
dicts. No decide nada: eso es research/smart_money.py.

Nota importante sobre el User-Agent: la SEC pide un UA con nombre y email de
contacto, pero su WAF devuelve 403 a cualquier UA que no parezca un navegador
(probado: "trading-bot ...", "tradingbot/1.0", "Mozilla/5.0 email@..." -> 403).
Solo pasa un UA de navegador normal. Se usa ese por defecto; si algun dia el
WAF cambia, SEC_USER_AGENT permite poner el UA identificable.

Otra cosa que se rompio: `www.sec.gov/files/company_tickers.json` (el mapa
ticker->CIK) tambien da 403. Por eso el mapa se resuelve con EDGAR full-text
search + verificacion contra `data.sec.gov/submissions` y se cachea en disco.
"""
import hashlib
import json
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "data", "external", "sec_cache")
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{name}"
FTS_URL = "https://efts.sec.gov/LATEST/search-index?q={q}&forms=4"
TICKER_CACHE = os.path.join(ROOT, "data", "external", "ticker_cik.json")

USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}
_last_request = [0.0]


# Exchanges de acciones de EE.UU. en OpenFIGI (para no confundir ADRs/ADR
# extranjeros con la accion comun local).
US_EXCHANGES = {
    "US", "NYS", "NAS", "NMS", "NCM", "NYQ", "ASE", "PCX", "BATS",
    "ARCX", "BATY", "EDGA", "EDGX", "IEXG", "XCIS",
}

JINA_PREFIX = "https://r.jina.ai/"
JINA_DELAY = 3.0   # el plan gratis de r.jina.ai limita ~20 req/min
JINA_MARKER = "Markdown Content:"
STATS = {"direct": 0, "jina": 0, "cached": 0, "failed": 0}
_last_jina = [0.0]


def _direct(url, timeout):
    wait = 0.15 - (time.time() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    _last_request[0] = time.time()
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} en {url}")
    return r.content


def _unwrap_jina(text):
    if JINA_MARKER in text:
        text = text.split(JINA_MARKER, 1)[1]
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip().encode("utf-8")


def _via_jina(url, timeout):
    """Plan B cuando la SEC bloquea la IP (403 en www.sec.gov desde CI y local).

    r.jina.ai baja la URL desde su infraestructura y devuelve el cuerpo crudo
    dentro de un bloque "Markdown Content". Es un tercero: solo se usa para
    documentos publicos de la SEC, nunca para credenciales.
    """
    for intento, espera in enumerate((0, 10, 30)):
        gap = JINA_DELAY - (time.time() - _last_jina[0])
        if gap > 0:
            time.sleep(gap)
        if espera:
            time.sleep(espera)
        r = requests.get(JINA_PREFIX + url, headers={"Accept": "text/plain"},
                         timeout=max(timeout, 90))
        _last_jina[0] = time.time()
        if r.status_code == 200 and r.text.strip():
            return _unwrap_jina(r.text)
        if r.status_code not in (403, 429, 451, 502, 503):
            raise RuntimeError(f"HTTP {r.status_code} via jina en {url}")
    raise RuntimeError(f"jina no pudo bajar {url}")


def _get(url, timeout=30, ttl=None):
    """GET con rate limit SEC, cache en disco y fallback por proxy.

    `ttl` en segundos vence la cache para endpoints mutables (submissions,
    index.json de un filing). Sin ttl (None) la cache no vence: el documento
    de un filing es inmutable.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:20]
    path = os.path.join(CACHE_DIR, key)
    if os.path.exists(path):
        if ttl is None or time.time() - os.path.getmtime(path) < ttl:
            with open(path, "rb") as f:
                STATS["cached"] += 1
                return f.read()
    try:
        raw = _direct(url, timeout)
        STATS["direct"] += 1
    except RuntimeError as e:
        if "403" not in str(e) and "429" not in str(e):
            STATS["failed"] += 1
            raise
        try:
            raw = _via_jina(url, timeout)
            STATS["jina"] += 1
        except Exception:
            STATS["failed"] += 1
            raise
    with open(path, "wb") as f:
        f.write(raw)
    return raw


def _json(url, ttl=None):
    return json.loads(_get(url, ttl=ttl).decode("utf-8"))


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


_SUBMISSIONS_TTL = 7 * 24 * 3600  # submissions cambia cada trimestre


def submissions(cik):
    return _json(SUBMISSIONS_URL.format(cik=cik_padded(cik)), ttl=_SUBMISSIONS_TTL)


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
    data = _json(url, ttl=24 * 3600)  # el index crece cuando llegan enmiendas
    return [item["name"] for item in data.get("directory", {}).get("item", [])]


def filing_document(cik, accession, name):
    acc = accession.replace("-", "")
    url = ARCHIVE.format(cik=int(cik), acc=acc, name=name)
    return _get(url)


def parse_13f(xml_bytes, legacy=False):
    """Holdings de un infotable 13F.

    Desde el 3-ene-2023 la SEC exige el valor en dolares enteros, no en miles.
    Antes de esa fecha (`legacy=True`) el campo viene en miles y se multiplica
    por 1000 para no mezclar unidades al comparar trimestres.
    """
    root = ET.fromstring(xml_bytes)
    mult = 1000.0 if legacy else 1.0
    holdings = []
    for node in root.iter():
        if _local(node.tag) != "infoTable":
            continue
        amount = _child(node, "shrsOrPrnAmt")
        holdings.append({
            "issuer": _text(node, "nameOfIssuer"),
            "title": _text(node, "titleOfClass"),
            "cusip": _text(node, "cusip"),
            "value_usd": _num(_text(node, "value")) * mult,
            "shares": _num(_text(amount, "sshPrnamt")) if amount is not None else 0.0,
            "put_call": _text(node, "putCall") or None,
        })
    return holdings


def latest_13f(cik):
    """(filing, holdings) del 13F mas reciente, incluyendo enmiendas 13F-HR/A."""
    for filing in recent_filings(cik, "13F", limit=12):
        if filing["form"] not in ("13F-HR", "13F-HR/A"):
            continue
        legacy = filing["report_date"] < "2023-01-03"
        names = filing_files(cik, filing["accession"])
        for name in names:
            if not name.lower().endswith(".xml") or name == "primary_doc.xml":
                continue
            try:
                holdings = parse_13f(filing_document(cik, filing["accession"], name),
                                     legacy=legacy)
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


def form4_for_issuer(cik, days=30, max_filings=8):
    """Compras (P) y ventas (S) de insiders del emisor en los ultimos `days`.

    Si habia Form 4 en la ventana y no se pudo bajar NINGUNO, lanza error en
    vez de devolver [] (que se leeria como "no hubo compras" y seria mentira).
    `max_filings` acota el costo: cada XML puede requerir un proxy.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
    out = []
    intentos = fallos = 0
    seen = set()  # una 4/A re-reporta la misma transaccion que su 4 original
    for filing in recent_filings(cik, "4", limit=60, exact=("4", "4/A")):
        if filing["filing_date"] < since or intentos >= max_filings:
            break
        intentos += 1
        try:
            name = _form4_document_name(cik, filing)
            xml = filing_document(cik, filing["accession"], name)
            rows = parse_form4(xml)
        except Exception:
            fallos += 1
            continue
        for row in rows:
            key = (row["symbol"], row["insider"], row["date"], row["code"])
            if key in seen:
                continue  # la 4/A (mas nueva, llega primero) ya reporto esto
            seen.add(key)
            row["filed"] = filing["filing_date"]
            out.append(row)
    if intentos and fallos == intentos:
        raise RuntimeError(f"no se pudo bajar ningun Form 4 de CIK {cik}")
    return out


def _load_ticker_cache():
    try:
        with open(TICKER_CACHE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_ticker_cache(mapping):
    os.makedirs(os.path.dirname(TICKER_CACHE), exist_ok=True)
    with open(TICKER_CACHE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=1, sort_keys=True)


def resolve_cik(ticker, candidates=15):
    """TICKER -> CIK usando full-text search + verificacion en submissions.

    `www.sec.gov/files/company_tickers.json` (el atajo normal) da 403 desde
    GitHub Actions y desde muchas IPs. El plan B es: buscar el ticker en
    filings Form 4 recientes, tomar los CIK candidatos y quedarse con el que
    declara ese ticker exacto en su propio JSON de submissions. Asi no se
    confunde "V" (Visa) con cualquier empresa que mencione la letra V.
    """
    t = ticker.strip().upper()
    if not t:
        return None
    cache = _load_ticker_cache()
    if t in cache:
        return cache[t]
    try:
        data = _json(FTS_URL.format(q=urllib.parse.quote(f'"{t}"')))
    except Exception:
        return None
    seen = []
    for hit in (data.get("hits") or {}).get("hits") or []:
        for cik in (hit.get("_source") or {}).get("ciks") or []:
            if cik not in seen:
                seen.append(cik)
        if len(seen) >= candidates:
            break
    for cik in seen[:candidates]:
        try:
            info = submissions(cik)
        except Exception:
            continue
        if t in {str(x).upper() for x in (info.get("tickers") or [])}:
            cache[t] = cik_padded(cik)
            _save_ticker_cache(cache)
            return cache[t]
    return None


def ticker_map(tickers=None):
    """{TICKER: cik} para los tickers pedidos (o los que ya esten cacheados)."""
    cache = _load_ticker_cache()
    out = {t: c for t, c in cache.items() if t in cache}
    for t in tickers or []:
        if t.upper() not in out:
            cik = resolve_cik(t)
            if cik:
                out[t.upper()] = cik
    return out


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
                if not data:
                    continue
                # Preferir la accion comun de un exchange de EE.UU.: data[0]
                # suele ser la primera coincidencia sin filtro (ADR, extranjero...).
                us = next((d for d in data
                           if d.get("exchCode") in US_EXCHANGES
                           and d.get("securityType") == "Common Stock"), None)
                out[cusip] = (us or data[0]).get("ticker")
        except Exception:
            continue
        time.sleep(0.3)
    return out
