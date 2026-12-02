"""Alpaca data adapter via REST API con Basic Auth."""
import datetime
import os
import requests
import pandas as pd

API_KEY = os.environ.get("ALPACA_API_KEY", "")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
DATA_URL = "https://data.alpaca.markets/v2/stocks"
# El endpoint de assets vive en la API de trading (paper), no en data.
# data.alpaca.markets/v2/assets devuelve 404.
ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
ACCOUNT_URL = "https://paper-api.alpaca.markets/v2/account"

AUTH = (API_KEY, SECRET_KEY) if API_KEY and SECRET_KEY else None

_keys_ok = None  # cache: None=no verificado, True/False=resultado

def verify_keys():
    global _keys_ok
    if _keys_ok is not None:
        return _keys_ok
    if not AUTH:
        print(f"Alpaca: API_KEY={'si' if API_KEY else 'no'}({len(API_KEY)}) SECRET={'si' if SECRET_KEY else 'no'}({len(SECRET_KEY)})")
        _keys_ok = False
        return False
    try:
        r = requests.get(ACCOUNT_URL, auth=AUTH, timeout=10)
        if r.status_code == 200:
            acct = r.json()
            print(f"Alpaca keys OK: paper ${float(acct.get('cash',0)):,.0f}")
            _keys_ok = True
        else:
            print(f"Alpaca keys FAIL: HTTP {r.status_code}")
            _keys_ok = False
    except Exception as e:
        print(f"Alpaca keys ERROR: {e}")
        _keys_ok = False
    return _keys_ok


def fetch_alpaca_bars(symbol, limit=500):
    if not verify_keys():
        return pd.DataFrame()
    try:
        url = f"{DATA_URL}/{symbol}/bars"
        # OJO: sin start/end el feed IEX devuelve {"bars": null} (200 vacio).
        # Hay que pedir un rango de fechas explicito. SIP da 403 en esta cuenta
        # (sin suscripcion), asi que se queda en iex.
        # adjustment=all: split+dividendos ajustados, igual que el auto_adjust
        # de yfinance. Antes iba raw y un split (URA/TAN/ARKK/XBI/IBIT) metia
        # un gap falso en trend/setup/ATR/barreras.
        end = datetime.date.today()
        start = end - datetime.timedelta(days=int(limit * 1.6) + 20)
        # sort=desc: devuelve las `limit` barras MAS recientes (nuevas primero).
        # Con sort=asc + limit se devuelven las mas viejas del rango y se
        # pierde el presente. Luego sort_index() las deja cronologicas.
        params = {"timeframe": "1Day", "start": start.isoformat(),
                  "end": end.isoformat(), "limit": limit, "feed": "iex",
                  "adjustment": "all", "sort": "desc"}
        response = requests.get(url, auth=AUTH, params=params, timeout=15)
        if response.status_code != 200:
            return pd.DataFrame()
        bars = response.json().get("bars") or []
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df["date"] = pd.to_datetime(df["t"])
        df = df.set_index("date").rename(columns={"o":"open","h":"high","l":"low","c":"close","v":"volume"})
        df = df[["open","high","low","close","volume"]].dropna(subset=["close"])
        df = df.sort_index()
        print(f"Alpaca {symbol}: {len(df)} bars OK")
        return df
    except Exception:
        return pd.DataFrame()


# Simbolos que no son acciones/ETF de EE.UU. y por tanto no existen en Alpaca.
_CRYPTO = {"BTCUSD", "BTCUSDT", "ETHUSD", "ETHUSDT", "SOLUSD", "SOLUSDT",
           "BNBUSD", "BNBUSDT", "XRPUSD", "XRPUSDT", "ADAUSD", "ADAUSDT",
           "AVAXUSD", "AVAXUSDT", "DOTUSD", "DOTUSDT", "LINKUSD", "LINKUSDT"}


def load_via_alpaca(symbol, exchange=""):
    """Barras diarias de cualquier accion/ETF de EE.UU. en Alpaca.

    Antes habia un mapa fijo de 12 ETFs: todo lo demas devolvia vacio y el
    bot lo saltaba en silencio (asi murio EXPANDED_UNIVERSE). Ahora se pide
    el simbolo tal cual; si Alpaca no lo tiene, el caller cae al cache CSV.
    """
    sym = str(symbol or "").upper()
    if not sym or not API_KEY or sym in _CRYPTO:
        return pd.DataFrame()
    return fetch_alpaca_bars(sym)


_tradable_cache = {}  # symbol -> bool (True/False); ausente = no verificado


def alpaca_tradable(symbols):
    """{symbol: bool} — tradeable en Alpaca (us_equity activo).

    Un simbolo puede existir en yfinance y NO ser operable en Alpaca. El
    universo se arma con yfinance (ADV/historia) pero se ejecuta en Alpaca:
    esta funcion cierra esa brecha. Cachea por simbolo; el que Alpaca no
    devuelve cuenta como False.
    """
    global _tradable_cache
    syms = [s.upper() for s in (symbols or []) if s and s.upper() not in _CRYPTO]
    if not syms:
        return {}
    unknown = [s for s in syms if s not in _tradable_cache]
    if unknown and verify_keys():
        # lotes chicos: el filtro symbols tiene limite practico y un lote
        # gigante devuelve vacio sin error claro.
        for i in range(0, len(unknown), 20):
            chunk = unknown[i:i + 20]
            try:
                r = requests.get(ASSETS_URL, auth=AUTH,
                                 params={"asset_class": "us_equity", "status": "active",
                                         "symbols": ",".join(chunk)},
                                 timeout=20)
                if r.status_code != 200:
                    print(f"Alpaca assets: HTTP {r.status_code} {r.text[:160]}")
                    continue
                data = r.json()
                print(f"Alpaca assets: {len(data)} activos devueltos para {len(chunk)} pedidos")
                # El endpoint ignora el filtro symbols y devuelve TODO el
                # catalogo: se cachea entero para no repetir 51 descargas.
                for a in data:
                    _tradable_cache[a["symbol"]] = bool(a.get("tradable"))
                for s in chunk:
                    _tradable_cache.setdefault(s, False)
            except Exception as e:
                print(f"Alpaca assets ERROR: {e}")
                continue
    # Solo se devuelve lo que se pudo verificar; ausente = sin confirmar.
    return {s: _tradable_cache[s] for s in syms if s in _tradable_cache}
