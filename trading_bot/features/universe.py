"""Universo operativo: una sola fuente (`universe.yaml`).

Antes el universo estaba repetido en cuatro sitios y cada uno tenia una
lista distinta. El resultado: `EXPANDED_UNIVERSE` pedia 8 simbolos que el
loader de Alpaca no conocia y que no tenian CSV, asi que se saltaban sin
error. Este modulo centraliza la lista y los filtros.

No decide senales: solo responde que simbolos se pueden mirar y cuales se
pueden operar hoy.
"""
import os

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNIVERSE_PATH = os.path.join(ROOT, "universe.yaml")
CACHE_DIR = os.path.join(ROOT, "data", "tv_cache")

DEFAULT_CONSTRAINTS = {
    "min_avg_dollar_volume_usd": 20_000_000,
    "min_bars_trade": 250,
    "max_positions_per_cluster": 2,
    "max_position_pct": 0.33,
}

_cache = {"mtime": None, "cfg": None}


def load_config(path=None):
    """Lee universe.yaml (cacheado por mtime). Si falta, devuelve vacio."""
    path = path or UNIVERSE_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {"core": [], "thematic": [], "crypto": [], "constraints": dict(DEFAULT_CONSTRAINTS)}
    if _cache["cfg"] is not None and _cache["mtime"] == mtime and _cache.get("path") == path:
        return _cache["cfg"]
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for section in ("core", "thematic", "crypto"):
        cfg.setdefault(section, [])
    merged = dict(DEFAULT_CONSTRAINTS)
    merged.update(cfg.get("constraints") or {})
    cfg["constraints"] = merged
    _cache.update(mtime=mtime, cfg=cfg, path=path)
    return cfg


def entries(sections=("core", "thematic"), path=None):
    """Lista plana de dicts con symbol/exchange/name/cluster/yf."""
    cfg = load_config(path)
    out = []
    seen = set()
    for section in sections:
        for e in cfg.get(section) or []:
            sym = str(e.get("symbol", "")).upper()
            if not sym or sym in seen:
                continue
            seen.add(sym)
            out.append({
                "symbol": sym,
                "exchange": e.get("exchange", "AMEX"),
                "name": e.get("name", sym),
                "cluster": e.get("cluster", "other"),
                "yf": e.get("yf", sym),
            })
    return out


def live_universe(path=None):
    """Tuplas (symbol, exchange, name) para el bot live.

    Solo `core` (11 ETFs, USO fuera por cola 2015). Decision 2026-12-11: el walk-forward 51 vs 12
    concluyo que los 39 thematic no pagan (D mediana -9.78%); el bot opera
    el nucleo y el optimizador (UNIVERSE_LIVE) ya lo usa, cerrando el
    desajuste live != backtest.
    """
    return [(e["symbol"], e["exchange"], e["name"]) for e in entries(("core",), path=path)]


def backtest_universe(path=None):
    """Core + thematic + crypto, para descargar historia larga."""
    return [(e["symbol"], e["exchange"], e["name"])
            for e in entries(("core", "thematic", "crypto"), path=path)]


def cluster_map(path=None):
    return {e["symbol"]: e["cluster"] for e in entries(("core", "thematic", "crypto"), path=path)}


def cluster_of(symbol, path=None):
    return cluster_map(path).get(str(symbol).upper(), "other")


def constraints(path=None):
    return load_config(path)["constraints"]


def _cache_path(symbol, exchange=""):
    exact = os.path.join(CACHE_DIR, f"{symbol}_{exchange}.csv")
    if exchange and os.path.exists(exact):
        return exact
    for exch in ("AMEX", "NASDAQ", "NYSE", "CBOE", "BINANCE"):
        p = os.path.join(CACHE_DIR, f"{symbol}_{exch}.csv")
        if os.path.exists(p):
            return p
    return None


def cached_bars(symbol, exchange=""):
    """DataFrame del cache local (volumen consolidado), o vacio."""
    p = _cache_path(symbol, exchange)
    if not p:
        return pd.DataFrame()
    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df.dropna(subset=["close"])
    except Exception:
        return pd.DataFrame()


def avg_dollar_volume(symbol, exchange="", days=20):
    """USD/dia promedio de las ultimas `days` sesiones. None si no hay dato."""
    df = cached_bars(symbol, exchange)
    if df.empty or "volume" not in df or len(df) < min(days, 5):
        return None
    tail = df.tail(days)
    return float((tail["close"] * tail["volume"]).mean())


def tradeable(symbol, exchange="", cfg=None):
    """(ok, motivo). Liquidez + historia + operabilidad real en Alpaca.

    Un ETF puede existir en yfinance y no en Alpaca; en ese caso no se puede
    comprar cuando pases a vivo, asi que no cuenta como tradeable aunque tenga
    cache y liquidez. La senal es otra capa, esta funcion es solo el gate.
    """
    cfg = cfg or constraints()
    sym = str(symbol).upper()
    try:
        from data import alpaca_loader
        ta = alpaca_loader.alpaca_tradable([sym])
    except Exception:
        ta = {}
    if ta.get(sym) is False:
        return False, "no_tradeable_alpaca"
    df = cached_bars(symbol, exchange)
    if df.empty:
        # Sin cache no se puede medir historia ni liquidez. Antes devolvia True
        # ("sin_cache") y un ETF sin historia podia operarse a ciegas.
        return False, "sin_historia"
    min_bars = int(cfg.get("min_bars_trade", 250))
    if len(df) < min_bars:
        return False, f"historia {len(df)}<{min_bars} (observacion)"
    adv = avg_dollar_volume(symbol, exchange)
    min_adv = float(cfg.get("min_avg_dollar_volume_usd", 20_000_000))
    if adv is not None and adv < min_adv:
        return False, f"ADV ${adv/1e6:.1f}M<${min_adv/1e6:.0f}M"
    return True, "ok"
