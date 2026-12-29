"""
Replay fiel del bot live (motor de 4 capas + triple barrier) sobre 10 anios.

Este es el puente que faltaba: el grid anterior optimizaba select_v8 (momentum
weighting), pero el bot live ejecuta MultiSignalEngine (regime + sentiment +
trend + setup) con triple barrier ATR. Aca se replaya ESE motor, punto a punto,
para que optimizar y aplicar sea la MISMA estrategia.

Reglas de honestidad:
- Todo es point-in-time: cada voto del dia d solo usa datos hasta d (rolling +
  shift; nunca el futuro).
- Capas no reconstruibles se neutralizan, no se inventan:
    * FinBERT (noticias) y OptionsHedge -> no participan del backtest (overlays live-only).
    * fear_greed / FRED (fed_funds, yields): si no hay historia, esa capa vota 0.
- Costos: fee + slippage sobre el turnover real de cada entrada/salida.
- La seleccion de parametros se hace en la primera mitad de ventanas; el reporte
  en la segunda (anidado), igual que backtest/validate.py.

Uso:
    python -m backtest.live_engine_backtest            # grid walk-forward completo
    python -m backtest.live_engine_backtest --years 5  # ventana corta (debug)
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from backtest.gate import evaluate as gate_evaluate  # noqa: E402
from backtest.run_v8_hedge_fund import load_macro_features  # noqa: E402
from features.triple_barrier import compute_barriers  # noqa: E402
from features.sizing import margin_mult, position_size_pct, BASE_POSITION_SIZE  # noqa: E402
from features.v38_predictive import rsi_ema_vwap_filter  # noqa: E402

HIST_DIR = os.path.join(ROOT, "data", "hist")
RESULTS_DIR = os.path.join(ROOT, "results")

RUN_STARTED_AT = datetime.now(timezone.utc)

# Seleccion robusta: no elegir la mediana mas alta de train a cualquier costo.
# Un ETF con 2 votos entra en mercados bajistas con demasiada facilidad; el
# piso de conviccion exige 3 capas. El peor train tambien debe respetar el
# mismo limite que el gate OOS, para no escoger una config que ya se rompio
# dentro de su propia muestra.
SELECTION_MIN_VOTES = 3
SELECTION_MAX_TRAIN_WORST = -5.0


def _git_sha():
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:12]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, timeout=5, check=False,
        )
        return out.stdout.strip()[:12] or None
    except Exception:
        return None


def _run_meta():
    now = datetime.now(timezone.utc)
    return {
        "generated_at": now.isoformat(),
        "started_at": RUN_STARTED_AT.isoformat(),
        "git_sha": _git_sha(),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "trigger": os.environ.get("GITHUB_EVENT_NAME", "local"),
        "workflow": os.environ.get("GITHUB_WORKFLOW"),
    }


def select_best(scored, max_train_worst=SELECTION_MAX_TRAIN_WORST):
    """Elige el mejor combo solo con informacion de train.

    Regla: entre los combos con piso de votos y peor ventana de train dentro
    del limite del gate, el de mejor peor ventana (maximin) y, en empate, la
    mayor mediana y el 4-tupla ordenado.

    Sin fallback: si ninguno califica devuelve (None, meta) con
    status="no_improvement". Elegir el "menos malo" del pool completo era
    justo lo que el gate OOS castigaba, y asi se reportaba una mejora que no
    existia.

    max_train_worst=None desactiva el piso absoluto (solo exige min_votes).
    El piso absoluto de -5 se calibro con un train sin crisis; con train
    expansivo que incluye 2020 deja cero elegibles. El gate OOS sigue
    aplicando -5 al resultado final.
    """
    def _worst(t):
        return t["train"].get("_worst_raw", t["train"].get("worst_pct", -999))

    eligible = [
        t for t in scored
        if int(t["params"].get("min_votes", 0)) >= SELECTION_MIN_VOTES
        and (max_train_worst is None or _worst(t) >= max_train_worst)
    ]
    floor_txt = "none" if max_train_worst is None else f">={max_train_worst}"
    policy = {
        "policy": "min_votes>={} and train.worst_pct {}; max(train.worst_pct), tie max(train.median_pct)".format(
            SELECTION_MIN_VOTES, floor_txt
        ),
        "eligible": len(eligible),
        "total": len(scored),
    }
    if not eligible:
        policy["status"] = "no_improvement"
        policy["reason"] = "ningun combo cumple min_votes>={} y train.worst_pct {}".format(
            SELECTION_MIN_VOTES, floor_txt
        )
        return None, policy

    best = max(eligible, key=lambda t: (
        t["train"].get("_worst_raw", t["train"].get("worst_pct", -999)),
        t["train"].get("_median_raw", t["train"].get("median_pct", -999)),
        -int(t["params"].get("min_votes", 0)),
        -float(t["params"].get("pt_factor", 0)),
        -float(t["params"].get("sl_factor", 0)),
        -int(t["params"].get("max_hold_days", 0)),
    ))
    policy["status"] = "selected"
    return best, policy

# Fallback del universo LIVE si `universe.yaml` no se puede leer. La fuente
# real es universe.yaml core; `UNIVERSE_LIVE` se deriva mas abajo con
# `live_universe_symbols()` para que agregar un core mueva live y backtest a
# la vez (antes estaba duplicado y el desajuste volvia en silencio).
_FALLBACK_UNIVERSE_LIVE = [
    "SPY", "QQQ", "XLK", "XLF", "XLE", "XLV",
    "XLY", "XLP", "XLI", "XLU", "GLD",
]

# Parametros que SI mueven la decision del bot live (los que el grid debe optimizar).
GRID = {
    "min_votes": [2, 3],
    "pt_factor": [3.0, 5.0, 8.0],
    "sl_factor": [3.0, 5.0, 8.0],
    "max_hold_days": [21, 42, 63],
    "trailing_trigger": [0.10],
    "trailing_drop": [-0.05],
}

# Baseline de la puerta relativa: la config sana por defecto con veto macro
# (min_votes=3, no el 2 que el optimizador descarta). Debe estar DENTRO del
# grid para que se mida en la misma corrida (pareado, mismo data_hash).
BASELINE_PARAMS = {
    "min_votes": 3,
    "pt_factor": 5.0,
    "sl_factor": 5.0,
    "max_hold_days": 63,
    "trailing_trigger": 0.10,
    "trailing_drop": -0.05,
}

MAX_POSITIONS = 5
# Costos: 6 bps por lado (1 fee + 5 slippage), aplicados sobre entrada y salida.
# Este es el modelo canonico del replay. (validate.py, el validador viejo de
# select_v8, usaba 10 bps por turnover; esta superseded por este engine.)
FEE_BPS = 1.0
SLIPPAGE_BPS = 5.0
COST_BPS = FEE_BPS + SLIPPAGE_BPS

TRAIN_BARS = 24
TEST_BARS = 6
HOLDOUT_FRAC = 0.20


# ---------------------------------------------------------------- datos ----
CACHE_DIR = os.path.join(ROOT, "data", "tv_cache")


def live_universe_symbols():
    """Simbolos de universe.yaml, en el mismo orden que usa el bot live."""
    path = os.path.join(ROOT, "universe.yaml")
    if not os.path.exists(path):
        return list(_FALLBACK_UNIVERSE_LIVE)
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        # Solo core (12), en linea con features.universe.live_universe.
        rows = list(cfg.get("core") or [])
        return [r["symbol"] for r in rows if isinstance(r, dict) and r.get("symbol")]
    except Exception:
        return list(_FALLBACK_UNIVERSE_LIVE)


# Derivado, no hardcodeado: la misma lista que usa el bot live.
UNIVERSE_LIVE = live_universe_symbols()


def _read_ohlcv(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "date"
    for c in ["open", "high", "low", "close", "volume"]:
        if c not in df.columns:
            df[c] = np.nan
    return df.dropna(subset=["close"])[["open", "high", "low", "close", "volume"]]


def _cache_path(sym):
    hits = sorted(glob.glob(os.path.join(CACHE_DIR, f"{sym}_*.csv")))
    return hits[0] if hits else None


def load_daily(universe=None, prefer_cache=False):
    """dict sym -> df diario (index date, cols open/high/low/close/volume).

    prefer_cache=True usa data/tv_cache (el mismo CSV que lee el bot) y lo
    concatena con data/hist para tener historia larga + las barras recientes.
    Sin ese flag el comportamiento historico no cambia.
    """
    universe = universe or UNIVERSE_LIVE
    out = {}
    for sym in universe:
        hist_path = os.path.join(HIST_DIR, f"{sym}.csv")
        df = None
        if os.path.exists(hist_path):
            df = _read_ohlcv(hist_path)
        if prefer_cache:
            cache_path = _cache_path(sym)
            if cache_path:
                cache = _read_ohlcv(cache_path)
                if df is not None and not df.empty:
                    # Evita filas duplicadas y conserva la barra mas reciente.
                    df = pd.concat([df, cache])
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                else:
                    df = cache
        if df is None or len(df) <= 100:
            continue
        out[sym] = df
    return out


def _ema(s, span):
    return s.ewm(span=span, adjust=False).mean()


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


# ------------------------------------------------- macro point-in-time -----
def build_macro(daily):
    """Series diarias de VIX/F&G/FedFunds/yields, alineadas al indice de SPY.

    VIX sale de data/hist; F&G y FRED de data/external si existen (sino NaN,
    y las capas que dependen de ellos votan 0). No se rellena hacia atras.
    """
    idx = daily["SPY"].index
    cols = {}

    vix_path = os.path.join(HIST_DIR, "VIX.csv")
    if os.path.exists(vix_path):
        vix = pd.read_csv(vix_path, index_col=0, parse_dates=True)["close"]
        cols["vix"] = vix.reindex(idx).ffill()

    macro = load_macro_features()
    if macro is not None and not macro.empty:
        # normalizar indice: naive, unico, ordenado (FRED/VIX pueden traer tz o duplicados)
        if getattr(macro.index, "tz", None) is not None:
            macro.index = macro.index.tz_convert(None)
        macro = macro[~macro.index.duplicated()].sort_index()
        for c in ["fear_greed", "fed_funds", "t10y", "t2y", "yield_spread"]:
            if c in macro.columns:
                cols[c] = macro[c].reindex(idx, method="ffill")

    # F&G diario para la capa sentiment (paridad con el live): SentimentSignal
    # lee data/external/fear_greed.csv a resolucion diaria, mientras el regime
    # (RegimeSignal) usa el F&G mensual de load_macro_features. Sin esto, el
    # backtest media el F&G mensual y el live el diario (voto distinto ~37% dias).
    fg_daily_path = os.path.join(ROOT, "data", "external", "fear_greed.csv")
    if os.path.exists(fg_daily_path):
        try:
            fg_daily = pd.read_csv(fg_daily_path)
            if "date" in fg_daily.columns and "value" in fg_daily.columns and not fg_daily.empty:
                fg_daily = fg_daily.set_index(pd.to_datetime(fg_daily["date"]))["value"].sort_index()
                fg_daily = fg_daily.reindex(idx).ffill()
                n_dato = int(fg_daily.notna().sum())
                if n_dato > 0:
                    cols["fear_greed_daily"] = fg_daily
                    print(f"[build_macro] F&G diario cargado ({n_dato}/{len(idx)} dias con dato; sentiment en paridad con live)")
                else:
                    print("[build_macro] WARN: fear_greed.csv sin fechas en el rango; sentiment usara F&G mensual (fallback)")
            else:
                print("[build_macro] WARN: fear_greed.csv sin columnas date/value o vacio; sentiment usara F&G mensual (fallback)")
        except Exception as exc:
            print(f"[build_macro] WARN: fallo al leer fear_greed.csv ({exc}); sentiment usara F&G mensual (fallback)")
    else:
        print("[build_macro] WARN: no existe data/external/fear_greed.csv; sentiment usara F&G mensual (fallback)")

    return pd.DataFrame(cols, index=idx)


# ------------------------------------------------------------- votos --------
def compute_macro_votes(macro, daily):
    """Votos macro por dia: regime (market score), sentiment (F&G), trend macro."""
    out = pd.DataFrame(index=macro.index)
    spy = daily["SPY"]["close"]

    # --- regime (espejo de RegimeSignal.evaluate) ---
    ema200 = _ema(spy, 200)
    above = spy > ema200
    mom20 = (spy / spy.shift(20) - 1) * 100
    mom50 = (spy / spy.shift(50) - 1) * 100
    vix = macro.get("vix")
    fg = macro.get("fear_greed")
    fg_daily = macro.get("fear_greed_daily")
    ff = macro.get("fed_funds")
    ysp = macro.get("yield_spread")

    # compute_market_score(vix, fg, spy_above, yield_inverted, fed_funds, mom20, mom50)
    from features.options_hedge import compute_market_score
    score = pd.Series(np.nan, index=macro.index)
    for i in macro.index:
        v = float(vix.loc[i]) if vix is not None and pd.notna(vix.loc[i]) else None
        f = float(fg.loc[i]) if fg is not None and pd.notna(fg.loc[i]) else None
        fed = float(ff.loc[i]) if ff is not None and pd.notna(ff.loc[i]) else None
        y = float(ysp.loc[i]) if ysp is not None and pd.notna(ysp.loc[i]) else None
        inv = (y is not None and y < 0)
        a = bool(above.loc[i]) if pd.notna(above.loc[i]) else False
        m20 = float(mom20.loc[i]) if pd.notna(mom20.loc[i]) else 0.0
        m50 = float(mom50.loc[i]) if pd.notna(mom50.loc[i]) else 0.0
        score.loc[i] = compute_market_score(v, f, a, inv, fed, m20, m50)
    out["regime"] = np.where(score >= 20, 1, np.where(score <= -20, -1, 0))

    # --- sentiment (F&G): paridad con live, que vota con F&G diario ---
    _fg_senti = fg_daily if fg_daily is not None else fg
    if _fg_senti is not None:
        out["sentiment"] = np.where(_fg_senti >= 60, 1, np.where(_fg_senti <= 25, -1, 0))
    else:
        out["sentiment"] = 0

    # --- trend macro (SPY>EMA200, VIX<25, XLK/XLF>EMA50) ---
    conds = pd.Series(0, index=macro.index)
    conds += (spy > ema200).astype(int)
    if vix is not None:
        conds += (vix < 25).astype(int)
    xlk = daily["XLK"]["close"]
    xlf = daily["XLF"]["close"]
    conds += ((xlk > _ema(xlk, 50)) | (xlf > _ema(xlf, 50))).astype(int)
    out["trend_macro"] = np.where(conds >= 2, 1, np.where(conds == 0, -1, 0))
    # Paridad: el trailing live usa VIX adaptativo; se expone el VIX crudo
    # para que el replay mida la MISMA salida que el bot (antes el backtest
    # media trailing fijo y el live endurecia en VIX>=25: optimizaba un fantasma).
    out["vix"] = vix

    return out


def compute_asset_votes(daily):
    """Votos por activo por dia: trend (EMA50/200 + mom20) y setup (find_setups)."""
    trend = {}
    setup = {}
    for sym, df in daily.items():
        close = df["close"]
        high = df["high"]
        vol = df["volume"]
        e50 = _ema(close, 50)
        e200 = _ema(close, 200)
        mom20 = close / close.shift(19) - 1

        tv = pd.Series(0, index=df.index)
        up = (close > e50) & (e50 > e200) & (mom20 > 0)
        dn = (close < e50) & (e50 < e200)
        tv[up] = 1
        tv[dn] = -1
        trend[sym] = tv

        # --- setup (espejo de SetupSignal.find_setups/score) ---
        last = close
        hi_20 = high.rolling(20).max().shift(1)          # 20 barras antes de hoy
        ma_20 = close.rolling(20).mean()
        ma_20_prev = close.rolling(20).mean().shift(1)
        run_10d = close.shift(5) / close.shift(15) - 1
        rng5 = (close.rolling(5).max() - close.rolling(5).min()) / last
        r = _rsi(close, 14)
        r_prev = r.shift(1)
        vol_avg = vol.rolling(20).mean()
        vol_ratio = vol / vol_avg
        ema9 = _ema(close, 9)

        score = pd.Series(0.0, index=df.index)
        score += ((last > hi_20) & (vol_ratio > 1.5) & (r >= 40) & (r <= 70)).astype(float) * 3
        score += ((run_10d > 0.10) & (rng5 < 0.05)).astype(float) * 2
        score += ((close.shift(1) < ma_20_prev) & (last > ma_20)).astype(float) * 2
        score += (r < 30).astype(float) * 1
        score += ((r_prev < 30) & (last > close.shift(1))).astype(float) * 2
        score += ((last > ma_20) & (ma_20 > ma_20_prev) & (r >= 45) & (r <= 72) & (last > ema9)).astype(float) * 2
        score += (vol_ratio > 2.0).astype(float) * 1
        setup[sym] = (score >= 2).astype(int)

    return trend, setup


# ------------------------------------------------------------- replay -------
def compute_atr_series(daily, period=14):
    """ATR(14) diario por simbolo, vectorizado (point-in-time)."""
    out = {}
    for sym, df in daily.items():
        high, low, close = df["high"], df["low"], df["close"]
        pc = close.shift(1)
        tr = pd.concat([(high - low), (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
        out[sym] = tr.ewm(alpha=1 / period, adjust=False).mean()
    return out


def compute_rebound_votes(daily, macro_votes=None):
    """Votos 0/1 de la capa de rebote por simbolo (experimental)."""
    from features.mean_reversion import rebound_series
    regime = macro_votes["regime"] if macro_votes is not None else None
    return {sym: rebound_series(df, regime) for sym, df in daily.items()}


def replay(daily, macro_votes, asset_trend, asset_setup, atr_series, params,
           rebound_votes=None, entry_start=None, cluster_map=None,
           cluster_cap=None, cluster_cap_map=None, rank_by_votes=False,
           momentum=None, rank_by_momentum=False, trades=None, exposure=None):
    """Replay diario del motor. Devuelve serie diaria de retorno neto de equity.

    rebound_votes=None mantiene el comportamiento historico (4 capas). Si se
    pasa el dict, agrega una quinta capa 0/1; el resto de la decision no cambia.

    entry_start: primer dia en que se permite abrir posiciones. Antes de esa
    fecha el replay solo calienta indicadores. Sin esto, un fold arrancaba con
    la cartera heredada del tramo anterior y el test dejaba de ser independiente.

    cluster_map/cluster_cap y rank_by_votes reproducen las reglas del bot live
    (max 2 por cluster, entradas por fuerza de voto). Con los valores por
    defecto el comportamiento es el historico. cluster_cap_map permite un cap
    distinto por cluster (p.ej. cap 1 en clusters volatiles); cae a cluster_cap
    para los clusters que no estan en el mapa.

    momentum: dict sym -> Series diaria de momentum combinado 3/6/12m (ya
    point-in-time, por ejemplo via compute_multi_lookback_momentum + ffill).
    rank_by_momentum=True ordena las entradas por ese momentum (top-N), con
    votos como desempate; es el espejo de RANK_BY_MOMENTUM del bot live y de
    features/entry_rank.rank_by_momentum. Sin momentum en un simbolo, va al final.

    trades: si se pasa una lista, recibe un dict por entrada y salida. Sirve
    para medir conducta (Jaccard) sin reconstruirla desde los retornos.
    """
    min_votes = params["min_votes"]
    pt = params["pt_factor"]
    sl = params["sl_factor"]
    mhd = params["max_hold_days"]
    trg = params["trailing_trigger"]
    drp = params["trailing_drop"]

    symbols = list(daily.keys())
    idx = daily["SPY"].index
    n_days = len(idx)
    dates = idx.tolist()
    entry_start = pd.Timestamp(entry_start) if entry_start is not None else None

    # estado (equity normalizada a 1.0)
    cash = 1.0
    equity = np.ones(n_days)
    positions = {}                 # sym -> dict(entry_date, entry_price, qty, peak, barriers)
    daily_ret = np.zeros(n_days)

    def _pos_value():
        v = 0.0
        for sym, pos in positions.items():
            df = daily[sym]
            if d in df.index:
                v += pos["qty"] * float(df.loc[:d]["close"].iloc[-1])
            else:
                v += pos["qty"] * pos["entry_price"]
        return v

    def _close(sym, dd):
        return float(daily[sym].loc[dd, "close"]) if dd in daily[sym].index else None

    for t in range(n_days):
        d = dates[t]

        # 1) salidas incrementales (solo la barra de hoy): barrier + trailing
        for sym in list(positions.keys()):
            pos = positions[sym]
            df = daily[sym]
            if d not in df.index:
                continue
            row = df.loc[d]
            px_today = float(row["close"])
            pos["peak"] = max(pos.get("peak", pos["entry_price"]), float(row["high"]))
            pos["hold_days"] = pos.get("hold_days", 0) + 1

            tp = pos["barriers"]["tp_price"]
            slp = pos["barriers"]["sl_price"]
            exit_price = None
            if float(row["low"]) <= slp:
                exit_price = slp
            elif float(row["high"]) >= tp:
                exit_price = tp
            elif pos["hold_days"] >= mhd:
                exit_price = px_today
            else:
                # Trailing como el bot live: se arma con la ganancia desde
                # entry al PEAK (no al cierre) y, con VIX>=25, el drop se
                # endurece a una banda ATR 3-5% (nunca mas laxa que -5%).
                peak = pos["peak"]
                gain = peak / pos["entry_price"] - 1 if pos["entry_price"] > 0 else 0.0
                drop = px_today / peak - 1 if peak > 0 else 0.0
                trail_drop = drp
                vix_series = macro_votes.get("vix") if hasattr(macro_votes, "get") else None
                if vix_series is not None and d in vix_series.index:
                    vix_today = vix_series.loc[d]
                    if pd.notna(vix_today) and float(vix_today) >= 25.0:
                        atr_val = atr_series[sym].loc[d]
                        atr_pct = (float(atr_val) / px_today) if (pd.notna(atr_val)
                                                                  and atr_val > 0 and px_today > 0) else 0.03
                        trail_drop = max(trail_drop, -max(0.03, min(0.05, atr_pct * 2)))
                if gain >= trg and drop <= trail_drop:
                    exit_price = px_today

            if exit_price is not None:
                proceeds = pos["qty"] * exit_price
                cost = COST_BPS / 10000.0 * proceeds
                cash += proceeds - cost
                if trades is not None:
                    trades.append({"date": d, "sym": sym, "action": "SELL"})
                del positions[sym]

        # 2) entradas (BUY si total>=min_votes y pos>=2)
        slots = MAX_POSITIONS - len(positions)
        if slots > 0 and (entry_start is None or d >= entry_start):
            cand = []
            for sym in symbols:
                if sym in positions:
                    continue
                if d not in daily[sym].index or t < 60:
                    continue
                regime = int(macro_votes["regime"].loc[d]) if pd.notna(macro_votes["regime"].loc[d]) else 0
                senti = int(macro_votes["sentiment"].loc[d]) if pd.notna(macro_votes["sentiment"].loc[d]) else 0
                tr = int(asset_trend[sym].loc[d]) if pd.notna(asset_trend[sym].loc[d]) else 0
                st = int(asset_setup[sym].loc[d]) if pd.notna(asset_setup[sym].loc[d]) else 0
                rb_val = 0
                if rebound_votes is not None and sym in rebound_votes:
                    rb_s = rebound_votes[sym].loc[d] if d in rebound_votes[sym].index else 0
                    rb_val = int(rb_s) if pd.notna(rb_s) else 0
                votes = {"regime": regime, "sentiment": senti, "trend": tr, "setup": st, "rebound": rb_val}
                total = sum(votes.values())
                pos_votes = sum(1 for v in votes.values() if v == 1)
                if not (total >= min_votes and pos_votes >= 2):
                    continue
                cand.append((int(total), sym))

            if rank_by_momentum:
                # PR #13: ordenar por momentum combinado 3/6/12m (top-N), con
                # votos como desempate. Sin momentum -> al final. Espejo de
                # features/entry_rank.rank_by_momentum.
                def _mom_key(item):
                    sym = item[1]
                    m = momentum.get(sym) if momentum is not None else None
                    if m is None or d not in m.index:
                        return -1e9
                    v = m.loc[d]
                    return float(v) if pd.notna(v) else -1e9
                cand.sort(key=lambda x: (-_mom_key(x), -x[0], x[1]))
            elif rank_by_votes:
                # Igual que main.py: primero la senal mas fuerte; empate por
                # simbolo para que la corrida sea determinista.
                cand.sort(key=lambda x: (-x[0], x[1]))

            cluster_counts = {}
            if cluster_map is not None:
                for sym in positions:
                    cl = cluster_map.get(sym, "other")
                    cluster_counts[cl] = cluster_counts.get(cl, 0) + 1

            for total, sym in cand:
                if slots <= 0:
                    break
                if cluster_map is not None:
                    cl = cluster_map.get(sym, "other")
                    cap_for_cl = cluster_cap
                    if cluster_cap_map is not None:
                        cap_for_cl = cluster_cap_map.get(cl, cluster_cap)
                    if cap_for_cl is not None and cluster_counts.get(cl, 0) >= cap_for_cl:
                        continue

                entry_price = float(daily[sym].loc[d, "close"])
                atr = atr_series[sym].loc[d]
                if pd.isna(atr) or atr <= 0 or entry_price <= 0:
                    continue
                barriers = compute_barriers(entry_price, float(atr), pt_factor=pt, sl_factor=sl, max_hold_days=mhd)
                # Mismo tamano que el bot live: cash * size_pct, con la parte
                # determinista (RSI/VWAP y margen por votos). Circuit breaker,
                # weekly/monthly size y vol targeting son live-only y quedan en
                # 1.0 (neutralizados, no inventados). Antes se asumia 1/N de
                # equity para todos, que es el tamano que el bot NUNCA aplica.
                rsi_size = rsi_ema_vwap_filter(daily[sym], d)
                margin = margin_mult(total)
                size_pct = position_size_pct(BASE_POSITION_SIZE, rsi_size=rsi_size, margin=margin)
                invest = min(cash * size_pct, cash)
                qty = invest / entry_price
                cost = COST_BPS / 10000.0 * qty * entry_price
                cash -= qty * entry_price + cost
                positions[sym] = {
                    "entry_date": d, "entry_price": entry_price, "qty": qty,
                    "peak": entry_price, "hold_days": 0, "barriers": barriers,
                }
                if trades is not None:
                    trades.append({"date": d, "sym": sym, "action": "BUY"})
                slots -= 1
                if cluster_map is not None:
                    cl = cluster_map.get(sym, "other")
                    cluster_counts[cl] = cluster_counts.get(cl, 0) + 1

        # 3) equity = cash + valor de posiciones
        equity[t] = cash + _pos_value()
        if t > 0:
            daily_ret[t] = equity[t] / equity[t - 1] - 1
        # Dias en mercado: una config que no opera no mejora la cola, solo
        # evita el riesgo. Sin esta metrica el gate puede aprobar un repliegue.
        if exposure is not None:
            exposure.append(1 if positions else 0)

    return pd.Series(daily_ret, index=idx)


def _atr(df, period=14):
    if len(df) < period + 1:
        return None
    high, low, close = df["high"], df["low"], df["close"]
    pc = close.shift(1)
    tr = pd.concat([(high - low), (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / period, adjust=False).mean().iloc[-1])


# ------------------------------------------------------------- walk-forward --
def build_windows(n_months):
    holdout_start = int(n_months * (1 - HOLDOUT_FRAC))
    wins, start = [], 0
    while start + TRAIN_BARS + TEST_BARS <= holdout_start:
        wins.append((start + TRAIN_BARS, min(start + TRAIN_BARS + TEST_BARS, holdout_start)))
        start += TEST_BARS
    return wins


def window_total(net_ret, a, b):
    return float((1 + net_ret.iloc[a:b]).prod() - 1) * 100


def run_grid(years=10, verbose=True):
    daily = load_daily()
    if len(daily) < 5:
        return {"status": "insufficient_data"}

    # recorte temporal (para debug rapido)
    if years and years < 10:
        end = daily["SPY"].index.max()
        start = end - pd.DateOffset(years=years)
        for sym in list(daily):
            daily[sym] = daily[sym].loc[daily[sym].index >= start]
        daily = {s: d for s, d in daily.items() if len(d) > 100}

    macro = build_macro(daily)
    macro_votes = compute_macro_votes(macro, daily)
    asset_trend, asset_setup = compute_asset_votes(daily)
    atr_series = compute_atr_series(daily)

    # serie mensual de equity para el walk-forward
    keys = list(GRID.keys())
    combos = list(itertools.product(*[GRID[k] for k in keys]))

    # precalcular serie mensual de retornos por combo (replay completo -> mensual)
    monthly_rets = {}
    trials = []
    for combo in combos:
        params = dict(zip(keys, combo))
        exp = []
        ret = replay(daily, macro_votes, asset_trend, asset_setup, atr_series, params,
                     exposure=exp)
        m = (1 + ret).resample("ME").prod() - 1
        monthly_rets[combo] = m
        # Fraccion de dias con al menos una posicion, por mes.
        e = pd.Series(exp, index=daily["SPY"].index).resample("ME").mean()
        trials.append({"params": params, "monthly": m, "exposure": e})

    n_months = len(monthly_rets[combos[0]])
    wins = build_windows(n_months)
    if len(wins) < 4:
        return {"status": "insufficient_windows", "n": len(wins), "months": n_months}

    k = len(wins) // 2
    train_wins, test_wins = wins[:k], wins[k:]

    def summ(win_list, m, e=None):
        tots = [window_total(m, a, b) for a, b in win_list if b <= len(m)]
        tots = [t for t in tots if t == t]
        if not tots:
            return {"n": 0}
        median_raw = float(np.median(tots))
        worst_raw = float(min(tots))
        exp_vals = []
        if e is not None:
            exp_vals = [float(e.iloc[a:b].mean()) for a, b in win_list if b <= len(e)]
            exp_vals = [x for x in exp_vals if x == x]
        return {
            "n": len(tots),
            "median_pct": round(median_raw, 2),
            "worst_pct": round(worst_raw, 2),
            "best_pct": round(float(max(tots)), 2),
            "neg": int(sum(t < 0 for t in tots)),
            # Exposicion: un retroceso de cola por no operar no es una mejora.
            "exposure_median_pct": round(float(np.median(exp_vals)) * 100, 1) if exp_vals else None,
            "exposure_min_pct": round(float(min(exp_vals)) * 100, 1) if exp_vals else None,
            # El gate usa estos valores sin redondear. publicar -5.0 cuando el
            # valor real es -5.004 no debe convertir un fail en pass.
            "_median_raw": median_raw,
            "_worst_raw": worst_raw,
        }

    scored = []
    for tr in trials:
        tr["train"] = summ(train_wins, tr["monthly"], tr["exposure"])
        tr["test"] = summ(test_wins, tr["monthly"], tr["exposure"])
        scored.append(tr)

    best, selection_policy = select_best(scored)
    if best is None:
        # Sin elegibles se informa, no se elige el "menos malo".
        return {
            "status": "no_improvement",
            "engine": "live_engine_replay",
            "reason": selection_policy.get("reason"),
            "selection_policy": selection_policy,
            "n_combos": len(combos),
            "months": n_months,
            "n_windows": len(wins),
            "cost_bps": COST_BPS,
            "universe": UNIVERSE_LIVE,
            "data_end": str(daily["SPY"].index.max().date()),
        }
    report = best["test"]

    # Regimen por ventana OOS (point-in-time, con SPY) y data_hash de evidencia.
    spy_close = daily["SPY"]["close"]

    def _regime_at(m, a):
        d = m.index[a]
        sub = spy_close.loc[:d]
        if len(sub) < 200:
            return "unknown"
        ema200 = sub.ewm(span=200, adjust=False).mean().iloc[-1]
        px = sub.iloc[-1]
        peak = sub.loc[sub.index >= d - pd.Timedelta(days=365)].max()
        dd = px / peak - 1 if peak > 0 else 0.0
        return "bear" if (px < ema200 and dd <= -0.10) else "bull"

    best_windows = []
    for a, b in test_wins:
        if b <= len(best["monthly"]):
            best_windows.append({
                "from": str(best["monthly"].index[a])[:7],
                "to": str(best["monthly"].index[b - 1])[:7],
                "net_total_pct": round(window_total(best["monthly"], a, b), 2),
                "regime": _regime_at(best["monthly"], a),
            })
    bear_windows = [w for w in best_windows if w["regime"] == "bear"]

    def _data_hash():
        h = hashlib.sha256()
        for sym in sorted(daily):
            h.update(sym.encode())
            h.update(daily[sym]["close"].values.tobytes())
        return h.hexdigest()[:16]

    data_hash = _data_hash()
    # Baseline pareado: la config sana (min_votes=3) medida en esta MISMA
    # corrida, sobre las mismas ventanas y con el mismo data_hash. El gate
    # relativo compara contra ella; sin baseline el gate falla cerrado.
    baseline = None
    for tr in scored:
        if tr["params"] == BASELINE_PARAMS:
            baseline = {"params": tr["params"], "report": tr["test"],
                        "data_hash": data_hash}
            break
    gate = gate_evaluate(
        report, bear_windows=bear_windows, data_hash=data_hash,
        require_data_hash=True, baseline=baseline,
    )
    status = gate["status"]

    out = {
        "status": status,
        "engine": "live_engine_replay",
        "params": best["params"],
        "selection": best["train"],
        "selection_policy": selection_policy,
        "gate": gate,
        "report": report,
        "windows": best_windows,
        "bear_windows": bear_windows,
        "data_hash": data_hash,
        "baseline": baseline,
        "data_end": str(daily["SPY"].index.max().date()),
        "all": [{"params": t["params"], "train": t["train"], "test": t["test"]} for t in scored],
        "n_combos": len(combos),
        "months": n_months,
        "n_windows": len(wins),
        "cost_bps": COST_BPS,
        "universe": UNIVERSE_LIVE,
        "neutralized": ["finbert_news", "options_hedge", "adaptive_sizing"],
        "missing_macro": [c for c in ["fear_greed", "fed_funds", "t10y", "t2y", "yield_spread"]
                          if c not in macro.columns or macro[c].isna().all()],
    }
    meta = _run_meta()
    out["generated_at"] = meta["generated_at"]
    out["run"] = meta
    # Alias de compatibilidad: dashboards/lectores viejos buscan `timestamp`.
    out["timestamp"] = meta["generated_at"]
    if verbose:
        print(json.dumps({k: out[k] for k in ["status", "params", "selection", "selection_policy",
                                               "report", "n_combos", "months", "n_windows",
                                               "missing_macro", "generated_at", "data_hash"]}, indent=2))
    with open(os.path.join(RESULTS_DIR, "optimized_config.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=10)
    args = ap.parse_args()
    run_grid(args.years)
