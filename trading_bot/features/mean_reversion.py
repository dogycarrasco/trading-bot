"""Capa de rebote (funnel) - APAGADA POR DEFECTO.

Idea: comprar solo rebotes de alta calidad, no cualquier sobreventa. El
"funnel" exige cinco condiciones a la vez:
  1. sobreventa corta (RSI2 <= 10) o media (RSI14 < 35)
  2. primer dia de giro (cierre > cierre previo)
  3. tendencia de fondo intacta (precio > EMA200 o regimen macro >= 0)
  4. volumen de capitulacion (>= 1.2x media 20)
  5. no estar haciendo minimos nuevos (cierre > minimo 10d * 1.01)

Si alguna falla, vota 0. Nunca vota -1: es una capa de entrada, no de salida.
Se activa con REBOUND_LAYER=1 o MultiSignalEngine(rebound_layer=True).
"""
import os

import numpy as np
import pandas as pd


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def rebound_series(df, macro_regime=None):
    """Serie 0/1 por dia. No usa datos futuros (todo es rolling/shift)."""
    if df is None or len(df) < 210:
        return pd.Series(0, index=getattr(df, "index", []), dtype=int)
    close = df["close"]
    low = df["low"]
    volume = df["volume"]
    r2 = _rsi(close, 2)
    r14 = _rsi(close, 14)
    e200 = _ema(close, 200)
    low10 = low.rolling(10).min()
    vol_avg = volume.rolling(20).mean()

    oversold = (r2 <= 10) | (r14 < 35)
    upturn = close > close.shift(1)
    trend_ok = close > e200
    if macro_regime is not None:
        regime = macro_regime.reindex(close.index).ffill()
        trend_ok = trend_ok | (regime >= 0)
    capitulation = volume >= 1.2 * vol_avg
    no_new_low = close > low10 * 1.01

    vote = (oversold & upturn & trend_ok & capitulation & no_new_low).astype(int)
    return vote


def rebound_vote(df_to_date, macro_regime=0):
    """Version escalar para el motor live. Devuelve dict compatible con capas."""
    if df_to_date is None or len(df_to_date) < 210:
        return {"vote": 0, "reason": "no_history", "active": False}
    regime = pd.Series(float(macro_regime), index=df_to_date.index[-1:])
    vote = int(rebound_series(df_to_date, regime).iloc[-1])
    return {
        "vote": vote,
        "reason": "funnel_ok" if vote else "no_funnel",
        "active": True,
    }


def enabled_from_env(default=False):
    raw = os.environ.get("REBOUND_LAYER", "1" if default else "0")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}
