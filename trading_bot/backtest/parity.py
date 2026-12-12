"""Paridad backtest <-> live: compara decisiones y numeros reales.

No reemplaza al backtest. Responde una pregunta concreta: cuando el bot live
compro un simbolo, el motor de backtest habria dicho lo mismo con los mismos
datos? Y los barriers/valores que guardo el bot coinciden con los que calcula
el backtest?

Uso:
    python -m backtest.parity
    python -m backtest.parity --json results/parity_report.json
"""
import argparse
import json
import os
from datetime import datetime

import pandas as pd

from backtest.live_engine_backtest import (
    ROOT, RESULTS_DIR, build_macro, compute_asset_votes, compute_atr_series,
    compute_macro_votes, load_daily, live_universe_symbols,
)
from features.config import MIN_VOTES_TO_BUY
from features.triple_barrier import compute_barriers
from features.v38_predictive import ewma_vol_at_date

STATE_PATH = os.path.join(RESULTS_DIR, "live_state_v8.json")
DEFAULT_MIN_VOTES = MIN_VOTES_TO_BUY
BARRIER_TOL = 0.02  # 2% de diferencia maxima aceptable en tp/sl
LEGACY_REASON = "previo al cambio de umbral/universo (excluido de paridad)"


def _ts(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize(None) if ts.tz is not None else ts


def _asof(series, ts):
    sub = series.loc[:ts]
    return sub.iloc[-1] if not sub.empty else None


def _asof_prev_bar(series, ts):
    """Ultima barra ANTERIOR al dia de la operacion (sin look-ahead).

    El bot corre cada hora; cuando compra antes del cierre, la barra del dia
    todavia no existe. Para comparar decisiones se usa la barra previa.
    """
    prev = ts - pd.Timedelta(days=1)
    sub = series.loc[:prev]
    if sub.empty:
        sub = series.loc[:ts]
    return sub.iloc[-1] if not sub.empty else None


def _factor(entry, barrier_price, atr):
    if not atr or atr <= 0:
        return None
    return round((barrier_price - entry) / atr, 2)


def _rel_diff(a, b):
    base = abs(b) if b else 1.0
    return abs(a - b) / base


def check_signals(state, daily, macro_votes, asset_trend, asset_setup, min_votes,
                  live_symbols=None):
    """Compara los BUY live con el replay.

    Dos tipos de trade no son comparables y se marcan `legacy` (match=None):
    - simbolo fuera del universo live actual (posicion heredada del universo 51);
    - trade comprado con un umbral menor al actual (umbral viejo).
    Contarlos como fallo daba un rojo falso; contarlos como match daba un
    verde falso.
    """
    live_symbols = set(live_symbols or daily.keys())
    rows = []
    for trade in state.get("history", []):
        if trade.get("action") != "BUY":
            continue
        sym = trade.get("symbol")
        ts = _ts(trade.get("date"))
        row = {"symbol": sym, "date": str(ts), "live_total": trade.get("total_votes")}
        if sym not in live_symbols:
            row.update({"replay_total": None, "match": None, "legacy": True,
                        "reason": "fuera_del_universo_live; " + LEGACY_REASON})
            rows.append(row)
            continue
        live_total = trade.get("total_votes")
        if live_total is not None and int(live_total) < int(min_votes):
            row.update({"replay_total": None, "match": None, "legacy": True,
                        "reason": f"trade con {live_total} votos < umbral {min_votes}; " + LEGACY_REASON})
            rows.append(row)
            continue
        if sym not in daily:
            row.update({"replay_total": None, "match": False, "reason": "sin_datos"})
            rows.append(row)
            continue
        try:
            regime = int(_asof_prev_bar(macro_votes["regime"], ts) or 0)
            senti = int(_asof_prev_bar(macro_votes["sentiment"], ts) or 0)
            tr = int(_asof_prev_bar(asset_trend[sym], ts) or 0)
            st = int(_asof_prev_bar(asset_setup[sym], ts) or 0)
        except Exception as exc:
            row.update({"replay_total": None, "match": False, "reason": f"error: {exc}"})
            rows.append(row)
            continue
        votes = {"regime": regime, "sentiment": senti, "trend": tr, "setup": st}
        total = sum(votes.values())
        pos = sum(1 for v in votes.values() if v == 1)
        replay_buy = total >= min_votes and pos >= 2
        row.update({
            "replay_votes": votes, "replay_total": total, "replay_buy": replay_buy,
            "match": replay_buy,
        })
        rows.append(row)
    return rows


def check_barriers(state, daily, atr_series):
    rows = []
    for sym, pos in (state.get("positions") or {}).items():
        if pos.get("strategy") == "williams_sleeve" or not pos.get("barriers"):
            continue
        stored = pos["barriers"]
        entry = float(pos.get("entry_price") or 0)
        ts = _ts(pos.get("entry_date"))
        row = {"symbol": sym, "entry_date": str(ts), "stored_atr": stored.get("atr")}
        if sym not in daily or entry <= 0:
            row.update({"match": False, "reason": "sin_datos"})
            rows.append(row)
            continue
        atr_now = _asof_prev_bar(atr_series[sym], ts)
        if atr_now is None or pd.isna(atr_now) or atr_now <= 0:
            row.update({"match": False, "reason": "sin_atr"})
            rows.append(row)
            continue
        pt_f = _factor(entry, stored["tp_price"], stored.get("atr"))
        sl_f = _factor(entry, stored["sl_price"], stored.get("atr"))
        if pt_f is None or sl_f is None:
            row.update({"match": False, "reason": "factor_no_inferible"})
            rows.append(row)
            continue
        pt_f, sl_f = abs(pt_f), abs(sl_f)
        recalc = compute_barriers(entry, float(atr_now), pt_factor=pt_f, sl_factor=sl_f,
                                  max_hold_days=stored.get("max_hold", 63))
        tp_diff = _rel_diff(recalc["tp_price"], stored["tp_price"])
        sl_diff = _rel_diff(recalc["sl_price"], stored["sl_price"])
        row.update({
            "atr_now": round(float(atr_now), 4),
            "atr_rel_diff": round(_rel_diff(float(atr_now), float(stored.get("atr") or atr_now)), 4),
            "tp_rel_diff": round(tp_diff, 4),
            "sl_rel_diff": round(sl_diff, 4),
            "match": max(tp_diff, sl_diff) <= BARRIER_TOL,
        })
        rows.append(row)
    return rows


def check_values(state, daily):
    rows = []
    data_as_of = _ts(state.get("data_as_of")) if state.get("data_as_of") else None
    for sym, pos in (state.get("positions") or {}).items():
        row = {"symbol": sym, "live_value": round(float(pos.get("value") or 0), 2)}
        if sym not in daily:
            row.update({"match": False, "reason": "sin_datos"})
            rows.append(row)
            continue
        ts = data_as_of or daily[sym].index.max()
        close = _asof(daily[sym]["close"], ts)
        if close is None or pd.isna(close):
            row.update({"match": False, "reason": "sin_precio"})
            rows.append(row)
            continue
        value = float(pos.get("qty") or 0) * float(close)
        diff = _rel_diff(value, float(pos.get("value") or 0))
        row.update({
            "replay_value": round(value, 2),
            "rel_diff": round(diff, 4),
            "match": diff <= 0.02,
            "bar_date": str(daily[sym].index.max().date()),
        })
        rows.append(row)
    return rows


def recommend(min_votes):
    return {
        "signals": "el replay debe reproducir BUY/NO BUY con los mismos votos",
        "barriers": f"tp/sl recalculados deben quedar dentro de {BARRIER_TOL:.0%}",
        "values": "diferencias >2% indican precio live (Alpaca) distinto al CSV local; no cambia la senal",
    }


def run(state_path=STATE_PATH):
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    universe = list(live_universe_symbols())
    # Los trades/posiciones previos al cambio pueden ser de simbolos que ya no
    # se operan (tematicos). Se cargan para valorarlos, no para exigirles match.
    live_symbols = set(universe)
    state_symbols = set((state.get("positions") or {}).keys())
    state_symbols.update(t.get("symbol") for t in state.get("history", [])
                         if t.get("action") == "BUY")
    universe += sorted(s for s in state_symbols if s and s not in live_symbols)
    daily = load_daily(universe, prefer_cache=True)
    macro_votes = compute_macro_votes(build_macro(daily), daily)
    asset_trend, asset_setup = compute_asset_votes(daily)
    atr_series = compute_atr_series(daily)

    # Parametros efectivos: live_config validado manda; si no, config.yaml.
    min_votes = DEFAULT_MIN_VOTES
    live_cfg_path = os.path.join(RESULTS_DIR, "live_config.json")
    if os.path.exists(live_cfg_path):
        try:
            with open(live_cfg_path, encoding="utf-8") as f:
                lc = json.load(f)
            if lc.get("status") == "validated":
                min_votes = int((lc.get("params") or {}).get("min_votes", min_votes))
        except Exception:
            pass

    signals = check_signals(state, daily, macro_votes, asset_trend, asset_setup,
                            min_votes, live_symbols=live_symbols)
    barriers = check_barriers(state, daily, atr_series)
    values = check_values(state, daily)

    counted = [r for r in signals if r.get("match") is not None]
    legacy = [r for r in signals if r.get("legacy")]
    sig_ok = sum(1 for r in counted if r["match"])
    bar_ok = sum(1 for r in barriers if r["match"])
    val_ok = sum(1 for r in values if r["match"])
    cache_end = max((df.index.max() for df in daily.values()), default=None)
    live_as_of = _ts(state.get("data_as_of")) if state.get("data_as_of") else None
    staleness = (live_as_of - cache_end).days if live_as_of is not None and cache_end is not None else None
    report = {
        "generated_at": datetime.utcnow().isoformat(),
        "state": {
            "data_as_of": state.get("data_as_of"),
            "positions": len(state.get("positions") or {}),
            "history_buys": sum(1 for t in state.get("history", []) if t.get("action") == "BUY"),
        },
        "data": {
            "universe_size": len(daily),
            "cache_end": str(cache_end.date()) if cache_end is not None else None,
            "live_data_as_of": state.get("data_as_of"),
            "staleness_days": staleness,
            "fresh": bool(staleness is not None and staleness <= 1),
            "note": "si cache_end < live_data_as_of, los valores del replay no son comparables",
        },
        "signals": {
            "matched": sig_ok, "total": len(counted),
            "rate": round(sig_ok / len(counted), 3) if counted else None,
            "legacy": len(legacy),
            "rows": signals,
        },
        "barriers": {
            "matched": bar_ok, "total": len(barriers),
            "max_rel_diff": round(max([max(r.get("tp_rel_diff", 0), r.get("sl_rel_diff", 0))
                                       for r in barriers] or [0]), 4),
            "rows": barriers,
        },
        "values": {
            "matched": val_ok, "total": len(values),
            "max_rel_diff": round(max([r.get("rel_diff", 0) for r in values] or [0]), 4),
            "rows": values,
        },
        "parity_ok": ((sig_ok == len(counted) and bar_ok == len(barriers))
                      if counted else None),
        "parity_note": ("sin trades comparables: todos son legacy (previos al cambio)"
                        if not counted else None),
        "notes": recommend(min_votes),
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=STATE_PATH)
    ap.add_argument("--json", default=None, help="escribe el reporte completo aqui")
    ap.add_argument("--strict", action="store_true", help="exit 1 si la paridad de senal/barriers falla")
    args = ap.parse_args()

    report = run(args.state)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps({
        "parity_ok": report["parity_ok"],
        "signals": {k: report["signals"][k] for k in ("matched", "total", "rate", "legacy")},
        "barriers": {k: report["barriers"][k] for k in ("matched", "total", "max_rel_diff")},
        "values": {k: report["values"][k] for k in ("matched", "total", "max_rel_diff")},
        "data": report["data"],
    }, indent=2))
    for r in report["signals"]["rows"]:
        if r.get("match") is False:
            print(f"  DIVERGENCIA senal {r['symbol']} {r['date']}: {r.get('reason') or r.get('replay_votes')}")
    for r in report["barriers"]["rows"]:
        if not r["match"]:
            print(f"  DIVERGENCIA barrier {r['symbol']}: {r.get('reason') or r}")
    if args.strict and report["parity_ok"] is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
