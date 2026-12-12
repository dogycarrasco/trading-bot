"""A/B de 10 anos para la capa de rebote/funnel (paso 4).

Compara el motor actual (4 capas) contra el mismo motor con la capa extra,
sobre las mismas ventanas OOS. La capa queda apagada por defecto; este script
solo decide si hay evidencia para recomendarla.

Uso:
    python -m backtest.ab_rebound
    python -m backtest.ab_rebound --json results/rebound_ab.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from backtest.live_engine_backtest import (
    COST_BPS, RESULTS_DIR, build_macro, build_windows, compute_asset_votes,
    compute_atr_series, compute_macro_votes, compute_rebound_votes, load_daily,
    replay, window_total,
)
from features.config import MIN_VOTES_TO_BUY

# Parametros live actuales (config.yaml) y los elegidos por el optimizador.
LIVE_PARAMS = {
    "min_votes": MIN_VOTES_TO_BUY, "pt_factor": 5.0, "sl_factor": 5.0, "max_hold_days": 63,
    "trailing_trigger": 0.10, "trailing_drop": -0.05,
}


def _summ(win_list, m):
    tots = [window_total(m, a, b) for a, b in win_list if b <= len(m)]
    tots = [t for t in tots if t == t]
    if not tots:
        return {"n": 0}
    return {
        "n": len(tots),
        "median_pct": round(float(np.median(tots)), 2),
        "worst_pct": round(float(min(tots)), 2),
        "best_pct": round(float(max(tots)), 2),
        "neg": int(sum(t < 0 for t in tots)),
    }


def _full_stats(ret):
    eq = (1 + ret).cumprod()
    total = float(eq.iloc[-1] - 1) * 100 if len(eq) else 0.0
    years = max(len(ret) / 252.0, 1e-9)
    cagr = ((eq.iloc[-1] ** (1 / years)) - 1) * 100 if len(eq) and eq.iloc[-1] > 0 else -100.0
    peak = eq.cummax()
    dd = (eq / peak - 1) * 100
    return {
        "total_pct": round(total, 2),
        "cagr_pct": round(float(cagr), 2),
        "max_dd_pct": round(float(dd.min()), 2),
    }


def _best_params():
    path = os.path.join(RESULTS_DIR, "optimized_config.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
            # Se compara la seleccion robusta aunque el gate la haya rechazado:
            # el A/B es diagnostico, no promocion.
            if cfg.get("params"):
                return "optimizado", cfg["params"]
        except Exception:
            pass
    return "live", dict(LIVE_PARAMS)


def run(json_path=None):
    daily = load_daily()
    macro_votes = compute_macro_votes(build_macro(daily), daily)
    asset_trend, asset_setup = compute_asset_votes(daily)
    atr_series = compute_atr_series(daily)
    rebound_votes = compute_rebound_votes(daily, macro_votes)

    active_days = sum(int(s.sum()) for s in rebound_votes.values())
    total_days = sum(len(s) for s in rebound_votes.values())
    activation = active_days / total_days if total_days else 0.0

    src, opt_params = _best_params()
    param_sets = [("live_actual", dict(LIVE_PARAMS)), ("optimizado", dict(opt_params))]
    seen = set()
    results = []
    for label, params in param_sets:
        key = tuple(sorted(params.items()))
        if key in seen:
            continue
        seen.add(key)
        entry = {"params_source": label, "params": params, "modes": {}}
        for mode, rv in (("off", None), ("on", rebound_votes)):
            ret = replay(daily, macro_votes, asset_trend, asset_setup, atr_series,
                         params, rebound_votes=rv)
            monthly = (1 + ret).resample("ME").prod() - 1
            wins = build_windows(len(monthly))
            k = len(wins) // 2
            entry["modes"][mode] = {
                "oos": _summ(wins[k:], monthly),
                "full": _full_stats(ret),
            }
        off, on = entry["modes"]["off"], entry["modes"]["on"]
        entry["delta_oos_median"] = round(on["oos"]["median_pct"] - off["oos"]["median_pct"], 2)
        entry["delta_oos_worst"] = round(on["oos"]["worst_pct"] - off["oos"]["worst_pct"], 2)
        entry["delta_max_dd"] = round(on["full"]["max_dd_pct"] - off["full"]["max_dd_pct"], 2)
        entry["better"] = (
            entry["delta_oos_median"] > 0
            and entry["delta_oos_worst"] >= 0
            and entry["delta_max_dd"] >= 0
        )
        results.append(entry)

    recommend_on = all(r["better"] for r in results) if results else False
    report = {
        "experiment": "rebound_funnel_10y",
        "engine": "live_engine_replay",
        "cost_bps": COST_BPS,
        "years": 10,
        "activation_rate_all_symbol_days": round(activation, 5),
        "params_evaluated": [r["params_source"] for r in results],
        "results": results,
        "recommend_enable": bool(recommend_on),
        "default": "OFF",
        "note": "La capa queda apagada por defecto aunque el A/B sea positivo; "
                "activarla requiere REBOUND_LAYER=1 y decision explicita.",
    }
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(RESULTS_DIR, "rebound_ab.json"))
    args = ap.parse_args()
    report = run(args.json)
    slim = {
        "activation_rate": report["activation_rate_all_symbol_days"],
        "recommend_enable": report["recommend_enable"],
        "results": [
            {
                "params": r["params_source"],
                "off_oos": r["modes"]["off"]["oos"],
                "on_oos": r["modes"]["on"]["oos"],
                "off_full": r["modes"]["off"]["full"],
                "on_full": r["modes"]["on"]["full"],
                "delta_oos_median": r["delta_oos_median"],
                "delta_oos_worst": r["delta_oos_worst"],
                "delta_max_dd": r["delta_max_dd"],
                "better": r["better"],
            }
            for r in report["results"]
        ],
    }
    print(json.dumps(slim, indent=2))
    print(f"\nA/B escrito en {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
