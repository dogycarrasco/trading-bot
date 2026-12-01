"""
Promocion de una configuracion validada a la config viva.

Regla dura: sin `status == "improved"` en optimized_config.json no se escribe
nada. Y solo se propagan las claves que el bot vivo realmente consume:
min_votes, pt_factor, sl_factor, max_hold_days, trailing_trigger, trailing_drop.
El optimizador (live_engine_backtest) mueve exactamente esas claves; las de
select_v8 (top_n_base, caps, bubble) ya no alimentan este puente.

Uso:
    python -m backtest.promote          # aplica si el gate paso
    python -m backtest.promote --dry    # solo muestra que haria
"""
import argparse
import json
import os
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OPTIMIZED = os.path.join(RESULTS, "optimized_config.json")
LIVE = os.path.join(RESULTS, "live_config.json")

# Claves de optimized_config -> clave en live_config. El optimizador live_engine
# mueve exactamente estos parametros, que son los que el bot vivo consume.
MAP = {
    "min_votes": "min_votes",
    "pt_factor": "pt_factor",
    "sl_factor": "sl_factor",
    "max_hold_days": "max_hold_days",
    "trailing_trigger": "trailing_trigger",
    "trailing_drop": "trailing_drop",
}

LIMITS = {
    "min_votes": (1, 4),
    "sl_factor": (1.0, 15.0),
    "pt_factor": (1.0, 15.0),
    "max_hold_days": (1, 252),
    "trailing_trigger": (0.0, 0.5),
    "trailing_drop": (-0.5, -0.01),
    "circuit_breaker_dd": (-0.40, -0.02),
    "circuit_breaker_days": (1, 120),
    "circuit_breaker_size_mult": (0.0, 1.0),
}


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def build_live(optimized):
    params = optimized.get("params") or {}
    mapped, unmapped = {}, {}
    for src, dst in MAP.items():
        if src in params:
            mapped[dst] = params[src]
        else:
            unmapped[src] = "no mapeada"
    for key, value in params.items():
        if key not in MAP:
            unmapped[key] = "el motor live no usa este parametro"
    for key, value in mapped.items():
        lo, hi = LIMITS.get(key, (None, None))
        if lo is not None and not (lo <= float(value) <= hi):
            raise ValueError(f"{key}={value} fuera de rango [{lo}, {hi}]")
    return {
        "status": "validated",
        "params": mapped,
        "unmapped": unmapped,
        "evidence": {
            "status": optimized.get("status"),
            "report": optimized.get("report"),
            "windows": optimized.get("windows"),
            "data_hash": optimized.get("data_hash"),
            "cost_bps": optimized.get("cost_bps"),
        },
        "applied_at": datetime.now(timezone.utc).isoformat(),
    }


def promote(dry=False):
    optimized = load_json(OPTIMIZED)
    if optimized is None:
        print("no hay optimized_config.json")
        return 0
    status = optimized.get("status")
    if status != "improved":
        print(f"rechazado: status={status}. No se promueve nada.")
        rep = optimized.get("report") or {}
        print(f"  evidencia: mediana {rep.get('median_pct')}% | peor {rep.get('worst_pct')}% "
              f"| dd {rep.get('worst_dd_pct')}% | ventanas {rep.get('n')}")
        return 0
    # Re-verificar el gate con la evidencia guardada, no solo con el status.
    rep = optimized.get("report") or {}
    if not (rep.get("n", 0) >= 4 and rep.get("median_pct", 0) > 0 and rep.get("worst_pct", -999) >= -5):
        print("rechazado: el report no pasa el gate al re-verificar.")
        print(f"  mediana {rep.get('median_pct')}% peor {rep.get('worst_pct')}% n {rep.get('n')}")
        return 0
    if not optimized.get("data_hash"):
        print("rechazado: sin data_hash en la evidencia.")
        return 0
    live = build_live(optimized)
    if not live["params"]:
        print("rechazado: ninguna clave mapeable al motor live.")
        print("  el optimizador mueve parametros de select_v8 (backtest), no del motor live.")
        print("no mapeadas:", json.dumps(live["unmapped"], indent=2))
        return 0
    if dry:
        print(json.dumps(live, indent=2))
        return 0
    with open(LIVE, "w") as f:
        json.dump(live, f, indent=2)
    print(f"escrito {LIVE}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    raise SystemExit(promote(ap.parse_args().dry))
