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

from backtest.gate import evaluate as gate_evaluate
from features.config import MIN_VOTES_TO_BUY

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
    # No se promueve por debajo del umbral aprobado: el grid puede medir 2,
    # pero escribir live_config con 2 revertiria la decision de 2026-12-11.
    "min_votes": (MIN_VOTES_TO_BUY, 4),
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
            "bear_windows": optimized.get("bear_windows"),
            "data_hash": optimized.get("data_hash"),
            "cost_bps": optimized.get("cost_bps"),
            "generated_at": optimized.get("generated_at"),
            "git_sha": (optimized.get("run") or {}).get("git_sha"),
            "run_id": (optimized.get("run") or {}).get("run_id"),
        },
        "applied_at": datetime.now(timezone.utc).isoformat(),
    }


def promote(dry=False):
    optimized = load_json(OPTIMIZED)
    if optimized is None:
        print("no hay optimized_config.json")
        return 0
    # El gate es el mismo modulo que usa el optimizador. No se confia en el
    # status guardado: se re-evalua la evidencia completa con el baseline
    # pareado que escribio la corrida.
    gate = gate_evaluate(
        optimized.get("report"),
        bear_windows=optimized.get("bear_windows"),
        data_hash=optimized.get("data_hash"),
        require_data_hash=True,
        require_raw=True,
        baseline=optimized.get("baseline"),
    )
    if not gate["passed"]:
        print(f"rechazado: gate={gate['status']}. No se promueve nada.")
        for reason in gate["reasons"]:
            print(f"  - {reason}")
        rep = optimized.get("report") or {}
        print(f"  evidencia: mediana {rep.get('median_pct')}% | peor {rep.get('worst_pct')}% "
              f"| ventanas {rep.get('n')}")
        return 0
    if not optimized.get("generated_at"):
        print("rechazado: sin generated_at; la evidencia no es auditable.")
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
