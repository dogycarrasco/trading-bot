"""Un solo gate para decidir si una configuracion pasa a produccion.

Lo usan el optimizador (live_engine_backtest) y la promocion (promote), para
que no existan dos definiciones distintas de "mejoro". Los umbrales viven
solo aqui.

Uso:
    python -m backtest.gate --check results/optimized_config.json
    python -m backtest.gate --check results/optimized_config.json --github-output
"""
import argparse
import json
import os

MIN_WINDOWS = 4
MIN_MEDIAN_PCT = 0.0
# Margen minimo de mejora de la mediana sobre el baseline (pp). Las 6 ventanas
# OOS tienen error alto: una mejora de 0.1pp es ruido, no senal. La puerta de
# cola es relativa al baseline (no hay umbral absoluto): se promueve solo si la
# cola no regresa y la mediana mejora con margen. Acordado con Gohan/Yamcha.
MEDIAN_EPSILON_PCT = 0.5


def _result(passed, status, reasons):
    return {"passed": passed, "status": status, "reasons": reasons,
            "thresholds": _thresholds()}


def evaluate(report, bear_windows=None, data_hash=None, require_data_hash=False,
             require_raw=False, baseline=None):
    """Devuelve el estado y las razones. No escribe nada.

    require_raw=True es la ruta de promocion: sin `_median_raw` y `_worst_raw`
    el resultado es invalid_evidence, nunca un fallback a los redondeados. Un
    -5.004 guardado como -5.0 no debe convertirse en un pass.

    La puerta de cola es RELATIVA al baseline: se promueve solo si el candidato
    no regresa la cola (worst >= baseline.worst) y mejora la mediana con margen
    (median > baseline.median + MEDIAN_EPSILON_PCT). El baseline debe estar
    pareado (mismo data_hash, medido en la misma corrida). Fail closed: sin
    baseline o sin pareo -> invalid_evidence, nunca se abre por omision.
    """
    report = report or {}
    reasons = []
    if require_raw and (report.get("_median_raw") is None or report.get("_worst_raw") is None):
        return _result(False, "invalid_evidence", ["sin valores crudos _median_raw/_worst_raw"])

    base_report = (baseline or {}).get("report") or {}
    base_median = base_report.get("_median_raw", base_report.get("median_pct"))
    base_worst = base_report.get("_worst_raw", base_report.get("worst_pct"))
    if baseline is None or base_median is None or base_worst is None:
        return _result(False, "invalid_evidence", ["sin baseline pareado (median/worst crudos)"])
    base_hash = baseline.get("data_hash")
    if data_hash and base_hash and base_hash != data_hash:
        return _result(False, "invalid_evidence", ["baseline de otro data_hash (no pareado)"])

    n = int(report.get("n") or 0)
    # Preferir valores sin redondear para no convertir -5.004% en un pass.
    median = report.get("_median_raw", report.get("median_pct"))
    worst = report.get("_worst_raw", report.get("worst_pct"))

    if n < MIN_WINDOWS:
        reasons.append(f"ventanas {n} < {MIN_WINDOWS}")
    if median is None or float(median) <= MIN_MEDIAN_PCT:
        reasons.append(f"mediana {median}% <= {MIN_MEDIAN_PCT}%")
    if median is not None and float(median) <= float(base_median) + MEDIAN_EPSILON_PCT:
        reasons.append(f"mediana {median}% no supera baseline {base_median}% + {MEDIAN_EPSILON_PCT}pp")
    if worst is None or float(worst) < float(base_worst):
        reasons.append(f"cola {worst}% peor que baseline {base_worst}%")
    if require_data_hash and not data_hash:
        reasons.append("sin data_hash")

    report_ok = not reasons
    if report_ok and not bear_windows:
        return _result(False, "insufficient_regime", reasons + ["sin ventana bajista OOS"])
    return _result(report_ok, "improved" if report_ok else "no_improvement", reasons)


def _thresholds():
    return {
        "min_windows": MIN_WINDOWS,
        "min_median_pct": MIN_MEDIAN_PCT,
        "median_epsilon_pct": MEDIAN_EPSILON_PCT,
        "tail_relative_to_baseline": True,
        "requires_bear_window": True,
        "baseline_required": True,
    }


def check_file(path):
    if not os.path.exists(path):
        return None, "no existe el archivo"
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    result = evaluate(
        cfg.get("report"),
        bear_windows=cfg.get("bear_windows"),
        data_hash=cfg.get("data_hash"),
        require_data_hash=True,
        require_raw=True,
        baseline=cfg.get("baseline"),
    )
    return cfg, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default=os.path.join("results", "optimized_config.json"))
    ap.add_argument("--github-output", action="store_true")
    args = ap.parse_args()

    cfg, result = check_file(args.check)
    if cfg is None:
        print(f"gate: skip ({result})")
        if args.github_output:
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write("improve=false\n")
        return 0

    print(json.dumps(result, indent=2))
    if args.github_output:
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("improve=%s\n" % ("true" if result["passed"] else "false"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
