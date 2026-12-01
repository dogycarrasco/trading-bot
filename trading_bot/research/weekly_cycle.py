"""
Ciclo semanal que reemplaza scripts/auto_mejora.py (mutacion random con
baseline inconsistente y salida que nadie leia).

Pasos:
  1. research.fetch_sources  -> documentos nuevos (cache + dedupe).
  2. research.extract_rules  -> reglas candidatas (marcadas needs_review).
  3. research.registry       -> registra cada regla nueva como hipotesis
                                PRE-registrada (status=proposed).
  4. backtest.validate       -> walk-forward honesto (nested + regimen + costos).
  5. feedback.trade_journal  -> atribucion de trades reales.
  6. Escribe results/weekly_cycle_report.json con todo lo anterior.

No escribe la config viva ni abre PR: eso lo hace backtest.promote y el
workflow, y solo si el gate paso.

Uso:
    python -m research.weekly_cycle
    python -m research.weekly_cycle --skip-validate
"""
import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research import fetch_sources, extract_rules, registry  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
REPORT_PATH = os.path.join(RESULTS, "weekly_cycle_report.json")


def _step(name, fn, required=True):
    print(f"\n== {name} ==")
    try:
        return {"status": "ok", "result": fn()}
    except Exception as e:
        print(f"ERROR {name}: {e}")
        if required:
            raise
        return {"status": "error", "error": str(e), "trace": traceback.format_exc(limit=3)}


def register_rules():
    """Registra como hipotesis las reglas que aun no estaban en el registro."""
    if not os.path.exists(extract_rules.RULES_PATH):
        return {"new_experiments": 0}
    known = {e.get("rule_id") for e in registry.latest() if e.get("rule_id")}
    new = 0
    with open(extract_rules.RULES_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rule = json.loads(line)
            except Exception:
                continue
            if rule.get("rule_id") in known:
                continue
            registry.register(
                hypothesis=rule.get("claim", "")[:400],
                params={"factors": rule.get("factors", []), "params": rule.get("params", [])},
                rule_id=rule.get("rule_id"),
                source_url=rule.get("source_url"),
                status="proposed",
                needs_review=True,
            )
            new += 1
    return {"new_experiments": new}


def run_validation_step():
    from backtest import validate

    out = validate.run_validation(verbose=False)
    status = out.get("status")
    report = out.get("report") or {}
    exp_id = registry.register(
        hypothesis=f"grid walk-forward vigente (status={status})",
        params=out.get("params") or {},
        dataset_hash=out.get("data_hash"),
        status="passed" if status == "improved" else "failed",
        n_windows=report.get("n"),
        median_pct=report.get("median_pct"),
        worst_pct=report.get("worst_pct"),
        worst_dd_pct=report.get("worst_dd_pct"),
        gate=status,
    )
    return {"status": status, "exp_id": exp_id, "report": report,
            "params": out.get("params"), "data_hash": out.get("data_hash")}


def run_journal_step():
    from feedback import trade_journal

    report = trade_journal.run()
    return {"n_trades": report.get("n_trades"),
            "overall": report.get("overall")}


def main(skip_validate=False):
    os.makedirs(RESULTS, exist_ok=True)
    started = datetime.now(timezone.utc)
    out = {"started_at": started.isoformat()}

    out["fetch"] = _step("fetch", fetch_sources.fetch_all, required=False)
    out["extract"] = _step("extract", extract_rules.extract_all, required=False)
    out["register"] = _step("register", register_rules)
    if skip_validate:
        out["validate"] = {"status": "skipped"}
    else:
        out["validate"] = _step("validate", run_validation_step)
    out["journal"] = _step("journal", run_journal_step, required=False)

    audit = registry.audit()
    out["registry"] = audit
    out["finished_at"] = datetime.now(timezone.utc).isoformat()
    with open(REPORT_PATH, "w") as f:
        json.dump(out, f, indent=2, default=str)

    print("\n== resumen ==")
    print(f"  documentos nuevos : {out['fetch'].get('result', {}).get('new', '?')}")
    print(f"  reglas nuevas     : {out['extract'].get('result', {}).get('new', '?')}")
    print(f"  experimentos      : {audit['total']} {audit['by_status']}")
    print(f"  validacion        : {out['validate'].get('result', out['validate']).get('status', '?')}")
    print(f"  trades reales     : {out['journal'].get('result', {}).get('n_trades', '?')}")
    print(f"  reporte           : {REPORT_PATH}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-validate", action="store_true")
    args = ap.parse_args()
    main(args.skip_validate)
