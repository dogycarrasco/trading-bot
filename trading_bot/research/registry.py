"""
Registro de experimentos (anti data snooping).

Cada hipotesis se registra ANTES de correr, con su fuente. Se cuentan todos
los intentos, no solo el ganador. Estados:
    proposed -> running -> passed | failed | promoted | rejected

Archivo: data/research/experiments.jsonl (append-only). Actualizar un
experimento agrega una linea nueva con el mismo exp_id; el estado vigente es
la ultima linea.

Uso:
    python -m research.registry --list
    python -m research.registry --count
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESEARCH_DIR = os.path.join(ROOT, "data", "research")
REGISTRY_PATH = os.path.join(RESEARCH_DIR, "experiments.jsonl")

VALID_STATUS = {"proposed", "running", "passed", "failed", "promoted", "rejected"}


def _exp_id(hypothesis, params):
    blob = json.dumps({"h": hypothesis, "p": params}, sort_keys=True, ensure_ascii=False)
    return "exp_" + hashlib.sha256(blob.encode("utf-8", "ignore")).hexdigest()[:16]


def _append(record):
    os.makedirs(RESEARCH_DIR, exist_ok=True)
    with open(REGISTRY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def register(hypothesis, params=None, rule_id=None, source_url=None,
             dataset_hash=None, status="proposed", **extra):
    """Registra una hipotesis. Devuelve el exp_id (dedupe por contenido)."""
    params = params or {}
    exp_id = _exp_id(hypothesis, params)
    if exp_id in {e["exp_id"] for e in load_all()}:
        return exp_id
    record = {
        "exp_id": exp_id,
        "hypothesis": hypothesis,
        "params": params,
        "rule_id": rule_id,
        "source_url": source_url,
        "dataset_hash": dataset_hash,
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    record.update(extra)
    _append(record)
    return exp_id


def update(exp_id, status, **extra):
    if status not in VALID_STATUS:
        raise ValueError(f"status invalido: {status}")
    record = {"exp_id": exp_id, "status": status,
              "updated_at": datetime.now(timezone.utc).isoformat()}
    record.update(extra)
    _append(record)
    return record


def load_all():
    if not os.path.exists(REGISTRY_PATH):
        return []
    records = []
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
    return records


def latest():
    """Estado vigente por exp_id (ultima linea gana)."""
    state = {}
    for rec in load_all():
        exp_id = rec.get("exp_id")
        if not exp_id:
            continue
        cur = state.setdefault(exp_id, {"exp_id": exp_id})
        cur.update(rec)
    return list(state.values())


def audit():
    exps = latest()
    by_status = {}
    for exp in exps:
        by_status[exp.get("status", "?")] = by_status.get(exp.get("status", "?"), 0) + 1
    return {"total": len(exps), "by_status": by_status,
            "with_source": sum(1 for e in exps if e.get("source_url"))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--count", action="store_true")
    args = ap.parse_args()
    if args.count:
        print(json.dumps(audit(), indent=2))
    else:
        for exp in latest():
            print(f"{exp['exp_id']}  {exp.get('status'):<9} {exp.get('hypothesis', '')[:90]}")
