"""
Extrae reglas candidatas de los documentos descargados.

No usa un LLM: aplica heuristica deterministica sobre frases que tienen una
condicion ("if/when/during/after") y un factor conocido. Cada regla sale con
`needs_review: true` porque una frase de un abstract NO es una estrategia
ejecutable; el registro la guarda como hipotesis a revisar, no como senal.

Uso:
    python -m research.extract_rules
"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESEARCH_DIR = os.path.join(ROOT, "data", "research")
DOCS_PATH = os.path.join(RESEARCH_DIR, "documents.jsonl")
RULES_PATH = os.path.join(RESEARCH_DIR, "rules.jsonl")

CONDITION = re.compile(r"\b(if|when|during|after|before|while|in periods?|following)\b", re.I)

FACTORS = {
    "momentum": re.compile(r"\bmomentum\b|\btrend\b|\bbreakout\b", re.I),
    "volatility": re.compile(r"\bvolatil|\bvol[- ]?target|\bvix\b", re.I),
    "drawdown": re.compile(r"\bdrawdown|\bdownside|\bcrash\b|\bsell-?off\b", re.I),
    "sentiment": re.compile(r"\bsentiment|\bnews\b|\battention\b", re.I),
    "regime": re.compile(r"\bregime\b|\bbull\b|\bbear\b|\brecession\b", re.I),
    "costs": re.compile(r"\btransaction cost|\bslippage|\bturnover|\bfee\b", re.I),
    "timing": re.compile(r"\brebalanc|\bholding period|\bholding horizon|\bmonthly\b|\bweekly\b", re.I),
    "risk": re.compile(r"\bstop[- ]?loss|\btake[- ]?profit|\bposition siz|\brisk parity\b", re.I),
}

PARAM = re.compile(r"(\d+(?:\.\d+)?)\s*(%|bps|months?|days?|weeks?|years?)", re.I)

MAX_SENTENCES = 12
MAX_RULES_PER_DOC = 4


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    return [p.strip() for p in parts if 20 <= len(p.strip()) <= 400]


def extract_from_doc(doc):
    rules, used = [], set()
    for sentence in _sentences(f"{doc.get('summary', '')} {doc.get('title', '')}"):
        if not CONDITION.search(sentence):
            continue
        factors = [name for name, rx in FACTORS.items() if rx.search(sentence)]
        if not factors:
            continue
        key = hashlib.sha256(sentence.lower().encode("utf-8", "ignore")).hexdigest()[:16]
        if key in used:
            continue
        used.add(key)
        params = [{"value": float(v), "unit": u.lower()} for v, u in PARAM.findall(sentence)]
        rules.append({
            "rule_id": key,
            "doc_sha": doc["sha"],
            "title": doc.get("title", ""),
            "source_url": doc.get("url", ""),
            "published_at": doc.get("published_at", ""),
            "claim": sentence,
            "condition": sentence,
            "factors": factors,
            "params": params,
            "needs_review": True,
            "status": "candidate",
        })
        if len(rules) >= MAX_RULES_PER_DOC:
            break
    return rules


def _existing_rule_ids():
    ids = set()
    if not os.path.exists(RULES_PATH):
        return ids
    with open(RULES_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["rule_id"])
            except Exception:
                continue
    return ids


def extract_all():
    if not os.path.exists(DOCS_PATH):
        print("no hay documents.jsonl: corre primero research.fetch_sources")
        return {"new": 0, "docs": 0}

    seen = _existing_rule_ids()
    new_rules, n_docs = [], 0
    with open(DOCS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except Exception:
                continue
            n_docs += 1
            for rule in extract_from_doc(doc):
                if rule["rule_id"] in seen:
                    continue
                seen.add(rule["rule_id"])
                new_rules.append(rule)

    if new_rules:
        with open(RULES_PATH, "a", encoding="utf-8") as f:
            for rule in new_rules:
                f.write(json.dumps(rule, ensure_ascii=False) + "\n")
    return {"new": len(new_rules), "docs": n_docs}


if __name__ == "__main__":
    result = extract_all()
    print(f"Documentos: {result['docs']} | reglas nuevas: {result['new']}")
