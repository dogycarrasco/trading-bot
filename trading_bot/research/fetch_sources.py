"""
Descarga papers y articulos de las fuentes declaradas en research/sources.yaml.

- Deduplica por sha256 del texto normalizado (titulo + resumen).
- Cachea cada documento en data/research/cache/{sha}.json.
- Guarda el indice en data/research/documents.jsonl (append-only).
- No interpreta nada: solo trae y normaliza.

Uso:
    python -m research.fetch_sources
    python -m research.fetch_sources --max-age-hours 24
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import requests
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESEARCH_DIR = os.path.join(ROOT, "data", "research")
CACHE_DIR = os.path.join(RESEARCH_DIR, "cache")
DOCS_PATH = os.path.join(RESEARCH_DIR, "documents.jsonl")
STATE_PATH = os.path.join(RESEARCH_DIR, "fetch_state.json")
SOURCES_PATH = os.path.join(ROOT, "research", "sources.yaml")

HEADERS = {"User-Agent": "trading-bot-research/1.0 (+https://github.com/dogycarrasco/trading-bot)"}


def _clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _sha(text):
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:32]


def _load_state():
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_state(state):
    os.makedirs(RESEARCH_DIR, exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def _existing_shas():
    seen = set()
    if not os.path.exists(DOCS_PATH):
        return seen
    with open(DOCS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line)["sha"])
            except Exception:
                continue
    return seen


def fetch_source(source, timeout=20):
    """Devuelve lista de documentos normalizados de una fuente."""
    import feedparser

    resp = requests.get(source["url"], headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)

    docs = []
    for entry in feed.entries:
        title = _clean(entry.get("title", ""))
        summary = _clean(entry.get("summary", ""))
        if not title:
            continue
        published = entry.get("published") or entry.get("updated") or ""
        sha = _sha(f"{title}\n{summary}")
        docs.append({
            "sha": sha,
            "source_id": source["id"],
            "source_type": source["type"],
            "title": title,
            "summary": summary,
            "url": entry.get("link", ""),
            "published_at": published,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        })
    return docs


def fetch_all(max_age_hours=24, sources_path=SOURCES_PATH):
    with open(sources_path) as f:
        sources = yaml.safe_load(f).get("sources", [])

    os.makedirs(CACHE_DIR, exist_ok=True)
    state = _load_state()
    seen = _existing_shas()
    now = datetime.now(timezone.utc)
    new_docs, errors = [], []

    for source in sources:
        last = state.get(source["id"], {}).get("fetched_at")
        if last:
            age = (now - datetime.fromisoformat(last)).total_seconds() / 3600
            if age < max_age_hours:
                print(f"  {source['id']:<14} cache ({age:.1f}h)")
                continue
        try:
            docs = fetch_source(source)
        except Exception as e:
            errors.append({"source_id": source["id"], "error": str(e)})
            print(f"  {source['id']:<14} ERROR {e}")
            continue

        added = 0
        for doc in docs:
            if doc["sha"] in seen:
                continue
            seen.add(doc["sha"])
            with open(os.path.join(CACHE_DIR, f"{doc['sha']}.json"), "w") as f:
                json.dump(doc, f, indent=2)
            new_docs.append(doc)
            added += 1
        state[source["id"]] = {"fetched_at": now.isoformat(), "docs": len(docs)}
        print(f"  {source['id']:<14} {len(docs)} docs, {added} nuevos")

    if new_docs:
        with open(DOCS_PATH, "a") as f:
            for doc in new_docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    _save_state(state)
    return {"new": len(new_docs), "errors": errors}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-age-hours", type=float, default=24)
    args = ap.parse_args()
    t0 = time.time()
    result = fetch_all(args.max_age_hours)
    print(f"\nNuevos: {result['new']} | errores: {len(result['errors'])} | {time.time() - t0:.1f}s")
    if result["errors"]:
        print(json.dumps(result["errors"], indent=2))
