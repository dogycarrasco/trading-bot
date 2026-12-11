"""Estado del loop de auto-mejora y detector de resultados huerfanos.

Responde dos preguntas cada semana:
  1. Que archivos de results/ produce el sistema y cual no los lee nadie.
  2. Cuando fue la ultima promocion real y si el loop lleva semanas en silencio.

Uso:
    python -m scripts.loop_status
    python -m scripts.loop_status --json results/loop_status.json
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(ROOT, "results")
SEARCH_DIRS = ("bot", "scripts", "research", "backtest", "features")
SEARCH_FILES = (".github/workflows",)

# Archivo -> quien lo produce (para el reporte, no se valida automaticamente).
PRODUCERS = {
    "optimized_config.json": "backtest.live_engine_backtest",
    "live_config.json": "backtest.promote",
    "parity_report.json": "backtest.parity",
    "rebound_ab.json": "backtest.ab_rebound",
    "weekly_cycle_report.json": "research.weekly_cycle",
    "trade_log.csv": "backtest.trade_log",
    "loop_status.json": "scripts.loop_status",
    "live_state_v8.json": "bot.main",
    "attribution.json": "feedback.trade_journal",
    "smart_money_report.json": "research.smart_money",
    "walk_forward_51.json": "research.walk_forward_51",
}


def _code_files():
    out = []
    for d in SEARCH_DIRS:
        base = os.path.join(ROOT, d)
        for cur, dirs, files in os.walk(base):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in files:
                if f.endswith((".py", ".yml", ".yaml", ".sh")):
                    out.append(os.path.join(cur, f))
    for d in SEARCH_FILES:
        base = os.path.join(os.path.dirname(ROOT), d)
        if os.path.isdir(base):
            for f in os.listdir(base):
                if f.endswith((".yml", ".yaml")):
                    out.append(os.path.join(base, f))
    return out


def consumers(name, files):
    """Archivos de codigo que mencionan el nombre del resultado."""
    hits = []
    for path in files:
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if name in text:
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            hits.append(rel)
    return sorted(set(hits))


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(RESULTS, "loop_status.json"))
    ap.add_argument("--silent-weeks", type=int, default=2)
    args = ap.parse_args()

    files = _code_files()
    rows = []
    if os.path.isdir(RESULTS):
        for name in sorted(os.listdir(RESULTS)):
            if not name.endswith((".json", ".csv")):
                continue
            who = consumers(name, files)
            producer = PRODUCERS.get(name)
            read_by = [w for w in who if producer is None or not w.endswith(producer.split(".")[-1] + ".py")]
            rows.append({
                "archivo": name,
                "produce": producer,
                "mencionado_en": who,
                "consumido": bool(read_by),
                "estado": "aplicado" if read_by else "huerfano",
            })

    optimized = _load(os.path.join(RESULTS, "optimized_config.json")) or {}
    live = _load(os.path.join(RESULTS, "live_config.json")) or {}
    cycle = _load(os.path.join(RESULTS, "weekly_cycle_report.json")) or {}

    now = datetime.now(timezone.utc)
    last_promo = live.get("applied_at") or live.get("generated_at")
    days_since = None
    if last_promo:
        try:
            ts = datetime.fromisoformat(str(last_promo).replace("Z", "+00:00"))
            days_since = (now - ts).days
        except ValueError:
            days_since = None

    ghost_weeks = None if days_since is None else days_since / 7.0
    silent = ghost_weeks is None or ghost_weeks >= args.silent_weeks

    orphans = [r["archivo"] for r in rows if r["estado"] == "huerfano"]
    out = {
        "generated_at": now.isoformat(),
        "optimized_status": optimized.get("status"),
        "optimized_generated_at": optimized.get("generated_at"),
        "live_config": bool(live),
        "live_applied_at": last_promo,
        "days_since_promotion": days_since,
        "loop_silent": bool(silent),
        "weekly_cycle_steps": (cycle.get("steps") or {}),
        "resultados": rows,
        "huerfanos": orphans,
    }

    print(f"Loop: status={out['optimized_status']} | live_config={'si' if live else 'NO'} "
          f"| ultima promocion={last_promo} ({days_since} dias)")
    print(f"Resultados: {len(rows)} | huerfanos: {len(orphans)}")
    for r in rows:
        mark = "OK " if r["consumido"] else "HUERFANO"
        print(f"  [{mark}] {r['archivo']:32s} produce={r['produce']}")
    if silent:
        print(f"AVISO: el loop lleva {days_since if days_since is not None else 'infinitos'} dias sin promocionar")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, sort_keys=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        lines = [
            "### Estado del loop de mejora",
            "",
            f"- status ultima optimizacion: **{out['optimized_status']}**",
            f"- live_config aplicado: **{'si' if live else 'no'}** (ultima: {last_promo or 'nunca'})",
            f"- dias sin promocion: **{days_since if days_since is not None else 'nunca'}**",
            f"- resultados huerfanos: **{len(orphans)}**",
        ]
        if orphans:
            lines += ["", "Huerfanos:", ""] + [f"- `{o}`" for o in orphans]
        with open(summary, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
