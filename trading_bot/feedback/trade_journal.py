"""
Diario de trades reales + atribucion por capa.

Fuente: results/trade_memory.json (lo escribe el bot al cerrar cada posicion,
con votes_at_entry, exit_reason, pnl y pnl_pct). No inventa datos: si no hay
memoria, devuelve un diario vacio.

Salidas:
    results/trade_journal.jsonl  un registro por trade cerrado (append-only)
    results/attribution.json     hit-rate y expectancy por capa / motivo / simbolo

Uso:
    python -m feedback.trade_journal
"""
import hashlib
import json
import os
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
MEMORY = os.path.join(RESULTS, "trade_memory.json")
STATE = os.path.join(RESULTS, "live_state_v8.json")
JOURNAL = os.path.join(RESULTS, "trade_journal.jsonl")
ATTRIBUTION = os.path.join(RESULTS, "attribution.json")


def _load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"WARN {os.path.basename(path)} ilegible: {e}")
        return None


def config_hash():
    for name in ("live_config.json", "optimized_config.json"):
        data = _load_json(os.path.join(RESULTS, name))
        if data is not None:
            blob = json.dumps(data.get("params") or data, sort_keys=True).encode()
            return hashlib.sha256(blob).hexdigest()[:12]
    return None


def normalize(trade):
    """Unifica el registro de trade_memory a un esquema estable."""
    entry = float(trade.get("entry_price") or 0)
    exit_price = float(trade.get("exit_price") or 0)
    pnl_pct = trade.get("pnl_pct")
    if pnl_pct is None and entry:
        pnl_pct = (exit_price / entry - 1) * 100
    return {
        "trade_id": hashlib.sha256(
            f"{trade.get('symbol')}|{trade.get('entry_date')}|{trade.get('exit_date')}".encode()
        ).hexdigest()[:16],
        "symbol": trade.get("symbol"),
        "entry_date": trade.get("entry_date"),
        "exit_date": trade.get("exit_date"),
        "entry_price": entry,
        "exit_price": exit_price,
        "pnl": round(float(trade.get("pnl") or 0), 4),
        "pnl_pct": round(float(pnl_pct or 0), 2),
        "exit_reason": trade.get("exit_reason") or "?",
        "votes_at_entry": trade.get("votes_at_entry") or {},
        "votes_yes": int(trade.get("votes_yes") or 0),
        "regime_vote": (trade.get("votes_at_entry") or {}).get("regime"),
        "config_hash": config_hash(),
    }


def _existing_ids():
    ids = set()
    if not os.path.exists(JOURNAL):
        return ids
    with open(JOURNAL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["trade_id"])
            except Exception:
                continue
    return ids


def _bucket(trades, key_fn):
    out = {}
    for t in trades:
        key = key_fn(t)
        b = out.setdefault(key, {"n": 0, "wins": 0, "pnl_pct": 0.0, "pnl": 0.0})
        b["n"] += 1
        b["wins"] += 1 if t["pnl"] > 0 else 0
        b["pnl_pct"] += t["pnl_pct"]
        b["pnl"] += t["pnl"]
    for b in out.values():
        b["hit_rate_pct"] = round(100 * b["wins"] / b["n"], 1) if b["n"] else 0.0
        b["avg_pnl_pct"] = round(b["pnl_pct"] / b["n"], 2) if b["n"] else 0.0
        b["expectancy"] = round(b["pnl"] / b["n"], 4) if b["n"] else 0.0
        b["pnl"] = round(b["pnl"], 2)
        b["pnl_pct"] = round(b["pnl_pct"], 2)
    return out


def attribute(trades):
    layers = sorted({k for t in trades for k in t.get("votes_at_entry", {})})
    layer_stats = {}
    for layer in layers:
        on = [t for t in trades if t.get("votes_at_entry", {}).get(layer) == 1]
        off = [t for t in trades if t.get("votes_at_entry", {}).get(layer) != 1]
        layer_stats[layer] = {"vote_yes": _bucket(on, lambda _: "yes"),
                              "vote_no": _bucket(off, lambda _: "no")}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_trades": len(trades),
        "overall": _bucket(trades, lambda _: "all").get("all", {}),
        "by_layer": layer_stats,
        "by_exit_reason": _bucket(trades, lambda t: t["exit_reason"]),
        "by_symbol": _bucket(trades, lambda t: t["symbol"]),
        "by_votes_yes": _bucket(trades, lambda t: str(t["votes_yes"])),
    }


def run():
    memory = _load_json(MEMORY) or {}
    raw = memory.get("closed_trades") or []
    trades = [normalize(t) for t in raw if t.get("symbol")]

    # Fallback: si no hay trade_memory, reconstruye pares BUY/SELL del state.
    if not trades:
        state = _load_json(STATE) or {}
        open_pos, rebuilt = {}, []
        for h in state.get("history") or []:
            sym = h.get("symbol")
            if h.get("action") == "BUY":
                open_pos[sym] = h
            elif h.get("action") == "SELL" and sym in open_pos:
                buy = open_pos.pop(sym)
                entry, exit_price = buy.get("price") or 0, h.get("price") or 0
                rebuilt.append({
                    "symbol": sym, "entry_date": buy.get("date"), "exit_date": h.get("date"),
                    "entry_price": entry, "exit_price": exit_price,
                    "pnl": h.get("pnl") or (exit_price - entry) * (buy.get("qty") or 0),
                    "pnl_pct": (exit_price / entry - 1) * 100 if entry else 0,
                    "exit_reason": h.get("reason") or "?",
                    "votes_at_entry": {}, "votes_yes": buy.get("total_votes") or 0,
                })
        trades = [normalize(t) for t in rebuilt]

    seen = _existing_ids()
    new = [t for t in trades if t["trade_id"] not in seen]
    if new:
        with open(JOURNAL, "a") as f:
            for t in new:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

    report = attribute(trades)
    with open(ATTRIBUTION, "w") as f:
        json.dump(report, f, indent=2)

    overall = report["overall"] or {}
    print(f"Trades: {len(trades)} (nuevos en diario: {len(new)}) | "
          f"hit rate {overall.get('hit_rate_pct', '-')}% | expectancy {overall.get('expectancy', '-')}")
    for layer, stats in report["by_layer"].items():
        yes = stats["vote_yes"].get("yes", {})
        print(f"  {layer:<10} con voto: n={yes.get('n', 0):<3} hit={yes.get('hit_rate_pct', 0):>5}% "
              f"avg={yes.get('avg_pnl_pct', 0):>6}%")
    return report


if __name__ == "__main__":
    run()
