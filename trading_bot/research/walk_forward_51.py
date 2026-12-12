"""Walk-forward 51 vs 12 ETFs (investigacion, no promueve nada).

Diseno: C:/Users/Daniel/OpenBot/Shared/walk-forward-51-design.md (v4).

Que hace
--------
9 folds de test de 6 meses que avanzan 6 meses sobre el CV 2016-12..2024-11.
En cada fold, dos pipelines con la MISMA regla de seleccion:

    combo_12 = select_best(train del universo 12 core)
    combo_51 = select_best(train del universo 51)

Metrica primaria: D_i = OOS_51(combo_51) - OOS_12(combo_12), apareada por fold.
Descomposicion: D = (universo con parametros de 12) + (reajuste en 51).

Reutiliza el motor de backtest.live_engine_backtest. No toca run_grid ni
optimized_config.json. Salida propia en results/walk_forward_51.json.

Uso
---
    python -m research.walk_forward_51 --folds 2      # humo
    python -m research.walk_forward_51                # completo
"""
import argparse
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backtest.live_engine_backtest import (  # noqa: E402
    COST_BPS,
    GRID,
    SELECTION_MAX_TRAIN_WORST,
    _git_sha,
    build_macro,
    compute_asset_votes,
    compute_atr_series,
    compute_macro_votes,
    load_daily,
    replay,
    select_best,
)
from features.universe import cluster_map, constraints, entries  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")
CORE = ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "GLD", "USO"]

CV_START = pd.Timestamp("2016-12-01")
HOLDOUT_START = pd.Timestamp("2024-12-01")
HOLDOUT_END = pd.Timestamp("2026-12-01")
TRAIN_MIN_MONTHS = 42
WARMUP_MONTHS = 12
TEST_MONTHS = 6
MIN_BARS = 250
MIN_ADV = 20_000_000.0
CLUSTER_CAP = 2
GATE_WORST = -5.0
MIN_POS_FOLDS = 7          # de 9: binomial p=0.0898
ALPHA = 0.10


# ------------------------------------------------------------------ fechas --
def _add_months(ts, months):
    return pd.Timestamp(ts) + pd.DateOffset(months=int(months))


def build_folds(n_folds=9):
    out = []
    for i in range(n_folds):
        start = _add_months(CV_START, TRAIN_MIN_MONTHS + TEST_MONTHS * i)
        end = _add_months(start, TEST_MONTHS)
        if end > HOLDOUT_START:
            break
        out.append({"id": i + 1, "train_start": CV_START, "test_start": start, "test_end": end})
    return out


def train_windows(test_start):
    wins, start = [], CV_START
    while _add_months(start, TEST_MONTHS) <= test_start:
        wins.append((start, _add_months(start, TEST_MONTHS)))
        start = _add_months(start, TEST_MONTHS)
    return wins


# ------------------------------------------------------------------ datos ---
def adv_at(df, ts, days=20):
    sub = df.loc[df.index < ts].tail(days)
    if len(sub) < min(days, 5):
        return None
    return float((sub["close"] * sub["volume"]).mean())


def availability(daily, universe, test_start):
    """Simbolos que cumplen 250 barras y ADV 20M antes del test.

    El ADV se evalua al inicio del fold (no dia a dia). Queda documentado como
    desviacion consciente del diseno: el motor no filtra liquidez por dia.
    """
    ok, dropped = [], {}
    for sym in universe:
        df = daily.get(sym)
        if df is None:
            dropped[sym] = "sin_datos"
            continue
        bars = int((df.index < test_start).sum())
        if bars < MIN_BARS:
            dropped[sym] = f"barras {bars}<{MIN_BARS}"
            continue
        adv = adv_at(df, test_start)
        if adv is not None and adv < MIN_ADV:
            dropped[sym] = f"adv ${adv/1e6:.1f}M"
            continue
        ok.append(sym)
    return ok, dropped


def total_between(ret, start, end):
    sub = ret.loc[(ret.index >= start) & (ret.index < end)]
    if len(sub) == 0:
        return None
    return float((1 + sub).prod() - 1) * 100


def summarize_windows(rets):
    vals = [r for r in rets if r is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "median_pct": round(float(np.median(vals)), 2),
        "worst_pct": round(float(min(vals)), 2),
        "best_pct": round(float(max(vals)), 2),
        "neg": int(sum(v < 0 for v in vals)),
        "_median_raw": float(np.median(vals)),
        "_worst_raw": float(min(vals)),
    }


def combo_params():
    keys = list(GRID.keys())
    return [dict(zip(keys, c)) for c in itertools.product(*[GRID[k] for k in keys])]


def pkey(params):
    # min_votes primero para poder filtrar la elegibilidad por k[0].
    return (int(params["min_votes"]),) + tuple(
        params[k] for k in sorted(params) if k != "min_votes")


def params_label(params):
    return "mv={} pt={} sl={} hold={}".format(
        params["min_votes"], params["pt_factor"], params["sl_factor"], params["max_hold_days"])


def run_replay(daily, macro_votes, trend, setup, atr, params, start, end,
               entry_start=None, trades=None):
    """Replay causal recortado a [start, end). Devuelve retornos diarios."""
    sub = {}
    for sym, df in daily.items():
        d = df.loc[df.index < end]
        if len(d) > 60:
            sub[sym] = d
    if "SPY" not in sub:
        return pd.Series(dtype=float)
    ret = replay(
        sub, macro_votes, {s: trend[s] for s in sub}, {s: setup[s] for s in sub},
        {s: atr[s] for s in sub}, params,
        entry_start=entry_start, cluster_map=CLUSTERS, cluster_cap=CLUSTER_CAP,
        rank_by_votes=True, trades=trades,
    )
    return ret.loc[(ret.index >= start) & (ret.index < end)]


# -------------------------------------------------------------- conducta ----
def trade_set(trades):
    return {(str(t["date"])[:10], t["sym"], t["action"]) for t in trades}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def behavior_clusters(trade_sets, threshold=0.7):
    """Single-link sobre Jaccard de trades ejecutados."""
    ids = list(trade_sets)
    parent = {k: k for k in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if jaccard(trade_sets[a], trade_sets[b]) >= threshold:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    groups = defaultdict(list)
    for k in ids:
        groups[find(k)].append(k)
    labels = {}
    for members in groups.values():
        rep = sorted(members)[0]
        for m in members:
            labels[m] = rep
    return labels, groups


# -------------------------------------------------------------- estadistica -
def binomial_p(k, n):
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def stationary_bootstrap_p(x, mean_block=42, iters=2000, seed=7):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 60:
        return {"p": None, "mean": None, "reason": "serie corta"}
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    means = np.empty(iters)
    for it in range(iters):
        idx = []
        while len(idx) < n:
            start = int(rng.integers(0, n))
            length = int(rng.geometric(p))
            idx.extend(((start + np.arange(length)) % n).tolist())
        means[it] = x[np.array(idx[:n])].mean()
    return {
        "p": float((means <= 0).mean()),
        "mean": float(x.mean()),
        "ci90": [float(np.percentile(means, 5)), float(np.percentile(means, 95))],
        "block_days": mean_block,
        "iters": iters,
    }


def deflated_sharpe(sr, sr_var, n_trials, t_obs, skew, kurt):
    if not np.isfinite(sr) or sr_var <= 0 or t_obs < 3:
        return None
    emc = 0.5772156649015329
    z = NormalDist().inv_cdf
    e_max = (1 - emc) * z(1 - 1.0 / n_trials) + emc * z(1 - 1.0 / (n_trials * math.e))
    sr0 = math.sqrt(sr_var) * e_max
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4.0 * sr * sr))
    return float(NormalDist().cdf((sr - sr0) * math.sqrt(t_obs - 1) / denom))


def neff(matrix):
    m = np.asarray(matrix, dtype=float)
    m = m[:, np.isfinite(m).all(axis=0)]
    if m.shape[1] < 2:
        return None
    c = np.corrcoef(m, rowvar=False)
    c = np.nan_to_num(c)
    ev = np.linalg.eigvalsh(c)
    ev = ev[ev > 1e-12]
    if len(ev) < 2:
        return None
    return float((ev.sum() ** 2) / (ev ** 2).sum())


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=9)
    ap.add_argument("--limit-combos", type=int, default=0,
                    help="solo para humo: recorta el grid (rompe la comparabilidad)")
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "walk_forward_51.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=2000)
    ap.add_argument("--selection-floor", choices=["absolute", "none"], default="absolute",
                    help="absolute = -5 en train (produccion); none = solo min_votes>=3")
    args = ap.parse_args()

    global CLUSTERS
    CLUSTERS = cluster_map()
    cap = int(constraints().get("max_positions_per_cluster", CLUSTER_CAP))
    floor = None if args.selection_floor == "none" else SELECTION_MAX_TRAIN_WORST

    live = [e["symbol"] for e in entries()]
    daily = load_daily(live, prefer_cache=False)
    missing = sorted(set(live) - set(daily))
    macro = build_macro(daily)
    macro_votes = compute_macro_votes(macro, daily)
    trend, setup = compute_asset_votes(daily)
    atr = compute_atr_series(daily)

    combos = combo_params()
    if args.limit_combos:
        step = max(1, len(combos) // args.limit_combos)
        combos = combos[::step][:args.limit_combos]
    folds = build_folds(args.folds)
    if not folds:
        raise SystemExit("sin folds: revisa CV_START/HOLDOUT_START")

    # --- mascara de disponibilidad por fold (250 barras + ADV 20M) ---------
    live_ok = [s for s in live if s in daily]
    masks = []
    for f in folds:
        a51, d51 = availability(daily, live_ok, f["test_start"])
        a12, d12 = availability(daily, CORE, f["test_start"])
        masks.append({"51": tuple(sorted(a51)), "12": tuple(sorted(a12)),
                      "dropped_51": d51, "dropped_12": d12})

    # Un dict de datos por (universo, mascara). Si la mascara no cambia entre
    # folds, se reutiliza el mismo conjunto y el replay de train se calcula una vez.
    unis = {}
    for m in masks:
        for u in ("51", "12"):
            key = (u, m[u])
            if key not in unis:
                unis[key] = {s: daily[s] for s in m[u]}
    # Los clusters de conducta se miden una sola vez, sobre la mascara mas
    # amplia, y se aplican a todos los folds por combo.
    cluster_mask = max((m["51"] for m in masks), key=len)
    print(f"universo {len(daily)} simbolos | {len(combos)} combos | {len(folds)} folds")
    print(f"piso de seleccion: {'ninguno' if floor is None else floor} | "
          f"cluster cap {cap} | coste {COST_BPS} bps | gate cola {GATE_WORST}%")

    # --- replays de train (causales; el prefijo sirve para folds posteriores) -
    long_rets = {}
    trade_sets = {}
    for (u, mkey), sub in unis.items():
        for params in combos:
            trades = []
            ret = run_replay(sub, macro_votes, trend, setup, atr, params,
                             CV_START, HOLDOUT_START, trades=trades)
            long_rets[(u, mkey, pkey(params))] = ret
            if u == "51" and int(params["min_votes"]) >= 3 and mkey == cluster_mask:
                trade_sets[pkey(params)] = trade_set(trades)
        print(f"  train {u} ({len(sub)} simbolos): {len(combos)} replays")

    cluster_of, groups = behavior_clusters(trade_sets)
    print(f"  clusters de conducta: {len(groups)}")

    results = []
    oos_daily = defaultdict(list)
    sel_series = []
    diff_series = []

    for fold, mask in zip(folds, masks):
        ts, te = fold["test_start"], fold["test_end"]
        m51, m12 = mask["51"], mask["12"]
        sub51, sub12 = unis[("51", m51)], unis[("12", m12)]
        wins = train_windows(ts)

        fold_out = {"id": fold["id"], "test_start": str(ts.date()), "test_end": str(te.date()),
                    "train_windows": len(wins), "symbols_51": len(sub51),
                    "symbols_12": len(sub12), "excluded_51": mask["dropped_51"],
                    "excluded_12": mask["dropped_12"]}

        chosen = {}
        for u, sub in (("51", sub51), ("12", sub12)):
            scored = []
            for params in combos:
                ret = long_rets[(u, (m51 if u == "51" else m12), pkey(params))]
                scored.append({"params": params,
                               "train": summarize_windows([total_between(ret, a, b)
                                                           for a, b in wins])})
            best, policy = select_best(scored, max_train_worst=floor)
            chosen[u] = {"params": best["params"] if best else None,
                         "train": best["train"] if best else None,
                         "policy": policy}
        fold_out["combo_51"] = chosen["51"]["params"]
        fold_out["combo_12"] = chosen["12"]["params"]
        fold_out["train_51"] = chosen["51"]["train"]
        fold_out["train_12"] = chosen["12"]["train"]
        fold_out["policy_51"] = chosen["51"]["policy"]
        fold_out["policy_12"] = chosen["12"]["policy"]

        # --- OOS fresco por fold -------------------------------------------
        # 51: los 54 combos (DSR y D). 12: solo el combo elegido.
        warm = _add_months(ts, -WARMUP_MONTHS)
        oos51 = {}
        for params in combos:
            ret = run_replay(sub51, macro_votes, trend, setup, atr, params,
                             warm, te, entry_start=ts)
            oos51[pkey(params)] = ret
            oos_daily[pkey(params)].extend(ret.tolist())
        oos12 = {}
        if chosen["12"]["params"]:
            oos12[pkey(chosen["12"]["params"])] = run_replay(
                sub12, macro_votes, trend, setup, atr, chosen["12"]["params"],
                warm, te, entry_start=ts)

        def oos_total(u, params):
            if params is None:
                return None
            src = oos51 if u == "51" else oos12
            ret = src.get(pkey(params))
            return None if ret is None else total_between(ret, ts, te)

        o51 = oos_total("51", chosen["51"]["params"])
        o12 = oos_total("12", chosen["12"]["params"])
        o51_from12 = oos_total("51", chosen["12"]["params"]) if chosen["12"]["params"] else None

        fold_out.update({
            "oos_51": None if o51 is None else round(o51, 2),
            "oos_12": None if o12 is None else round(o12, 2),
            "d_universo": None if (o51_from12 is None or o12 is None) else round(o51_from12 - o12, 2),
            "d_tuning": None if (o51 is None or o51_from12 is None) else round(o51 - o51_from12, 2),
            "d": None if (o51 is None or o12 is None) else round(o51 - o12, 2),
            "_d_raw": None if (o51 is None or o12 is None) else o51 - o12,
        })
        if chosen["51"]["params"]:
            fold_out["cluster"] = cluster_of.get(pkey(chosen["51"]["params"]))
            sel_series.extend(oos51[pkey(chosen["51"]["params"])].tolist())
        if chosen["51"]["params"] and chosen["12"]["params"]:
            joined = pd.concat([oos51[pkey(chosen["51"]["params"])].rename("a"),
                                oos12[pkey(chosen["12"]["params"])].rename("b")], axis=1).dropna()
            diff_series.extend((joined["a"] - joined["b"]).tolist())

        results.append(fold_out)
        # Checkpoint por fold: si el proceso muere a mitad, no se pierde lo hecho.
        with open(args.out + ".partial.json", "w", encoding="utf-8") as f:
            json.dump({"folds_done": len(results), "results": results},
                      f, indent=2, sort_keys=True, default=str)
        print(f"  fold {fold['id']}: 51 [{params_label(chosen['51']['params']) if chosen['51']['params'] else 'ninguno'}] "
              f"{fold_out['oos_51']}% | 12 [{params_label(chosen['12']['params']) if chosen['12']['params'] else 'ninguno'}] "
              f"{fold_out['oos_12']}% | D {fold_out['d']}")

    # --- puertas -----------------------------------------------------------
    ds = [r["_d_raw"] for r in results if r["_d_raw"] is not None]
    pos = sum(1 for d in ds if d > 0)
    n_valid = len(ds)
    med_d = float(np.median(ds)) if ds else None
    p_binom = binomial_p(pos, n_valid) if n_valid else 1.0

    levels = [r["oos_51"] for r in results if r["oos_51"] is not None]
    worst_level = min(levels) if levels else None

    cluster_ids = [r.get("cluster") for r in results if r.get("cluster")]
    modal = Counter(cluster_ids).most_common(1)[0] if cluster_ids else (None, 0)
    stability = modal[1] / len(results) if results else 0.0

    boot = stationary_bootstrap_p(diff_series, iters=args.bootstrap_iters)

    # DSR sobre OOS diario de los 54 combos del universo 51
    matrix, keys = [], []
    for params in combos:
        x = np.asarray(oos_daily[pkey(params)], dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 60:
            continue
        matrix.append(x)
        keys.append(pkey(params))
    dsr = {}
    if matrix and sel_series:
        t_obs = min(len(x) for x in matrix)
        m = np.vstack([x[:t_obs] for x in matrix]).T
        srs = np.array([m[:, j].mean() / (m[:, j].std() or np.nan) for j in range(m.shape[1])])
        sr_var = float(np.nanvar(srs))
        sel = np.asarray(sel_series[:t_obs], dtype=float)
        sel_sr = float(sel.mean() / (sel.std() or np.nan))
        skew = float(pd.Series(sel).skew())
        kurt = float(pd.Series(sel).kurt() + 3.0)
        ne = neff(m[:, [i for i, k in enumerate(keys) if k[0] >= 3]])
        for label, n in (("N54", len(keys)), ("N27", sum(1 for k in keys if k[0] >= 3)),
                         ("Neff", ne)):
            if n and n >= 2:
                dsr[label] = deflated_sharpe(sel_sr, sr_var, int(round(n)), t_obs, skew, kurt)
        dsr["_selected_sr_daily"] = sel_sr
        dsr["_t_obs"] = t_obs

    # --- holdout, una sola lectura (solo en la corrida completa) -----------
    ho = None
    if len(results) == 9 and results[-1]["combo_51"]:
        params = results[-1]["combo_51"]
        last51 = unis[("51", masks[-1]["51"])]
        warm = _add_months(HOLDOUT_START, -WARMUP_MONTHS)
        ret = run_replay(last51, macro_votes, trend, setup, atr, params,
                         warm, HOLDOUT_END, entry_start=HOLDOUT_START)
        blocks, b = [], HOLDOUT_START
        while _add_months(b, 6) <= HOLDOUT_END:
            blocks.append(total_between(ret, b, _add_months(b, 6)))
            b = _add_months(b, 6)
        valid_blocks = [x for x in blocks if x is not None]
        ho = {"combo": params,
              "total_pct": round(total_between(ret, HOLDOUT_START, HOLDOUT_END), 2),
              "blocks_pct": [None if x is None else round(x, 2) for x in blocks],
              "worst_block_pct": round(min(valid_blocks), 2) if valid_blocks else None}

    gates = {
        "retorno": {
            "folds_validos": n_valid,
            "folds_positivos": pos,
            "minimo_requerido": MIN_POS_FOLDS,
            "mediana_d": None if med_d is None else round(med_d, 2),
            "binomial_p": round(p_binom, 4),
            "passed": bool(n_valid >= MIN_POS_FOLDS and pos >= MIN_POS_FOLDS
                           and med_d is not None and med_d > 0 and p_binom < ALPHA),
        },
        "cola": {
            "peor_ventana_51": worst_level,
            "umbral": GATE_WORST,
            "passed": bool(worst_level is not None and worst_level >= GATE_WORST),
        },
        "estabilidad": {
            "cluster_modal": modal[0],
            "folds_cluster_modal": modal[1],
            "total_folds": len(results),
            "passed": bool(stability >= MIN_POS_FOLDS / 9.0),
        },
        "multiples_pruebas": {
            "dsr": dsr,
            "bootstrap": boot,
            "passed": bool((dsr.get("N54") or 0) >= 0.95
                           and boot.get("p") is not None and boot["p"] < 0.05),
        },
        "holdout": ho,
    }
    gates["passed"] = bool(gates["retorno"]["passed"] and gates["cola"]["passed"]
                           and gates["estabilidad"]["passed"]
                           and gates["multiples_pruebas"]["passed"]
                           and ho and ho["worst_block_pct"] is not None
                           and ho["worst_block_pct"] >= GATE_WORST)

    out = {
        "status": "improved" if gates["passed"] else "no_improvement",
        "engine": "walk_forward_51",
        "design": "walk-forward-51-design.md v4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "data_end": str(daily["SPY"].index.max().date()),
        "data_hash": _data_hash(daily),
        "cost_bps": COST_BPS,
        "cluster_cap": cap,
        "selection_floor": args.selection_floor,
        "universe_51": sorted(daily),
        "universe_12": CORE,
        "missing_symbols": missing,
        "n_combos": len(combos),
        "n_folds": len(results),
        "folds": results,
        "gates": gates,
        "params_12": results[-1]["combo_12"] if results else None,
        "params_51": results[-1]["combo_51"] if results else None,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
    print(f"\nguardado: {args.out} (status={out['status']})")
    print(f"D: mediana {gates['retorno']['mediana_d']}% | positivos {pos}/{n_valid} | p={gates['retorno']['binomial_p']}")
    print(f"cola 51: peor {worst_level}% | estabilidad {modal[1]}/{len(results)} | DSR {dsr.get('N54')}")
    print(f"bootstrap p={boot.get('p')} | holdout {ho and ho.get('total_pct')}%")
    return 0 if gates["passed"] else 1


def _data_hash(daily):
    import hashlib
    h = hashlib.sha256()
    for sym in sorted(daily):
        h.update(sym.encode())
        h.update(daily[sym]["close"].values.tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    raise SystemExit(main())
