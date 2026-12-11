"""Walk-forward A/B: veto macro (3 votos) + trailing 5% sin VIX vs produccion.

Pre-registro (2026-12-11, Master Trader). Hipotesis unica: en el universo que
de verdad opera el bot (los 51 ETF de universe.yaml), subir la regla de entrada
de min_votes=2 (produccion) a min_votes=3 (veto macro) mejora el OOS, con la
salida en trailing fijo de 5% sin ensancharlo por VIX (que es exactamente lo
que ya modela replay: trailing_trigger=0.10, trailing_drop=-0.05).

Los demas parametros quedan congelados en los valores por defecto del bot live
(pt=5, sl=5, hold=63). No hay grid ni seleccion: es un A/B de dos configs fijas.

- Mismos 9 folds que walk_forward_51 (CV 2016-12..2024-11, test 6m cada 6m).
- Misma mascara de disponibilidad (250 barras + ADV 20M) y mismo cap de 2 por
  cluster, mismo orden por fuerza de voto.
- Metricas y puertas congeladas, adaptadas a un A/B de una sola intervencion.

Puertas (congeladas del diseno v4, adaptadas a 2 configs):
  1. Retorno: D_i = OOS(cand) - OOS(base) > 0 en >= 7/9, mediana>0, p<0.10.
  2. Cola: peor ventana 6m del candidato >= -5.0.
  3. Multiples pruebas: bootstrap estacionario apareado p<0.05 sobre D diario;
     DSR con N=2 se reporta como formalidad (1 sola intervencion).
  4. Holdout: 2024-12..2026-11 leido una sola vez, positivo y peor bloque >= -5.

Uso:
    python -m research.walk_forward_veto --folds 2      # humo
    python -m research.walk_forward_veto                # completo
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import research.walk_forward_51 as wf  # noqa: E402  (harness folds/mascara/gates)

from backtest.live_engine_backtest import (  # noqa: E402
    _git_sha,
    build_macro,
    compute_asset_votes,
    compute_atr_series,
    compute_macro_votes,
    load_daily,
)
from features.universe import cluster_map, constraints, entries  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")

# Configs fijas (parametros del bot live; solo cambia min_votes).
BASE = {"min_votes": 2, "pt_factor": 5.0, "sl_factor": 5.0, "max_hold_days": 63,
        "trailing_trigger": 0.10, "trailing_drop": -0.05}
CAND = {"min_votes": 3, "pt_factor": 5.0, "sl_factor": 5.0, "max_hold_days": 63,
        "trailing_trigger": 0.10, "trailing_drop": -0.05}

GATE_WORST = -5.0
MIN_POS_FOLDS = 7
ALPHA = 0.10


def replay_oos(sub, macro_votes, trend, setup, atr, params, start, end, entry_start):
    trades = []
    ret = wf.run_replay(sub, macro_votes, trend, setup, atr, params,
                        start, end, entry_start=entry_start, trades=trades)
    return ret, trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=9)
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "walk_forward_veto.json"))
    args = ap.parse_args()

    # Mismo harness que walk_forward_51: clusters y cap de produccion.
    wf.CLUSTERS = cluster_map()
    cap = int(constraints().get("max_positions_per_cluster", wf.CLUSTER_CAP))

    live = [e["symbol"] for e in entries()]
    daily = load_daily(live, prefer_cache=False)
    missing = sorted(set(live) - set(daily))
    macro = build_macro(daily)
    macro_votes = compute_macro_votes(macro, daily)
    trend, setup = compute_asset_votes(daily)
    atr = compute_atr_series(daily)

    folds = wf.build_folds(args.folds)
    if not folds:
        raise SystemExit("sin folds")

    live_ok = [s for s in live if s in daily]
    masks = []
    for f in folds:
        a51, d51 = wf.availability(daily, live_ok, f["test_start"])
        masks.append(tuple(sorted(a51)))

    print(f"universo {len(daily)} simbolos | {len(folds)} folds | cluster cap {cap}")
    print(f"base  {BASE}")
    print(f"cand  {CAND}")

    results = []
    diff_series = []
    cand_series = []
    base_series = []
    for fold, mask in zip(folds, masks):
        sub51 = {s: daily[s] for s in mask}
        ts, te = fold["test_start"], fold["test_end"]
        warm = wf._add_months(ts, -wf.WARMUP_MONTHS)

        rb, tb = replay_oos(sub51, macro_votes, trend, setup, atr, BASE, warm, te, entry_start=ts)
        rc, tc = replay_oos(sub51, macro_votes, trend, setup, atr, CAND, warm, te, entry_start=ts)

        ob = wf.total_between(rb, ts, te)
        oc = wf.total_between(rc, ts, te)
        d = None if (oc is None or ob is None) else oc - ob

        results.append({
            "id": fold["id"], "test_start": str(ts.date()), "test_end": str(te.date()),
            "symbols": len(sub51),
            "oos_base": None if ob is None else round(ob, 2),
            "oos_cand": None if oc is None else round(oc, 2),
            "d": None if d is None else round(d, 2),
            "_d_raw": d,
            "entries_base": sum(1 for t in tb if t["action"] == "BUY"),
            "entries_cand": sum(1 for t in tc if t["action"] == "BUY"),
        })
        joined = pd.concat([rc.rename("c"), rb.rename("b")], axis=1).dropna()
        diff_series.extend((joined["c"] - joined["b"]).tolist())
        cand_series.extend(rc.tolist())
        base_series.extend(rb.tolist())

        with open(args.out + ".partial.json", "w", encoding="utf-8") as f:
            json.dump({"folds_done": len(results), "results": results},
                      f, indent=2, sort_keys=True, default=str)
        print(f"  fold {fold['id']} (n={len(sub51)}): base {results[-1]['oos_base']}% "
              f"cand {results[-1]['oos_cand']}% D {results[-1]['d']} | "
              f"entradas {results[-1]['entries_base']}->{results[-1]['entries_cand']}")

    # --- puertas -----------------------------------------------------------
    ds = [r["_d_raw"] for r in results if r["_d_raw"] is not None]
    pos = sum(1 for d in ds if d > 0)
    n_valid = len(ds)
    med_d = float(np.median(ds)) if ds else None
    p_binom = wf.binomial_p(pos, n_valid) if n_valid else 1.0

    levels = [r["oos_cand"] for r in results if r["oos_cand"] is not None]
    worst_level = min(levels) if levels else None

    boot = wf.stationary_bootstrap_p(diff_series, iters=2000)

    # DSR N=2 (formalidad: una sola intervencion pre-registrada).
    dsr = {}
    cb = pd.Series(diff_series)
    cc = pd.Series(cand_series)
    bl = pd.Series(base_series)
    if len(cb) >= 60:
        cand_sr = float(cc.mean() / (cc.std() or np.nan))
        base_sr = float(bl.mean() / (bl.std() or np.nan))
        sr_var = float(np.var([cand_sr, base_sr]))
        skew = float(cc.skew())
        kurt = float(cc.kurt() + 3.0)
        t_obs = len(cb)
        dsr["N2"] = wf.deflated_sharpe(cand_sr, sr_var, 2, t_obs, skew, kurt)
        dsr["_cand_sr_daily"] = cand_sr
        dsr["_base_sr_daily"] = base_sr
        dsr["_t_obs"] = t_obs

    # --- holdout (una sola lectura) ---------------------------------------
    ho = None
    if len(results) == 9:
        last_mask = masks[-1]
        last51 = {s: daily[s] for s in last_mask}
        warm = wf._add_months(wf.HOLDOUT_START, -wf.WARMUP_MONTHS)
        rh_b, _ = replay_oos(last51, macro_votes, trend, setup, atr, BASE,
                             warm, wf.HOLDOUT_END, entry_start=wf.HOLDOUT_START)
        rh_c, _ = replay_oos(last51, macro_votes, trend, setup, atr, CAND,
                             warm, wf.HOLDOUT_END, entry_start=wf.HOLDOUT_START)
        blocks_b, blocks_c = [], []
        b = wf.HOLDOUT_START
        while wf._add_months(b, 6) <= wf.HOLDOUT_END:
            blocks_b.append(wf.total_between(rh_b, b, wf._add_months(b, 6)))
            blocks_c.append(wf.total_between(rh_c, b, wf._add_months(b, 6)))
            b = wf._add_months(b, 6)
        vb = [x for x in blocks_b if x is not None]
        vc = [x for x in blocks_c if x is not None]
        ho = {
            "base_total_pct": round(wf.total_between(rh_b, wf.HOLDOUT_START, wf.HOLDOUT_END), 2),
            "cand_total_pct": round(wf.total_between(rh_c, wf.HOLDOUT_START, wf.HOLDOUT_END), 2),
            "cand_blocks_pct": [None if x is None else round(x, 2) for x in blocks_c],
            "cand_worst_block_pct": round(min(vc), 2) if vc else None,
        }

    gates = {
        "retorno": {
            "folds_validos": n_valid, "folds_positivos": pos,
            "minimo_requerido": MIN_POS_FOLDS,
            "mediana_d": None if med_d is None else round(med_d, 2),
            "binomial_p": round(p_binom, 4),
            "passed": bool(n_valid >= MIN_POS_FOLDS and pos >= MIN_POS_FOLDS
                           and med_d is not None and med_d > 0 and p_binom < ALPHA),
        },
        "cola": {
            "peor_ventana_cand": worst_level, "umbral": GATE_WORST,
            "passed": bool(worst_level is not None and worst_level >= GATE_WORST),
        },
        "multiples_pruebas": {
            "bootstrap": boot, "dsr": dsr,
            "passed": bool(boot.get("p") is not None and boot["p"] < 0.05),
        },
        "holdout": ho,
    }
    gates["passed"] = bool(gates["retorno"]["passed"] and gates["cola"]["passed"]
                           and gates["multiples_pruebas"]["passed"]
                           and ho and ho["cand_worst_block_pct"] is not None
                           and ho["cand_worst_block_pct"] >= GATE_WORST)

    out = {
        "status": "improved" if gates["passed"] else "no_improvement",
        "engine": "walk_forward_veto",
        "intervention": "min_votes 2->3 (veto macro), trailing 5% fijo sin VIX",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "data_end": str(daily["SPY"].index.max().date()),
        "universe": sorted(daily),
        "missing_symbols": missing,
        "n_folds": len(results),
        "base": BASE, "cand": CAND,
        "folds": results,
        "gates": gates,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
    print(f"\nguardado: {args.out} (status={out['status']})")
    print(f"D: mediana {gates['retorno']['mediana_d']}% | positivos {pos}/{n_valid} | p={p_binom:.4f}")
    print(f"cola cand: peor {worst_level}% | bootstrap p={boot.get('p')} | DSR N2={dsr.get('N2')}")
    print(f"holdout: base {ho and ho['base_total_pct']}% cand {ho and ho['cand_total_pct']}% "
          f"peor bloque {ho and ho['cand_worst_block_pct']}%")
    return 0 if gates["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
