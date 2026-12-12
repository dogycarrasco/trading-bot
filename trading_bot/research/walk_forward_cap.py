"""Walk-forward A/B: cap 1 en clusters volatiles vs cap 2 (produccion).

Pre-registro (2026-12-11, Master Trader). Hipotesis unica: en el universo que
opera el bot (51 ETF), el dano viene de la concentracion en clusters volatiles
(metals -13pp), y el cap de 2 por cluster no protege porque dos posiciones en un
grupo correlacionado son una sola apuesta al doble. Cambiar el cap de 2 a 1 SOLO
en los clusters volatiles mejora el OOS, con todo lo demas congelado.

Criterio de "cluster volatil", fijado ANTES de mirar el resultado:
  - ATR% diario = ATR(14)/close, mediana por simbolo sobre la ventana del CV
    (2016-12-01 a 2024-11-30), solo train, sin holdout.
  - Volatilidad del cluster = mediana de sus simbolos.
  - Volatil = mediana del cluster >= 1.5x la mediana general de clusters.

Config fija de produccion en ambos lados (min_votes=2, pt=5, sl=5, hold=63,
trailing 10%/-5% fijo). Solo cambia el cap por cluster: base cap=2 en todos,
candidato cap=1 en volatiles y cap=2 en el resto.

- Mismos 9 folds, misma mascara de disponibilidad, mismo orden por fuerza de
  voto y mismas puertas congeladas que walk_forward_51 (adaptadas a un A/B).
- Metricas: D_i = OOS(cand) - OOS(base). Puertas: retorno 7/9, cola -5,
  bootstrap apareado p<0.05, holdout leido una vez.

Uso:
    python -m research.walk_forward_cap --folds 2      # humo
    python -m research.walk_forward_cap                # completo
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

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
    replay,
)
from features.universe import cluster_map, entries  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")

# Config de produccion fija (solo cambia el cap por cluster).
PROD = {"min_votes": 2, "pt_factor": 5.0, "sl_factor": 5.0, "max_hold_days": 63,
        "trailing_trigger": 0.10, "trailing_drop": -0.05}

GATE_WORST = -5.0
MIN_POS_FOLDS = 7
ALPHA = 0.10
VOLATILE_MULT = 1.5          # pre-registrado: >= 1.5x la mediana general


def symbol_atr_pct(df, start, end, period=14):
    """Mediana del ATR(14)/close diario en [start, end)."""
    sub = df.loc[(df.index >= start) & (df.index < end)]
    if len(sub) < 60:
        return None
    high, low, close = sub["high"], sub["low"], sub["close"]
    pc = close.shift(1)
    tr = pd.concat([(high - low), (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    return float((atr / close).median())


def compute_volatile_clusters(daily, cmap):
    """Cluster volatil = mediana ATR% >= 1.5x mediana general (solo CV)."""
    per_sym = {}
    for sym, df in daily.items():
        v = symbol_atr_pct(df, wf.CV_START, wf.HOLDOUT_START)
        if v is not None:
            per_sym[sym] = v
    cl_atr = {}
    for sym, v in per_sym.items():
        cl_atr.setdefault(cmap.get(sym, "other"), []).append(v)
    cl_med = {cl: float(np.median(vs)) for cl, vs in cl_atr.items() if vs}
    if not cl_med:
        return {}, cl_med, None, set()
    grand = float(np.median(list(cl_med.values())))
    volatile = {cl for cl, m in cl_med.items() if m >= VOLATILE_MULT * grand}
    return per_sym, cl_med, grand, volatile


def run_replay(sub, macro_votes, trend, setup, atr, params, start, end,
               entry_start, cap_map):
    """Replay causal recortado a [start, end) con cap por cluster."""
    sub2 = {}
    for sym, df in sub.items():
        d = df.loc[df.index < end]
        if len(d) > 60:
            sub2[sym] = d
    if "SPY" not in sub2:
        return pd.Series(dtype=float), []
    trades = []
    ret = replay(
        sub2, macro_votes, {s: trend[s] for s in sub2}, {s: setup[s] for s in sub2},
        {s: atr[s] for s in sub2}, params,
        entry_start=entry_start, cluster_map=CMAP, cluster_cap=2,
        cluster_cap_map=cap_map, rank_by_votes=True, trades=trades,
    )
    return ret.loc[(ret.index >= start) & (ret.index < end)], trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=9)
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "walk_forward_cap.json"))
    args = ap.parse_args()

    global CMAP
    CMAP = cluster_map()

    live = [e["symbol"] for e in entries()]
    daily = load_daily(live, prefer_cache=False)
    missing = sorted(set(live) - set(daily))
    macro = build_macro(daily)
    macro_votes = compute_macro_votes(macro, daily)
    trend, setup = compute_asset_votes(daily)
    atr = compute_atr_series(daily)

    per_sym, cl_med, grand, volatile = compute_volatile_clusters(daily, CMAP)
    cap_map = {cl: 1 for cl in volatile}

    folds = wf.build_folds(args.folds)
    if not folds:
        raise SystemExit("sin folds")

    live_ok = [s for s in live if s in daily]
    masks = []
    for f in folds:
        a51, d51 = wf.availability(daily, live_ok, f["test_start"])
        masks.append(tuple(sorted(a51)))

    print(f"universo {len(daily)} simbolos | {len(folds)} folds")
    print(f"ATR% mediana general: {grand:.3f} | umbral volatil {VOLATILE_MULT}x = {grand*VOLATILE_MULT:.3f}")
    for cl in sorted(cl_med, key=lambda c: -cl_med[c]):
        tag = " <- VOLATIL (cap 1)" if cl in volatile else ""
        print(f"  {cl:12s} ATR% {cl_med[cl]:.3f}{tag}")
    print(f"clusters volatiles: {sorted(volatile)}")

    results = []
    diff_series = []
    cand_series = []
    base_series = []
    for fold, mask in zip(folds, masks):
        sub51 = {s: daily[s] for s in mask}
        ts, te = fold["test_start"], fold["test_end"]
        warm = wf._add_months(ts, -wf.WARMUP_MONTHS)

        rb, tb = run_replay(sub51, macro_votes, trend, setup, atr, PROD, warm, te, entry_start=ts, cap_map=None)
        rc, tc = run_replay(sub51, macro_votes, trend, setup, atr, PROD, warm, te, entry_start=ts, cap_map=cap_map)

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

    ho = None
    if len(results) == 9:
        last51 = {s: daily[s] for s in masks[-1]}
        warm = wf._add_months(wf.HOLDOUT_START, -wf.WARMUP_MONTHS)
        rh_b, _ = run_replay(last51, macro_votes, trend, setup, atr, PROD,
                             warm, wf.HOLDOUT_END, entry_start=wf.HOLDOUT_START, cap_map=None)
        rh_c, _ = run_replay(last51, macro_votes, trend, setup, atr, PROD,
                             warm, wf.HOLDOUT_END, entry_start=wf.HOLDOUT_START, cap_map=cap_map)
        blocks_c = []
        b = wf.HOLDOUT_START
        while wf._add_months(b, 6) <= wf.HOLDOUT_END:
            blocks_c.append(wf.total_between(rh_c, b, wf._add_months(b, 6)))
            b = wf._add_months(b, 6)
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
        "engine": "walk_forward_cap",
        "intervention": "cap 1 en clusters volatiles (ATR% >= 1.5x mediana general)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "data_end": str(daily["SPY"].index.max().date()),
        "universe": sorted(daily),
        "missing_symbols": missing,
        "volatile_rule": {"mult": VOLATILE_MULT, "grand_atr_pct": grand,
                          "volatile_clusters": sorted(volatile)},
        "cluster_atr_pct": {cl: round(m, 4) for cl, m in sorted(cl_med.items(), key=lambda x: -x[1])},
        "n_folds": len(results),
        "prod": PROD,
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
