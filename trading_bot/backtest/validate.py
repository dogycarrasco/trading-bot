"""
Validador walk-forward honesto (reemplaza la logica de grid_search_optimize).

Cambios respecto de la version anterior:
- Ventanas no solapadas: step = TEST_BARS (6 meses), no start = test_end sin control.
- Seleccion anidada: los parametros se eligen en la PRIMERA mitad de ventanas y
  se reportan en la SEGUNDA, que no participo de la eleccion.
- Metrica: retorno TOTAL de la ventana (no CAGR anualizado de 6 meses, que
  convertia ruido en "Calmar 12").
- Costos: se descuentan sobre el turnover real de cada rebalanceo.
- Gate por regimen: exige al menos una ventana OOS en mercado bajista. Si no
  hay bear en la muestra -> insufficient_regime (no se promueve nada).
- etf_scores: se fuerza 0 en backtest. El cache de fundamentales es una foto
  actual (no point-in-time); su tilt es look-ahead aunque hoy sea inerte.
"""
import hashlib
import itertools
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backtest.run_v8_hedge_fund import (
    UNIVERSE_V8,
    compute_multi_lookback_momentum,
    load_macro_features,
    load_tv_data,
    select_v8,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
HIST_DIR = os.path.join(ROOT, "data", "hist")

TRAIN_BARS = 24
TEST_BARS = 6
HOLDOUT_FRAC = 0.20
COST_BPS = 10.0          # costo por unidad de turnover (10 bps = 0.10%)
MIN_WINDOWS = 4
MIN_MEDIAN_RET = 0.0
MIN_WORST_RET = -0.05
BEAR_MIN_RET = -0.10
BEAR_MIN_DD = -0.15

GRID = {
    "top_n_base": [2, 3, 4],
    "max_crypto_weight": [0.2, 0.3, 0.4],
    "max_single_asset": [0.3, 0.4, 0.5],
    "bubble_penalty": [0.3, 0.5, 0.7],
}


def _read_hist(sym):
    path = os.path.join(HIST_DIR, f"{sym}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if "close" not in df.columns:
        return None
    return df.dropna(subset=["close"])


def load_all_data():
    """Cierra mensual. Prefiere data/hist (10y); cae a tv_cache (5y)."""
    closes = {}
    source = "hist"
    for sym, exch, _ in UNIVERSE_V8:
        df = _read_hist(sym)
        if df is None:
            source = "mixed"
            df = load_tv_data(sym, exch)
        if df is not None and len(df) > 100:
            closes[sym] = df["close"]
    daily = pd.DataFrame(closes).dropna(how="all").sort_index()
    monthly = daily.resample("ME").last()
    print(f"  [{source}] {len(daily)} dias -> {len(monthly)} meses x {monthly.shape[1]} simbolos")
    return monthly


def momentum_from_hist():
    """Tabla de momentum sobre la misma fuente de 10y que los precios.

    build_momentum_table() lee tv_cache (5y): mezclarlo con closes de 10y
    deja 4 anios de pesos en cero y el backtest miente.
    """
    data = {}
    for sym, exch, _ in UNIVERSE_V8:
        df = _read_hist(sym)
        if df is None:
            df = load_tv_data(sym, exch)
        if df is None or df.empty:
            continue
        mom = compute_multi_lookback_momentum(df)
        if len(mom.dropna()) == 0:
            continue
        if getattr(mom.index, "tz", None) is not None:
            mom.index = mom.index.tz_convert(None)
        data[sym] = mom
    return pd.DataFrame(data)


def macro_from_hist():
    """VIX de 10y; fear_greed solo existe desde el cache actual (NaN antes)."""
    base = load_macro_features()
    vix = _read_hist("VIX")
    if vix is None:
        return base
    out = pd.DataFrame({"vix": vix["close"].resample("ME").last()})
    if base is not None and "fear_greed" in getattr(base, "columns", []):
        out["fear_greed"] = base["fear_greed"].reindex(out.index)
    return out


def data_hash(closes):
    return hashlib.sha256(
        pd.util.hash_pandas_object(closes, index=True).values.tobytes()
    ).hexdigest()[:16]


def portfolio_returns(weights_df, rets, closes, cost_bps=COST_BPS):
    """Retornos netos por mes, con costo sobre turnover."""
    cols = weights_df.columns.intersection(rets.columns)
    if len(cols) == 0:
        return None
    w = weights_df[cols].reindex(closes.index).fillna(0)
    r = rets[cols].reindex(closes.index).fillna(0)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    gross = (w.shift(1).fillna(0) * r).sum(axis=1).fillna(0)
    net = gross - turnover * (cost_bps / 10000.0)
    return {"net": net, "gross": gross, "turnover": turnover, "weights": w}


def build_windows(n_months):
    holdout_start = int(n_months * (1 - HOLDOUT_FRAC))
    wins, start = [], 0
    while start + TRAIN_BARS + TEST_BARS <= holdout_start:
        wins.append((start + TRAIN_BARS, min(start + TRAIN_BARS + TEST_BARS, holdout_start)))
        start += TEST_BARS
    return wins


def _spy_regime(spy_daily, when):
    """Clasifica el regimen al INICIO de la ventana, con datos previos."""
    if spy_daily is None or spy_daily.empty:
        return "unknown"
    sub = spy_daily.loc[:when]
    if len(sub) < 200:
        return "unknown"
    ma200 = sub.rolling(200).mean().iloc[-1]
    px = sub.iloc[-1]
    peak = sub.loc[sub.index >= when - pd.Timedelta(days=365)].max()
    dd = px / peak - 1 if peak > 0 else 0.0
    ret6 = px / sub.iloc[-126] - 1 if len(sub) >= 126 else 0.0
    if px < ma200 and dd <= -0.10:
        return "bear"
    if dd <= -0.05 or ret6 < -0.05:
        return "high_vol"
    return "bull"


def window_metrics(net, gross, weights, idx_start, idx_end, spy_daily):
    win_net = net.iloc[idx_start:idx_end]
    win_gross = gross.iloc[idx_start:idx_end]
    if len(win_net) < 4:
        return None
    eq = (1 + win_net).cumprod()
    dd = float(((eq - eq.cummax()) / eq.cummax()).min() * 100)
    when = net.index[idx_start]
    return {
        "from": str(win_net.index[0])[:7],
        "to": str(win_net.index[-1])[:7],
        "net_total_pct": round(float((1 + win_net).prod() - 1) * 100, 2),
        "gross_total_pct": round(float((1 + win_gross).prod() - 1) * 100, 2),
        "max_dd_pct": round(dd, 2),
        "turnover": round(float(weights.iloc[idx_start:idx_end].diff().abs().sum().sum()), 2),
        "regime": _spy_regime(spy_daily, when),
    }


def summarize(windows):
    if not windows:
        return {"n": 0}
    rets = [w["net_total_pct"] for w in windows]
    return {
        "n": len(windows),
        "median_pct": round(float(np.median(rets)), 2),
        "worst_pct": round(float(min(rets)), 2),
        "best_pct": round(float(max(rets)), 2),
        "neg": int(sum(r < 0 for r in rets)),
        "worst_dd_pct": round(float(min(w["max_dd_pct"] for w in windows)), 2),
        "by_regime": {
            reg: round(float(np.mean([w["net_total_pct"] for w in windows if w["regime"] == reg])), 2)
            for reg in sorted({w["regime"] for w in windows})
        },
    }


def gate(report, bear_windows):
    # DEPRECADO: este validador (select_v8) ya no es productor de
    # optimized_config.json. El gate canonico es backtest.gate (puerta relativa
    # al baseline). Mantener solo por compatibilidad; no alinear umbrales aqui.
    if report.get("n", 0) < MIN_WINDOWS:
        return "insufficient_windows"
    if report["median_pct"] <= MIN_MEDIAN_RET * 100:
        return "no_improvement"
    if report["worst_pct"] < MIN_WORST_RET * 100:
        return "no_improvement"
    ok_bear = [w for w in bear_windows
               if w["net_total_pct"] >= BEAR_MIN_RET * 100 and w["max_dd_pct"] >= BEAR_MIN_DD * 100]
    if not bear_windows:
        return "insufficient_regime"
    if not ok_bear:
        return "no_improvement"
    return "improved"


def run_validation(verbose=True):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 64)
    print(f"Validador walk-forward: train {TRAIN_BARS}m / test {TEST_BARS}m / holdout {HOLDOUT_FRAC:.0%}")
    print("=" * 64)

    closes = load_all_data()
    if len(closes) < TRAIN_BARS + TEST_BARS:
        return _write({"status": "insufficient_data", "months": len(closes)})

    features = macro_from_hist()
    mom_df = momentum_from_hist()
    if mom_df is None or mom_df.empty:
        return _write({"status": "no_momentum"})

    rets = closes.pct_change().fillna(0)
    spy_daily = _read_hist("SPY")
    spy_daily = spy_daily["close"] if spy_daily is not None else None

    # Guard: el cache de fundamentales es una foto actual (no point-in-time).
    # select_v8 hace etf_scores.get(asset, 0), asi que un dict vacio lo anula
    # sin salir a yfinance ni depender de un cache envenenado.
    etf_scores = {}

    wins = build_windows(len(closes))
    print(f"  ventanas: {len(wins)} ({wins[0][0]}..{wins[-1][1]})")
    if len(wins) < MIN_WINDOWS:
        return _write({"status": "insufficient_windows", "n": len(wins), "months": len(closes)})

    k = len(wins) // 2
    train_wins, test_wins = wins[:k], wins[k:]

    keys = list(GRID.keys())
    combos = list(itertools.product(*[GRID[x] for x in keys]))
    print(f"  configs: {len(combos)} | seleccion en {len(train_wins)} ventanas, reporte en {len(test_wins)}")

    trials, weight_hashes = [], set()
    for combo in combos:
        params = dict(zip(keys, combo))
        try:
            res = select_v8(mom_df=mom_df, features=features, etf_scores=etf_scores, **params)
            wdf = res[0] if isinstance(res, tuple) else res
            if wdf is None or wdf.empty:
                continue
            pr = portfolio_returns(wdf, rets, closes)
            if pr is None:
                continue
            weight_hashes.add(hashlib.sha256(wdf.round(4).values.tobytes()).hexdigest())

            train_metrics = [m for m in (window_metrics(pr["net"], pr["gross"], pr["weights"], a, b, spy_daily)
                                         for a, b in train_wins) if m]
            test_metrics = [m for m in (window_metrics(pr["net"], pr["gross"], pr["weights"], a, b, spy_daily)
                                        for a, b in test_wins) if m]
            trials.append({"params": params, "all_windows": train_metrics + test_metrics,
                           "train": summarize(train_metrics), "test": summarize(test_metrics)})
        except Exception as e:
            print(f"  [WARN] {params}: {e}")

    if not trials:
        return _write({"status": "all_failed"})

    # Seleccion anidada: criterio = mediana de retorno neto en train.
    best = max(trials, key=lambda t: (t["train"].get("median_pct", -999), t["train"].get("worst_pct", -999)))
    # Reporte: solo ventanas del segundo tramo.
    report = best["test"]
    # Cobertura de regimen solo cuenta ventanas OOS del GANADOR (antes usaba
    # test_metrics de la ultima combinacion del loop, no de best).
    best_test_win = best["all_windows"][k:]
    bear_windows = [w for w in best_test_win if w["regime"] == "bear"]
    status = gate(report, bear_windows)

    print(f"\n  Mejor en train: {best['params']}")
    print(f"  Train: mediana {best['train'].get('median_pct'):+.2f}% peor {best['train'].get('worst_pct'):+.2f}%")
    print(f"  Test : mediana {report.get('median_pct'):+.2f}% peor {report.get('worst_pct'):+.2f}% "
          f"dd {report.get('worst_dd_pct'):+.2f}% neg {report.get('neg')}/{report.get('n')}")
    print(f"  Regimenes en OOS: {report.get('by_regime')} | ventanas bear: {len(bear_windows)}")
    print(f"  Configs con pesos distintos: {len(weight_hashes)} de {len(combos)}")
    print(f"  GATE: {status}")

    output = {
        "status": status,
        "params": best["params"],
        "selection": best["train"],
        "report": report,
        "windows": best["all_windows"],
        "bear_windows": bear_windows,
        "n_trials": len(trials),
        "n_combos": len(combos),
        "distinct_weight_sets": len(weight_hashes),
        "months": len(closes),
        "data_hash": data_hash(closes),
        "cost_bps": COST_BPS,
        "grid": GRID,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return _write(output)


def _write(output):
    # Deprecado como productor de optimized_config.json: usa el motor viejo
    # (run_v8_hedge_fund), escribe sin generated_at/run, y sus params rompen
    # ab_rebound. Su salida va a un archivo propio y ningun consumidor la lee.
    path = os.path.join(RESULTS_DIR, "validate_v8_report.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  guardado: {path} (status={output.get('status')})")
    print("  [DEPRECADO] no escribe optimized_config.json; usa live_engine_backtest")
    return output


if __name__ == "__main__":
    run_validation()
