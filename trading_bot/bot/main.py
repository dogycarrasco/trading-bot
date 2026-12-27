"""
Orquestador live paper trading - Bot v38 PREDICTIVE.

Mejor version validada por grid search (17 iteraciones v13-v29):
  - CAGR +11.33% > SPY +8.58%
  - Win semanal 44.9% > SPY 14.6% (3x mejor)
  - Sharpe semanal 0.921
  - DSR > 0.95 (edge estadisticamente real)

Stack:
  Capa 1: MultiSignalEngine - 4 capas votando
    - RegimeSignal: VIX + F&G + EMA200 + yield + FedFunds + momentum
    - SentimentSignal: Fear & Greed
    - TrendSignal: cross-asset SPY+VIX+sectors
    - SetupSignal: find_setups + score
    Compra si >=2 de 4 capas votan +1

  Risk management:
    - Triple Barrier ATR-based (PT=5x ATR, SL=5x ATR, max hold 63d)
    - Bear regime filter: market_score < -20 = no abrir nuevas
    - Circuit breaker: DD > -15% reduce size al 50% x 30d
    - Trailing stop: ganancia +10% desde entry, drop -5% desde peak = salir

NO usa:
    - Meta-labeler (v16+ lo agregamos, reduce win sem sin mejorar CAGR)
    - Mean reversion paralela (v21+, agrega ruido)
    - Volatility targeting (v22+, colapsa CAGR)
    - SMA 10m filter (v24, demasiado crudo)

Estado persistente: results/live_state_v8.json (compatible con dashboard).
Log: results/live_log_v8.txt.
"""
import os
import sys
import time
import json
import yaml
import signal as sig_module
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from backtest.run_v8_hedge_fund import (
    load_tv_data, load_macro_features, compute_multi_lookback_momentum,
)

from features.config import MIN_VOTES_TO_BUY
from features.universe import (
    live_universe, cluster_of, constraints as universe_constraints, tradeable,
)

# Fallback si universe.yaml no se puede leer. La fuente real es universe.yaml.
_FALLBACK_UNIVERSE = [
    ('SPY','AMEX','S&P 500'),('QQQ','NASDAQ','Nasdaq 100'),
    ('XLK','AMEX','Technology'),('XLF','AMEX','Financials'),
    ('XLE','AMEX','Energy'),('XLV','AMEX','Healthcare'),
    ('XLY','AMEX','Consumer Disc.'),('XLP','AMEX','Consumer Staples'),
    ('XLI','AMEX','Industrials'),('XLU','AMEX','Utilities'),
    ('GLD','AMEX','Gold'),
]
from features.signal_engine import MultiSignalEngine
from features.entry_rank import rank_opportunities, rank_by_momentum
from features.sizing import margin_mult, position_size_pct
from features.triple_barrier import (
    atr_at_date, compute_barriers, evaluate_trade_outcome,
)
from features.options_hedge import compute_market_score, OptionsHedgeManager
from features.v34_extras import BoomCrashDetector, check_daily_weekly_alignment, ETF_DIVIDENDS
from features.v38_predictive import GMMCrisis, PCAFactor, rsi_ema_vwap_filter, ewma_vol_at_date
try:
    from features.finbert_sentiment import FinBERTSentiment, fetch_rss_headlines, filter_headlines_by_asset
    HAS_FINBERT = True
except ImportError:
    HAS_FINBERT = False


class TradingBotV15:
    """Bot v15 multi-signal para paper trading live."""

    # Parametros (mismos del backtest v15)
    MAX_POSITIONS = 5
    BASE_POSITION_SIZE = 0.33
    MIN_TRADE_USD = 10
    LAMBDA_BLEND = 0.2
    MICRO_TRADE_EPS = 0.01
    TRADE_FEE_RATE = 0.001
    RISK_VETO_DD = -0.20
    TARGET_VOL = 0.20  # vol target 20% anualizado
    VOL_SPAN = 63  # EWMA window
    LEVERAGE_CAP = 3.0  # max leverage 3x
    VOL_INERTIA = 0.9  # 90% previo + 10% actual (suavizar)  # ignorar cambios < 1%  # gautierpetit: 20% cambio por ciclo
    COOLDOWN_DAYS = 5
    PT_FACTOR = 5.0
    SL_FACTOR = 5.0
    MAX_HOLD_DAYS = 63
    MIN_VOTES = MIN_VOTES_TO_BUY  # veto macro: 3 votos (antes 2). Una sola fuente: features/config.py
    CIRCUIT_BREAKER_DD = -0.10
    CIRCUIT_BREAKER_DAYS = 30
    CIRCUIT_BREAKER_SIZE_MULT = 0.5
    BEAR_REGIME_THRESHOLD = -20
    TRAILING_TRIGGER = 0.10
    TRAILING_DROP = -0.05
    # Paso 2 (rotacion mensual por momentum): al activarlo, las entradas BUY se
    # ordenan por momentum combinado 3/6/12m (top-N) en vez de por votos.
    # Default OFF: se enciende solo tras validar OOS en el harness v8.
    RANK_BY_MOMENTUM = False

    def __init__(self, config_path=None):
        if config_path is None:
            config_path = os.path.join(ROOT, "config.yaml")
        if os.path.exists(config_path):
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}

        # Fix 4+5: leer params de riesgo desde config.yaml (antes hardcoded)
        risk_cfg = (self.config or {}).get("risk", {}) or {}
        self.SL_FACTOR = float(risk_cfg.get("sl_factor", 5.0))
        self.PT_FACTOR = float(risk_cfg.get("pt_factor", 5.0))
        self.CIRCUIT_BREAKER_DD = float(risk_cfg.get("circuit_breaker_dd", -0.10))
        self.CIRCUIT_BREAKER_DAYS = int(risk_cfg.get("circuit_breaker_days", 30))
        self.CIRCUIT_BREAKER_SIZE_MULT = float(risk_cfg.get("circuit_breaker_size_mult", 0.5))
        self.running = False
        self.log_path = os.path.join(ROOT, "results", "live_log_v8.txt")
        self.state_path = os.path.join(ROOT, "results", "live_state_v8.json")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        # Puente cero: solo se aplica una config que paso el gate y quedo
        # escrita por backtest/promote.py. Si falta o no esta validada, se usa
        # config.yaml tal cual. Nunca se lee el output crudo del optimizador.
        self.live_config = {}
        live_path = os.path.join(ROOT, "results", "live_config.json")
        if os.path.exists(live_path):
            try:
                with open(live_path) as f:
                    live = json.load(f)
                if live.get("status") == "validated" and isinstance(live.get("params"), dict):
                    self.live_config = live
                    self.log(f"live_config aplicado: {live['params']} ({live.get('applied_at', 'sin fecha')})")
                else:
                    self.log(f"WARN live_config ignorado: status={live.get('status')}")
            except Exception as e:
                self.log(f"WARN live_config ilegible: {e}")
        for key, attr, cast in (
            ("min_votes", "MIN_VOTES", int),
            ("sl_factor", "SL_FACTOR", float),
            ("pt_factor", "PT_FACTOR", float),
            ("max_hold_days", "MAX_HOLD_DAYS", int),
            ("trailing_trigger", "TRAILING_TRIGGER", float),
            ("trailing_drop", "TRAILING_DROP", float),
            ("circuit_breaker_dd", "CIRCUIT_BREAKER_DD", float),
            ("circuit_breaker_days", "CIRCUIT_BREAKER_DAYS", int),
            ("circuit_breaker_size_mult", "CIRCUIT_BREAKER_SIZE_MULT", float),
        ):
            if key in (self.live_config.get("params") or {}):
                setattr(self, attr, cast(self.live_config["params"][key]))

        self.state = self._load_state()
        self.state.setdefault("version", "v38_predictive")
        self.state.setdefault("positions", {})
        self.state.setdefault("cash", 500.0)
        self.state.setdefault("history", [])
        self.state.setdefault("daily_snapshots", [])
        self.state.setdefault("cooldowns", {})
        self.state.setdefault("peak_equity", self.state.get("total_value", 500.0))
        self.state.setdefault("circuit_breaker_until", None)
        self.state.setdefault("weekly_stats", [])

        self.engine = MultiSignalEngine(min_votes_to_buy=self.MIN_VOTES)
        # Universo: universe.yaml es la fuente unica. Si falta, 12 ETFs core.
        self.universe = live_universe() or _FALLBACK_UNIVERSE
        self.universe_constraints = universe_constraints()
        self.cluster_cap = int(self.universe_constraints.get("max_positions_per_cluster", 2))
        self.boom_detector = BoomCrashDetector()
        self.gmm_crisis = GMMCrisis()
        self.pca_factor = PCAFactor()
        self.monthly_size_mult = self.state.get('monthly_size_mult', 1.0)
        # FIX: vol targeting nunca corria (prev_vol_scaling no existia -> AttributeError silencioso)
        self.vol_scaling = float(self.state.get("vol_scaling", 1.0))
        self.prev_vol_scaling = float(self.state.get("prev_vol_scaling", self.vol_scaling))
        self.last_month_check = None
        self.weekly_size_mult = 1.0
        self.finbert = None
        if HAS_FINBERT:
            try:
                self.finbert = FinBERTSentiment()
            except Exception:
                self.finbert = None
        self.hedge_manager = OptionsHedgeManager()
        self.news_headlines = []
        self.news_last_fetch = None
        self.news_cache_path = os.path.join(ROOT, "data", "external", "news_headlines.json")
        # Cargar headlines pre-cacheados si existen
        if os.path.exists(self.news_cache_path):
            try:
                with open(self.news_cache_path) as f:
                    self.news_headlines = json.load(f)
                self.log(f"finBERT: {len(self.news_headlines)} headlines pre-cacheados cargados")
            except Exception:
                self.news_headlines = []
        self.weekly_returns_history = []
        self.dividends_collected = self.state.get('dividends_collected', 0.0)
        self.macro_features = None

    # ---------- logging ----------
    def log(self, msg):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts}] {msg}"
        print(line)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    # ---------- estado ----------
    def _load_state(self):
        if os.path.exists(self.state_path):
            try:
                with open(self.state_path) as f:
                    return json.load(f)
            except Exception as e:
                # Nunca arrancar de cero por un JSON corrupto: eso borra el
                # historial. Intentar el backup y, si no hay, fallar en rojo.
                bak = self.state_path + ".bak"
                if os.path.exists(bak):
                    try:
                        with open(bak) as f:
                            st = json.load(f)
                        self.log(f"  WARN state corrupto ({type(e).__name__}: {e}); restaurado desde {bak}")
                        return st
                    except Exception as e2:
                        self.log(f"  ERROR backup tambien corrupto: {type(e2).__name__}: {e2}")
                raise RuntimeError(f"state corrupto y sin backup valido ({self.state_path}): {e}")
        return {"version": "v38_predictive",
                "positions": {}, "cash": 500.0,
                "history": [], "daily_snapshots": [],
                "cooldowns": [], "peak_equity": 500.0,
                "circuit_breaker_until": None,
                "weekly_stats": []}

    def _save_state(self):
        # Backup del ultimo estado valido antes de sobrescribir.
        bak = self.state_path + ".bak"
        if os.path.exists(self.state_path):
            try:
                with open(self.state_path) as f:
                    json.load(f)
                with open(self.state_path) as src, open(bak, "w") as dst:
                    dst.write(src.read())
            except Exception:
                pass
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2, default=str)
        os.replace(tmp, self.state_path)

    # ---------- conexion ----------
    def connect_brokers(self):
        self.log("Modo: PAPER TRADING SIMULADO (sin broker real)")
        self.log(f"Capital inicial: ${self.state.get('cash', 500.0):.2f}")
        self.log(f"Posiciones actuales: {len(self.state.get('positions', {}))}")
        self.log(f"Estrategia: 4 capas votando (Regime+Sentiment+Trend+Setup)")
        self.log(f"Compra si >= {self.MIN_VOTES} capas votan +1")

    # ---------- helpers ----------
    def _today(self):
        return datetime.now(timezone.utc).replace(tzinfo=None)

    @staticmethod
    def _align_ts(df, ts):
        """Alinea un timestamp con la zona horaria del indice de df.

        Alpaca devuelve indices tz-aware (UTC) y los CSV naive. Sin alinear,
        df.loc[:ts] lanza TypeError y el ciclo completo muere.
        """
        idx = df.index
        t = pd.Timestamp(ts)
        tz = getattr(idx, "tz", None)
        if tz is not None:
            return t.tz_localize("UTC").tz_convert(tz) if t.tzinfo is None else t.tz_convert(tz)
        return t.tz_localize(None) if t.tzinfo is not None else t

    def _asof(self, df, ts):
        """df hasta ts con zona horaria alineada; devuelve df si falla."""
        try:
            return df.loc[:self._align_ts(df, ts)]
        except Exception:
            return df

    def _data_as_of(self):
        """Fecha del ultimo dato de mercado usado (barra diaria de SPY)."""
        try:
            df = load_tv_data("SPY", "")
            if df is not None and not df.empty:
                idx = df.index
                if getattr(idx, "tz", None) is not None:
                    idx = idx.tz_convert(None)
                return pd.Timestamp(idx[-1]).date().isoformat()
        except Exception as e:
            self.log(f"  WARN data_as_of: {type(e).__name__}: {e}")
        return None

    def _cooldown_active(self, symbol):
        cd = self.state.get("cooldowns", {})
        until_iso = cd.get(symbol) if isinstance(cd, dict) else None
        if not until_iso:
            return False
        try:
            until = datetime.fromisoformat(until_iso.replace("Z", "+00:00"))
            return self._today() < until
        except Exception:
            return False

    def _set_cooldown(self, symbol):
        if "cooldowns" not in self.state:
            self.state["cooldowns"] = {}
        self.state["cooldowns"][symbol] = (self._today() +
                                          timedelta(days=self.COOLDOWN_DAYS)).isoformat()

    def _load_macro(self):
        if self.macro_features is None:
            try:
                self.macro_features = load_macro_features()
            except Exception as e:
                self.log(f"Error cargando macro features: {e}")

    def _get_market_score(self):
        self._load_macro()
        if self.macro_features is None or self.macro_features.empty:
            return 0
        ts = pd.Timestamp(self._today())
        if ts.tz is not None:
            ts = ts.tz_localize(None)
        try:
            m = self.macro_features.loc[:ts]
            if m.empty:
                return 0
            last_m = m.iloc[-1]
            vix = float(last_m.get("vix", 0)) if pd.notna(last_m.get("vix")) else None
            fed_funds = float(last_m.get("fed_funds", 0)) if pd.notna(last_m.get("fed_funds")) else None
            yield_spread = float(last_m.get("yield_spread", 0)) if pd.notna(last_m.get("yield_spread")) else None
            fear_greed = float(last_m.get("fear_greed", 50)) if pd.notna(last_m.get("fear_greed")) else None
        except Exception:
            return 0

        spy_df = load_tv_data("SPY", "")
        if spy_df is None or spy_df.empty or len(spy_df) < 200:
            return 0
        spy_close = spy_df["close"]
        ema200 = spy_close.ewm(span=200, adjust=False).mean().iloc[-1]
        spy_price = spy_close.iloc[-1]
        spy_above = spy_price > ema200
        mom_20d = (spy_price / spy_close.iloc[-21] - 1) * 100 if len(spy_close) > 21 else 0
        mom_50d = (spy_price / spy_close.iloc[-51] - 1) * 100 if len(spy_close) > 51 else 0
        yield_inverted = (yield_spread is not None and yield_spread < 0)
        score = compute_market_score(
            vix, fear_greed, spy_above, yield_inverted,
            fed_funds, mom_20d, mom_50d,
        )
        return score

    # ---------- ciclo pasos ----------

    def update_positions_prices(self):
        positions = self.state.get("positions", {})
        if not positions:
            return
        # Mapeo symbol -> exchange para leer el cache correcto
        exch_map = {sym: exch for sym, exch, _ in self.universe}
        for sym, pos in positions.items():
            exch = exch_map.get(sym, "")
            df = load_tv_data(sym, exch)
            if df.empty:
                # FIX: sin datos -> mantener ultimo precio conocido, no saltar
                pos["current_price"] = pos.get("current_price", pos.get("entry_price", 0))
                continue
            price = float(df["close"].iloc[-1])
            pos["current_price"] = price
            peak = pos.get("peak_price", pos.get("entry_price", price))
            if price > peak:
                pos["peak_price"] = price
            pos["value"] = pos.get("qty", 0) * price
            entry = pos.get("entry_price", price)
            pnl = (price - entry) * pos.get("qty", 0)
            pnl_pct = (price / entry - 1) * 100 if entry > 0 else 0
            self.log(f"  {sym}: ${price:.2f} x {pos.get('qty', 0):.6f} = ${pos['value']:.2f} "
                     f"(P&L ${pnl:+.2f}, {pnl_pct:+.2f}%)")

    def check_exits(self):
        """Verifica triple barrier + trailing stop."""
        positions = self.state.get("positions", {})
        if not positions:
            return
        today = self._today()
        today_ts = pd.Timestamp(today)
        # VIX para trailing adaptativo (ATR cuando VIX >= 25)
        vix_df = load_tv_data("VIX", "CBOE")
        vix_current = float(vix_df["close"].iloc[-1]) if not vix_df.empty else 20.0
        to_sell = []

        # SLEEVE Williams: salida por reglas propias
        for sym, pos in list(positions.items()):
            if pos.get("strategy") != "williams_sleeve":
                continue
            df_w = load_tv_data(sym, "")
            if df_w.empty:
                # FIX: sin datos → evaluar salida con último precio conocido
                px = pos.get("current_price", pos.get("entry_price", 0))
                prev_high = pos.get("prev_high", px)
                wr2 = -50  # neutral: no forzar salida por W%R sin datos
            else:
                sub_w = self._asof(df_w, today_ts)
                if len(sub_w) < 2:
                    continue
                prev_high = pos.get("prev_high", float(sub_w["high"].iloc[-2]))
                px = float(sub_w["close"].iloc[-1])
                hh = float(sub_w["high"].iloc[-2:].max())
                ll = float(sub_w["low"].iloc[-2:].min())
                wr2 = -100 * (hh - px) / (hh - ll) if (hh - ll) > 0 else -50
            if px > prev_high or wr2 > -30:
                proceeds = pos["qty"] * px * (1 - 0.001)
                self.state["cash"] += proceeds
                pnl = proceeds - pos["qty"] * pos["entry_price"]
                self.log(f"  SLEEVE SELL {sym} px={px:.2f} wr2={wr2:.0f} pnl={pnl:+.2f}")
                try:
                    self._record_trade_memory(sym, pos, px, "williams_exit", pnl)
                except Exception as e:
                    self.log(f"  WARN memoria sleeve {sym}: {type(e).__name__}: {e}")
                del positions[sym]

        for sym, pos in positions.items():
            if pos.get("strategy") == "williams_sleeve":
                continue
            df = load_tv_data(sym, "")
            if df.empty:
                # FIX: sin datos → evaluar trailing stop con último precio conocido
                px = pos.get("current_price", pos.get("entry_price", 0))
                peak = pos.get("peak_price", px)
                if peak > 0 and px < peak * 0.92:
                    reason = "TRAILING_NODATA"
                    exit_price = px
                    to_sell.append((sym, reason, exit_price))
                continue
            entry_date_str = pos.get("entry_date")
            try:
                entry_date = pd.Timestamp(datetime.fromisoformat(entry_date_str.replace("Z", "+00:00")))
            except Exception:
                continue

            barriers = pos.get("barriers", {})
            if not barriers:
                continue

            ts_aligned = self._align_ts(df, today_ts)
            outcome = evaluate_trade_outcome(
                df.loc[:ts_aligned], entry_date, pos["entry_price"], barriers,
                max_hold_days=self.MAX_HOLD_DAYS,
            )
            if outcome is None:
                continue

            price_today = float(df["close"].iloc[-1])
            entry = pos["entry_price"]

            reason = None
            exit_price = price_today

            if outcome["outcome"] == +1:
                reason = "TP"
                exit_price = barriers["tp_price"]
            elif outcome["outcome"] == -1:
                reason = "SL"
                exit_price = barriers["sl_price"]
            elif outcome["hold_days"] >= self.MAX_HOLD_DAYS:
                reason = "TIMEOUT"

            # Trailing stop (ATR-adaptive cuando VIX >= 25)
            peak_pos = pos.get("peak_price", entry)
            gain = (peak_pos / entry - 1) if entry > 0 else 0
            # La valoracion puede tener un precio mas fresco que la ultima barra
            # diaria. Usar el mas reciente y dejarlo en el log: antes la salida
            # se quedaba un dia atras y no avisaba.
            px_live = float(pos.get("current_price") or 0)
            px_check = px_live if px_live > 0 else price_today
            drop = (px_check / peak_pos - 1) if peak_pos > 0 else 0
            if gain >= self.TRAILING_TRIGGER:
                trail_drop = self.TRAILING_DROP
                if vix_current >= 25:
                    # Banda por ATR, pero nunca mas ancha que el trailing
                    # configurado: 2*ATR la aflojaba de 5% a ~7%.
                    try:
                        atr_val = atr_at_date(df, ts_aligned)
                        atr_pct = (atr_val / px_check) if atr_val and px_check > 0 else 0.03
                        trail_drop = max(trail_drop, -max(0.03, min(0.05, atr_pct * 2)))
                    except Exception:
                        trail_drop = self.TRAILING_DROP
                if drop <= trail_drop:
                    reason = "TRAILING"
                    exit_price = px_check
                    self.log(
                        f"  EXIT {sym}: TRAILING bar={df.index[-1].date()} "
                        f"px_bar={price_today:.2f} px_live={px_live:.2f} "
                        f"peak={peak_pos:.2f} drop={drop:.1%} umbral={trail_drop:.1%}"
                    )

            if reason:
                to_sell.append((sym, reason, exit_price))

        for sym, reason, exit_price in to_sell:
            pos = positions[sym]
            entry = pos["entry_price"]
            qty = pos["qty"]
            pnl = (exit_price - entry) * qty
            self.state["cash"] = self.state.get("cash", 0) + qty * exit_price
            self.log(f"  VENTA {sym}: {reason} @ ${exit_price:.2f} (entry ${entry:.2f}) "
                     f"P&L ${pnl:+.2f} -> cash ${self.state['cash']:.2f}")
            try:
                self._record_trade_memory(sym, pos, exit_price, reason, pnl)
            except Exception as _e:
                self.log(f"  MEMORIA warn: {_e}")

            if reason == "SL":
                self._set_cooldown(sym)
                self.log(f"  Cooldown {sym} activado {self.COOLDOWN_DAYS} dias")

            self.state["history"].append({
                "date": today.isoformat(),
                "action": "SELL",
                "symbol": sym, "price": exit_price, "qty": qty,
                "pnl": pnl, "reason": reason,
                "hold_days": outcome.get("hold_days", 0) if outcome else 0,
            })
            del positions[sym]

        if to_sell:
            self._save_state()

    def _record_trade_memory(self, sym, pos, exit_price, reason, pnl):
        """Trader-memory-core: diario persistente + signal post-mortem por capa."""
        mem_path = os.path.join(ROOT, "results", "trade_memory.json")
        mem = {}
        if os.path.exists(mem_path):
            try:
                mem = json.load(open(mem_path))
            except Exception:
                mem = {}
        trades = mem.setdefault("closed_trades", [])
        entry = pos.get("entry_price", exit_price) or exit_price
        votes = pos.get("votes", {})
        trades.append({
            "symbol": sym,
            "strategy": pos.get("strategy", "votes"),
            "entry_date": pos.get("entry_date", ""),
            "exit_date": self._today().isoformat(),
            "entry_price": entry,
            "exit_price": exit_price,
            "pnl": round(pnl, 4),
            "pnl_pct": round((exit_price / entry - 1) * 100, 2) if entry else 0,
            "exit_reason": reason,
            "votes_at_entry": votes,
            "votes_yes": sum(1 for v in votes.values() if v == 1),
        })
        if len(trades) > 500:
            mem["closed_trades"] = trades[-500:]
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]
        layers = ["regime", "sentiment", "trend", "setup"]
        layer_stats = {}
        for layer in layers:
            approved = [t for t in trades if t["votes_at_entry"].get(layer) == 1]
            wr = (sum(1 for t in approved if t["pnl"] > 0) / len(approved) * 100) if approved else None
            layer_stats[layer] = {
                "aprobo_en": len(approved),
                "win_rate_si_aprobo": round(wr, 1) if wr is not None else None,
            }
        mem["post_mortem"] = {
            "total_trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0,
            "layer_stats": layer_stats,
        }
        with open(mem_path, "w") as f:
            json.dump(mem, f, indent=2)
        pm = mem["post_mortem"]
        self.log(f"  MEMORIA: {pm['total_trades']} trades cerrados | win rate {pm['win_rate']:.0f}%")
        partes = []
        for layer in ("regime", "trend", "setup"):
            s = layer_stats[layer]
            if s["win_rate_si_aprobo"] is not None:
                partes.append(f"{layer} {s['win_rate_si_aprobo']:.0f}%")
        if partes:
            self.log(f"  POST-MORTEM (WR cuando la capa aprobo): {' | '.join(partes)}")

    def _entry_strength(self, df, ts, price):
        """Fuerza de la senal en unidades de ATR: (precio/MA50 - 1) / ATR%.

        Sirve para desempatar oportunidades con el mismo numero de votos. Antes
        el sort era estable y decidia el orden del universe.yaml, no la senal.
        """
        try:
            sub = df.loc[:ts]
            if len(sub) < 50:
                return 0.0
            ma50 = float(sub["close"].rolling(50).mean().iloc[-1])
            atr = float(atr_at_date(df, ts))
            if ma50 <= 0 or atr <= 0 or price <= 0:
                return 0.0
            return (price / ma50 - 1.0) / (atr / price)
        except Exception:
            return 0.0

    def scan_opportunities(self):
        if self.finbert is not None and len(self.news_headlines) == 0:
            try:
                self.news_headlines = fetch_rss_headlines(max_per_feed=10)
                self.news_last_fetch = self._today()
                self.log(f"finBERT: {len(self.news_headlines)} headlines RSS cargados")
            except Exception as e:
                self.log(f"  WARN RSS: {type(e).__name__}: {e} (sentiment sin noticias este ciclo)")
        if self.finbert is not None:
            today = self._today()
            if self.news_last_fetch is None or (today - self.news_last_fetch).total_seconds() > 86400:
                try:
                    self.news_headlines = fetch_rss_headlines(max_per_feed=10)
                    self.news_last_fetch = today
                except Exception:
                    self.news_headlines = []

        """Busca setups con multi-signal voting (4 capas)."""
        positions = self.state.get("positions", {})
        cash = self.state.get("cash", 0)
        if cash < self.MIN_TRADE_USD:
            self.log(f"  Cash ${cash:.2f} < min ${self.MIN_TRADE_USD}. No se compra.")
            return
        if len(positions) >= self.MAX_POSITIONS:
            self.log(f"  {len(positions)} posiciones = max {self.MAX_POSITIONS}. No se compra.")
            return

        # Bear regime filter (bypass high-conviction)
        market_score = self._get_market_score()
        bear_active = market_score < self.BEAR_REGIME_THRESHOLD
        if bear_active:
            self.log(f"  Bear regime (score {market_score:+.0f}). Solo high-conviction.")

        # Circuit breaker
        cb_until_iso = self.state.get("circuit_breaker_until")
        cb_active = False
        if cb_until_iso:
            try:
                cb_until = datetime.fromisoformat(cb_until_iso.replace("Z", "+00:00"))
                if self._today() < cb_until:
                    cb_active = True
                    self.log(f"  Circuit breaker ACTIVO (size al {self.CIRCUIT_BREAKER_SIZE_MULT*100:.0f}%)")
            except Exception as e:
                self.log(f"  WARN circuit_breaker_until ilegible ({cb_until_iso}): {e} -> se ignora, size 1.0x")
        size_mult = self.CIRCUIT_BREAKER_SIZE_MULT if cb_active else 1.0

        # Evaluar macro votes
        ts = pd.Timestamp(self._today())
        if ts.tz is not None:
            ts = ts.tz_localize(None)
        try:
            macro_votes = self.engine.evaluate_macro(ts)
            r = macro_votes['regime']
            s = macro_votes['sentiment']
            t = macro_votes['trend']
            self.log(f"  Macro votes: regime={r['vote']:+d} [{r.get('reason') or ''} as_of={r.get('as_of') or '-'}] "
                     f"sentiment={s['vote']:+d} [{s.get('reason') or ''} as_of={s.get('as_of') or '-'}] "
                     f"trend={t['vote']:+d} [{t.get('reason') or ''}]")
        except Exception as e:
            self.log(f"  Error macro votes: {e}")
            return

        opportunities = []
        n_skipped_cooldown = 0
        n_no_signal = 0
        n_watch = 0
        for sym, exch, _ in self.universe:
            if sym in positions:
                continue
            if self._cooldown_active(sym):
                n_skipped_cooldown += 1
                continue
            ok, why = tradeable(sym, exch, self.universe_constraints)
            if not ok:
                n_watch += 1
                self.log(f"    {sym}: observacion ({why})")
                continue
            df = load_tv_data(sym, exch)
            if df.empty or len(df) < 25:
                continue
            try:
                result = self.engine.evaluate_asset(ts, df, sym, macro_votes)
                self.log("    %s: %s votes=%s setup_score=%s" % (sym, result["decision"], result["votes"], result["details"].get("setup", {}).get("score", 0)))
            except Exception as e:
                continue
            if result["decision"] != "BUY":
                n_no_signal += 1
                continue
            sub = df.loc[:ts]
            if len(sub) < 25:
                continue
            price = float(sub["close"].iloc[-1])
            if price <= 0:
                continue

            rsi_size = rsi_ema_vwap_filter(df, ts)
            vol = ewma_vol_at_date(df, ts)
            if vol > 0.30: sl_f, pt_f = 7.0, 7.0
            elif vol < 0.15: sl_f, pt_f = 3.0, 3.0
            else: sl_f, pt_f = self.SL_FACTOR, self.PT_FACTOR
            if market_score < 0: sl_f = min(sl_f, 3.0)
            margin = margin_mult(result.get("total", 3))
            size_pct = position_size_pct(
                self.BASE_POSITION_SIZE,
                size_mult=size_mult,
                rsi_size=rsi_size,
                weekly_mult=self.weekly_size_mult,
                monthly_mult=self.monthly_size_mult,
                margin=margin,
                vol_scaling=getattr(self, "vol_scaling", 1.0),
            )
            if bear_active:
                if result["total"] >= 2:
                    size_pct *= 0.5
                else:
                    size_pct = 0
            # Paso 2: momentum combinado 3/6/12m (point-in-time), para el
            # ranking top-N. Solo se calcula si RANK_BY_MOMENTUM esta activo.
            mom = None
            if self.RANK_BY_MOMENTUM:
                try:
                    m_series = compute_multi_lookback_momentum(df)
                    m_series = m_series.dropna()
                    mom = float(m_series.iloc[-1]) if len(m_series) else None
                except Exception:
                    mom = None
            opportunities.append({
                "symbol": sym, "price": price,
                "size_pct": size_pct,
                "votes": result["votes"],
                "total": result["total"],
                "strength": self._entry_strength(df, ts, price),
                "momentum": mom,
                "tags": result["details"]["setup"].get("tags", []),
                "cluster": cluster_of(sym),
                # Antes sl_f/pt_f se calculaban por simbolo pero se usaban
                # despues del loop: todos heredaban los del ultimo escaneado.
                "sl_factor": sl_f, "pt_factor": pt_f,
            })

        self.log(f"  Oportunidades: {len(opportunities)} "
                 f"(skip cooldown {n_skipped_cooldown}, no signal {n_no_signal}, "
                 f"observacion {n_watch})")

        if not opportunities:
            self.log("  Sin oportunidades BUY")
            return

        # Ordenar por total votes (más votos = mejor)
        # SLEEVE Williams %R(2) sobre SPY con cash ocioso (validado 19.7 anos)
        if "SPY" not in positions and cash > 50:
            df_spy = load_tv_data("SPY", "")
            if not df_spy.empty and len(df_spy) >= 3:
                sub_spy = df_spy.loc[:ts] if ts in df_spy.index else df_spy
                if len(sub_spy) >= 3:
                    hh = float(sub_spy["high"].iloc[-2:].max())
                    ll = float(sub_spy["low"].iloc[-2:].min())
                    sc = float(sub_spy["close"].iloc[-1])
                    if hh > ll:
                        wr2 = -100 * (hh - sc) / (hh - ll)
                        if wr2 < -90:
                            amt = cash * 0.5
                            qty = amt * (1 - 0.001) / sc
                            self.state["cash"] -= amt
                            positions["SPY"] = {
                                "qty": qty, "entry_price": sc, "current_price": sc,
                                "peak_price": sc, "value": amt,
                                "entry_date": self._today().isoformat(),
                                "strategy": "williams_sleeve",
                                "prev_high": float(sub_spy["high"].iloc[-2]),
                            }
                            self.log(f"  SLEEVE COMPRA SPY (Williams%R(2)={wr2:.0f}) @ ${sc:.2f} = ${amt:.2f}")

        # Paso 2: si esta activo, top-N por momentum combinado 3/6/12m.
        # Si no, el orden historico: votos primero, fuerza de senal de desempate.
        if self.RANK_BY_MOMENTUM:
            opportunities = rank_by_momentum(opportunities)
        else:
            opportunities = rank_opportunities(opportunities)
        slots = self.MAX_POSITIONS - len(positions)
        # Cap por cluster: 5 posiciones en semis/IA no son diversificacion.
        cluster_counts = {}
        for held in positions:
            c = positions[held].get("cluster") or cluster_of(held)
            cluster_counts[c] = cluster_counts.get(c, 0) + 1
        for opp in opportunities:
            if slots <= 0:
                break
            cl = opp["cluster"]
            if cluster_counts.get(cl, 0) >= self.cluster_cap:
                self.log(f"  SKIP {opp['symbol']}: cluster '{cl}' lleno "
                         f"({cluster_counts.get(cl, 0)}/{self.cluster_cap})")
                continue
            amount = min(self.state["cash"] * opp["size_pct"], self.state["cash"])
            if amount < self.MIN_TRADE_USD:
                break
            atr_val = atr_at_date(load_tv_data(opp["symbol"], ""),
                                   pd.Timestamp(self._today()))
            barriers = compute_barriers(
                opp["price"], atr_val,
                pt_factor=opp["pt_factor"], sl_factor=opp["sl_factor"],
                max_hold_days=self.MAX_HOLD_DAYS,
            )
            qty = amount / opp["price"]
            self.state["positions"][opp["symbol"]] = {
                "qty": qty,
                "entry_price": opp["price"],
                "current_price": opp["price"],
                "peak_price": opp["price"],
                "value": amount,
                "tags": opp["tags"],
                "entry_date": self._today().isoformat(),
                "barriers": barriers,
                "votes": opp["votes"],
                "total_votes": opp["total"],
                "cluster": cl,
            }
            self.state["cash"] -= amount
            cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
            slots -= 1
            self.log(f"  COMPRA {opp['symbol']}: votes {opp['total']:+d} "
                     f"tags {opp['tags']} @ ${opp['price']:.2f} "
                     f"qty {qty:.6f} = ${amount:.2f}")
            self.state["history"].append({
                "date": self._today().isoformat(),
                "action": "BUY",
                "symbol": opp["symbol"],
                "price": opp["price"], "qty": qty,
                "tags": opp["tags"], "total_votes": opp["total"],
                "size_pct": opp["size_pct"],
            })

        if opportunities:
            self._save_state()

    def update_circuit_breaker(self):
        """Verifica y activa circuit breaker si DD > -15%."""
        cash = self.state.get("cash", 0)
        total_value = cash + sum(p.get("value", 0) for p in self.state.get("positions", {}).values())
        peak = self.state.get("peak_equity", total_value)
        if total_value > peak:
            self.state["peak_equity"] = total_value
            peak = total_value
        dd = (total_value / peak - 1) if peak > 0 else 0

        cb_until_iso = self.state.get("circuit_breaker_until")
        cb_active = False
        if cb_until_iso:
            try:
                cb_until = datetime.fromisoformat(cb_until_iso.replace("Z", "+00:00"))
                if self._today() < cb_until:
                    cb_active = True
            except Exception as e:
                self.log(f"  WARN circuit_breaker_until ilegible ({cb_until_iso}): {e} -> se reevalua por drawdown")

        if dd <= self.CIRCUIT_BREAKER_DD and not cb_active:
            self.state["circuit_breaker_until"] = (self._today() +
                    timedelta(days=self.CIRCUIT_BREAKER_DAYS)).isoformat()
            self.log(f"  CIRCUIT BREAKER activado: DD {dd*100:+.2f}% <= {self.CIRCUIT_BREAKER_DD*100}%, "
                     f"size reducido al {self.CIRCUIT_BREAKER_SIZE_MULT*100:.0f}% por {self.CIRCUIT_BREAKER_DAYS} dias")
        elif cb_active and total_value >= peak * 0.98:
            self.state["circuit_breaker_until"] = None
        ms = self._get_market_score()
        # Hedge virtual DESACTIVADO: causaba inflacion del total ($1090 vs $500 real)

    def snapshot(self):
        """Guarda snapshot diario + reporta resultado semanal."""
        cash = self.state.get("cash", 0)
        total_value = cash + sum(p.get("value", 0) for p in self.state.get("positions", {}).values())
        # Hedge virtual desactivado — no se suma al total
        self.log(f"Total portfolio value: ${total_value:.2f} "
                 f"(cash ${cash:.2f}, invertido ${total_value - cash:.2f})")

        # --- Reporte semanal: "que gane esta semana" ---
        today = self._today()
        monday = today - timedelta(days=today.weekday())
        monday = monday.replace(hour=0, minute=0, second=0, microsecond=0)

        snaps = self.state.get("daily_snapshots", [])
        monday_value = None
        for s in reversed(snaps):
            try:
                snap_date = datetime.fromisoformat(s["date"].replace("Z", "+00:00"))
                if snap_date < monday:
                    monday_value = s.get("total_value", total_value)
                    break
            except Exception:
                continue
        if monday_value is None:
            monday_value = self.state.get("peak_equity", total_value)

        # Sanity check anti-corrupcion: total debe ser cash + posiciones reales
        real_total = cash + sum(p.get("value", 0) for p in self.state.get("positions", {}).values())
        if abs(total_value - real_total) > max(1.0, real_total * 0.01):
            self.log(f"  WARNING: total_value {total_value:.2f} != cash+posiciones {real_total:.2f}. Corrigiendo.")
            total_value = real_total
        week_pnl = total_value - monday_value
        week_pct = (total_value / monday_value - 1) * 100 if monday_value > 0 else 0
        week_sign = "+" if week_pnl >= 0 else ""
        self.log(f"  Esta semana (desde {monday.strftime('%Y-%m-%d')}): "
                 f"{week_sign}${week_pnl:.2f} ({week_sign}{week_pct:.2f}%)")
        if week_pnl >= 0:
            self.log(f"  >>> Semana POSITIVA")
        else:
            self.log(f"  >>> Semana NEGATIVA")

        # Stats semanales acumuladas
        if "weekly_stats" not in self.state:
            self.state["weekly_stats"] = []
        week_key = monday.strftime("%Y-%m-%d")
        existing = [w for w in self.state["weekly_stats"] if w.get("week") == week_key]
        if existing:
            existing[0]["current_value"] = total_value
            existing[0]["current_pnl"] = week_pnl
            existing[0]["current_pct"] = week_pct
        else:
            self.state["weekly_stats"].append({
                "week": week_key,
                "start_value": monday_value,
                "current_value": total_value,
                "current_pnl": week_pnl,
                "current_pct": week_pct,
            })
        if len(self.state["weekly_stats"]) > 52:
            self.state["weekly_stats"] = self.state["weekly_stats"][-52:]

        closed_weeks = [w for w in self.state["weekly_stats"]
                        if w.get("week") != week_key]
        if closed_weeks:
            pos_weeks = sum(1 for w in closed_weeks if w.get("current_pnl", 0) > 0)
            wr = pos_weeks / len(closed_weeks) * 100 if closed_weeks else 0
            self.log(f"  Historico semanal: {len(closed_weeks)} semanas cerradas, "
                     f"{pos_weeks} positivas ({wr:.0f}% win rate semanal)")

        snaps_hist = self.state.get("daily_snapshots", [])
        if len(snaps_hist) >= 5:
            week_ago = snaps_hist[-5].get("total_value", total_value)
            week_ret = (total_value / week_ago - 1) if week_ago > 0 else 0
            self.weekly_returns_history.append(week_ret)
            if len(self.weekly_returns_history) >= 2:
                recent = self.weekly_returns_history[-4:]
                avg = sum(recent) / len(recent)
                if avg > 0.01:
                    self.weekly_size_mult = min(1.3, self.weekly_size_mult + 0.05)
                elif avg < -0.01:
                    self.weekly_size_mult = max(0.7, self.weekly_size_mult - 0.05)
                if len(self.weekly_returns_history) >= 2:
                    last2 = self.weekly_returns_history[-2:]
                    if all(r < -0.01 for r in last2):
                        self.weekly_size_mult = 0.5
        self.log(f"  v34 weekly size: {self.weekly_size_mult:.2f}x | dividends: ${self.dividends_collected:.2f}")
        snap = {
            "date": today.isoformat(),
            "total_value": total_value,
            "cash": cash,
            "positions_count": len(self.state.get("positions", {})),
            "positions": {k: {"value": v.get("value", 0),
                              "pnl_pct": (v.get("current_price", 0) / v.get("entry_price", 1) - 1) * 100
                              if v.get("entry_price", 0) > 0 else 0}
                          for k, v in self.state.get("positions", {}).items()},
            "week_pnl": week_pnl,
            "week_pct": week_pct,
        }
        snaps = self.state.setdefault("daily_snapshots", [])
        snaps.append(snap)
        if len(snaps) > 90:
            self.state["daily_snapshots"] = snaps[-90:]
        self.state["total_value"] = total_value
        self.state["dividends_collected"] = self.dividends_collected
        self.state["monthly_size_mult"] = self.monthly_size_mult
        # v38: monthly compounding
        ts_now = pd.Timestamp(self._today())
        month_start = ts_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if self.last_month_check is not None and month_start > self.last_month_check:
            snaps = self.state.get("daily_snapshots", [])
            if len(snaps) >= 21:
                month_ago = snaps[-21].get("total_value", total_value)
                month_ret = (total_value / month_ago - 1) if month_ago > 0 else 0
                if month_ret > 0.02:
                    self.monthly_size_mult = min(1.5, self.monthly_size_mult + 0.10)
                elif month_ret < -0.05:
                    self.monthly_size_mult = max(0.7, self.monthly_size_mult - 0.10)
        elif self.last_month_check is None:
            self.last_month_check = month_start
        # Vol targeting con inertia (gautierpetit)
        try:
            snaps = self.state.get("daily_snapshots", [])
            if len(snaps) >= 30:
                import numpy as np
                vals = [s.get("total_value", 500) for s in snaps[-63:]]
                rets = [(vals[i]/vals[i-1]-1) for i in range(1, len(vals)) if vals[i-1] > 0]
                if rets:
                    rv = float(np.std(rets) * np.sqrt(252))
                    if rv > 0:
                        raw = min(self.TARGET_VOL / rv, self.LEVERAGE_CAP)
                        self.vol_scaling = self.VOL_INERTIA * self.prev_vol_scaling + (1-self.VOL_INERTIA) * raw
                        self.prev_vol_scaling = self.vol_scaling
                        self.log(f"  vol target: vol={rv*100:.1f}% scale={self.vol_scaling:.2f}x")
        except Exception as e:
            self.log(f"  WARN vol targeting: {type(e).__name__}: {e}")
        self.state["vol_scaling"] = self.vol_scaling
        self.state["prev_vol_scaling"] = self.prev_vol_scaling
        self.log(f"  v38 monthly size: {self.monthly_size_mult:.2f}x")
        self.state["last_update"] = today.isoformat()
        self.state["last_success"] = today.isoformat()
        self.state["last_trigger"] = os.environ.get("GITHUB_EVENT_NAME", "manual")
        self.state["data_as_of"] = self._data_as_of()
        self.state["cycle_status"] = "ok"
        self.state.pop("last_error", None)
        self.state["current_week_pnl"] = week_pnl
        self.state["current_week_pct"] = week_pct
        self._save_state()

    # ---------- ciclo principal ----------
    def run_cycle(self):
        # Heartbeat: si el ciclo muere, queda 'running' y el siguiente
        # disparo (GitHub o respaldo) lo reintenta sin esperar otra hora.
        self.state["last_attempt"] = self._today().isoformat()
        self.state["cycle_status"] = "running"
        self._save_state()
        self.log("=" * 60)
        self.log("Ciclo bot v35 ADAPTIVE")
        self.log("=" * 60)
        self.log("Paso 1/5: Actualizar precios de posiciones")
        self.update_positions_prices()
        self.log("Paso 2/5: Verificar exits (triple barrier + trailing)")
        self.check_exits()
        self.log("Paso 3/5: Circuit breaker check")
        self.update_circuit_breaker()
        self.log("Paso 4/5: Escanear oportunidades (4 capas votando)")
        self.scan_opportunities()
        self.log("Paso 5/5: Snapshot + reporte semanal")
        self.snapshot()
        self.log("Ciclo completado")

    def run(self, interval_seconds=3600):
        self.running = True
        self.log(f"Bot v15 iniciado. Intervalo: {interval_seconds}s. Ctrl-C para parar.")
        self.log(f"Log: {self.log_path}")
        self.log(f"State: {self.state_path}")

        def handle_sig(signum, frame):
            self.log("Senal de parada recibida. Cerrando...")
            self.running = False
        sig_module.signal(sig_module.SIGINT, handle_sig)
        sig_module.signal(sig_module.SIGTERM, handle_sig)

        while self.running:
            try:
                self.run_cycle()
            except Exception as e:
                self.log(f"ERROR en ciclo: {e}")
                import traceback
                traceback.print_exc()
            slept = 0
            while slept < interval_seconds and self.running:
                time.sleep(min(5, interval_seconds - slept))
                slept += 5
        self.log("Bot detenido")

    def reset(self):
        self.log("RESET completo -> $500 cash, 0 posiciones, 0 cooldowns")
        self.state = {"version": "v38_predictive",
                      "positions": {}, "cash": 500.0,
                      "history": [], "daily_snapshots": [],
                      "cooldowns": [],
                      "peak_equity": 500.0,
                      "circuit_breaker_until": None,
                      "weekly_stats": [],
                      "total_value": 500.0,
                      "last_update": self._today().isoformat()}
        self._save_state()


if __name__ == "__main__":
    bot = TradingBotV15()
    bot.connect_brokers()
    if "--once" in sys.argv:
        try:
            bot.run_cycle()
        except Exception as e:
            bot.state["cycle_status"] = "error"
            bot.state["last_error"] = f"{type(e).__name__}: {e}"
            bot._save_state()
            raise
    elif "--scan" in sys.argv:
        bot.update_positions_prices()
        bot.scan_opportunities()
        bot.snapshot()
    elif "--reset" in sys.argv:
        bot.reset()
    elif "--sell-all" in sys.argv:
        bot.update_positions_prices()
        positions = bot.state.get("positions", {})
        for sym in list(positions.keys()):
            pos = positions[sym]
            price = pos.get("current_price", 0)
            qty = pos.get("qty", 0)
            entry = pos.get("entry_price", 0)
            pnl = (price - entry) * qty
            bot.state["cash"] += qty * price
            bot.log(f"SELL_ALL {sym} @ ${price:.2f} P&L ${pnl:+.2f}")
            bot.state["history"].append({
                "date": bot._today().isoformat(),
                "action": "SELL",
                "symbol": sym, "price": price, "qty": qty,
                "pnl": pnl, "reason": "MANUAL",
            })
            del positions[sym]
        bot._save_state()
        bot.snapshot()
    else:
        bot.run(interval_seconds=6 * 3600)
