"""
Local Web/Desktop GUI Control Center for the BTCC High-Leverage AI Trading Agent System.
Auto-runs multi-asset market scans, monitors open positions for Profit-Flatline Stalls,
displays live BUY/SELL/WATCH recommendations, and shows real-time component health diagnostics.
"""

from __future__ import annotations
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import webbrowser

from aiohttp import web

from config import AppConfig, DEFAULT_ASSETS, StrategyParams
from detector import ImpulseFlatlineDetector, ReversalSetupSignal
from execution_engine import OpenPosition
from krypton_engine import live_params_for
from main import BTCCTradingOrchestrator


def fmt_price(val: float) -> str:
    """Format prices cleanly without scientific notation or float rounding noise."""
    v = float(val or 0.0)
    av = abs(v)
    if av == 0:
        return "0"
    if av < 0.001:
        return f"{v:.8f}"
    if av < 1.0:
        return f"{v:.5f}".rstrip("0").rstrip(".")
    if av < 100.0:
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return f"{v:.2f}"


class DashboardController:
    def __init__(self, port: int = 8765):
        self.port = port
        self.runner_id: str = "local"
        self.config = AppConfig()
        self.orchestrator = BTCCTradingOrchestrator(self.config)
        self.timeframe: str = "4h"
        self.poll_interval_sec: int = 15
        self.auto_scan_enabled: bool = True
        self.is_scanning: bool = False
        self.last_scan_ts: Optional[str] = None
        self.last_scan_duration_ms: int = 0
        self.scan_count: int = 0

        self.asset_cards: Dict[str, Dict[str, Any]] = {}
        self.feed_health: Dict[str, Dict[str, Any]] = {}
        self.recent_alerts: List[Dict[str, Any]] = []
        self.backtest_jobs: Dict[str, Dict[str, Any]] = {}
        self.sentiment_alert_cooldowns: Dict[str, float] = {}
        self.pending_alert_slots: Dict[str, Dict[str, Any]] = {}
        self.alert_confidence_threshold: int = 80
        self.sizing_equity_usd: Optional[float] = None
        self.daily_digest_enabled: bool = os.getenv("DAILY_DIGEST_ENABLED", "true").lower() != "false"
        self.daily_digest_hour_utc: int = int(os.getenv("DAILY_DIGEST_HOUR_UTC", "13"))
        self.last_daily_digest_date: str = ""
        self._lock = threading.Lock()
        self._git_lock = threading.Lock()
        self._last_git_pull_ts: float = 0.0
        self._last_git_push_ts: float = 0.0
        self._repo_root = Path(__file__).resolve().parent
        self._alert_cache_file = self._repo_root / "state" / "cloud_alert_cache.json"
        self._load_alert_cache()

    def _clear_symbol_position_cooldowns(self, symbol: Optional[str] = None) -> None:
        """Clear stale position/exit alert cooldowns & pending slots when a symbol (or ALL) is manually closed."""
        if not symbol or symbol.upper() == "ALL":
            self.pending_alert_slots.clear()
            self.sentiment_alert_cooldowns = {
                k: v
                for k, v in self.sentiment_alert_cooldowns.items()
                if not k.startswith("exit_") and not k.endswith("_OPEN")
            }
            return
        sym = symbol.upper()
        self.pending_alert_slots.pop(sym, None)
        sl = sym.lower()
        self.sentiment_alert_cooldowns = {
            k: v
            for k, v in self.sentiment_alert_cooldowns.items()
            if not k.startswith(f"exit_{sym}_")
            and not k.startswith(f"exit_manual-{sl}-")
            and not k.startswith(f"exit_screenshot-{sl}-")
            and not (k.startswith(f"{sym}_") and k.endswith("_OPEN"))
        }

    def pull_remote_portfolio_if_newer(self, min_interval_sec: float = 45.0) -> bool:
        """
        Conflict-free state check against `origin/live-state` (falling back to `origin/main`)
        so Local & GitHub Cloud never split-brain without touching code files or triggering Pages builds.
        """
        now = time.time()
        if (now - self._last_git_pull_ts) < min_interval_sec:
            return False
        if not (self._repo_root / ".git").exists():
            return False
        if not self._git_lock.acquire(blocking=False):
            return False
        adopted = False
        try:
            import subprocess

            self._last_git_pull_ts = now
            state_ref = None
            for cand_branch in ("live-state", "main"):
                fetch_res = subprocess.run(
                    ["git", "fetch", "origin", cand_branch, "--depth=1"],
                    cwd=str(self._repo_root),
                    check=False,
                    capture_output=True,
                    timeout=6,
                )
                if fetch_res.returncode == 0:
                    chk = subprocess.run(
                        ["git", "rev-parse", "--verify", f"origin/{cand_branch}"],
                        cwd=str(self._repo_root),
                        check=False,
                        capture_output=True,
                        timeout=4,
                    )
                    if chk.returncode == 0:
                        state_ref = f"origin/{cand_branch}"
                        break
            if not state_ref:
                return False

            rem_port_res = subprocess.run(
                ["git", "show", f"{state_ref}:state/portfolio_state.json"],
                cwd=str(self._repo_root),
                check=False,
                capture_output=True,
                text=True,
                timeout=4,
            )
            if rem_port_res.returncode == 0 and rem_port_res.stdout:
                rem_port = json.loads(rem_port_res.stdout)
                rem_ver = float(rem_port.get("positions_version_ts", 0.0))
                self.orchestrator.execution._load_state()
                loc_ver = float(self.orchestrator.execution.positions_version_ts or 0.0)
                if rem_ver > loc_ver + 0.01:
                    self.orchestrator.execution.state_file.write_text(json.dumps(rem_port, indent=2))
                    self.orchestrator.execution._load_state()
                    adopted = True

            rem_cache_res = subprocess.run(
                ["git", "show", f"{state_ref}:state/cloud_alert_cache.json"],
                cwd=str(self._repo_root),
                check=False,
                capture_output=True,
                text=True,
                timeout=4,
            )
            if rem_cache_res.returncode == 0 and rem_cache_res.stdout:
                rem_cache = json.loads(rem_cache_res.stdout)
                rem_uid = int(rem_cache.get("last_update_id", 0))
                if rem_uid > self.orchestrator.telegram.last_update_id:
                    self.orchestrator.telegram.last_update_id = rem_uid
                for k, v in (rem_cache.get("cooldowns") or {}).items():
                    self.sentiment_alert_cooldowns[str(k)] = max(
                        float(v), float(self.sentiment_alert_cooldowns.get(str(k), 0.0))
                    )
                for bk in (rem_cache.get("alerted_bar_keys") or []):
                    self.orchestrator.alerted_bar_keys.add(str(bk))
                for ps_sym, ps_val in (rem_cache.get("pending_alert_slots") or {}).items():
                    if isinstance(ps_val, dict):
                        cur = self.pending_alert_slots.get(str(ps_sym))
                        if not cur or float(ps_val.get("ts", 0.0)) > float(cur.get("ts", 0.0)):
                            self.pending_alert_slots[str(ps_sym)] = ps_val
                if rem_cache.get("last_daily_digest_date"):
                    self.last_daily_digest_date = max(
                        self.last_daily_digest_date, str(rem_cache.get("last_daily_digest_date"))
                    )
                self._save_alert_cache()
        except Exception:
            pass
        finally:
            self._git_lock.release()
        return adopted

    def push_state_to_git_async(self, commit_msg: str = "chore(live-state): sync manual position update") -> None:
        """
        Immediately export `state.json` and push updated state ONLY to the `live-state` orphan branch
        in background — ZERO pushes to `main` and ZERO GitHub Pages builds!
        """
        self._last_git_push_ts = time.time()
        self._save_alert_cache()
        self.export_static_cloud_dashboard()
        if getattr(self, "runner_id", "local") == "cloud":
            return  # cloud_runner performs a single synchronous sync to `live-state`
        if not (self._repo_root / ".git").exists():
            return

        def _sync_worker() -> None:
            try:
                from cloud_runner import sync_state_to_git

                sync_state_to_git(self, commit_msg=commit_msg)
            except Exception:
                pass

        threading.Thread(target=_sync_worker, daemon=True).start()

    def _load_alert_cache(self) -> None:
        if self._alert_cache_file.exists():
            try:
                data = json.loads(self._alert_cache_file.read_text())
                self.sentiment_alert_cooldowns = {
                    str(k): float(v) for k, v in (data.get("cooldowns") or {}).items()
                }
                self.pending_alert_slots = {
                    str(k): dict(v) for k, v in (data.get("pending_alert_slots") or {}).items() if isinstance(v, dict)
                }
                self.orchestrator.alerted_bar_keys = set(data.get("alerted_bar_keys") or [])
                if data.get("last_update_id"):
                    self.orchestrator.telegram.last_update_id = int(data["last_update_id"])
                if data.get("alert_confidence_threshold"):
                    self.alert_confidence_threshold = max(30, min(99, int(data["alert_confidence_threshold"])))
                if data.get("compound_risk_pct") is not None:
                    self.config.risk.compound_risk_pct = max(0.5, min(5.0, float(data["compound_risk_pct"])))
                if data.get("sizing_equity_usd") is not None and float(data["sizing_equity_usd"]) > 0:
                    self.sizing_equity_usd = round(float(data["sizing_equity_usd"]), 2)
                if data.get("daily_digest_enabled") is not None:
                    self.daily_digest_enabled = bool(data["daily_digest_enabled"])
                if data.get("last_daily_digest_date"):
                    self.last_daily_digest_date = str(data["last_daily_digest_date"])
            except Exception:
                pass

    def get_sizing_equity_usd(self) -> float:
        """
        Live equity used for Dynamic Equity Compounding (2.0% of equity per 1R):
        Uses the user's explicit BTCC balance set via `/balance <usd>` (auto-compounded with closed PnL),
        falling back safely to `ACCOUNT_BALANCE_USD` ($100 default) rather than legacy $10,000 paper balances.
        """
        if self.sizing_equity_usd is not None and self.sizing_equity_usd > 0:
            return float(self.sizing_equity_usd)
        return float(getattr(self.config.risk, "total_account_balance_usd", 100.0))

    def _save_alert_cache(self) -> None:
        try:
            self._alert_cache_file.parent.mkdir(parents=True, exist_ok=True)
            self._alert_cache_file.write_text(
                json.dumps(
                    {
                        "cooldowns": self.sentiment_alert_cooldowns,
                        "pending_alert_slots": self.pending_alert_slots,
                        "alerted_bar_keys": sorted(list(self.orchestrator.alerted_bar_keys))[-200:],
                        "last_update_id": self.orchestrator.telegram.last_update_id,
                        "alert_confidence_threshold": self.alert_confidence_threshold,
                        "compound_risk_pct": round(float(getattr(self.config.risk, "compound_risk_pct", 2.0)), 2),
                        "sizing_equity_usd": self.sizing_equity_usd,
                        "daily_digest_enabled": bool(self.daily_digest_enabled),
                        "last_daily_digest_date": str(self.last_daily_digest_date or ""),
                    },
                    indent=2,
                )
            )
        except Exception:
            pass

    def get_system_diagnostics(self) -> Dict[str, Any]:
        """Return clear status of active Quantitative Engine, per-asset OOS validation, and live 24/7 feeds."""
        state_dir = Path(__file__).resolve().parent / "state"
        opt_profiles = {}
        expected_opt_engine = "KRYPTON_V3_TREND_BREAKOUT" if self.orchestrator.is_krypton else "CARBON_V2_PURGED_META"
        for sym in self.config.watchlist:
            prof = DEFAULT_ASSETS.get(sym)
            oos = self.orchestrator.bridge_for(sym).get_oos_asset_summary(sym, self.timeframe)
            opt_file = state_dir / f"optimized_{sym.lower()}_{self.timeframe}.json"
            used_custom = False
            if opt_file.exists() and not self.orchestrator.is_krypton:
                try:
                    data = json.loads(opt_file.read_text())
                    if data.get("engine") == expected_opt_engine:
                        bm = data.get("best_metrics", {})
                        opt_profiles[sym] = {
                            "optimized": True,
                            "validated_for_alerts": bool(getattr(prof, "validated_for_alerts", False)),
                            "profitable": float(bm.get("profit_factor", 0.0)) >= 1.0,
                            "win_rate_pct": bm.get("win_rate_pct", 0.0),
                            "profit_factor": bm.get("profit_factor", 0.0),
                            "total_net_pnl_usd": bm.get("total_net_pnl_usd", 0.0),
                            "total_trades": bm.get("total_trades", 0),
                            "profit_stall_exits": bm.get("profit_stall_exits_count", 0),
                        }
                        used_custom = True
                except Exception:
                    pass
            if not used_custom:
                is_val = bool(oos.get("validated", oos.get("scope") == "ASSET_OOS")) and bool(
                    getattr(prof, "validated_for_alerts", False)
                )
                pf_val = float(oos.get("profit_factor", 0.0))
                opt_profiles[sym] = {
                    "optimized": is_val,
                    "validated_for_alerts": is_val,
                    "scope": str(oos.get("scope", "UNVALIDATED")),
                    "profitable": is_val and (pf_val >= 1.0 or float(oos.get("portfolio_pf", 0.0)) >= 1.2),
                    "win_rate_pct": round(float(oos.get("win_rate_pct", 0.0)), 1),
                    "profit_factor": round(min(pf_val, 99.0), 2),
                    "total_net_pnl_usd": round(float(oos.get("total_net_pnl_usd", 0.0)), 2),
                    "total_trades": int(oos.get("total_trades", 0)),
                    "profit_stall_exits": 0,
                }

        gemini_ok = bool(self.config.gemini_api_key and self.config.gemini_api_key != "your_gemini_api_key_here")
        has_tg_token = bool(
            self.config.telegram_bot_token
            and self.config.telegram_bot_token != "your_telegram_bot_token_here"
        )
        telegram_ok = bool(has_tg_token and self.config.telegram_chat_id)
        btcc_api_ok = bool(self.config.btcc_api_key and self.config.btcc_api_secret)

        wl_set = set(self.config.watchlist)
        feeds_online = sum(1 for k, v in self.feed_health.items() if k in wl_set and v.get("ok") and v.get("reliable_24_7", True))
        feeds_fallback = sum(1 for k, v in self.feed_health.items() if k in wl_set and v.get("ok") and not v.get("reliable_24_7", True))
        feeds_total = len(self.config.watchlist)
        feed_status_str = (
            f"{feeds_online}/{feeds_total} VERIFIED 24/7 FEEDS"
            + (f" ({feeds_fallback} YAHOO FALLBACK — ALERTS MUTED)" if feeds_fallback else "")
        )

        return {
            "scanner_daemon": {
                "working": True,
                "status": "ACTIVE (AUTO-RUNNING)" if self.auto_scan_enabled else "PAUSED",
                "detail": f"Scans every {self.poll_interval_sec}s ({self.scan_count} scans completed, {self.last_scan_duration_ms}ms last pass)",
            },
            "market_data_feeds": {
                "working": feeds_online > 0,
                "status": feed_status_str,
                "detail": "24/7 Binance Perps / Binance Vision 12-Col / OKX Perps (Yahoo fallback suppressed for live alerts)",
                "per_symbol": self.feed_health,
            },
            "strategy_optimizers": {
                "working": True,
                "status": (
                    f"KRYPTON V5 DUAL-ENGINE + PYRAMID + METALS + EQUITIES ({self.timeframe.upper()})"
                    if self.orchestrator.is_krypton
                    else f"CARBON V2 PURGED META-ENSEMBLE ({self.timeframe.upper()})"
                ),
                "detail": (
                    "Krypton V5 (Donchian + V-Bottom Flip + CTA TSMOM + CVD + F&G>25 + +2R Pyramid + 2% Equity Compounding) + Metals (XAU/XAG) + Equities (GOOGL/NVDA/AAPL)"
                    if self.orchestrator.is_krypton
                    else "4H OOS Verified: +$247.26 Net PnL (PF 1.26 • Absorption Reversal PF 1.97) + Maker-Limit Routing"
                ),
                "profiles": opt_profiles,
            },
            "sentiment_agent": {
                "working": True,
                "mode": "GEMINI_LIVE_SEARCH" if gemini_ok else "TV_SOCIAL_STATISTICAL_ENGINE",
                "status": "ACTIVE TREND GATE: F&G + GEMINI + 50-POST z-TEST + L/S",
                "detail": (
                    "Actively gates breakouts: blocks crypto shorts in Extreme Fear (F&G<=25) & opposing news waves + Gemini live catalyst checks"
                ),
            },
            "telegram_alerts": {
                "working": telegram_ok,
                "status": (
                    "CONNECTED (@kaintraderbot)"
                    if telegram_ok
                    else (
                        "WAITING FOR FIRST MESSAGE (@kaintraderbot)"
                        if has_tg_token
                        else "NOT CONFIGURED (On-Screen GUI Alerts Active)"
                    )
                ),
                "detail": (
                    f"Sending phone alerts to chat {self.config.telegram_chat_id}"
                    if telegram_ok
                    else (
                        "Bot token saved! Open @kaintraderbot in Telegram and send 'hi' or '/start' — it will auto-pair within 5s!"
                        if has_tg_token
                        else "Optional: add TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID in .env for phone push alerts"
                    )
                ),
            },
            "btcc_execution": {
                "working": True,
                "status": "LIVE BTCC API" if (btcc_api_ok and self.config.live_trading_enabled) else "LOCAL PAPER & MANUAL TRACKER",
                "detail": (
                    "Connected to BTCC API"
                    if btcc_api_ok
                    else "Runs full local simulation & tracks manual BTCC trades without needing an exchange API key"
                ),
            },
        }

    def run_single_scan(self) -> None:
        if self.is_scanning:
            return
        self.is_scanning = True
        t0 = time.time()
        tf = self.timeframe
        self.config.strategy.timeframe = tf

        try:
            self.pull_remote_portfolio_if_newer(min_interval_sec=45.0)
            self.orchestrator.execution._load_state()
            kr_queue: List[Dict[str, Any]] = []  # Krypton ENTER NOW alerts, sent after the portfolio cap is applied
            scan_symbols = list(
                dict.fromkeys(list(self.config.watchlist) + list(self.orchestrator.execution.open_positions.keys()))
            )
            # Prune stale cards/health for removed unvalidated symbols once no longer open
            for stale_sym in list(self.asset_cards.keys()):
                if stale_sym not in scan_symbols:
                    self.asset_cards.pop(stale_sym, None)
            for stale_sym in list(self.feed_health.keys()):
                if stale_sym not in scan_symbols:
                    self.feed_health.pop(stale_sym, None)

            for symbol in scan_symbols:
                in_watchlist = symbol in self.config.watchlist
                f_t0 = time.time()
                sym_detector = self.orchestrator.get_detector_for_symbol(symbol, tf)
                params = sym_detector.params
                profile = DEFAULT_ASSETS.get(symbol)

                try:
                    df, btc_df = self.orchestrator.feed.fetch_enriched_ohlcv(
                        symbol=symbol, interval=tf, limit=self.orchestrator.scan_bars(tf)
                    )
                    latency_ms = int((time.time() - f_t0) * 1000)
                    actual_source = str(df.attrs.get("data_source", "Unknown Feed"))
                    reliable_24_7 = bool(df.attrs.get("is_reliable_24_7_feed", False))
                    self.feed_health[symbol] = {
                        "ok": True,
                        "reliable_24_7": reliable_24_7,
                        "has_true_orderflow": bool(df.attrs.get("has_true_orderflow", False)),
                        "latency_ms": latency_ms,
                        "bars": len(df),
                        "source": actual_source,
                        "updated_at": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                    }
                except Exception as e:
                    self.feed_health[symbol] = {
                        "ok": False,
                        "reliable_24_7": False,
                        "error": str(e),
                        "updated_at": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                    }
                    continue

                last_idx = len(df) - 1
                curr_bar = df.iloc[last_idx]
                curr_price = float(curr_bar["close"])
                curr_rsi = float(curr_bar["rsi"])
                curr_atr = float(curr_bar["atr"])

                # 1. Update & Check Open Position for Chandelier Trail / Mature Stall / TP / SL
                if symbol in self.orchestrator.execution.open_positions:
                    pos = self.orchestrator.execution.open_positions[symbol]
                    pos.current_price = curr_price
                    if pos.side == "LONG":
                        pos.peak_favorable_price = max(float(getattr(pos, "peak_favorable_price", 0.0) or curr_price), curr_price)
                    else:
                        prev_pk = float(getattr(pos, "peak_favorable_price", 0.0) or curr_price)
                        pos.peak_favorable_price = min(prev_pk, curr_price) if prev_pk > 0 else curr_price
                    tf_sec_map = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800, "1M": 2592000}
                    bar_sec = tf_sec_map.get(tf, 14400)
                    try:
                        opened_dt = datetime.fromisoformat(pos.opened_at)
                        pos.bars_held = max(0, int((datetime.now(timezone.utc) - opened_dt).total_seconds() // bar_sec))
                    except Exception:
                        pos.bars_held = 0
                    if self.orchestrator.is_krypton:
                        # Krypton V3 exits: initial stop -> chandelier trail ratchet -> exit-channel close -> time stop
                        pos_bridge = self.orchestrator.bridge_for(symbol)
                        exit_sig, trail_upd = pos_bridge.check_position_exit(df, pos, tf)
                        if trail_upd is not None:
                            self.orchestrator.execution.touch_positions_version()
                            self.orchestrator.execution._save_state()
                            trail_key = f"trail_{symbol}_{trail_upd['new_sl']}"
                            if trail_key not in self.sentiment_alert_cooldowns and self.orchestrator.telegram.is_configured:
                                self.sentiment_alert_cooldowns[trail_key] = time.time()
                                self.orchestrator.telegram.send_message(
                                    f"🔒 *{symbol} {pos.side} — RAISE YOUR STOP*\n"
                                    f"• {pos_bridge.display_name} trail moved SL `{fmt_price(trail_upd['old_sl'])}` → `{fmt_price(trail_upd['new_sl'])}`\n"
                                    f"• _Update the stop on BTCC so the trend can keep running with locked-in risk._"
                                )
                    else:
                        exit_sig = sym_detector.check_position_exit_or_stall(
                            df=df,
                            idx=last_idx,
                            symbol=symbol,
                            side=pos.side,
                            entry_price=pos.entry_price,
                            stop_loss=pos.stop_loss,
                            tp1_price=pos.tp1_price,
                            tp2_price=pos.tp2_price,
                            leverage=pos.leverage,
                            margin_usd=pos.remaining_margin_usd,
                            bars_held=pos.bars_held,
                            tp1_already_hit=pos.tp1_hit,
                            warning_already_sent=getattr(pos, "warning_sent", False),
                            use_live_spot_only=True,
                            trail_atr_mult=float(getattr(pos, "trail_atr_mult", 1.75)),
                            peak_favorable_price=float(getattr(pos, "peak_favorable_price", 0.0)),
                        )
                    if exit_sig is not None:
                        pos_id_tag = str(getattr(pos, "position_id", symbol))
                        closed_rec = self.orchestrator.execution.process_exit_signal(exit_sig)
                        exit_cd_key = f"exit_{pos_id_tag}_{exit_sig.reason}"
                        now_exit_ts = time.time()
                        # Alert immediately once per position+reason; remind at most every 12h if still manually open
                        if now_exit_ts - self.sentiment_alert_cooldowns.get(exit_cd_key, 0.0) >= 43200:
                            self.sentiment_alert_cooldowns[exit_cd_key] = now_exit_ts
                            self.orchestrator.telegram.send_exit_or_stall_alert(exit_sig, closed_rec)
                        self.recent_alerts.insert(
                            0,
                            {
                                "time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                                "type": "EXIT_OR_STALL",
                                "symbol": symbol,
                                "side": exit_sig.position_side,
                                "reason": exit_sig.reason,
                                "urgency": exit_sig.urgency,
                                "price": curr_price,
                                "roe_pct": round(exit_sig.unrealized_pnl_pct_on_margin, 2),
                                "pnl_usd": round(exit_sig.unrealized_pnl_usd, 2),
                                "explanation": exit_sig.explanation,
                            },
                        )
                        self.recent_alerts = self.recent_alerts[:25]

                # If this symbol is NOT in the validated watchlist (e.g. an older manual position like NVDAUSDT),
                # keep updating its live price/exit monitor above, but do NOT generate new entry cards/alerts for it.
                if not in_watchlist:
                    continue

                # 2. Fetch live market sentiment FIRST so Krypton V4's causal Fear & Greed gate runs live
                is_kr = self.orchestrator.is_krypton
                sym_bridge = self.orchestrator.bridge_for(symbol)
                eng_lbl = getattr(sym_bridge, "display_name", self.orchestrator.engine_label)
                curr_ema20 = float(df["ema20"].iloc[last_idx]) if "ema20" in df.columns else curr_price
                market_intel = self.orchestrator.sentiment_agent.get_live_market_intel_dict(symbol)
                fng_live_val = market_intel.get("fear_greed_value")
                if is_kr:
                    carbon_res = sym_bridge.evaluate_symbol_live(
                        df=df,
                        btc_df=btc_df,
                        symbol=symbol,
                        timeframe=tf,
                        fear_greed_value=fng_live_val,
                        market_intel=market_intel,
                        account_balance_usd=self.get_sizing_equity_usd(),
                    )
                else:
                    carbon_res = sym_bridge.evaluate_symbol_live(
                        df=df, btc_df=btc_df, symbol=symbol, timeframe=tf
                    )
                active_signal: Optional[ReversalSetupSignal] = carbon_res.active_signal
                signal_bars_ago: Optional[int] = carbon_res.signal_bars_ago
                c_tel = carbon_res.telemetry
                c_oos = carbon_res.oos_benchmark_stats

                # Keep lightweight box telemetry for UI reference without overriding engine signals
                mtf_radar = sym_detector.inspect_mtf_breakout_radar(
                    df, None, symbol=symbol, closeup_tf="15m"
                )
                mtf_radar.pop("closeup_signal", None)
                mtf_radar["pending_order_plan"] = carbon_res.pending_order_plan
                mtf_radar["closeup_status"] = (
                    (
                        f"⚡ {eng_lbl.upper()} TREND BREAKOUT {active_signal.trade_side} ACTIVE (trend {c_tel.get('trend')} • stop {fmt_price(active_signal.stop_loss)})"
                        if active_signal is not None
                        else (
                            f"🛡️ {eng_lbl} SHORTS PAUSED (Extreme Fear F&G={fng_live_val}) — waiting for trend reclaim above "
                            f"${fmt_price(carbon_res.pending_order_plan['trigger_entry_price'])}"
                            if carbon_res.pending_order_plan.get("order_type") == "SHORTS_PAUSED_EXTREME_FEAR"
                            else f"👀 {eng_lbl} {c_tel['archetype']}: {carbon_res.pending_order_plan['side']} if the "
                            f"{c_tel.get('decision_label', tf + ' candle close')} is "
                            f"{'above' if carbon_res.pending_order_plan['side'] == 'LONG' else 'below'} "
                            f"${fmt_price(carbon_res.pending_order_plan['trigger_entry_price'])} ({c_tel['dist_to_trap_pct']:.2f}% away)"
                        )
                    )
                    if is_kr
                    else f"⚡ CARBON V2 {c_tel['archetype']} ACTIVE (E[{c_tel['meta_pred_r']:+.2f}R] • Taker Δ {c_tel['delta_norm_pct']:+.1f}%)"
                    if active_signal is not None
                    else (
                        f"🎯 Carbon V2 Maker-Limit Trap {carbon_res.pending_order_plan['side']} @ "
                        f"${fmt_price(carbon_res.pending_order_plan['limit_entry_price'])} "
                        f"(VWAP-Z {c_tel['z_vwap']:+.2f} • Taker Δ {c_tel['delta_norm_pct']:+.1f}%)"
                    )
                )

                # 3. Compute Live Microstructure & Geometry Diagnostics for the UI Card
                w_imp = params.impulse_window_bars
                w_flat = params.flatline_bars
                imp_start = max(0, last_idx - w_flat - w_imp)
                imp_end = max(0, last_idx - w_flat - 1)
                flat_start = max(0, last_idx - w_flat)

                imp_slice = df.iloc[imp_start : imp_end + 1]
                flat_slice = df.iloc[flat_start : last_idx]
                if flat_slice.empty:
                    flat_slice = df.iloc[max(0, last_idx - w_flat + 1) : last_idx + 1]
                baseline_atr = float(c_tel["atr14"]) or curr_atr or 1e-6

                imp_open = float(imp_slice["open"].iloc[0]) if not imp_slice.empty else curr_price
                imp_close = float(imp_slice["close"].iloc[-1]) if not imp_slice.empty else curr_price
                net_move = imp_close - imp_open
                impulse_pct = (net_move / imp_open) * 100.0 if imp_open else 0.0
                impulse_atr_mult = abs(net_move) / baseline_atr if baseline_atr > 0 else 0.0

                flat_high = float(mtf_radar.get("box_high", float(flat_slice["high"].max())))
                flat_low = float(mtf_radar.get("box_low", float(flat_slice["low"].min())))
                flat_range_atr = float(mtf_radar.get("box_range_atr", (flat_high - flat_low) / baseline_atr if baseline_atr > 0 else 0.0))
                body_decay = float(c_tel["ker20"])

                recent_48 = df.iloc[max(0, len(df) - 48) :]
                hi_48 = float(recent_48["high"].max())
                lo_48 = float(recent_48["low"].min())
                range_pos_pct = ((curr_price - lo_48) / (hi_48 - lo_48) * 100.0) if hi_48 > lo_48 else 50.0

                impulse_met = abs(float(c_tel["z_vwap"])) >= 1.75 or impulse_atr_mult >= 1.85
                flatline_met = active_signal is not None or float(c_tel["dist_to_trap_pct"]) <= 0.75

                prec = 8 if curr_price < 0.001 else (5 if curr_price < 1.0 else (4 if curr_price < 100.0 else 2))
                sparkline = [round(float(x), prec) for x in df["close"].tail(24).tolist()]
                macro_compass = self.orchestrator.feed.get_macro_trend_compass(symbol)

                import math
                base_margin_usd = self.config.risk.margin_per_trade_usd
                min_notional = profile.min_notional_usd if profile else 15.0
                min_lot_lbl = profile.min_lot_label if profile else "0.01"
                min_lev_needed = max(1, int(math.ceil(min_notional / max(base_margin_usd, 0.5))))
                rec_lev = max(min_lev_needed, min(self.config.risk.default_leverage, profile.max_btcc_leverage if profile else 100))
                est_sl_loss = round(base_margin_usd * (getattr(self.config.risk, "target_sl_margin_risk_pct", 15.0) / 100.0), 2)

                sentiment_overlap = self.orchestrator.sentiment_agent.evaluate_pre_move_sentiment_overlap(
                    symbol=symbol,
                    curr_price=curr_price,
                    curr_rsi=curr_rsi,
                    curr_atr=curr_atr,
                    curr_ema20=curr_ema20,
                    mtf_radar=mtf_radar,
                    macro_compass=macro_compass,
                    rec_leverage=rec_lev,
                )

                # Live Sentiment & Catalyst Validation (Trend-Aware for Krypton V4 / Metals / Equities; Exhaustion-Reversal for Carbon V2)
                verdict_dict = None
                if active_signal is not None:
                    if is_kr:
                        verdict = self.orchestrator.sentiment_agent.evaluate_trend_breakout(active_signal)
                    else:
                        verdict = self.orchestrator.sentiment_agent.evaluate_setup(active_signal)
                    verdict_dict = verdict.model_dump()

                is_vetoed = bool(
                    verdict_dict is not None
                    and (
                        str(verdict_dict.get("decision", "")).startswith("VETO")
                        or float(verdict_dict.get("leverage_multiplier", 1.0)) <= 0.0
                    )
                )
                is_caution = bool(
                    verdict_dict is not None
                    and str(verdict_dict.get("decision", "")) == "CAUTION_REDUCE_LEVERAGE"
                )

                plan = carbon_res.pending_order_plan
                active_sz = c_tel.get("active_sizing") if isinstance(c_tel.get("active_sizing"), dict) else None
                active_g = c_tel.get("active_guidance") if isinstance(c_tel.get("active_guidance"), dict) else None
                watch_g = c_tel.get("watch_guidance") if isinstance(c_tel.get("watch_guidance"), dict) else None
                if active_signal is not None and not is_vetoed:
                    u_side = active_signal.trade_side
                    u_mode = "ENTER NOW"
                    u_order_style = "MARKET OR MAKER LIMIT (ON CLOSE)" if is_kr else "POST-ONLY MAKER LIMIT"
                    u_entry = float(active_signal.entry_price)
                    u_g = active_g or {}
                    u_maker_entry = float(u_g.get("ideal_maker_entry") or round(u_entry * (0.9995 if u_side == "LONG" else 1.0005), prec))
                    u_sl = float(active_signal.stop_loss)
                    u_tp1 = float(active_signal.tp1_price)
                    u_tp2 = float(active_signal.tp2_price)
                    u_lev = int(active_signal.recommended_leverage)
                    if is_caution:
                        u_lev = max(self.config.risk.min_leverage, int(round(u_lev * 0.5)))
                    u_margin_usd = float(active_sz.get("margin_usd", base_margin_usd)) if active_sz else float(plan.get("recommended_margin_usd", base_margin_usd))
                    u_sl_loss_usd = float(active_sz.get("actual_sl_loss_usd", est_sl_loss)) if active_sz else float(plan.get("actual_sl_loss_usd", est_sl_loss))
                    u_risk_mult = float(active_sz.get("risk_multiple_of_1r", 1.0)) if active_sz else float(plan.get("risk_multiple_of_1r", 1.0))
                    u_pyr_margin_usd = float(active_sz.get("pyramid_add_margin_usd", plan.get("pyramid_add_margin_usd", 0.0))) if active_sz else float(plan.get("pyramid_add_margin_usd", 0.0))
                    u_compound_mode = bool(active_sz.get("compound_mode", False)) if active_sz else bool(plan.get("compound_mode", False))
                    u_compound_pct = float(active_sz.get("compound_risk_pct", getattr(self.config.risk, "compound_risk_pct", 2.0))) if active_sz else float(plan.get("compound_risk_pct", getattr(self.config.risk, "compound_risk_pct", 2.0)))
                    u_sizing_note = str(active_sz.get("sizing_note", "")) if active_sz else str(plan.get("sizing_note", ""))
                else:
                    u_side = str(plan["side"])
                    if is_kr:
                        if is_vetoed:
                            u_mode = "SENTIMENT VETOED — STAND ASIDE"
                        elif plan.get("order_type") == "SHORTS_PAUSED_EXTREME_FEAR":
                            u_mode = "SHORTS PAUSED (EXTREME FEAR)"
                        elif plan.get("order_type") != "ENTER_ON_CLOSE_BEYOND_LEVEL":
                            u_mode = "NO TREND — STAND ASIDE"
                        else:
                            u_mode = "WATCH BREAKOUT"
                    else:
                        u_mode = "SET MAKER LIMIT TRAP"
                    u_order_style = "ENTER ON CANDLE CLOSE BEYOND LEVEL" if is_kr else "RESTING MAKER LIMIT TRAP"
                    u_entry = float(plan["limit_entry_price"])
                    u_g = watch_g or {}
                    u_maker_entry = float(u_g.get("ideal_maker_entry") or plan.get("maker_limit_price", u_entry))
                    u_sl = float(plan["stop_loss"])
                    u_tp1 = float(plan["tp1_price"])
                    u_tp2 = float(plan["tp2_price"])
                    u_lev = int(plan["recommended_leverage"])
                    u_margin_usd = float(plan.get("recommended_margin_usd", base_margin_usd))
                    u_sl_loss_usd = float(plan.get("actual_sl_loss_usd", est_sl_loss))
                    u_risk_mult = float(plan.get("risk_multiple_of_1r", 1.0))
                    u_pyr_margin_usd = float(plan.get("pyramid_add_margin_usd", 0.0))
                    u_compound_mode = bool(plan.get("compound_mode", False))
                    u_compound_pct = float(plan.get("compound_risk_pct", getattr(self.config.risk, "compound_risk_pct", 2.0)))
                    u_sizing_note = str(plan.get("sizing_note", ""))

                sgn_u = 1.0 if u_side == "LONG" else -1.0
                r_u = max(abs(u_entry - u_sl), u_entry * 0.002)
                u_safe_low = float(u_g.get("safe_entry_low") or plan.get("safe_entry_low") or min(u_entry, u_entry + sgn_u * 0.50 * r_u))
                u_safe_high = float(u_g.get("safe_entry_high") or plan.get("safe_entry_high") or max(u_entry, u_entry + sgn_u * 0.50 * r_u))
                u_max_chase = float(u_g.get("max_chase_price") or plan.get("max_chase_price") or (u_entry + sgn_u * 0.50 * r_u))
                u_pyr_price = float(u_g.get("pyramid_add_price") or plan.get("pyramid_add_price") or (u_entry + sgn_u * 2.0 * r_u))
                u_pyr_be_sl = float(u_g.get("pyramid_be_stop") or plan.get("pyramid_be_stop") or (u_entry + sgn_u * 0.10 * r_u))
                u_next_close_utc = str(u_g.get("next_close_utc") or plan.get("next_close_utc") or "")
                u_next_close_eta = str(u_g.get("next_close_eta_str") or plan.get("next_close_eta_str") or "")
                u_valid_until_utc = str(u_g.get("entry_valid_until_utc") or "")
                u_valid_window = str(u_g.get("entry_valid_window_str") or plan.get("entry_valid_window_str") or "")
                u_trigger_eta = str(u_g.get("trigger_eta_str") or plan.get("trigger_eta_str") or "")
                u_exp_pyr_eta = str(u_g.get("expected_pyramid_eta_str") or plan.get("expected_pyramid_eta_str") or "")
                u_exp_hold_win = str(u_g.get("expected_hold_winner_str") or plan.get("expected_hold_winner_str") or "")
                u_exp_stop_win = str(u_g.get("expected_stop_window_str") or plan.get("expected_stop_window_str") or "")

                margin_usd = u_margin_usd

                # Calibrated Confidence % (grounded in breakout + live Sentiment verdict + Macro + Orderflow CVD)
                dom_trend = macro_compass.get("dominant_trend", "MIXED")
                macro_bonus = (
                    4.0
                    if (u_side == "LONG" and dom_trend == "BULLISH") or (u_side == "SHORT" and dom_trend == "BEARISH")
                    else (-3.0 if dom_trend in ("BULLISH", "BEARISH") else 0.0)
                )
                so_sig = bool(sentiment_overlap.get("is_statistically_significant"))
                so_matches = sentiment_overlap.get("bias_side") == u_side
                sent_bonus = (4.0 if so_matches else -4.0) if so_sig else (1.5 if so_matches else -1.0)
                cvd_val = float(c_tel.get("cvd_window_pct", c_tel.get("cvd_6_pct", 0.0)))
                cvd_aligned = (u_side == "LONG" and cvd_val > 0) or (u_side == "SHORT" and cvd_val < 0)

                meta_er = float(c_tel["meta_pred_r"])
                meta_wp = float(c_tel["meta_win_prob_pct"])
                is_abs = "ABSORPTION" in str(c_tel["archetype"])
                if is_kr:
                    if is_vetoed:
                        u_conf = 25
                    elif u_mode == "ENTER NOW":
                        v_conf = float((verdict_dict or {}).get("confidence", 0.75))
                        raw_kr = 83.0 + (v_conf - 0.65) * 20.0 + macro_bonus + sent_bonus + (2.0 if cvd_aligned else -2.0)
                        if is_caution:
                            raw_kr = min(76.0, raw_kr - 10.0)
                        u_conf = int(round(max(60.0, min(95.0, raw_kr))))
                    elif u_mode == "WATCH BREAKOUT":
                        prox_bonus = max(0.0, 8.0 - float(c_tel["dist_to_trap_pct"]) * 2.0)
                        u_conf = int(round(max(42.0, min(70.0, 50.0 + prox_bonus + macro_bonus * 0.6 + sent_bonus * 0.6))))
                    else:
                        # STAND ASIDE / SHORTS PAUSED (EXTREME FEAR)
                        u_conf = int(round(max(25.0, min(42.0, 34.0 + macro_bonus * 0.5 + sent_bonus * 0.5))))
                elif u_mode == "ENTER NOW":
                    # Active meta-validated setup: 78% - 95%
                    raw_conf = 74.0 + min(14.0, max(0.0, meta_er * 32.0)) + (4.0 if is_abs else 0.0) + max(-3.0, min(5.0, (meta_wp - 50.0) * 0.35))
                    if tf not in ("4h", "1d", "1w", "1M"):
                        raw_conf -= 4.0  # Reflect higher intraday friction hurdle honestly
                    u_conf = int(round(max(72.0, min(95.0, raw_conf + macro_bonus + sent_bonus))))
                else:
                    # Resting Maker-Limit Trap: 45% - 76% depending on proximity & expected R
                    prox_bonus = max(0.0, 9.0 - float(c_tel["dist_to_trap_pct"]) * 3.0)
                    raw_conf = 52.0 + min(10.0, max(-4.0, meta_er * 22.0)) + prox_bonus
                    u_conf = int(round(max(44.0, min(76.0, raw_conf + macro_bonus * 0.6 + sent_bonus * 0.6))))

                sent_lbl = f"{sentiment_overlap.get('dominant_pct', 50):.0f}% {'Bull' if sentiment_overlap.get('bias_side') == 'LONG' else 'Bear'}"
                fng_tag = f"F&G {fng_live_val} ({market_intel.get('fear_greed_label', 'Neutral')})" if fng_live_val is not None else "F&G n/a"
                arch_short = "Absorption Reversal" if is_abs else ("Whale Breakout" if u_mode == "ENTER NOW" else "VWAP Flush Trap")
                if is_kr:
                    exit_lvl = (plan.get("exit_channel") if active_signal is None else None)
                    if active_signal is not None:
                        exit_lvl = c_tel.get("exit_channel_long") if u_side == "LONG" else c_tel.get("exit_channel_short")
                    if is_vetoed and verdict_dict:
                        simple_why = f"🛑 {verdict_dict.get('decision')}: {verdict_dict.get('reasoning', '')} • {fng_tag}"
                    elif u_mode == "SHORTS PAUSED (EXTREME FEAR)":
                        simple_why = (
                            f"🛡️ {eng_lbl} shorts paused ({fng_tag} <= 25 capitulation floor) • "
                            f"Waiting for upside reclaim above ${fmt_price(u_entry)} • CVD {cvd_val:+.1f}% • Sent {sent_lbl}"
                        )
                    elif u_mode == "NO TREND — STAND ASIDE":
                        simple_why = (
                            f"⚪ {eng_lbl} stand aside (rebound/mixed trend {c_tel.get('trend')}, {fng_tag}) • "
                            f"Long breakout level ${fmt_price(u_entry)} • CVD {cvd_val:+.1f}% • Sent {sent_lbl}"
                        )
                    else:
                        v_note = (
                            f" • Sentiment {verdict_dict.get('decision')}: {str(verdict_dict.get('reasoning', ''))[:110]}"
                            if verdict_dict
                            else ""
                        )
                        simple_why = (
                            f"{eng_lbl} {'trend breakout' if u_mode == 'ENTER NOW' else 'breakout watch'} "
                            f"(trend {c_tel.get('trend')}, CVD {cvd_val:+.1f}%, {fng_tag}, E[{meta_er:+.2f}R]) • "
                            f"Trail stop + exit on {c_tel.get('decision_label', tf + ' close')} beyond ${fmt_price(float(exit_lvl or 0))}{v_note}"
                        )
                else:
                    simple_why = (
                        f"Carbon V2 {arch_short} (E[{meta_er:+.2f}R]) • "
                        f"Taker Δ {c_tel['delta_norm_pct']:+.1f}% • Whale {c_tel['whale_print_ratio']:.2f}x • "
                        f"Macro {dom_trend} • Sent {sent_lbl}"
                    )

                is_stand_aside = is_kr and (u_mode not in ("ENTER NOW", "WATCH BREAKOUT"))
                sig_arch_lbl = str(c_tel.get("signal_archetype") or c_tel.get("archetype") or "TREND_BREAKOUT").replace("_", " ").title()
                trade_plan = {
                    "side": u_side,
                    "entry_mode": u_mode,
                    "order_style": u_order_style,
                    "confidence_pct": u_conf,
                    "safe_entry": round(u_entry, prec),
                    "safe_entry_str": fmt_price(u_entry),
                    "maker_limit_entry": round(u_maker_entry, prec),
                    "maker_limit_str": fmt_price(u_maker_entry),
                    "safe_entry_low": round(u_safe_low, prec),
                    "safe_entry_low_str": fmt_price(u_safe_low),
                    "safe_entry_high": round(u_safe_high, prec),
                    "safe_entry_high_str": fmt_price(u_safe_high),
                    "max_chase_price": round(u_max_chase, prec),
                    "max_chase_str": fmt_price(u_max_chase),
                    "pyramid_add_price": round(u_pyr_price, prec),
                    "pyramid_add_str": fmt_price(u_pyr_price),
                    "pyramid_be_stop": round(u_pyr_be_sl, prec),
                    "pyramid_be_stop_str": fmt_price(u_pyr_be_sl),
                    "pyramid_add_margin_usd": round(u_pyr_margin_usd, 2),
                    "next_close_utc": u_next_close_utc,
                    "next_close_eta_str": u_next_close_eta,
                    "entry_valid_until_utc": u_valid_until_utc,
                    "entry_valid_window_str": u_valid_window,
                    "trigger_eta_str": u_trigger_eta,
                    "expected_pyramid_eta_str": u_exp_pyr_eta,
                    "expected_hold_winner_str": u_exp_hold_win,
                    "expected_stop_window_str": u_exp_stop_win,
                    "sl": round(u_sl, prec),
                    "sl_str": fmt_price(u_sl),
                    "tp1": round(u_tp1, prec),
                    "tp1_str": fmt_price(u_tp1),
                    "tp2": round(u_tp2, prec),
                    "tp2_str": fmt_price(u_tp2),
                    "leverage": u_lev,
                    "margin_usd": round(u_margin_usd, 2),
                    "actual_sl_loss_usd": round(u_sl_loss_usd, 2),
                    "risk_multiple_of_1r": round(u_risk_mult, 2),
                    "compound_mode": u_compound_mode,
                    "compound_risk_pct": round(u_compound_pct, 2),
                    "sizing_note": u_sizing_note,
                    "fear_greed_value": fng_live_val,
                    "tsmom_now": c_tel.get("tsmom_now"),
                    "sentiment_decision": verdict_dict.get("decision") if verdict_dict else ("SHORTS_PAUSED_EXTREME_FEAR" if u_mode == "SHORTS PAUSED (EXTREME FEAR)" else None),
                    "sentiment_reasoning": verdict_dict.get("reasoning") if verdict_dict else None,
                    "simple_why": simple_why,
                    "meta_pred_r": meta_er,
                    "archetype": c_tel["archetype"],
                    "engine": eng_lbl,
                    "breakout_score": float(active_signal.impulse_atr_mult) if (is_kr and active_signal is not None) else 0.0,
                    "entry_label": (
                        ("Ideal Maker Limit:" if u_mode == "ENTER NOW" else
                         ("Enter if daily close (00:00 UTC) is above:" if c_tel.get("decision_label") else "Enter if candle closes beyond:"))
                        if is_kr else None
                    ),
                    "tp1_label": "Milestone +3R (no auto-TP):" if is_kr else None,
                    "tp2_label": "Milestone +6R (trail exit):" if is_kr else None,
                    "mode_label": (
                        (
                            f"⚡ {eng_lbl.upper()} {sig_arch_lbl.upper()} — ENTER NOW"
                            if u_mode == "ENTER NOW"
                            else (f"🛡️ {eng_lbl.upper()} — {u_mode}" if is_stand_aside else f"👀 {eng_lbl.upper()} — {u_mode}")
                        )
                        if is_kr else None
                    ),
                }

                rec_action = (
                    f"STAND ASIDE ⚪ — {u_mode}"
                    if is_stand_aside
                    else f"{u_side} {'📈' if u_side == 'LONG' else '📉'} — {u_conf}% CONFIDENCE ({u_mode})"
                )
                rec_color = (
                    "neutral"
                    if is_stand_aside
                    else (
                        ("green" if u_side == "LONG" else "red")
                        if u_mode == "ENTER NOW"
                        else ("amber-long" if u_side == "LONG" else "amber-short")
                    )
                )
                rec_summary = (
                    f"Safe Entry: ${trade_plan['safe_entry_str']} | TP1: ${trade_plan['tp1_str']} | TP2: ${trade_plan['tp2_str']} | SL: ${trade_plan['sl_str']} • {simple_why}"
                )

                # Single Unified Telegram Alert — strictly gated on:
                #   1. Backtest-validated asset (`profile.validated_for_alerts` and OOS `validated`)
                #   2. Reliable 24/7 exchange feed (`reliable_24_7` — NEVER fire off gappy Yahoo fallback data!)
                #   3. Sufficient bar warmup (`archetype != INSUFFICIENT_HISTORY`)
                #   4. Live Sentiment approval (not vetoed) + user's `alert_confidence_threshold`
                #   5. Bar-timestamp deduplication + pending-slot portfolio cap
                asset_alert_eligible = (
                    in_watchlist
                    and bool(getattr(profile, "validated_for_alerts", False))
                    and reliable_24_7
                    and c_tel.get("archetype") != "INSUFFICIENT_HISTORY"
                    and (not is_kr or bool(c_oos.get("validated", False)))
                )
                should_alert = asset_alert_eligible and (not is_vetoed) and (u_conf >= self.alert_confidence_threshold) and (
                    u_mode == "ENTER NOW" or flatline_met or u_conf >= self.alert_confidence_threshold
                )
                if is_kr:
                    # Under Krypton V4 / Metals / Equities, ONLY fire push alerts on confirmed, sentiment-approved
                    # breakouts ("ENTER NOW") that clear the user's alert confidence threshold.
                    should_alert = asset_alert_eligible and (u_mode == "ENTER NOW") and (not is_vetoed) and (u_conf >= self.alert_confidence_threshold)
                if is_kr and symbol in self.orchestrator.execution.open_positions:
                    should_alert = False  # open Krypton positions are managed by the exit monitor (trail / channel alerts)
                if should_alert and self.orchestrator.telegram.is_configured:
                    open_pos = self.orchestrator.execution.open_positions.get(symbol)
                    sig_bar_ts = str(active_signal.timestamp) if active_signal is not None else ""
                    bar_dedup_key = f"kr_brk:{symbol}:{tf}:{u_side}:{sig_bar_ts}" if (is_kr and sig_bar_ts) else ""
                    alert_key = (
                        bar_dedup_key
                        if bar_dedup_key
                        else f"{symbol}_{tf}_{u_side}_{u_mode}_{'OPEN' if open_pos else 'NEW'}"
                    )
                    now_ts = time.time()
                    cooldown = 86400 if bar_dedup_key else (14400 if u_mode == "ENTER NOW" else 21600)
                    already_sent_bar = bool(bar_dedup_key and bar_dedup_key in self.orchestrator.alerted_bar_keys)
                    if (not already_sent_bar) and (now_ts - self.sentiment_alert_cooldowns.get(alert_key, 0.0) >= cooldown):
                        self.sentiment_alert_cooldowns[alert_key] = now_ts
                        if open_pos is not None:
                            pnl_usd = open_pos.unrealized_pnl_usd()
                            roe_pct = open_pos.unrealized_roe_pct()
                            same_dir = (open_pos.side == u_side)
                            pos_action = (
                                f"HOLD / TRAIL {open_pos.side} ({u_conf}% Conf)"
                                if same_dir
                                else f"⚠️ OPPOSITE SIGNAL ({u_side} {u_conf}% Conf) — TIGHTEN SL"
                            )
                            tg_msg = (
                                f"🟠 *POSITION UPDATE: {symbol} ({open_pos.side} Open)*\n"
                                f"• *Your Open Position*: `{open_pos.side}` @ `{fmt_price(open_pos.entry_price)}` → Now `{fmt_price(curr_price)}` (`${pnl_usd:+.2f}` / `{roe_pct:+.1f}% ROE`)\n"
                                f"• *Update Action*: `{pos_action}` _({tf.upper()})_\n"
                                f"• *Updated Targets*: TP1 `{trade_plan['tp1_str']}` | TP2 `{trade_plan['tp2_str']}`\n"
                                f"• *Updated Stop-Loss*: `{trade_plan['sl_str']}`\n"
                                f"• *Why*: _{simple_why}_"
                            )
                            tg_markup = self.orchestrator.telegram.build_close_buttons([symbol])
                        else:
                            tg_markup = None
                            icon = "🟢" if u_side == "LONG" else "🔴"
                            entry_lbl = "Maker Limit Entry" if u_mode == "ENTER NOW" else "Resting Maker Trap"
                            if is_kr:
                                ex_word = "below" if u_side == "LONG" else "above"
                                chase_word = "above" if u_side == "LONG" else "below"
                                eng_code = str(c_tel.get("engine", "")).upper()
                                sent_line = (
                                    f"• *Sentiment*: `{verdict_dict.get('decision', 'APPROVED')}` _({fng_tag} • {str(verdict_dict.get('reasoning', ''))[:120]})_\n"
                                    if verdict_dict
                                    else f"• *Sentiment*: `{sent_lbl}` _({fng_tag})_\n"
                                )
                                sizing_line = (
                                    f"• *Sizing Note*: _{u_sizing_note}_\n"
                                    if u_sizing_note
                                    else ""
                                )
                                pyr_line = (
                                    f"  └ *Pyramid Add (+2R)*: `{trade_plan['pyramid_add_str']}` _(add +${u_pyr_margin_usd:.0f} @ {u_lev}x & move SL → BE `{trade_plan['pyramid_be_stop_str']}`)_\n"
                                    if u_pyr_margin_usd > 0
                                    else ""
                                )
                                if eng_code == "EQUITIES_TREND":
                                    foot_note = "• _Equities Trend V1 (gap-honest daily close): ~40–53% winners, ~3–4 trades/yr — rides multi-month trends._"
                                elif c_tel.get("decision_label"):
                                    foot_note = "• _Metals Trend V1 (daily close): ~40% winners, ~4 trades per metal per year — the edge comes from letting trends run._"
                                else:
                                    foot_note = "• _Krypton V5 (Dual-Engine Donchian + V-Bottom Flip + CTA TSMOM + +2R Pyramid): lets runners compound while cutting small stops._"
                                tg_msg = (
                                    f"{icon} *{eng_lbl.upper()} SIGNAL: {symbol} — {u_side} {'📈' if u_side == 'LONG' else '📉'} ({u_conf}% Conf)*\n"
                                    f"• *Status*: `{u_mode}` _(Now: `${fmt_price(curr_price)}` | "
                                    f"{'daily-close' if c_tel.get('decision_label') else tf.upper()} {sig_arch_lbl} • {actual_source})_\n"
                                    f"• *Price Suggestions (Delayed-Read Ladder)*:\n"
                                    f"  ├ *Ideal Maker Limit*: `{trade_plan['maker_limit_str']}` _(0.020% fee — best retest fill)_\n"
                                    f"  ├ *Safe Entry Zone*: `{trade_plan['safe_entry_low_str']} – {trade_plan['safe_entry_high_str']}`\n"
                                    f"  ├ *Do NOT Chase Past*: `{trade_plan['max_chase_str']}` _(skip or wait for pullback if price is {chase_word} this!)_\n"
                                    f"  ├ *Stop-Loss (SL)*: `{trade_plan['sl_str']}` _(${u_margin_usd:.0f} @ {u_lev}x • SL `~${u_sl_loss_usd:.2f}` / {u_compound_pct:.1f}% risk)_\n"
                                    + pyr_line
                                    + f"• *Time Estimations*:\n"
                                    f"  ├ *Entry Valid*: `{u_valid_window}` _(next close in `{u_next_close_eta}` at `{u_next_close_utc}`)_\n"
                                    f"  ├ *Est. +2R Window*: `{u_exp_pyr_eta}`\n"
                                    f"  └ *Typical Hold*: `Winners {u_exp_hold_win}` | `Stops {u_exp_stop_win}`\n"
                                    + sizing_line
                                    + sent_line
                                    + f"• *Exit*: _no fixed TP_ — I'll alert you at +2R to pyramid & move SL to breakeven, and close if a "
                                    f"{c_tel.get('decision_label', tf + ' candle close')} is {ex_word} the exit channel\n"
                                    f"• *Milestones*: +3R `{trade_plan['tp1_str']}` | +6R `{trade_plan['tp2_str']}` _(info only)_\n"
                                    + foot_note
                                )
                            else:
                                tg_msg = (
                                    f"{icon} *CARBON V2 SIGNAL: {symbol} — {u_side} {'📈' if u_side == 'LONG' else '📉'} ({u_conf}% Confidence)*\n"
                                    f"• *Status*: `{u_mode}` _(Now: `${fmt_price(curr_price)}` | {tf.upper()})_\n"
                                    f"• *{entry_lbl}*: `{trade_plan['safe_entry_str']}` _(Post-Only 0.020% Fee)_\n"
                                    f"• *Take-Profit*: TP1 `{trade_plan['tp1_str']}` _(55%)_ | TP2 `{trade_plan['tp2_str']}` _(45% Chandelier Runner)_\n"
                                    f"• *Stop-Loss (SL)*: `{trade_plan['sl_str']}` _(${u_margin_usd:.0f} @ {u_lev}x Kelly Safe)_\n"
                                    f"• *Why*: _{simple_why}_"
                                )
                        if is_kr and open_pos is None and u_mode == "ENTER NOW":
                            kr_queue.append({"symbol": symbol, "side": u_side, "msg": tg_msg, "key": alert_key, "bar_key": bar_dedup_key})
                        else:
                            self.orchestrator.telegram.send_message(tg_msg, reply_markup=tg_markup)

                self.asset_cards[symbol] = {
                    "symbol": symbol,
                    "category": profile.category.upper() if profile else "CRYPTO",
                    "max_btcc_leverage": profile.max_btcc_leverage if profile else 100,
                    "min_lot_label": min_lot_lbl,
                    "min_notional_usd": min_notional,
                    "min_lev_needed": min_lev_needed,
                    "rec_leverage": u_lev,
                    "margin_per_trade_usd": round(u_margin_usd, 2),
                    "est_sl_loss_usd": round(u_sl_loss_usd, 2),
                    "timeframe": tf,
                    "price": round(curr_price, prec),
                    "price_str": fmt_price(curr_price),
                    "rsi": round(curr_rsi, 1),
                    "atr": round(curr_atr, prec),
                    "atr_str": fmt_price(curr_atr),
                    "range_low": round(lo_48, prec),
                    "range_low_str": fmt_price(lo_48),
                    "range_high": round(hi_48, prec),
                    "range_high_str": fmt_price(hi_48),
                    "range_pos_pct": round(range_pos_pct, 1),
                    "recommendation": rec_action,
                    "rec_color": rec_color,
                    "rec_summary": rec_summary,
                    "trade_plan": trade_plan,
                    "checklist": {
                        "impulse_move_pct": round(impulse_pct, 3),
                        "impulse_atr_mult": round(impulse_atr_mult, 2),
                        "req_impulse_atr": params.impulse_min_atr_mult,
                        "req_impulse_pct": params.impulse_min_pct,
                        "impulse_met": impulse_met,
                        "flatline_range_atr": round(flat_range_atr, 2),
                        "req_flatline_atr": params.flatline_max_range_atr,
                        "body_decay": round(body_decay, 2),
                        "req_body_decay": params.flatline_body_decay_ratio,
                        "flatline_met": flatline_met,
                    },
                    "mtf_radar": mtf_radar,
                    "macro_compass": macro_compass,
                    "market_intel": market_intel,
                    "sentiment_overlap": sentiment_overlap,
                    "carbon_telemetry": c_tel,
                    "carbon_oos": c_oos,
                    "active_signal": asdict(active_signal) if active_signal else None,
                    "signal_bars_ago": signal_bars_ago,
                    "sentiment_verdict": verdict_dict,
                    "sparkline": sparkline,
                }

            if self.orchestrator.is_krypton:
                self._apply_krypton_portfolio_cap(kr_queue)

            self.orchestrator.execution._save_state()
            self.last_scan_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            self.last_scan_duration_ms = int((time.time() - t0) * 1000)
            self.scan_count += 1
            self.maybe_send_daily_heartbeat_digest()
            self._save_alert_cache()
            self.export_static_cloud_dashboard()
            if getattr(self, "runner_id", "local") != "cloud" and (time.time() - self._last_git_push_ts) >= 180.0:
                self.push_state_to_git_async(f"chore(state): auto-sync live {self.orchestrator.engine_label} cloud state [skip ci]")
        except Exception as scan_err:
            print(f"[SCAN ERROR] {scan_err}", flush=True)
        finally:
            self.is_scanning = False

    def _apply_krypton_portfolio_cap(self, kr_queue: List[Dict[str, Any]]) -> None:
        """
        Apply the portfolio limits (default 4 open, max 3 long, max 1 short): count BOTH tracked open
        positions AND recently alerted pending slots (12h TTL on 4h / 4h TTL on 1h) so the bot never
        machine-guns multiple correlated alerts before the user logs their manual BTCC entry.
        """
        max_conc = int(getattr(self.config.risk, "max_concurrent_positions", 4))
        legacy = int(getattr(self.config.risk, "max_same_side_positions", 2))
        side_lim = {
            "LONG": int(getattr(self.config.risk, "max_long_positions", legacy)),
            "SHORT": int(getattr(self.config.risk, "max_short_positions", legacy)),
        }
        opens = self.orchestrator.execution.open_positions
        now_ts = time.time()
        pending_ttl = 43200.0 if self.timeframe in ("4h", "1d", "1w", "1M") else 14400.0
        # Prune expired pending alert slots or ones already converted into open positions
        self.pending_alert_slots = {
            s: v
            for s, v in self.pending_alert_slots.items()
            if s not in opens and (now_ts - float(v.get("ts", 0.0))) < pending_ttl
        }

        n_open = len(opens) + len(self.pending_alert_slots)
        side_ct = {
            "LONG": sum(1 for p in opens.values() if p.side == "LONG")
            + sum(1 for v in self.pending_alert_slots.values() if str(v.get("side", "")).upper() == "LONG"),
            "SHORT": sum(1 for p in opens.values() if p.side == "SHORT")
            + sum(1 for v in self.pending_alert_slots.values() if str(v.get("side", "")).upper() == "SHORT"),
        }
        live = [
            c for s, c in self.asset_cards.items()
            if s not in opens
            and s not in self.pending_alert_slots
            and (c.get("trade_plan") or {}).get("entry_mode") == "ENTER NOW"
        ]
        live.sort(key=lambda c: -float(c["trade_plan"].get("breakout_score", 0.0)))
        allowed = set()
        for c in live:
            tp = c["trade_plan"]
            if n_open >= max_conc or side_ct.get(tp["side"], 0) >= side_lim.get(tp["side"], legacy):
                tp["portfolio_cap_skip"] = True
                continue
            tp["portfolio_cap_skip"] = False
            allowed.add(c["symbol"])
            n_open += 1
            side_ct[tp["side"]] = side_ct.get(tp["side"], 0) + 1
        for item in kr_queue:
            if item["symbol"] in allowed:
                if item.get("bar_key"):
                    self.orchestrator.alerted_bar_keys.add(item["bar_key"])
                self.pending_alert_slots[item["symbol"]] = {
                    "side": item.get("side", "LONG"),
                    "ts": now_ts,
                    "tf": self.timeframe,
                }
                self.orchestrator.telegram.send_message(item["msg"])
            else:
                # Do not burn the cooldown: if a slot frees up while the breakout is still valid, alert then.
                self.sentiment_alert_cooldowns.pop(item["key"], None)

    def get_state_payload(self) -> Dict[str, Any]:
        open_pos_list = []
        for sym, p in self.orchestrator.execution.open_positions.items():
            d = asdict(p)
            d["unrealized_pnl_usd"] = round(p.unrealized_pnl_usd(), 2)
            d["unrealized_roe_pct"] = round(p.unrealized_roe_pct(), 2)
            open_pos_list.append(d)

        return {
            "runner_id": getattr(self, "runner_id", "local"),
            "heartbeat_epoch": round(time.time(), 1),
            "timeframe": self.timeframe,
            "poll_interval_sec": self.poll_interval_sec,
            "auto_scan_enabled": self.auto_scan_enabled,
            "is_scanning": self.is_scanning,
            "last_scan_ts": self.last_scan_ts,
            "last_scan_duration_ms": self.last_scan_duration_ms,
            "scan_count": self.scan_count,
            "alert_confidence_threshold": self.alert_confidence_threshold,
            "diagnostics": self.get_system_diagnostics(),
            "risk": asdict(self.config.risk),
            "asset_cards": self.asset_cards,
            "portfolio": {
                "account_balance_usd": self.orchestrator.execution.account_balance_usd,
                "daily_realized_pnl_usd": self.orchestrator.execution.daily_realized_pnl_usd,
                "open_positions": open_pos_list,
                "closed_trades": [asdict(c) for c in self.orchestrator.execution.closed_trades],
            },
            "recent_alerts": self.recent_alerts,
            "backtest_jobs": self.backtest_jobs,
        }

    def export_static_cloud_dashboard(self) -> None:
        """
        Write live `state.json` (synced to the `live-state` branch with ZERO GitHub Pages builds).
        Static HTML files (`docs/index.html`, `btcc/index.html`, `index.html`) are only rewritten
        during local/release runs so cloud scans never dirty `main`.
        """
        try:
            root = Path(__file__).resolve().parent
            state_json = json.dumps(self.get_state_payload(), indent=2)
            (root / "state.json").write_text(state_json)
            if getattr(self, "runner_id", "local") != "cloud":
                for out_dir in (root / "docs", root / "btcc"):
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "index.html").write_text(HTML_PAGE)
                    (out_dir / "state.json").write_text(state_json)
                (root / "index.html").write_text(HTML_PAGE)
        except Exception:
            pass

    def build_daily_heartbeat_digest(self) -> str:
        """Build a concise 1x/day Telegram status pulse so you always know the bot is alive."""
        if not self.asset_cards:
            self.run_single_scan()
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        diag = self.get_system_diagnostics()
        feed_str = diag.get("market_data_feeds", {}).get("status", "12/12 VERIFIED 24/7 FEEDS")
        cards = list(self.asset_cards.values())

        # Market snapshot & Fear & Greed
        fng_val = None
        fng_lbl = "Neutral"
        for c in cards:
            mi = c.get("market_intel") or {}
            if mi.get("fear_greed_value") is not None:
                fng_val = int(mi["fear_greed_value"])
                fng_lbl = str(mi.get("fear_greed_label") or "Neutral")
                break
        fng_str = f"`{fng_val}` ({fng_lbl})" if fng_val is not None else "`n/a`"
        gate_note = " — _crypto shorts paused (<=25 guard)_" if (fng_val is not None and fng_val <= 25) else ""

        snap_syms = ["BTCUSDT", "ETHUSDT", "XAUUSDT", "NVDAUSDT", "AAPLUSDT"]
        snap_bits = [
            f"{s.replace('USDT', '')} `${self.asset_cards[s]['price_str']}`"
            for s in snap_syms
            if s in self.asset_cards
        ]

        # Open positions summary
        open_pos = self.orchestrator.execution.open_positions
        if open_pos:
            pos_bits = [
                f"`{sym}` {p.side} ({p.unrealized_roe_pct():+.1f}%)"
                for sym, p in open_pos.items()
            ]
            pos_line = f"🟠 *Open Positions ({len(open_pos)})*: " + ", ".join(pos_bits)
        else:
            pos_line = "📭 *Open Positions*: `0` _(standing by for qualified breakouts)_"

        # Top 3 active or closest-to-trigger setups
        ranked = sorted(
            cards,
            key=lambda c: (
                1 if (c.get("trade_plan") or {}).get("entry_mode") == "ENTER NOW" else 0,
                1 if (c.get("trade_plan") or {}).get("entry_mode") == "WATCH BREAKOUT" else 0,
                (c.get("trade_plan") or {}).get("confidence_pct", 0),
                -float((c.get("carbon_telemetry") or {}).get("dist_to_trap_pct", 99.0)),
            ),
            reverse=True,
        )
        top_lines = []
        for c in ranked[:4]:
            tp = c.get("trade_plan") or {}
            mode = str(tp.get("entry_mode", "STAND ASIDE"))
            icon = "⚡" if mode == "ENTER NOW" else ("👀" if mode == "WATCH BREAKOUT" else "⚪")
            px_lbl = "Maker" if mode == "ENTER NOW" else "Trigger"
            px_val = tp.get("maker_limit_str", tp.get("safe_entry_str")) if mode == "ENTER NOW" else tp.get("safe_entry_str")
            eta = tp.get("entry_valid_window_str") if mode == "ENTER NOW" else tp.get("trigger_eta_str")
            top_lines.append(
                f"  {icon} *{c['symbol']}* (`{mode}` • {tp.get('side')}): {px_lbl} `{px_val}` _(Now `{c['price_str']}`)_ | ETA: _{eta}_"
            )

        eq = self.get_sizing_equity_usd()
        rk = float(getattr(self.config.risk, "compound_risk_pct", 2.0))
        return (
            f"☀️ *BTCC Daily Pulse — Bot Online ({now_str})*\n"
            f"• *Health*: `{feed_str}` • *Krypton V5 + Metals + Equities ({self.timeframe.upper()})*\n"
            f"• *Sizing*: `${eq:,.0f}` equity @ `{rk:.1f}%`/1R (`${max(0.75, eq * rk / 100.0):.2f}` risk/trade)\n"
            f"• *Fear & Greed*: {fng_str}{gate_note}\n"
            f"• *Markets*: {' | '.join(snap_bits)}\n"
            f"• {pos_line}\n"
            f"• *Closest Setups*:\n"
            + "\n".join(top_lines)
            + "\n\n💬 _Reply any ticker (`btc`, `aapl`, `nvda`), `/sheet` for all 12, `/balance 500` to sync equity, or `/digest off` to mute daily pulses._"
        )

    def maybe_send_daily_heartbeat_digest(self) -> bool:
        """Send one quiet Daily Pulse message per UTC day at/after `daily_digest_hour_utc` (default 13:00 UTC)."""
        if not self.daily_digest_enabled or not self.orchestrator.telegram.is_configured:
            return False
        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")
        if self.last_daily_digest_date == today_str:
            return False
        if now_utc.hour < int(self.daily_digest_hour_utc):
            return False
        try:
            msg = self.build_daily_heartbeat_digest()
            sent = self.orchestrator.telegram.send_message(msg)
            if sent:
                self.last_daily_digest_date = today_str
                return True
        except Exception:
            pass
        return False

    def trigger_backtest_async(self, symbol: str, timeframe: str) -> None:
        key = f"{symbol}_{timeframe}"
        if self.backtest_jobs.get(key, {}).get("status") == "RUNNING":
            return

        self.backtest_jobs[key] = {
            "status": "RUNNING",
            "started_at": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        }

        def _worker():
            try:
                res = self.orchestrator.researcher.run_research_sweep(
                    symbol=symbol, interval=timeframe, limit=1200
                )
                self.backtest_jobs[key] = {
                    "status": "COMPLETED",
                    "completed_at": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                    "best_metrics": res.get("best_metrics", {}),
                }
                self.run_single_scan()
            except Exception as e:
                self.backtest_jobs[key] = {
                    "status": "FAILED",
                    "error": str(e),
                }

        threading.Thread(target=_worker, daemon=True).start()

    def _resolve_all_symbols_from_text(self, text: str) -> List[str]:
        import re

        tl = text.lower()
        aliases = [
            ("BTCUSDT", ["btcusdt", "bitcoin", "btc"]),
            ("ETHUSDT", ["ethusdt", "ethereum", "ether", "eth"]),
            ("SOLUSDT", ["solusdt", "solana", "sol"]),
            ("XRPUSDT", ["xrpusdt", "ripple", "xrp"]),
            ("DOGEUSDT", ["dogeusdt", "dogecoin", "doge"]),
            ("SUIUSDT", ["suiusdt", "sui"]),
            ("XAUUSDT", ["xauusdt", "goldusdt", "gold", "xau"]),
            ("XAGUSDT", ["xagusdt", "silverusdt", "silver", "xag"]),
            ("PEPEUSDT", ["pepeusdt", "1000pepeusdt", "1000pepe", "pepe"]),
            ("AVAXUSDT", ["avaxusdt", "avalanche", "avax"]),
            ("WIFUSDT", ["wifusdt", "dogwifhat", "wif"]),
            ("INJUSDT", ["injusdt", "injective", "inj"]),
            ("GOOGLUSDT", ["googlusdt", "google", "googl", "alphabet"]),
            ("NVDAUSDT", ["nvdausdt", "nvidia", "nvda"]),
            ("AAPLUSDT", ["aaplusdt", "apple", "aapl"]),
            ("SPACEXUSDT", ["spacexusdt", "spcxusdt", "spacex", "space x", "spcx"]),
        ]
        found: List[str] = []
        for sym, words in aliases:
            for w in words:
                if re.search(rf"\b{w}\b", tl):
                    if sym not in found:
                        found.append(sym)
                    break
        # Also match any custom symbol currently in open_positions (e.g. ADAUSDT -> 'ada' / 'adausdt')
        for open_sym in list(self.orchestrator.execution.open_positions.keys()):
            if open_sym in found:
                continue
            base = open_sym.lower().removesuffix("usdt")
            if re.search(rf"\b(?:{re.escape(open_sym.lower())}|{re.escape(base)})\b", tl):
                found.append(open_sym)
        return found

    def _resolve_symbol_from_text(self, text: str) -> Optional[str]:
        matches = self._resolve_all_symbols_from_text(text)
        return matches[0] if matches else None

    def _format_single_coin_card(self, sym: str) -> str:
        if not self.asset_cards:
            self.run_single_scan()
        c = self.asset_cards.get(sym)
        if not c:
            return f"ℹ️ Could not find live data for `{sym}`."
        tp = c.get("trade_plan") or {}
        side = tp.get("side", "LONG")
        conf = tp.get("confidence_pct", 65)
        mode = tp.get("entry_mode", "WAIT FOR SAFE ENTRY")
        arrow = "📈" if side == "LONG" else "📉"
        icon = "🟢" if side == "LONG" else "🔴"
        open_pos = self.orchestrator.execution.open_positions.get(sym)
        pos_block = ""
        if open_pos is not None:
            open_pos.current_price = float(c.get("price") or open_pos.current_price)
            pnl_usd = open_pos.unrealized_pnl_usd()
            roe_pct = open_pos.unrealized_roe_pct()
            pos_block = (
                f"\n🟠 *YOUR OPEN POSITION*: `{open_pos.side}` ({open_pos.leverage}x)\n"
                f"• *Entry*: `{fmt_price(open_pos.entry_price)}` → *Now*: `{c.get('price_str')}` (`${pnl_usd:+.2f}` / `{roe_pct:+.1f}% ROE`)\n"
                f"• *Your Active Targets*: {self._targets_text(open_pos.tp1_price, open_pos.tp2_price)} | SL `{fmt_price(open_pos.stop_loss)}`\n"
            )
        entry_lbl = "Maker Limit Entry" if mode == "ENTER NOW" else "Resting Maker Trap"
        if self.orchestrator.is_krypton:
            ex_word = "below" if side == "LONG" else "above"
            chase_word = "above" if side == "LONG" else "below"
            eng_name = tp.get("engine") or "Krypton V5"
            close_lbl = (c.get("carbon_telemetry") or {}).get("decision_label") or f"{self.timeframe} candle close"
            m_usd = float(tp.get("margin_usd") or self.config.risk.margin_per_trade_usd)
            sl_usd = float(tp.get("actual_sl_loss_usd") or 0.0)
            pyr_m = float(tp.get("pyramid_add_margin_usd") or 0.0)
            sz_note = f"\n• *Sizing*: _{tp['sizing_note']}_" if tp.get("sizing_note") else ""
            if mode == "ENTER NOW":
                price_block = (
                    f"• *Price Suggestions (Delayed-Read Ladder)*:\n"
                    f"  ├ *Ideal Maker Limit*: `{tp.get('maker_limit_str', tp.get('safe_entry_str'))}` _(0.020% fee)_\n"
                    f"  ├ *Safe Entry Zone*: `{tp.get('safe_entry_low_str', tp.get('safe_entry_str'))} – {tp.get('safe_entry_high_str', tp.get('safe_entry_str'))}`\n"
                    f"  ├ *Do NOT Chase Past*: `{tp.get('max_chase_str', tp.get('safe_entry_str'))}` _(skip if {chase_word})_\n"
                    f"  ├ *Stop-Loss (SL)*: `{tp.get('sl_str')}` _(${m_usd:.0f} @ {tp.get('leverage', 5)}x • SL `${sl_usd:.2f}`)_\n"
                    + (
                        f"  └ *Pyramid Add (+2R)*: `{tp.get('pyramid_add_str')}` _(add +${pyr_m:.0f} & SL → BE `{tp.get('pyramid_be_stop_str')}`)_\n"
                        if tp.get("pyramid_add_str")
                        else ""
                    )
                )
                time_block = (
                    f"• *Time Estimations*:\n"
                    f"  ├ *Entry Valid*: `{tp.get('entry_valid_window_str', 'n/a')}` _(next close in `{tp.get('next_close_eta_str', 'n/a')}`)_\n"
                    f"  ├ *Est. +2R Window*: `{tp.get('expected_pyramid_eta_str', 'n/a')}`\n"
                    f"  └ *Typical Hold*: `Winners {tp.get('expected_hold_winner_str', 'n/a')}` | `Stops {tp.get('expected_stop_window_str', 'n/a')}`\n"
                )
            else:
                price_block = (
                    f"• *Price Suggestions ({'Watch' if mode == 'WATCH BREAKOUT' else 'Recovery'} Ladder)*:\n"
                    f"  ├ *Trigger ({close_lbl} {'above' if side == 'LONG' else 'below'})*: `{tp.get('safe_entry_str')}` _(Maker `{tp.get('maker_limit_str', tp.get('safe_entry_str'))}`)_\n"
                    f"  ├ *Max Chase After Trigger*: `{tp.get('max_chase_str', tp.get('safe_entry_str'))}`\n"
                    f"  ├ *Planned Stop-Loss*: `{tp.get('sl_str')}` _(${m_usd:.0f} @ {tp.get('leverage', 5)}x • SL `${sl_usd:.2f}`)_\n"
                    + (
                        f"  └ *Planned +2R Pyramid*: `{tp.get('pyramid_add_str')}` _(SL → BE `{tp.get('pyramid_be_stop_str')}`)_\n"
                        if tp.get("pyramid_add_str")
                        else ""
                    )
                )
                time_block = (
                    f"• *Time Estimations*:\n"
                    f"  ├ *Next Close*: `in {tp.get('next_close_eta_str', 'n/a')}` _({tp.get('next_close_utc', '')})_\n"
                    f"  ├ *Est. Trigger ETA*: `{tp.get('trigger_eta_str', 'n/a')}`\n"
                    f"  └ *Typical Hold (if triggered)*: `Winners {tp.get('expected_hold_winner_str', 'n/a')}` | `+2R {tp.get('expected_pyramid_eta_str', 'n/a')}`\n"
                )
            return (
                f"{icon} *{sym} ({self.timeframe.upper()}) — {side} {arrow} ({eng_name})*\n"
                f"• *Status*: `{mode}` _(Live Price: `${c.get('price_str')}` | {conf}% Conf)_\n"
                + price_block
                + time_block
                + (f"{sz_note.lstrip()}\n" if sz_note else "")
                + f"• *Exit*: _no fixed TP_ — trail stop + close if the {close_lbl} is {ex_word} the exit channel "
                f"_(milestones +3R `{tp.get('tp1_str')}` | +6R `{tp.get('tp2_str')}`)_\n"
                f"• *Why*: _{tp.get('simple_why', '')}_"
                + pos_block
                + f"\n\n💡 _Tell me e.g. \"I went {side.lower()} on {sym.replace('USDT', '')} at {tp.get('safe_entry_str')} {tp.get('leverage', 5)}x\" when you enter!_"
            )
        return (
            f"{icon} *{sym} ({self.timeframe.upper()}) — {side} {arrow} ({conf}% Confidence)*\n"
            f"• *Status*: `{mode}` _(Live Price: `${c.get('price_str')}`)_\n"
            f"• *{entry_lbl}*: `{tp.get('safe_entry_str')}` _(Post-Only 0.020% Fee)_\n"
            f"• *Take-Profit*: TP1 `{tp.get('tp1_str')}` _(55%)_ | TP2 `{tp.get('tp2_str')}` _(45% Runner)_\n"
            f"• *Stop-Loss (SL)*: `{tp.get('sl_str')}` _({tp.get('leverage', 5)}x Kelly Safe)_\n"
            f"• *Why*: _{tp.get('simple_why', '')}_"
            + pos_block
            + f"\n\n💡 _Tell me e.g. \"I went {side.lower()} on {sym.replace('USDT', '')} at {tp.get('safe_entry_str')} {tp.get('leverage', 5)}x\" when you enter!_"
        )

    def _targets_text(self, tp1: float, tp2: float) -> str:
        """Krypton has no fixed take-profit: show the trail/exit-channel rule and treat TP1/TP2 as info-only milestones."""
        if self.orchestrator.is_krypton:
            return (
                f"no fixed TP — trailing stop + exit when a {self.timeframe} candle closes through the exit channel "
                f"_(milestones `{fmt_price(tp1)}` / `{fmt_price(tp2)}`, info only)_"
            )
        return f"TP1 `{fmt_price(tp1)}` | TP2 `{fmt_price(tp2)}`"

    def _format_open_positions(self) -> str:
        self.orchestrator.execution._load_state()
        if not self.orchestrator.execution.open_positions:
            return (
                "📭 *No Open Positions Currently Tracked*\n"
                "• Tell me anytime in plain English when you enter a trade, e.g.:\n"
                "  _\"I went long on BTC at 74500 with 20x\"_\n"
                "  _\"Shorted SOL at 86.5\"_"
            )
        if not self.asset_cards:
            self.run_single_scan()
        lines = [f"🟠 *Your Active Tracked Positions ({len(self.orchestrator.execution.open_positions)})*:"]
        for sym, pos in self.orchestrator.execution.open_positions.items():
            card = self.asset_cards.get(sym)
            if card and card.get("price"):
                pos.current_price = float(card["price"])
            pnl_usd = pos.unrealized_pnl_usd()
            roe_pct = pos.unrealized_roe_pct()
            lines.append(
                f"\n🟠 *{sym} — {pos.side} ({pos.leverage}x)*\n"
                f"   • *Entry*: `{fmt_price(pos.entry_price)}` → *Now*: `{fmt_price(pos.current_price)}`\n"
                f"   • *Open PnL*: `${pnl_usd:+.2f}` (`{roe_pct:+.1f}% ROE` on `${pos.remaining_margin_usd:.0f}` margin)\n"
                f"   • *Targets*: {self._targets_text(pos.tp1_price, pos.tp2_price)} | SL `{fmt_price(pos.stop_loss)}`"
            )
        lines.append("\n👉 _Reply \"closed BTC\" or \"move BTC SL to 74000\" anytime to update!_")
        return "\n".join(lines)

    def build_simple_telegram_sheet(self, top_n: int = 15) -> str:
        """Build a simple, unified signal sheet identical to the live website."""
        if not self.asset_cards:
            self.run_single_scan()
        cards = list(self.asset_cards.values())
        cards.sort(
            key=lambda c: (
                1 if c["symbol"] in self.orchestrator.execution.open_positions else 0,
                1 if (c.get("trade_plan") or {}).get("entry_mode") == "ENTER NOW" else 0,
                (c.get("trade_plan") or {}).get("confidence_pct", 0),
            ),
            reverse=True,
        )
        tf_lbl = self.timeframe.upper()
        is_kr = self.orchestrator.is_krypton
        risk_pct = float(getattr(self.config.risk, "compound_risk_pct", 2.0))
        lines = (
            [
                f"🎯 *BTCC KRYPTON V5 + METALS + EQUITIES SIGNALS ({tf_lbl} • {len(cards)} Assets)*",
                f"_⚡ = active signal • 👀 = breakout watch • 🛡️/⚪ = stand aside • Risk: {risk_pct:.1f}% equity/1R • Alert Threshold: {self.alert_confidence_threshold}%+:_\n",
            ]
            if is_kr
            else [
                f"🎯 *BTCC CARBON V2 MAKER SIGNALS ({tf_lbl})*",
                f"_Alert Threshold: {self.alert_confidence_threshold}%+ Conf • Post-Only Maker Limits (0.020% Fee):_\n",
            ]
        )
        for c in cards[:top_n]:
            tp = c.get("trade_plan") or {}
            sym = c["symbol"]
            side = tp.get("side", "LONG")
            conf = tp.get("confidence_pct", 65)
            mode = tp.get("entry_mode", "SET MAKER LIMIT TRAP")
            is_open = sym in self.orchestrator.execution.open_positions
            icon = "🟠" if is_open else ("⚡" if mode == "ENTER NOW" else ("🟢" if side == "LONG" else "🔴"))
            lbl = f"{sym} (OPEN)" if is_open else sym
            arrow = "📈" if side == "LONG" else "📉"
            entry_tag = "Maker Entry" if mode == "ENTER NOW" else "Maker Trap"
            if is_kr:
                m_str = str(mode)
                is_paused = ("PAUSED" in m_str) or ("VETOED" in m_str)
                is_stand = ("STAND ASIDE" in m_str) or is_paused
                if mode == "ENTER NOW" or is_open:
                    icon = "🟠" if is_open else "⚡"
                elif is_paused:
                    icon = "🛡️"
                elif is_stand:
                    icon = "⚪"
                else:
                    icon = "👀"
                trig = "Maker" if mode == "ENTER NOW" else ("Trigger" if not is_stand else "Upside level")
                mode_txt = mode
                if mode == "ENTER NOW" and tp.get("portfolio_cap_skip") and not is_open:
                    r_ = self.config.risk
                    icon, mode_txt = "⛔", (
                        f"BREAKOUT — SKIP (limit {r_.max_concurrent_positions} open / "
                        f"{r_.max_long_positions} long / {r_.max_short_positions} short)"
                    )
                side_disp = "STAND ASIDE" if (is_stand and not is_open) else f"{side} {arrow}"
                m_usd = float(tp.get("margin_usd") or self.config.risk.margin_per_trade_usd)
                if mode == "ENTER NOW":
                    eta_bit = f" | Max Chase: `{tp.get('max_chase_str')}` | Valid: _{tp.get('entry_valid_window_str', '')}_"
                else:
                    eta_bit = f" | ETA: _{tp.get('trigger_eta_str', tp.get('next_close_eta_str', ''))}_"
                px_val = tp.get("maker_limit_str", tp.get("safe_entry_str")) if mode == "ENTER NOW" else tp.get("safe_entry_str")
                lines.append(
                    f"{icon} *{lbl}* — *{side_disp}* (`{mode_txt}`)\n"
                    f"   {trig}: `{px_val}` _(Now: `{c.get('price_str')}` | ${m_usd:.0f} @ {tp.get('leverage', 5)}x)_ | SL: `{tp.get('sl_str')}`{eta_bit}"
                )
                continue
            lines.append(
                f"{icon} *{lbl}* — *{side} {arrow}* (*{conf}% Conf*)\n"
                f"   {entry_tag}: `{tp.get('safe_entry_str')}` _(Now: `{c.get('price_str')}` | {tp.get('leverage', 5)}x)_\n"
                f"   TP1: `{tp.get('tp1_str')}` | TP2: `{tp.get('tp2_str')}` | SL: `{tp.get('sl_str')}`"
            )
        lines.append(
            "\n💬 _Reply any coin (e.g. `eth`, `nvda`, `aapl`) for its full Price Ladder & Time ETA, send a BTCC screenshot, or type `set risk to 2%` / `set threshold to 75%`_"
        )
        return "\n".join(lines)

    def handle_telegram_photo(self, img_bytes: bytes, mime_type: str = "image/jpeg", caption: str = "") -> str:
        """
        Parse a screenshot sent to Telegram (BTCC Positions screen, Order ticket, Closed PnL card, or Chart)
        using Gemini Vision and automatically track/update/sync open positions!
        """
        if not self.config.gemini_api_key:
            return "⚠️ `GEMINI_API_KEY` is required to read screenshots."

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.config.gemini_api_key)
            prompt = f"""
You are examining a mobile or desktop trading screenshot sent by the user (typically from the BTCC exchange app, TradingView, or another crypto/RWA platform).
User's optional caption: "{caption}"

Extract ALL trading positions or order tickets visible in the image.
Important BTCC / exchange conventions:
- "Buy" or green badge/direction = "LONG"; "Sell" or red badge/direction = "SHORT".
- "Open Price" / "Avg. Open Price" / "Entry Price" = entry_price.
- "Margin" / "Position Margin" = margin_usd.
- Leverage is usually shown like "20X", "50x", "100x", "5x".
- Common BTCC symbols: BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, SUIUSDT, XAUUSDT (Gold / GOLDUSDT), XAGUSDT (Silver / SILVERUSDT), GOOGLUSDT (Google / Alphabet), NVDAUSDT (Nvidia / NVDA), AAPLUSDT (Apple / AAPL), PEPEUSDT (1000PEPE), AVAXUSDT, WIFUSDT, INJUSDT, SPACEXUSDT (SpaceX / SPCX).
- If the screenshot is an exchange "Positions" tab showing ZERO open positions (e.g. "Positions (0)", "No Data", "No open positions"), set screen_type="EMPTY_POSITIONS" and positions=[].
- If the screenshot is a full exchange "Positions" list tab showing currently open positions, set screen_type="OPEN_POSITIONS".
- If the screenshot is a "Closed Position" / "Position History" / "Realized PnL" card or row (or the user caption says "closed"), set screen_type="CLOSED_PNL" and set is_closed=true (and exit_price if visible) for closed rows.
- If the screenshot is a single order entry ticket before execution, set screen_type="ORDER_TICKET".
- If the screenshot is ONLY a price chart with no position panel, set screen_type="CHART_ONLY" and fill chart_symbol and visual_summary.

Return ONLY valid JSON (no markdown fences) matching this exact structure:
{{
  "screen_type": "OPEN_POSITIONS" | "EMPTY_POSITIONS" | "CLOSED_PNL" | "ORDER_TICKET" | "CHART_ONLY",
  "positions": [
    {{
      "symbol_raw": "string (e.g. BTCUSDT, ETH, GOLD, SILVER, SOLUSDT)",
      "side": "LONG" | "SHORT",
      "entry_price": 0.0,
      "current_price": null,
      "exit_price": null,
      "leverage": 20,
      "margin_usd": null,
      "stop_loss": null,
      "take_profit": null,
      "liq_price": null,
      "is_closed": false
    }}
  ],
  "chart_symbol": "string or null",
  "visual_summary": "Brief 1-sentence summary of what is shown in the screenshot"
}}
"""
            resp = client.models.generate_content(
                model=self.config.gemini_model,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            raw_json = (resp.text or "").strip()
            if raw_json.startswith("```"):
                raw_json = raw_json.strip("`").removeprefix("json").strip()
            parsed = json.loads(raw_json)
        except Exception as e:
            return f"⚠️ Could not parse screenshot with Vision AI: `{e}`"

        if not self.asset_cards:
            self.run_single_scan()
        self.orchestrator.execution._load_state()

        screen_type = str(parsed.get("screen_type") or "OPEN_POSITIONS").upper()
        positions_list = parsed.get("positions") or []
        cap_lower = (caption or "").lower()
        force_close = any(w in cap_lower for w in ("close", "closed", "exit", "exited", "sold", "out")) or screen_type == "CLOSED_PNL"
        keep_others = any(w in cap_lower for w in ("add", "keep", "also"))
        # Full BTCC Positions screen syncs open positions automatically unless it's a single order ticket or user said 'add'
        sync_mode = (screen_type == "OPEN_POSITIONS" and not keep_others) or any(
            w in cap_lower for w in ("sync", "replace", "only")
        )

        # Case A: Screenshot shows an empty BTCC Positions tab ("Positions (0)" / "No Data")
        if screen_type == "EMPTY_POSITIONS" or (not positions_list and any(w in cap_lower for w in ("empty", "none", "clear", "closed all", "no positions"))):
            live_px = {s: float(c.get("price") or 0.0) for s, c in self.asset_cards.items() if c.get("price")}
            closed_recs = self.orchestrator.execution.close_all_manual(live_prices=live_px, reason="SCREENSHOT_EMPTY_SYNC")
            self._clear_symbol_position_cooldowns("ALL")
            self.push_state_to_git_async("chore(state): close all via empty BTCC positions screenshot [skip ci]")
            if closed_recs:
                summary = ", ".join(f"`{r.symbol}` (`${r.net_pnl_usd:+.2f}`)" for r in closed_recs)
                return f"✅ *Synced Empty BTCC Positions Screen*\n• Closed all tracked positions: {summary}"
            return "📭 *BTCC Positions Screen Confirmed Empty* — no active positions tracked."

        if not positions_list:
            chart_sym_raw = str(parsed.get("chart_symbol") or "")
            sym = self._resolve_symbol_from_text(chart_sym_raw) or self._resolve_symbol_from_text(caption)
            vis_note = parsed.get("visual_summary") or "Chart screenshot analyzed."
            if sym and force_close and sym in self.orchestrator.execution.open_positions:
                px = float((self.asset_cards.get(sym) or {}).get("price") or 0.0) or None
                rec = self.orchestrator.execution.close_position_manual(sym, exit_price=px, reason="SCREENSHOT_CLOSE")
                self._clear_symbol_position_cooldowns(sym)
                self.push_state_to_git_async(f"chore(state): close {sym} via screenshot [skip ci]")
                pnl_note = f" (`${rec.net_pnl_usd:+.2f}` / `{rec.roe_pct:+.1f}% ROE`)" if rec else ""
                return f"✅ *Closed `{sym}`*{pnl_note} — removed from active monitoring."
            if sym:
                return f"📸 *Screenshot Read*: _{vis_note}_\n\n" + self._format_single_coin_card(sym)
            return (
                f"📸 *Screenshot Analyzed*: _{vis_note}_\n"
                "• No open position rows were detected in the image. Make sure your Entry Price and Coin name are visible!"
            )

        seen_open_syms: List[str] = []
        reply_blocks: List[str] = [f"📸 *BTCC Screenshot Processed ({len(positions_list)} Position{'s' if len(positions_list) != 1 else ''})*"]

        for item in positions_list:
            sym_raw = str(item.get("symbol_raw") or "")
            sym = self._resolve_symbol_from_text(sym_raw)
            if not sym and sym_raw:
                clean_s = "".join(ch for ch in sym_raw.upper() if ch.isalnum())
                if not clean_s.endswith("USDT"):
                    clean_s += "USDT"
                sym = clean_s
            if not sym:
                continue

            is_closed = bool(item.get("is_closed")) or force_close
            if is_closed:
                exit_px = float(item.get("exit_price") or item.get("current_price") or (self.asset_cards.get(sym) or {}).get("price") or 0.0) or None
                rec = self.orchestrator.execution.close_position_manual(sym, exit_price=exit_px, reason="SCREENSHOT_CLOSED_PNL")
                self._clear_symbol_position_cooldowns(sym)
                if rec is not None:
                    reply_blocks.append(f"\n✅ *Closed `{sym}`* (`${rec.net_pnl_usd:+.2f}` / `{rec.roe_pct:+.1f}% ROE` — removed from active monitoring)")
                else:
                    reply_blocks.append(f"\nℹ️ *Closed `{sym}`* noted (was not in active tracker)")
                continue

            seen_open_syms.append(sym)
            card = self.asset_cards.get(sym) or {}
            tp_plan = card.get("trade_plan") or {}
            live_price = float(card.get("price") or item.get("current_price") or tp_plan.get("safe_entry") or 0.0)
            curr_atr = float(card.get("atr") or (live_price * 0.015) or 1.0)

            side = str(item.get("side") or tp_plan.get("side") or "LONG").upper()
            if side not in ("LONG", "SHORT"):
                side = "LONG"

            entry_p = float(item.get("entry_price") or 0.0)
            if entry_p <= 0:
                entry_p = live_price if live_price > 0 else float(tp_plan.get("safe_entry") or 1.0)

            lev = int(item.get("leverage") or tp_plan.get("leverage") or self.config.risk.default_leverage)
            lev = max(1, min(500, lev))
            margin = float(item.get("margin_usd") or self.config.risk.margin_per_trade_usd)

            # Calculate recommended SL / TP1 / TP2
            is_kr_pos = self.orchestrator.is_krypton
            kr_p = live_params_for(self.timeframe) if is_kr_pos else None
            if (
                tp_plan
                and tp_plan.get("side") == side
                and tp_plan.get("safe_entry")
                and abs(entry_p - float(tp_plan["safe_entry"])) / max(entry_p, 1e-9) < 0.015
            ):
                sl = float(tp_plan["sl"])
                tp1 = float(tp_plan["tp1"])
                tp2 = float(tp_plan["tp2"])
            elif is_kr_pos and kr_p is not None:
                r_dist = max(kr_p.init_stop_atr * curr_atr, kr_p.min_stop_pct * entry_p)
                if side == "LONG":
                    sl = entry_p - r_dist
                    tp1 = entry_p + 3.0 * r_dist
                    tp2 = entry_p + 6.0 * r_dist
                else:
                    sl = entry_p + r_dist
                    tp1 = entry_p - 3.0 * r_dist
                    tp2 = entry_p - 6.0 * r_dist
            else:
                if side == "LONG":
                    sl = entry_p - 1.5 * curr_atr
                    tp1 = entry_p + 1.8 * curr_atr
                    tp2 = entry_p + 3.2 * curr_atr
                else:
                    sl = entry_p + 1.5 * curr_atr
                    tp1 = entry_p - 1.8 * curr_atr
                    tp2 = entry_p - 3.2 * curr_atr

            if item.get("stop_loss") and float(item["stop_loss"]) > 0:
                sl = float(item["stop_loss"])
            if item.get("take_profit") and float(item["take_profit"]) > 0:
                tp1 = float(item["take_profit"])

            liq = (
                float(item["liq_price"])
                if (item.get("liq_price") and float(item["liq_price"]) > 0)
                else (entry_p * (1.0 - 0.90 / lev) if side == "LONG" else entry_p * (1.0 + 0.90 / lev))
            )

            pos = OpenPosition(
                position_id=f"screenshot-{sym.lower()}-{int(time.time())}",
                symbol=sym,
                side=side,
                entry_price=entry_p,
                current_price=live_price if live_price > 0 else entry_p,
                stop_loss=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                leverage=lev,
                initial_margin_usd=margin,
                remaining_margin_usd=margin,
                notional_usd=margin * lev,
                liq_price=liq,
                opened_at=datetime.now(timezone.utc).isoformat(),
                sentiment_decision="SCREENSHOT_BTCC_SYNC",
                sentiment_reasoning="Imported from Telegram BTCC Screenshot",
                archetype="KRYPTON_TREND_BREAKOUT" if is_kr_pos else "CARBON_ABSORPTION_REVERSAL",
                order_type="MARKET_ON_CANDLE_CLOSE" if is_kr_pos else "POST_ONLY_LIMIT",
                partial_frac=0.0 if is_kr_pos else 0.48,
                trail_atr_mult=float(kr_p.trail_atr) if (is_kr_pos and kr_p is not None) else 1.75,
                peak_favorable_price=entry_p,
                initial_risk_dist=abs(float(entry_p) - float(sl)),
            )
            self.orchestrator.execution.open_positions[sym] = pos
            self.pending_alert_slots.pop(sym, None)
            pnl_usd = pos.unrealized_pnl_usd()
            roe_pct = pos.unrealized_roe_pct()

            model_side = tp_plan.get("side", side)
            model_conf = tp_plan.get("confidence_pct", 65)
            align_note = (
                f"✅ Aligned with our *{model_conf}% {model_side}* signal"
                if model_side == side
                else f"⚠️ Caution: 4H model leans *{model_side} ({model_conf}% Conf)* — keep SL tight"
            )
            reply_blocks.append(
                f"\n🟠 *{sym} — {side} ({lev}x)*\n"
                f"   • *Entry*: `{fmt_price(entry_p)}` → *Live*: `{fmt_price(pos.current_price)}` (`${pnl_usd:+.2f}` / `{roe_pct:+.1f}% ROE`)\n"
                f"   • *Exit plan*: {self._targets_text(tp1, tp2)}\n"
                f"   • *Set SL*: `{fmt_price(sl)}` _(${margin:.0f} margin)_\n"
                f"   • *AI Check*: {align_note}"
            )

        if sync_mode and seen_open_syms:
            removed = [s for s in list(self.orchestrator.execution.open_positions.keys()) if s not in seen_open_syms]
            for s in removed:
                px = float((self.asset_cards.get(s) or {}).get("price") or 0.0) or None
                self.orchestrator.execution.close_position_manual(s, exit_price=px, reason="SCREENSHOT_SYNC_CLOSED")
                self._clear_symbol_position_cooldowns(s)
            if removed:
                reply_blocks.append(f"\n🧹 *Synced with BTCC Screen*: Closed `{', '.join(removed)}` (no longer open in screenshot).")

        self.orchestrator.execution.touch_positions_version()
        self.push_state_to_git_async("chore(state): sync BTCC screenshot positions [skip ci]")
        if seen_open_syms:
            reply_blocks.append(
                "\n🔔 _Monitoring active positions 24/7 — tap *✅ Mark Closed* below anytime you exit!_"
            )
        return "\n".join(reply_blocks)

    def handle_telegram_command(self, cmd_text: str) -> str:
        """
        Unified Telegram command & Natural-Language Chat handler.
        Understands both /slash commands and plain-English position / threshold messages.
        """
        import re

        raw = (cmd_text or "").strip()
        if not raw:
            return ""
        tl = raw.lower()
        parts = raw.split()
        cmd = parts[0].lower()

        # 1. Alert Threshold Control (slash or natural language)
        is_threshold_msg = (
            cmd in ("/threshold", "/alert", "/alerts")
            or "threshold" in tl
            or re.search(r"\b(?:alert|alerts|notify)\b.*\b(?:\d{2}\s*%|above|over|at|below|under|confidence|conf)\b", tl)
            or re.search(r"\b(?:confidence|conf)\b.*\b(?:threshold|alert|alerts|minimum|min)\b", tl)
        )
        if is_threshold_msg:
            m_num = re.search(r"\b(\d{2})\s*%?", tl)
            if m_num:
                new_thresh = max(30, min(99, int(m_num.group(1))))
                self.alert_confidence_threshold = new_thresh
                self._save_alert_cache()
                if not self.asset_cards:
                    self.run_single_scan()
                self.push_state_to_git_async(f"chore(state): update alert threshold to {new_thresh}% [skip ci]")
                qualifying = [
                    f"{c['symbol']} ({c['trade_plan']['confidence_pct']}% {c['trade_plan']['side']})"
                    for c in self.asset_cards.values()
                    if (c.get("trade_plan") or {}).get("confidence_pct", 0) >= new_thresh
                ]
                qual_str = ", ".join(qualifying) if qualifying else "None right now (monitoring 24/7)"
                return (
                    f"🔔 *Alert Threshold Updated to `{new_thresh}%` Confidence!*\n"
                    f"• You will now receive automatic push alerts whenever a setup reaches *{new_thresh}%+ confidence*.\n"
                    f"• *Currently ≥ {new_thresh}%*: `{qual_str}`"
                )
            return (
                f"🔔 *Current Alert Threshold*: `{self.alert_confidence_threshold}% Confidence`\n"
                "• To change it, just reply e.g. _\"set alert threshold to 75%\"_ or `/threshold 75`."
            )

        # 1b. Dynamic Compounding Risk % Control (/risk 2.5 or "set risk to 2.5%")
        is_risk_msg = (
            cmd in ("/risk", "/compound")
            or bool(re.search(r"\b(?:set|change|update)?\s*(?:compound\s*)?risk\b.*\b\d+(?:\.\d+)?\s*%?", tl))
        )
        if is_risk_msg:
            m_rk = re.search(r"(\d+(?:\.\d+)?)\s*%?", tl)
            if m_rk:
                new_rk = round(max(0.5, min(5.0, float(m_rk.group(1)))), 2)
                self.config.risk.compound_risk_pct = new_rk
                self._save_alert_cache()
                self.run_single_scan()
                self.push_state_to_git_async(f"chore(state): update compound risk to {new_rk:.1f}% [skip ci]")
                eq = self.get_sizing_equity_usd()
                return (
                    f"⚖️ *Dynamic Compounding Risk Updated to `{new_rk:.1f}%` of Equity per 1R!*\n"
                    f"• *Sizing Equity*: `${eq:,.2f}` → *Target 1R Risk*: `${max(0.75, eq * new_rk / 100.0):.2f}`/trade\n"
                    f"• *Turtle Pyramid (+2R)*: automatically suggests adding `+0.75R` and raising SL to breakeven.\n"
                    f"• _Change your BTCC balance anytime with `/balance 500` (allowed risk: `0.5%`–`5.0%`)._"
                )
            cur_rk = float(getattr(self.config.risk, "compound_risk_pct", 2.0))
            eq = self.get_sizing_equity_usd()
            return (
                f"⚖️ *Current Dynamic Risk*: `{cur_rk:.1f}%` of equity (`${eq:,.2f}` → `${max(0.75, eq * cur_rk / 100.0):.2f}` per 1R)\n"
                "• To change risk: _\"set risk to 2.5%\"_ or `/risk 2.5`.\n"
                "• To set your BTCC balance: _\"my balance is 500\"_ or `/balance 500`."
            )

        # 1c. Live BTCC Equity Balance for Dynamic Compounding (/balance 500 or "my balance is $500")
        is_bal_msg = (
            cmd in ("/balance", "/equity")
            or bool(re.search(r"\b(?:my\s+|set\s+|update\s+)?(?:btcc\s+|account\s+)?(?:balance|equity)\b", tl))
        )
        if is_bal_msg:
            m_bal = re.search(r"\$?(\d+(?:,\d{3})*(?:\.\d+)?)", tl)
            if m_bal:
                new_bal = round(max(10.0, float(m_bal.group(1).replace(",", ""))), 2)
                self.sizing_equity_usd = new_bal
                self._save_alert_cache()
                self.run_single_scan()
                self.push_state_to_git_async(f"chore(state): update sizing balance to ${new_bal:.0f} [skip ci]")
                cur_rk = float(getattr(self.config.risk, "compound_risk_pct", 2.0))
                return (
                    f"💰 *Sizing Equity Updated to `${new_bal:,.2f}`!*\n"
                    f"• *Dynamic 1R Risk (`{cur_rk:.1f}%`)*: `${max(0.75, new_bal * cur_rk / 100.0):.2f}` per trade\n"
                    f"• *Auto-Compounding*: All future entry alerts & +2R pyramid sizes now scale automatically with your equity."
                )
            eq = self.get_sizing_equity_usd()
            cur_rk = float(getattr(self.config.risk, "compound_risk_pct", 2.0))
            return (
                f"💰 *Current Sizing Equity*: `${eq:,.2f}` (`{cur_rk:.1f}%` risk = `${max(0.75, eq * cur_rk / 100.0):.2f}`/1R)\n"
                "• Reply e.g. _\"my balance is 500\"_ or `/balance 500` to sync your BTCC balance."
            )

        # 1d. Daily Heartbeat Digest control (/digest on | off | now)
        if cmd in ("/digest", "/pulse", "/heartbeat") or re.search(r"\b(?:daily\s+(?:digest|pulse|heartbeat)|mute\s+digest)\b", tl):
            if re.search(r"\b(?:off|mute|stop|disable|pause)\b", tl):
                self.daily_digest_enabled = False
                self._save_alert_cache()
                self.push_state_to_git_async("chore(live-state): disable daily digest")
                return "🔕 *Daily Heartbeat Digest Muted.* You'll still receive all live entry, +2R pyramid, and exit alerts. Reply `/digest on` anytime to re-enable."
            if re.search(r"\b(?:on|enable|resume|unmute)\b", tl):
                self.daily_digest_enabled = True
                self._save_alert_cache()
                self.push_state_to_git_async("chore(live-state): enable daily digest")
                return f"☀️ *Daily Heartbeat Digest Enabled* (1×/day around `{self.daily_digest_hour_utc:02d}:00 UTC`). Reply `/digest now` anytime for an instant pulse."
            if not self.asset_cards:
                self.run_single_scan()
            return self.build_daily_heartbeat_digest()

        # 2. Timeframe Switch via Chat
        tf_match = re.search(r"\b(?:timeframe|tf|chart|switch to)\s+(5m|15m|1h|4h|1d|1w|1m|1mo)\b", tl)
        if cmd == "/tf" and len(parts) >= 2:
            tf_val = parts[1]
        elif tf_match:
            tf_val = tf_match.group(1)
        else:
            tf_val = None
        if tf_val:
            norm_tf = "1M" if tf_val.lower() in ("1m", "1mo", "monthly") and "month" in tl else tf_val
            if norm_tf in ("5m", "15m", "1h", "4h", "1d", "1w", "1M"):
                self.timeframe = norm_tf
                self.run_single_scan()
                self.push_state_to_git_async(f"chore(state): switch timeframe to {self.timeframe} [skip ci]")
                return f"⏱️ *Switched Chart Timeframe to `{self.timeframe.upper()}`*\n\n" + self.build_simple_telegram_sheet(top_n=8)

        # 3. Close / Exit Position via Natural Language, 1-Tap Button, or /close
        self.orchestrator.execution._load_state()
        all_syms_in_msg = self._resolve_all_symbols_from_text(raw)
        sym_in_msg = all_syms_in_msg[0] if all_syms_in_msg else None
        is_close_intent = (
            cmd in ("/close", "/exit", "/clear", "/flat")
            or bool(
                re.search(
                    r"\b(?:close|closed|closing|exit|exited|exiting|out of|i'm out|im out|all out|got out|stopped out|stop hit|sl hit|tp hit|hit sl|hit tp|took profit|took profits|cashed out|sold|covered|cut|flat|no positions|no open positions|nothing open|clear positions|clear all|remove|cancel|liquidated|done with)\b",
                    tl,
                )
            )
        )
        if is_close_intent:
            wants_close_all = bool(
                re.search(
                    r"\b(?:all|everything|both|every|all out|i'm out|im out|flat|no positions|no open positions|nothing open|clear|my positions|my trades)\b",
                    tl,
                )
            ) and not all_syms_in_msg
            live_px = {s: float(c.get("price") or 0.0) for s, c in self.asset_cards.items() if c.get("price")}

            if wants_close_all:
                if not self.orchestrator.execution.open_positions:
                    return "📭 *No open positions currently tracked* — you're already flat!"
                recs = self.orchestrator.execution.close_all_manual(live_prices=live_px, reason="MANUAL_CLOSE_ALL")
                if recs:
                    self.sizing_equity_usd = round(max(10.0, self.get_sizing_equity_usd() + sum(r.net_pnl_usd for r in recs)), 2)
                    self._save_alert_cache()
                self._clear_symbol_position_cooldowns("ALL")
                self.push_state_to_git_async("chore(state): close all manual positions [skip ci]")
                closed_summary = ", ".join(
                    f"`{r.symbol}` (`${r.net_pnl_usd:+.2f}` / `{r.roe_pct:+.1f}%`)" for r in recs
                )
                return f"✅ *Closed All Tracked Positions ({len(recs)})*:\n• {closed_summary}"

            # Parse optional explicit exit price (e.g. "closed ETH at 2062" or "sold nvda @ 171.5")
            explicit_exit_m = re.search(r"\b(?:at|@|for|price|exit)\s*\$?(\d+(?:\.\d+)?)", tl)
            explicit_exit_px = float(explicit_exit_m.group(1)) if explicit_exit_m else None

            target_syms = list(all_syms_in_msg)
            if not target_syms and len(self.orchestrator.execution.open_positions) == 1:
                target_syms = [next(iter(self.orchestrator.execution.open_positions.keys()))]

            if target_syms:
                closed_msgs: List[str] = []
                not_open: List[str] = []
                for t_sym in target_syms:
                    if t_sym in self.orchestrator.execution.open_positions:
                        pos_ref = self.orchestrator.execution.open_positions[t_sym]
                        ref_px = live_px.get(t_sym) or pos_ref.current_price or pos_ref.entry_price
                        use_px = (
                            explicit_exit_px
                            if (
                                explicit_exit_px is not None
                                and len(target_syms) == 1
                                and (ref_px <= 0 or 0.15 * ref_px <= explicit_exit_px <= 6.0 * ref_px)
                            )
                            else (live_px.get(t_sym) or None)
                        )
                        rec = self.orchestrator.execution.close_position_manual(
                            t_sym, exit_price=use_px, reason="MANUAL_CLOSE"
                        )
                        if rec is not None:
                            self.sizing_equity_usd = round(max(10.0, self.get_sizing_equity_usd() + rec.net_pnl_usd), 2)
                            self._save_alert_cache()
                        self._clear_symbol_position_cooldowns(t_sym)
                        if rec is not None:
                            closed_msgs.append(
                                f"✅ *Closed `{t_sym}`* @ `{fmt_price(rec.exit_price)}` "
                                f"(`${rec.net_pnl_usd:+.2f}` / `{rec.roe_pct:+.1f}% ROE`)"
                            )
                    else:
                        not_open.append(t_sym)
                if closed_msgs:
                    self.push_state_to_git_async(f"chore(state): close {','.join(target_syms)} [skip ci]")
                    rem_cnt = len(self.orchestrator.execution.open_positions)
                    rem_note = f"\n• _Remaining open positions: `{rem_cnt}`_" if rem_cnt else "\n• _All tracked positions are now flat (`0` open)._"
                    return "\n".join(closed_msgs) + rem_note
                return f"ℹ️ `{', '.join(not_open)}` is not currently in your open positions."

            if not self.orchestrator.execution.open_positions:
                return "📭 *No open positions currently tracked* — you're already flat!"

            open_list = ", ".join(f"`{s}`" for s in self.orchestrator.execution.open_positions.keys())
            return (
                f"🟠 *Which position did you close?* ({open_list})\n"
                "• Tap a *✅ Mark Closed* button below, or reply e.g. `closed all`!"
            )

        # 4. Update SL / TP on an Already-Open Position (e.g. "move BTC sl to 73800")
        is_modify_open = (
            sym_in_msg in self.orchestrator.execution.open_positions
            and bool(re.search(r"\b(?:move|moved|update|updated|set|change|changed|trail)\b", tl))
            and bool(re.search(r"\b(?:sl|stop|tp|tp1|tp2|target)\b", tl))
            and not bool(re.search(r"\b(?:went|bought|shorted|entered|opened|took)\b", tl))
        )
        if is_modify_open and sym_in_msg:
            pos = self.orchestrator.execution.open_positions[sym_in_msg]
            sl_m = re.search(r"\b(?:sl|stop(?:\s*loss)?)\s*(?:to|at|@|:|=)?\s*\$?(\d+(?:\.\d+)?)", tl)
            tp2_m = re.search(r"\btp2\s*(?:to|at|@|:|=)?\s*\$?(\d+(?:\.\d+)?)", tl)
            tp1_m = re.search(r"\b(?:tp1?|take\s*profit|target)\s*(?:to|at|@|:|=)?\s*\$?(\d+(?:\.\d+)?)", tl)
            changes = []
            if sl_m:
                pos.stop_loss = float(sl_m.group(1))
                changes.append(f"SL → `{fmt_price(pos.stop_loss)}`")
            if tp1_m:
                pos.tp1_price = float(tp1_m.group(1))
                changes.append(f"TP1 → `{fmt_price(pos.tp1_price)}`")
            if tp2_m:
                pos.tp2_price = float(tp2_m.group(1))
                changes.append(f"TP2 → `{fmt_price(pos.tp2_price)}`")
            if changes:
                self.orchestrator.execution.touch_positions_version()
                self.push_state_to_git_async(f"chore(state): update {sym_in_msg} targets [skip ci]")
                return (
                    f"🟠 *Updated Open Position: {sym_in_msg} ({pos.side})*\n"
                    f"• *Changes*: {', '.join(changes)}\n"
                    f"• *Current Levels*: Entry `{fmt_price(pos.entry_price)}` | TP1 `{fmt_price(pos.tp1_price)}` | TP2 `{fmt_price(pos.tp2_price)}` | SL `{fmt_price(pos.stop_loss)}`"
                )

        # 5. Open / Track a Position via Natural Language or /track
        has_entry_intent = (
            cmd == "/track"
            or bool(
                re.search(
                    r"\b(?:long|longed|short|shorted|bought|buy|buying|sell|selling|entered|enter|took|taking|opened|open|in on|i'm in|im in|track|tracking|position)\b",
                    tl,
                )
            )
        )
        if sym_in_msg and has_entry_intent:
            if not self.asset_cards:
                self.run_single_scan()
            card = self.asset_cards.get(sym_in_msg) or {}
            tp_plan = card.get("trade_plan") or {}
            live_price = float(card.get("price") or tp_plan.get("safe_entry") or 0.0)
            curr_atr = float(card.get("atr") or (live_price * 0.015) or 1.0)

            # Determine Side
            if re.search(r"\b(?:short|shorted|selling|sell|puts|bear)\b", tl):
                side = "SHORT"
            elif re.search(r"\b(?:long|longed|bought|buy|buying|calls|bull)\b", tl):
                side = "LONG"
            else:
                side = str(tp_plan.get("side") or "LONG").upper()

            # Extract optional custom SL, TP1, TP2, Leverage, Margin
            work_text = re.sub(r"\b1000pepe\b", "pepe", tl)
            sl_m = re.search(r"\b(?:sl|stop(?:\s*loss)?)\s*(?:at|@|to|:|=)?\s*\$?(\d+(?:\.\d+)?)", work_text)
            tp2_m = re.search(r"\btp2\s*(?:at|@|to|:|=)?\s*\$?(\d+(?:\.\d+)?)", work_text)
            tp1_m = re.search(r"\b(?:tp1?|take\s*profit|target)\s*(?:at|@|to|:|=)?\s*\$?(\d+(?:\.\d+)?)", work_text)
            lev_m = re.search(r"\b(\d{1,3})\s*x\b|\bleverage\s*(?:of\s*|at\s*|:|=)?\s*(\d{1,3})\b", work_text)
            margin_m = re.search(r"\b(?:margin\s*\$?(\d+(?:\.\d+)?)|\$(\d+(?:\.\d+)?)\s*margin)\b", work_text)

            lev = int(lev_m.group(1) or lev_m.group(2)) if lev_m else int(tp_plan.get("leverage") or self.config.risk.default_leverage)
            lev = max(1, min(500, lev))
            margin = float(margin_m.group(1) or margin_m.group(2)) if margin_m else float(self.config.risk.margin_per_trade_usd)

            # Remove matched substrings before searching for entry price
            cleaned_for_entry = work_text
            for m_obj in (sl_m, tp2_m, tp1_m, lev_m, margin_m):
                if m_obj:
                    cleaned_for_entry = cleaned_for_entry.replace(m_obj.group(0), " ")

            entry_p: Optional[float] = None
            # Explicit 'at / @ / entry' price
            explicit_entry_m = re.search(r"\b(?:at|@|entry|from|around|price)\s*\$?(\d+(?:\.\d+)?)", cleaned_for_entry)
            if explicit_entry_m:
                cand = float(explicit_entry_m.group(1))
                if live_price <= 0 or (0.15 * live_price <= cand <= 6.0 * live_price):
                    entry_p = cand
            if entry_p is None:
                # Any remaining number in the message that looks like a valid asset price
                for num_str in re.findall(r"\$?(\d+(?:\.\d+)?)", cleaned_for_entry):
                    cand = float(num_str)
                    if live_price > 0 and (0.20 * live_price <= cand <= 5.0 * live_price):
                        entry_p = cand
                        break
                    elif live_price <= 0 and cand > 0:
                        entry_p = cand
                        break
            if entry_p is None or entry_p <= 0:
                entry_p = live_price if live_price > 0 else float(tp_plan.get("safe_entry") or 1.0)

            # Compute default SL / TP1 / TP2 around entry_p
            is_kr_pos = self.orchestrator.is_krypton
            kr_p = live_params_for(self.timeframe) if is_kr_pos else None
            if (
                tp_plan
                and tp_plan.get("side") == side
                and tp_plan.get("safe_entry")
                and abs(entry_p - float(tp_plan["safe_entry"])) / max(entry_p, 1e-9) < 0.012
            ):
                sl = float(tp_plan["sl"])
                tp1 = float(tp_plan["tp1"])
                tp2 = float(tp_plan["tp2"])
            elif is_kr_pos and kr_p is not None:
                r_dist = max(kr_p.init_stop_atr * curr_atr, kr_p.min_stop_pct * entry_p)
                if side == "LONG":
                    sl = entry_p - r_dist
                    tp1 = entry_p + 3.0 * r_dist
                    tp2 = entry_p + 6.0 * r_dist
                else:
                    sl = entry_p + r_dist
                    tp1 = entry_p - 3.0 * r_dist
                    tp2 = entry_p - 6.0 * r_dist
            else:
                if side == "LONG":
                    sl = entry_p - 1.5 * curr_atr
                    tp1 = entry_p + 1.8 * curr_atr
                    tp2 = entry_p + 3.2 * curr_atr
                else:
                    sl = entry_p + 1.5 * curr_atr
                    tp1 = entry_p - 1.8 * curr_atr
                    tp2 = entry_p - 3.2 * curr_atr

            if sl_m:
                sl = float(sl_m.group(1))
            if tp1_m:
                tp1 = float(tp1_m.group(1))
            if tp2_m:
                tp2 = float(tp2_m.group(1))

            liq = entry_p * (1.0 - 0.90 / lev) if side == "LONG" else entry_p * (1.0 + 0.90 / lev)
            pos = OpenPosition(
                position_id=f"manual-{sym_in_msg.lower()}-{int(time.time())}",
                symbol=sym_in_msg,
                side=side,
                entry_price=entry_p,
                current_price=live_price if live_price > 0 else entry_p,
                stop_loss=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                leverage=lev,
                initial_margin_usd=margin,
                remaining_margin_usd=margin,
                notional_usd=margin * lev,
                liq_price=liq,
                opened_at=datetime.now(timezone.utc).isoformat(),
                sentiment_decision="MANUAL_BTCC_TRADE",
                sentiment_reasoning=f"Reported via Telegram: {raw[:80]}",
                archetype="KRYPTON_TREND_BREAKOUT" if is_kr_pos else "CARBON_ABSORPTION_REVERSAL",
                order_type="MARKET_ON_CANDLE_CLOSE" if is_kr_pos else "POST_ONLY_LIMIT",
                partial_frac=0.0 if is_kr_pos else 0.48,
                trail_atr_mult=float(kr_p.trail_atr) if (is_kr_pos and kr_p is not None) else 1.75,
                peak_favorable_price=entry_p,
                initial_risk_dist=abs(float(entry_p) - float(sl)),
            )
            self.orchestrator.execution.open_positions[sym_in_msg] = pos
            self.pending_alert_slots.pop(sym_in_msg, None)
            self.orchestrator.execution.touch_positions_version()
            self.push_state_to_git_async(f"chore(state): track manual {sym_in_msg} position [skip ci]")
            pnl_usd = pos.unrealized_pnl_usd()
            roe_pct = pos.unrealized_roe_pct()
            return (
                f"🟠 *Position Tracked: {sym_in_msg} — {side} ({lev}x)*\n"
                f"• *Your Entry*: `{fmt_price(entry_p)}` _(Live: `{fmt_price(pos.current_price)}` | `${pnl_usd:+.2f}` / `{roe_pct:+.1f}% ROE`)_\n"
                f"• *Exit plan*: {self._targets_text(tp1, tp2)}\n"
                f"• *Stop-Loss (SL)*: `{fmt_price(sl)}`\n"
                f"• _Monitoring 24/7 — tap *✅ Mark Closed* below or reply \"closed {sym_in_msg.replace('USDT', '')}\" anytime you exit!_"
            )

        # 6. Check Open Positions (/positions or natural language)
        if cmd == "/positions" or re.search(r"\b(?:my positions|open positions|my trades|what am i in|active trades|positions)\b", tl):
            return self._format_open_positions()

        # 7. Single-Coin Check (e.g. "how is btc?", "sol", "what about gold?")
        if sym_in_msg and cmd not in ("/backtest",):
            return self._format_single_coin_card(sym_in_msg)

        # 8. Scan / Signals / Status / Help
        if cmd in ("/scan", "/prices", "/sheet", "/signals", "/start") or re.search(
            r"\b(?:scan|signals|sheet|prices|what looks good|best trades|setups|market|update)\b", tl
        ):
            self.run_single_scan()
            return self.build_simple_telegram_sheet()

        if cmd == "/status" or re.search(r"\b(?:status|hi|hello|hey|help|commands)\b", tl):
            self.run_single_scan()
            return (
                f"📊 *BTCC Cloud Bot Status ({self.timeframe.upper()} Chart)*\n"
                f"• *Last Scan*: `{self.last_scan_ts}`\n"
                f"• *Alert Threshold*: `{self.alert_confidence_threshold}%+ Confidence`\n"
                f"• *Open Positions*: `{len(self.orchestrator.execution.open_positions)}`\n\n"
                + self.build_simple_telegram_sheet(top_n=6)
                + "\n\n📖 *What You Can Say Anytime:*\n"
                "• _\"I went long on BTC at 74500 with 20x\"_\n"
                "• _\"Shorted SOL at 86.5, sl 89 tp 81\"_\n"
                "• _\"Closed my BTC trade\"_ or _\"My positions\"_\n"
                "• _\"Set alert threshold to 75%\"_\n"
                "• _\"How is ETH looking?\"_ or _\"Signals\"_"
            )

        return self.orchestrator.handle_telegram_command(cmd_text)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>BTCC AI Trading Agent — Live Control Center</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131b2e;
    --panel-alt: #19233c;
    --border: #263554;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --green: #10b981;
    --green-bg: rgba(16, 185, 129, 0.14);
    --red: #f43f5e;
    --red-bg: rgba(244, 63, 94, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --blue: #38bdf8;
    --blue-bg: rgba(56, 189, 248, 0.14);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.45;
    padding: 18px 24px 40px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 18px;
  }
  .brand h1 {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .pulse-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 10px var(--green);
    display: inline-block;
  }
  .brand p { color: var(--muted); font-size: 0.85rem; margin-top: 2px; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  button, select, input {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 12px;
    border-radius: 6px;
    font-size: 0.85rem;
  }
  button {
    cursor: pointer;
    font-weight: 600;
    transition: all 0.15s ease;
  }
  button:hover { border-color: var(--blue); background: #223052; }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #059669; border-color: #10b981; color: #fff; }
  button.danger { background: #e11d48; border-color: #f43f5e; color: #fff; }

  .section-title {
    font-size: 0.95rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin: 18px 0 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  /* System Health Grid */
  .health-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }
  .health-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }
  .health-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .badge {
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
  }
  .badge.ok { background: var(--green-bg); color: var(--green); border: 1px solid rgba(16,185,129,0.35); }
  .badge.warn { background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245,158,11,0.35); }
  .badge.err { background: var(--red-bg); color: var(--red); border: 1px solid rgba(244,63,94,0.35); }
  .health-status { font-size: 0.92rem; font-weight: 700; margin-bottom: 4px; }
  .health-detail { font-size: 0.78rem; color: var(--muted); }

  /* Asset Recommendation Cards */
  .cards-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }
  .asset-card {
    background: var(--panel);
    border: 2px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .asset-card.rec-green { border-color: var(--green); box-shadow: 0 0 20px rgba(16, 185, 129, 0.12); }
  .asset-card.rec-red { border-color: var(--red); box-shadow: 0 0 20px rgba(244, 63, 94, 0.12); }
  .asset-card.rec-amber-short, .asset-card.rec-amber-long { border-color: var(--amber); }

  .asset-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
  }
  .symbol-title {
    font-size: 1.2rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .cat-pill {
    font-size: 0.7rem;
    padding: 2px 6px;
    border-radius: 4px;
    background: var(--panel-alt);
    color: var(--muted);
    font-weight: 600;
  }
  .price-box { text-align: right; }
  .price-val { font-size: 1.25rem; font-weight: 800; font-family: monospace; }
  .sub-metrics { font-size: 0.76rem; color: var(--muted); }

  .rec-banner {
    padding: 10px 12px;
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .rec-banner.green { background: var(--green-bg); border: 1px solid var(--green); }
  .rec-banner.red { background: var(--red-bg); border: 1px solid var(--red); }
  .rec-banner.amber-short, .rec-banner.amber-long, .rec-banner.amber {
    background: var(--amber-bg); border: 1px solid var(--amber);
  }
  .rec-banner.neutral { background: var(--panel-alt); border: 1px solid var(--border); }

  .rec-action {
    font-size: 1.05rem;
    font-weight: 800;
    letter-spacing: 0.02em;
  }
  .rec-banner.green .rec-action { color: var(--green); }
  .rec-banner.red .rec-action { color: var(--red); }
  .rec-banner.amber-short .rec-action, .rec-banner.amber-long .rec-action { color: var(--amber); }
  .rec-desc { font-size: 0.8rem; color: var(--text); }

  .signal-levels {
    background: rgba(0, 0, 0, 0.25);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px 12px;
    font-size: 0.8rem;
  }
  .signal-levels div span { color: var(--muted); }
  .signal-levels div strong { font-family: monospace; font-size: 0.88rem; }

  .checklist {
    background: var(--panel-alt);
    border-radius: 6px;
    padding: 9px 11px;
    font-size: 0.78rem;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .chk-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .chk-pass { color: var(--green); font-weight: 700; }
  .chk-wait { color: var(--muted); }

  /* Two-Column Bottom Layout */
  .bottom-grid {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 18px;
  }
  @media (max-width: 1024px) {
    .bottom-grid { grid-template-columns: 1fr; }
  }
  .panel-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-top: 8px;
  }
  th, td {
    text-align: left;
    padding: 8px 6px;
    border-bottom: 1px solid var(--border);
  }
  th { color: var(--muted); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; }
  .pnl-pos { color: var(--green); font-weight: 700; font-family: monospace; }
  .pnl-neg { color: var(--red); font-weight: 700; font-family: monospace; }

  .track-form {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    align-items: center;
  }
  .track-form input, .track-form select { flex: 1; min-width: 95px; }
</style>
</head>
<body>

<header>
  <div class="brand">
    <h1><span class="pulse-dot" id="liveDot"></span> BTCC AI Trading Agent — Live Control Center</h1>
    <p id="lastScanText">Initializing local scanner daemon...</p>
  </div>
  <div class="controls">
    <label style="font-size:0.8rem;color:var(--muted);">Trade Margin:
      <select id="marginSelect" onchange="changeRisk()">
        <option value="2">$2 (Ultra-Micro)</option>
        <option value="5" selected>$5 (Micro / Low-Risk)</option>
        <option value="10">$10 (Small)</option>
        <option value="25">$25 (Moderate)</option>
        <option value="100">$100 (Standard)</option>
      </select>
    </label>
    <label style="font-size:0.8rem;color:var(--muted);">Max Leverage:
      <select id="levSelect" onchange="changeRisk()">
        <option value="3">3x (Ultra-Low)</option>
        <option value="5" selected>5x (Lowest Multiplier)</option>
        <option value="10">10x (Conservative)</option>
        <option value="20">20x (Low Risk)</option>
        <option value="50">50x (Medium)</option>
        <option value="100">100x (High)</option>
      </select>
    </label>
    <label style="font-size:0.8rem;color:var(--muted);">Timeframe:
      <select id="tfSelect" onchange="changeTimeframe(this.value)">
        <option value="1m">1m (Scalp — High Fee Hurdle)</option>
        <option value="5m">5m (Intraday — Maker Only)</option>
        <option value="15m">15m (Intraday — Maker Only)</option>
        <option value="1h">1h (Krypton V5 Dual-Engine + TSMOM + Pyramid)</option>
        <option value="4h" selected>4h (Krypton V5 Dual-Engine + TSMOM + Pyramid)</option>
        <option value="1d">1d (Daily Macro Swing &#11088; Low Friction)</option>
        <option value="1w">1w (Weekly Macro Swing)</option>
        <option value="1M">1M (Monthly Macro Swing)</option>
      </select>
    </label>
    <button class="primary" id="scanNowBtn" onclick="scanNow()">Scan All Now</button>
    <button id="toggleAutoBtn" onclick="toggleAutoScan()">Auto-Scan: ON (15s)</button>
  </div>
</header>

<div class="section-title">
  <span>1. System Status & Component Diagnostics (What Is & Isn't Working)</span>
</div>
<div class="health-grid" id="healthGrid"></div>

<div class="section-title">
  <span>2. Live Trend Signals (Krypton V5 Dual-Engine + Metals + Equities — 12 Assets) &amp; Price/Time Guidance</span>
  <span style="font-size:0.78rem;text-transform:none;">Engine: Donchian + V-Bottom Flip + CTA TSMOM + CVD + F&amp;G&gt;25 + Turtle Pyramid (+2R) + 2% Equity Compounding</span>
</div>
<div class="cards-grid" id="cardsGrid"></div>

<div class="bottom-grid">
  <div class="panel-box">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h3 style="font-size:1rem;">3. Active Positions & Profit-Flatline Stall Monitor</h3>
      <span id="accountSummary" style="font-size:0.82rem;color:var(--muted);"></span>
    </div>
    <div id="positionsContainer"></div>

    <div class="track-form">
      <strong style="font-size:0.8rem;width:100%;color:var(--blue);">+ Manually Track a BTCC Trade (Monitors for +2R Pyramid, Trail SL & Exit Channel):</strong>
      <select id="trkSymbol">
        <option value="XRPUSDT">XRPUSDT</option>
        <option value="DOGEUSDT">DOGEUSDT</option>
        <option value="SUIUSDT">SUIUSDT</option>
        <option value="SOLUSDT">SOLUSDT</option>
        <option value="ETHUSDT">ETHUSDT</option>
        <option value="BTCUSDT">BTCUSDT</option>
        <option value="XAUUSDT">XAUUSDT (Gold)</option>
        <option value="XAGUSDT">XAGUSDT (Silver)</option>
        <option value="GOOGLUSDT">GOOGLUSDT (Google)</option>
        <option value="NVDAUSDT">NVDAUSDT (Nvidia)</option>
        <option value="AAPLUSDT">AAPLUSDT (Apple)</option>
        <option value="AVAXUSDT">AVAXUSDT</option>
        <option value="PEPEUSDT">PEPEUSDT</option>
        <option value="WIFUSDT">WIFUSDT</option>
        <option value="INJUSDT">INJUSDT</option>
        <option value="SPACEXUSDT">SPACEXUSDT (SpaceX)</option>
      </select>
      <select id="trkSide">
        <option value="LONG">BUY / LONG</option>
        <option value="SHORT">SELL / SHORT</option>
      </select>
      <input type="number" step="any" id="trkEntry" placeholder="Entry Price (blank = current)" />
      <input type="number" id="trkLev" value="5" min="2" max="500" placeholder="Leverage (e.g. 5)" />
      <button class="success" onclick="trackManualTrade()">Track Trade</button>
    </div>
  </div>

  <div class="panel-box">
    <h3 style="font-size:1rem;">4. Per-Asset Backtest Optimizer & Recent Exit Alerts</h3>
    <p style="font-size:0.78rem;color:var(--muted);margin-top:4px;">
      Click <strong>Optimize</strong> on any asset to sweep parameter combinations on historical candles and save its best profile to <code>state/</code>:
    </p>
    <div id="optimizerList" style="margin-top:10px;display:flex;flex-direction:column;gap:8px;"></div>

    <h4 style="font-size:0.85rem;color:var(--muted);margin-top:18px;text-transform:uppercase;">Recent Exit / Stall Alerts & Closed Trades</h4>
    <div id="alertsContainer" style="margin-top:8px;max-height:180px;overflow-y:auto;font-size:0.8rem;"></div>

    <div class="track-form" style="margin-top:16px;">
      <strong style="font-size:0.82rem;width:100%;color:var(--green);">5. Quick-Connect Telegram Phone Alerts &amp; Gemini API (Saves to .env):</strong>
      <p style="font-size:0.75rem;color:var(--muted);width:100%;">
        1. In Telegram, message <code>@BotFather</code> &rarr; send <code>/newbot</code> &rarr; copy the token.<br/>
        2. Send any message (like <code>hi</code>) to your new bot in Telegram, paste the token below, and click <strong>Connect &amp; Test Telegram</strong> (Chat ID auto-detects!).
      </p>
      <input type="text" id="tgToken" placeholder="Telegram Bot Token (123456:ABC...)" style="min-width:210px;" />
      <input type="text" id="tgChatId" placeholder="Chat ID (leave blank to auto-detect)" style="min-width:160px;" />
      <input type="password" id="geminiKey" placeholder="Optional: Gemini API Key" style="min-width:160px;" />
      <button class="primary" onclick="connectTelegram()">Connect &amp; Send Test Alert</button>
      <div id="tgStatusMsg" style="width:100%;font-size:0.78rem;margin-top:4px;"></div>
    </div>
  </div>
</div>

<script>
let currentState = null;

const isGithubPagesHost = window.location.hostname.endsWith('github.io') || window.location.protocol === 'file:';
let isStaticCloud = isGithubPagesHost;
let lastCloudFetchMs = 0;
const GITHUB_LIVE_STATE_URL = 'https://raw.githubusercontent.com/mitosiskain/btcc-trading-agent/live-state/state.json';
const GITHUB_LIVE_COMMIT_API = 'https://api.github.com/repos/mitosiskain/btcc-trading-agent/commits/live-state';
const GITHUB_RAW_STATE_URL = 'https://raw.githubusercontent.com/mitosiskain/btcc-trading-agent/main/docs/state.json';

function showCloudToast(msg) {
  let toast = document.getElementById('cloudToast');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'cloudToast';
    toast.style.cssText = 'position:fixed;bottom:18px;right:18px;z-index:9999;background:#111827;color:#e5e7eb;border:1px solid #3b82f6;border-radius:8px;padding:10px 14px;font-size:0.82rem;box-shadow:0 10px 25px rgba(0,0,0,0.5);max-width:360px;transition:opacity 0.25s;';
    document.body.appendChild(toast);
  }
  toast.innerHTML = msg;
  toast.style.opacity = '1';
  clearTimeout(window._cloudToastTimer);
  window._cloudToastTimer = setTimeout(() => { toast.style.opacity = '0'; }, 4200);
}

function sendViaTelegramBot(cmdText, actionLabel) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(cmdText).catch(() => {});
  }
  showCloudToast(`<strong>&#9729;&#65039; ${actionLabel}:</strong> Copied <code>${cmdText}</code> &amp; opening <strong>@kaintraderbot</strong> — tap Send in Telegram to sync!`);
  window.open('https://t.me/kaintraderbot?text=' + encodeURIComponent(cmdText), '_blank');
}

async function fetchState(force = false) {
  if (isStaticCloud && !force && lastCloudFetchMs > 0 && (Date.now() - lastCloudFetchMs) < 12000) {
    return;
  }
  const ts = Date.now();
  let shaLiveUrl = null;
  if (isGithubPagesHost && (force || lastCloudFetchMs === 0)) {
    try {
      const cRes = await fetch(GITHUB_LIVE_COMMIT_API, { cache: 'no-store' });
      if (cRes.ok) {
        const cData = await cRes.json();
        if (cData && cData.sha) {
          shaLiveUrl = `https://raw.githubusercontent.com/mitosiskain/btcc-trading-agent/${cData.sha}/state.json`;
        }
      }
    } catch (e) {}
  }
  const urls = isGithubPagesHost
    ? [
        ...(shaLiveUrl ? [shaLiveUrl] : []),
        GITHUB_LIVE_STATE_URL + '?t=' + ts,
        GITHUB_RAW_STATE_URL + '?t=' + ts,
        './state.json?t=' + ts
      ]
    : [
        '/api/state',
        GITHUB_LIVE_STATE_URL + '?t=' + ts,
        GITHUB_RAW_STATE_URL + '?t=' + ts,
        './state.json?t=' + ts
      ];
  for (let i = 0; i < urls.length; i++) {
    try {
      const res = await fetch(urls[i], { cache: 'no-store' });
      if (res.ok) {
        const data = await res.json();
        if (data && data.asset_cards) {
          isStaticCloud = isGithubPagesHost || (i > 0);
          if (isStaticCloud) lastCloudFetchMs = Date.now();
          currentState = data;
          renderDashboard(data);
          return;
        }
      }
    } catch (err) {
      // try next fallback URL
    }
  }
  document.getElementById('lastScanText').innerText = 'Waiting for live state...';
}

function renderDashboard(data) {
  document.getElementById('tfSelect').value = data.timeframe;
  if (data.risk) {
    const mSel = document.getElementById('marginSelect');
    const lSel = document.getElementById('levSelect');
    if (mSel && document.activeElement !== mSel) mSel.value = String(Math.round(data.risk.margin_per_trade_usd));
    if (lSel && document.activeElement !== lSel) lSel.value = String(data.risk.default_leverage);
  }
  const modePrefix = isStaticCloud ? '☁️ Cloud Live View (@kaintraderbot)' : 'Running locally';
  document.getElementById('lastScanText').innerText =
    `${modePrefix} | Last scan: ${data.last_scan_ts || 'Running...'} | Alert Threshold: ${data.alert_confidence_threshold || 80}%+`;

  const scanBtn = document.getElementById('scanNowBtn');
  if (scanBtn) scanBtn.innerText = isStaticCloud ? 'Refresh Cloud Now' : 'Scan All Now';
  const autoBtn = document.getElementById('toggleAutoBtn');
  autoBtn.innerText = isStaticCloud
    ? 'Cloud Sync: LIVE (3m)'
    : (data.auto_scan_enabled ? `Auto-Scan: ON (${data.poll_interval_sec}s)` : 'Auto-Scan: PAUSED');
  document.getElementById('liveDot').style.background = data.auto_scan_enabled ? 'var(--green)' : 'var(--amber)';

  // 1. Render Diagnostics
  const d = data.diagnostics;
  const healthItems = [
    { title: 'Auto-Scanner Daemon', info: d.scanner_daemon, badgeClass: d.scanner_daemon.working ? 'ok' : 'warn' },
    { title: 'Live Market Feeds', info: d.market_data_feeds, badgeClass: d.market_data_feeds.working ? 'ok' : 'err' },
    { title: 'Backtest Profiles', info: d.strategy_optimizers, badgeClass: d.strategy_optimizers.working ? 'ok' : 'warn' },
    { title: 'Sentiment Analyst', info: d.sentiment_agent, badgeClass: d.sentiment_agent.mode === 'GEMINI_LIVE_SEARCH' ? 'ok' : 'warn' },
    { title: 'Telegram Bot Alerts', info: d.telegram_alerts, badgeClass: d.telegram_alerts.working ? 'ok' : 'warn' },
    { title: 'Execution & Tracking', info: d.btcc_execution, badgeClass: 'ok' }
  ];
  document.getElementById('healthGrid').innerHTML = healthItems.map(item => `
    <div class="health-card">
      <div class="health-top">
        <span>${item.title}</span>
        <span class="badge ${item.badgeClass}">${item.info.working ? 'WORKING' : 'OPTIONAL / OFF'}</span>
      </div>
      <div class="health-status">${item.info.status}</div>
      <div class="health-detail">${item.info.detail}</div>
    </div>
  `).join('');

  // 2. Render Asset Recommendation Cards (Sorted by Highest Confidence & Active Status, Single Unified Trade Box)
  const profiles = d.strategy_optimizers.profiles || {};
  const cards = Object.values(data.asset_cards || {}).sort((a, b) => {
    const tpA = a.trade_plan || {};
    const tpB = b.trade_plan || {};
    const actA = tpA.entry_mode === 'ENTER NOW' ? 1 : 0;
    const actB = tpB.entry_mode === 'ENTER NOW' ? 1 : 0;
    if (actA !== actB) return actB - actA;
    return (tpB.confidence_pct || 0) - (tpA.confidence_pct || 0);
  });
  document.getElementById('cardsGrid').innerHTML = cards.map(c => {
    const tp = c.trade_plan || {};
    const side = tp.side || 'LONG';
    const isLong = side === 'LONG';
    const isNow = tp.entry_mode === 'ENTER NOW';
    const isStandAside = String(tp.entry_mode || '').includes('STAND ASIDE') || String(tp.entry_mode || '').includes('PAUSED') || String(tp.entry_mode || '').includes('VETOED');
    const conf = tp.confidence_pct || 65;
    const confColor = isStandAside ? 'var(--muted)' : (conf >= 78 ? 'var(--green)' : (conf >= 65 ? 'var(--blue)' : 'var(--amber)'));
    const sideColor = isStandAside ? 'var(--muted)' : (isLong ? 'var(--green)' : 'var(--red)');
    const sideBg = isStandAside ? 'rgba(148,163,184,0.14)' : (isLong ? 'rgba(16,185,129,0.14)' : 'rgba(244,63,94,0.14)');
    const mUsd = tp.margin_usd || c.margin_per_trade_usd || 5;
    const lev = tp.leverage || c.rec_leverage || 5;
    const slLossStr = typeof tp.actual_sl_loss_usd === 'number' ? ` • SL ~$${tp.actual_sl_loss_usd.toFixed(2)}` : '';
    const sizingWarn = tp.sizing_note ? `<div style="font-size:0.71rem;color:var(--amber);margin-top:2px;">&#9888;&#65039; ${tp.sizing_note}</div>` : '';
    const fngVal = (c.market_intel && typeof c.market_intel.fear_greed_value === 'number') ? c.market_intel.fear_greed_value : tp.fear_greed_value;
    const fngStr = (typeof fngVal === 'number') ? `${fngVal}` : 'n/a';
    const priceStr = c.price_str || c.price;
    const isKr = !!tp.entry_label;
    const entryStr = (isNow && tp.maker_limit_str) ? tp.maker_limit_str : (tp.safe_entry_str || tp.safe_entry || priceStr);
    const slStr = tp.sl_str || tp.sl;
    const tp1Str = tp.tp1_str || tp.tp1;
    const tp2Str = tp.tp2_str || tp.tp2;
    const maxChaseStr = tp.max_chase_str || '';
    const safeZoneStr = (tp.safe_entry_low_str && tp.safe_entry_high_str) ? `$${tp.safe_entry_low_str}–$${tp.safe_entry_high_str}` : '';
    const pyrStr = tp.pyramid_add_str || '';
    const pyrBeStr = tp.pyramid_be_stop_str || '';
    const etaLine = isNow
      ? `Valid: <strong>${tp.entry_valid_window_str || 'n/a'}</strong> &bull; Next close: ${tp.next_close_eta_str || 'n/a'} &bull; +2R: ${tp.expected_pyramid_eta_str || 'n/a'}`
      : `Next close: <strong>${tp.next_close_eta_str || 'n/a'}</strong> &bull; Trigger ETA: <strong>${tp.trigger_eta_str || 'n/a'}</strong>`;
    const guidanceHtml = isKr ? `
        <div style="background:rgba(30,41,59,0.65);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:0.72rem;margin-top:2px;line-height:1.45;">
          <div><span style="color:var(--blue);font-weight:700;">&#128205; Price Ladder:</span> ${safeZoneStr ? `Safe Zone <strong>${safeZoneStr}</strong> &bull; ` : ''}${maxChaseStr ? `No-Chase <strong style="color:var(--amber);">$${maxChaseStr}</strong>` : ''}${pyrStr ? ` &bull; +2R Add <strong style="color:var(--green);">$${pyrStr}</strong> (BE $${pyrBeStr})` : ''}</div>
          <div><span style="color:var(--blue);font-weight:700;">&#9201; Time ETA:</span> ${etaLine}${tp.expected_hold_winner_str ? ` &bull; Hold: ${tp.expected_hold_winner_str}` : ''}</div>
        </div>` : '';
    const ctel = c.carbon_telemetry || {};
    const deltaPct = typeof ctel.delta_norm_pct === 'number' ? `${ctel.delta_norm_pct >= 0 ? '+' : ''}${ctel.delta_norm_pct.toFixed(1)}%` : 'n/a';
    const cvd6Pct = typeof ctel.cvd_6_pct === 'number' ? `${ctel.cvd_6_pct >= 0 ? '+' : ''}${ctel.cvd_6_pct.toFixed(1)}%` : 'n/a';
    const whaleRatio = typeof ctel.whale_print_ratio === 'number' ? `${ctel.whale_print_ratio.toFixed(2)}x` : 'n/a';
    const metaEr = typeof ctel.meta_pred_r === 'number' ? `${ctel.meta_pred_r >= 0 ? '+' : ''}${ctel.meta_pred_r.toFixed(2)}R` : 'n/a';
    const entryLbl = tp.entry_label || (isNow ? 'Maker Limit Entry:' : 'Maker Limit Trap:');
    const pillLabel = isStandAside ? 'STAND ASIDE' : `${side} ${isLong ? '&#9650;' : '&#9660;'}`;

    return `
      <div class="asset-card rec-${c.rec_color}">
        <div class="asset-header">
          <div>
            <div class="symbol-title">
              ${c.symbol}
              <span class="cat-pill" style="background:${sideBg};color:${sideColor};border:1px solid ${sideColor};font-weight:800;">
                ${pillLabel}
              </span>
              <span class="cat-pill" style="color:${confColor};border:1px solid ${confColor};font-weight:800;">
                ${conf}% CONFIDENCE
              </span>
            </div>
            <div class="sub-metrics">${tp.mode_label || (isNow ? '&#9889; CARBON V2 MAKER LIMIT — ENTER NOW' : '&#127919; RESTING VWAP MAKER-LIMIT TRAP')} (${c.timeframe.toUpperCase()})</div>
          </div>
          <div class="price-box">
            <div class="price-val">$${priceStr}</div>
            <div class="sub-metrics">Live Price</div>
          </div>
        </div>

        <div class="signal-levels" style="border-color:${isNow ? sideColor : 'var(--border)'};margin-top:4px;">
          <div style="grid-column:1 / -1;font-weight:800;color:${sideColor};font-size:0.8rem;border-bottom:1px solid var(--border);padding-bottom:4px;margin-bottom:4px;display:flex;justify-content:space-between;align-items:center;">
            <span>${isStandAside ? '&#128737;&#65039; ' + tp.entry_mode : ((isLong ? '&#128200; LONG' : '&#128201; SHORT') + ' ' + (isNow ? 'ACTIVE SETUP' : (isKr ? 'BREAKOUT WATCH' : 'LIMIT TRAP')))} (Click price to copy)</span>
            <span style="color:${confColor};">${conf}% Conf</span>
          </div>
          <div style="cursor:pointer;font-size:0.84rem;" onclick="copyPrice('${entryStr}', this)" title="Click to copy Entry">
            <span>${entryLbl}</span> <strong>$${entryStr} &#128203;</strong>
          </div>
          <div style="cursor:pointer;font-size:0.84rem;" onclick="copyPrice('${slStr}', this)" title="Click to copy Stop-Loss">
            <span>Stop-Loss (SL):</span> <strong style="color:var(--red)">$${slStr} &#128203;</strong>
          </div>
          <div style="cursor:pointer;font-size:0.84rem;" onclick="copyPrice('${tp1Str}', this)" title="Click to copy TP1 / Milestone">
            <span>${tp.tp1_label || 'TP1 (55% Partial):'}</span> <strong style="color:var(--green)">$${tp1Str} &#128203;</strong>
          </div>
          <div style="cursor:pointer;font-size:0.84rem;" onclick="copyPrice('${tp2Str}', this)" title="Click to copy TP2 / Milestone">
            <span>${tp.tp2_label || 'TP2 (45% Runner):'}</span> <strong style="color:var(--green)">$${tp2Str} &#128203;</strong>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:4px;background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:6px;padding:5px 6px;font-size:0.71rem;margin-top:2px;">
          <div><span style="color:var(--muted);display:block;">Taker &Delta;</span><strong>${deltaPct}</strong></div>
          <div><span style="color:var(--muted);display:block;">24h CVD</span><strong>${cvd6Pct}</strong></div>
          <div><span style="color:var(--muted);display:block;">Fear &amp; Greed</span><strong style="color:${fngVal <= 25 ? 'var(--amber)' : 'var(--text)'}">${fngStr}</strong></div>
          <div><span style="color:var(--muted);display:block;">${isKr ? 'Hold-out E[R]' : 'Meta E[R]'}</span><strong style="color:${ctel.meta_pred_r > 0 ? 'var(--green)' : 'var(--amber)'}">${metaEr}</strong></div>
        </div>

        ${guidanceHtml}

        <div style="font-size:0.74rem;color:var(--muted);padding:4px 2px;">
          ${tp.simple_why || ''} &bull; Safe Size: <strong>$${mUsd} @ ${lev}x${slLossStr}</strong>${sizingWarn}
        </div>

        <div style="display:flex;gap:6px;margin-top:2px;">
          <button class="primary" style="flex:1.4;" onclick="quickTrack('${c.symbol}', '${side}', ${tp.safe_entry || c.price}, ${lev})">
            Track ${side} ($${mUsd} @ ${lev}x)
          </button>
          <button style="flex:1;" onclick="openBtccDesktop('${c.symbol}', '${entryStr}')">
            Open BTCC &#8599;
          </button>
        </div>
      </div>
    `;
  }).join('');

  // 3. Render Active Positions
  document.getElementById('accountSummary').innerText =
    `Reserve: $${data.portfolio.account_balance_usd.toFixed(2)} | Daily Realized PnL: $${data.portfolio.daily_realized_pnl_usd.toFixed(2)}`;

  const openPos = data.portfolio.open_positions || [];
  if (openPos.length === 0) {
    document.getElementById('positionsContainer').innerHTML =
      `<p style="color:var(--muted);font-size:0.84rem;padding:12px 0;">No active positions currently open. Use the form below or click a confirmed signal card to track a trade.</p>`;
  } else {
    document.getElementById('positionsContainer').innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Symbol</th>
            <th>Side / Lev</th>
            <th>Entry &rarr; Current</th>
            <th>TP1 / TP2 / SL</th>
            <th>Unrealized PnL (ROE)</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          ${openPos.map(p => `
            <tr>
              <td><strong>${p.symbol}</strong></td>
              <td><span class="badge ${p.side === 'LONG' ? 'ok' : 'err'}">${p.side} ${p.leverage}x</span></td>
              <td style="font-family:monospace;">$${p.entry_price} &rarr; <strong>$${p.current_price}</strong></td>
              <td style="font-family:monospace;font-size:0.75rem;">
                TP1: $${p.tp1_price}<br/>TP2: $${p.tp2_price}<br/>SL: <span style="color:var(--red)">$${p.stop_loss}</span>
              </td>
              <td class="${p.unrealized_pnl_usd >= 0 ? 'pnl-pos' : 'pnl-neg'}">
                ${p.unrealized_pnl_usd >= 0 ? '+' : ''}$${p.unrealized_pnl_usd.toFixed(2)} (${p.unrealized_roe_pct >= 0 ? '+' : ''}${p.unrealized_roe_pct.toFixed(1)}%)
              </td>
              <td><button class="danger" style="padding:4px 8px;font-size:0.75rem;" onclick="closePosition('${p.symbol}')">Close</button></td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
  }

  // 4. Render Optimizer Status List
  const jobs = data.backtest_jobs || {};
  document.getElementById('optimizerList').innerHTML = Object.keys(profiles).map(sym => {
    const prof = profiles[sym];
    const job = jobs[`${sym}_${data.timeframe}`];
    const isRunning = job && job.status === 'RUNNING';
    let statusSpan = '';
    if (prof.optimized) {
      if (prof.profitable) {
        statusSpan = `<span style="color:var(--green);margin-left:6px;font-weight:600;">&#10003; WORKING (Win Rate: ${prof.win_rate_pct}%, PF: ${prof.profit_factor}, Net: +$${prof.total_net_pnl_usd}, Stall Saves: ${prof.profit_stall_exits})</span>`;
      } else {
        statusSpan = `<span style="color:var(--red);margin-left:6px;font-weight:600;">&#9888; UNDERPERFORMING (Win Rate: ${prof.win_rate_pct}%, PF: ${prof.profit_factor}, Net: $${prof.total_net_pnl_usd})</span>`;
      }
    } else {
      statusSpan = `<span style="color:var(--amber);margin-left:6px;">Using Default Profile (Not Yet Optimized on ${data.timeframe})</span>`;
    }
    return `
      <div style="display:flex;justify-content:space-between;align-items:center;background:var(--panel-alt);padding:8px 12px;border-radius:6px;font-size:0.82rem;">
        <div>
          <strong>${sym} (${data.timeframe})</strong>:
          ${statusSpan}
        </div>
        <button onclick="runBacktest('${sym}')" ${isRunning ? 'disabled' : ''}>
          ${isRunning ? 'Optimizing...' : (prof.optimized ? 'Re-Optimize' : 'Optimize Now')}
        </button>
      </div>
    `;
  }).join('');

  // 5. Render Recent Alerts & Closed Trades
  const alerts = data.recent_alerts || [];
  const closed = (data.portfolio.closed_trades || []).slice(-6).reverse();
  let alertsHtml = '';
  if (alerts.length === 0 && closed.length === 0) {
    alertsHtml = `<p style="color:var(--muted);">No exit/stall alerts fired yet in this session.</p>`;
  } else {
    alertsHtml += alerts.map(a => `
      <div style="padding:6px 8px;border-left:3px solid var(--amber);background:var(--panel-alt);margin-bottom:6px;">
        <strong>[${a.time}] ${a.symbol} ${a.side} — ${a.reason}</strong> (${a.roe_pct >= 0 ? '+' : ''}${a.roe_pct}% ROE / $${a.pnl_usd})<br/>
        <span style="color:var(--muted);">${a.explanation}</span>
      </div>
    `).join('');
    alertsHtml += closed.map(c => `
      <div style="padding:6px 8px;border-left:3px solid ${c.net_pnl_usd >= 0 ? 'var(--green)' : 'var(--red)'};background:var(--panel-alt);margin-bottom:6px;">
        <strong>Closed ${c.symbol} ${c.side} (${c.leverage}x)</strong> &bull; ${c.exit_reason} &bull;
        <span class="${c.net_pnl_usd >= 0 ? 'pnl-pos' : 'pnl-neg'}">${c.net_pnl_usd >= 0 ? '+' : ''}$${c.net_pnl_usd} (${c.roe_pct}%)</span>
      </div>
    `).join('');
  }
  document.getElementById('alertsContainer').innerHTML = alertsHtml;
}

async function scanNow() {
  if (isStaticCloud) {
    await fetchState(true);
    showCloudToast('&#9989; Synced latest live signal state from GitHub Cloud!');
    return;
  }
  await fetch('/api/scan', { method: 'POST' });
  await fetchState(true);
}

function copyPrice(val, el) {
  navigator.clipboard.writeText(String(val));
  const orig = el.innerHTML;
  el.innerHTML = `<span style="color:var(--green);font-weight:800;">&#10003; Copied $${val}!</span>`;
  setTimeout(() => { el.innerHTML = orig; }, 1200);
}

function openBtccDesktop(symbol, entryPrice) {
  navigator.clipboard.writeText(String(entryPrice));
  window.open('https://www.btcc.com/en-US/trade/perpetual/' + symbol, '_blank');
}

async function toggleAutoScan() {
  if (isStaticCloud) {
    showCloudToast('&#9729;&#65039; Auto-Sync pushes fresh signal scans to this cloud page every 3 minutes 24/7.');
    return;
  }
  await fetch('/api/toggle-auto', { method: 'POST' });
  await fetchState(true);
}

async function changeTimeframe(tf) {
  if (isStaticCloud) {
    sendViaTelegramBot(`/tf ${tf}`, `Switch Timeframe (${tf})`);
    return;
  }
  await fetch('/api/timeframe', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ timeframe: tf })
  });
  await fetchState(true);
}

async function changeRisk() {
  const margin = parseFloat(document.getElementById('marginSelect').value || '5');
  const lev = parseInt(document.getElementById('levSelect').value || '20', 10);
  document.getElementById('trkLev').value = lev;
  if (isStaticCloud) {
    showCloudToast(`&#8505;&#65039; Updated manual tracker leverage to <strong>${lev}x</strong> ($${margin} margin) for your next @kaintraderbot command.`);
    return;
  }
  await fetch('/api/risk', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ margin_per_trade_usd: margin, default_leverage: lev })
  });
  await fetchState(true);
}

async function trackManualTrade() {
  const symbol = document.getElementById('trkSymbol').value;
  const side = document.getElementById('trkSide').value;
  const entryRaw = document.getElementById('trkEntry').value;
  const leverage = parseInt(document.getElementById('trkLev').value || '100', 10);
  const entry_price = entryRaw ? parseFloat(entryRaw) : null;

  if (isStaticCloud) {
    const pxPart = entry_price ? ` at ${entry_price}` : '';
    sendViaTelegramBot(`I went ${side} on ${symbol}${pxPart} ${leverage}x`, `Track ${symbol} ${side}`);
    document.getElementById('trkEntry').value = '';
    return;
  }

  await fetch('/api/track', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol, side, entry_price, leverage })
  });
  document.getElementById('trkEntry').value = '';
  await fetchState(true);
}

async function quickTrack(symbol, side, entry_price, leverage) {
  if (isStaticCloud) {
    sendViaTelegramBot(`I went ${side} on ${symbol} at ${entry_price} ${leverage}x`, `Track ${symbol} ${side}`);
    return;
  }
  await fetch('/api/track', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol, side, entry_price, leverage })
  });
  await fetchState(true);
}

async function closePosition(symbol) {
  if (isStaticCloud) {
    sendViaTelegramBot(`/close ${symbol}`, `Close ${symbol}`);
    return;
  }
  await fetch('/api/close', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol })
  });
  await fetchState(true);
}

async function runBacktest(symbol) {
  if (isStaticCloud) {
    showCloudToast('&#9729;&#65039; Purged Meta-Ensemble OOS profiles run on your local daemon and auto-sync here.');
    return;
  }
  await fetch('/api/backtest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol })
  });
  await fetchState(true);
}

async function connectTelegram() {
  if (isStaticCloud) {
    window.open('https://t.me/kaintraderbot', '_blank');
    return;
  }
  const bot_token = document.getElementById('tgToken').value.trim();
  const chat_id = document.getElementById('tgChatId').value.trim();
  const gemini_key = document.getElementById('geminiKey').value.trim();
  const statusEl = document.getElementById('tgStatusMsg');
  statusEl.style.color = 'var(--blue)';
  statusEl.innerText = 'Connecting & checking Telegram...';

  const res = await fetch('/api/connect-telegram', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bot_token, chat_id, gemini_key })
  });
  const out = await res.json();
  statusEl.style.color = out.ok ? 'var(--green)' : 'var(--red)';
  statusEl.innerText = out.message || '';
  await fetchState(true);
}

fetchState(true);
setInterval(() => fetchState(false), 4000);
</script>
</body>
</html>
"""


def create_app(controller: DashboardController) -> web.Application:
    app = web.Application()

    async def handle_index(request: web.Request) -> web.Response:
        return web.Response(
            text=HTML_PAGE,
            content_type="text/html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    async def handle_state(request: web.Request) -> web.Response:
        return web.json_response(
            controller.get_state_payload(),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    async def handle_scan(request: web.Request) -> web.Response:
        await asyncio.to_thread(controller.run_single_scan)
        return web.json_response({"ok": True})

    async def handle_toggle_auto(request: web.Request) -> web.Response:
        controller.auto_scan_enabled = not controller.auto_scan_enabled
        return web.json_response({"ok": True, "auto_scan_enabled": controller.auto_scan_enabled})

    async def handle_timeframe(request: web.Request) -> web.Response:
        body = await request.json()
        tf = body.get("timeframe", "4h")
        if tf in ("1m", "5m", "15m", "1h", "4h", "1d", "1w", "1M"):
            controller.timeframe = tf
            await asyncio.to_thread(controller.run_single_scan)
        return web.json_response({"ok": True, "timeframe": controller.timeframe})

    async def handle_risk(request: web.Request) -> web.Response:
        body = await request.json()
        margin = float(body.get("margin_per_trade_usd", controller.config.risk.margin_per_trade_usd))
        lev = int(body.get("default_leverage", controller.config.risk.default_leverage))
        controller.config.risk.margin_per_trade_usd = max(1.0, margin)
        controller.config.risk.default_leverage = max(3, min(500, lev))
        await asyncio.to_thread(controller.run_single_scan)
        return web.json_response({"ok": True, "risk": asdict(controller.config.risk)})

    async def handle_track(request: web.Request) -> web.Response:
        body = await request.json()
        sym = body.get("symbol", "ETHUSDT").upper()
        side = body.get("side", "LONG").upper()
        lev = int(body.get("leverage", 100))
        entry_p = body.get("entry_price")

        card = controller.asset_cards.get(sym)
        if not entry_p and card:
            entry_p = float(card["price"])
        if not entry_p:
            df = await asyncio.to_thread(
                controller.orchestrator.feed.fetch_ohlcv, sym, controller.timeframe, 30
            )
            entry_p = float(df.iloc[-1]["close"])

        cmd = f"I went {side.lower()} on {sym} at {entry_p} {lev}x"
        msg = await asyncio.to_thread(controller.handle_telegram_command, cmd)
        if controller.orchestrator.telegram.is_configured:
            markup = controller.orchestrator.telegram.build_close_buttons([sym])
            await asyncio.to_thread(controller.orchestrator.telegram.send_message, msg, markup)
        return web.json_response({"ok": True, "message": msg})

    async def handle_close(request: web.Request) -> web.Response:
        body = await request.json()
        sym = body.get("symbol", "").upper()
        msg = await asyncio.to_thread(controller.handle_telegram_command, f"/close {sym}")
        if controller.orchestrator.telegram.is_configured and msg:
            await asyncio.to_thread(controller.orchestrator.telegram.send_message, msg)
        return web.json_response({"ok": True, "message": msg})

    async def handle_backtest(request: web.Request) -> web.Response:
        body = await request.json()
        sym = body.get("symbol", "ETHUSDT").upper()
        controller.trigger_backtest_async(sym, controller.timeframe)
        return web.json_response({"ok": True})

    async def handle_connect_telegram(request: web.Request) -> web.Response:
        import requests
        from telegram_bot import TelegramNotifier
        from sentiment_agent import SentimentAnalystAgent

        body = await request.json()
        bot_token = (body.get("bot_token") or "").strip() or controller.config.telegram_bot_token
        chat_id = (body.get("chat_id") or "").strip() or controller.config.telegram_chat_id
        gemini_key = (body.get("gemini_key") or "").strip() or controller.config.gemini_api_key

        if not bot_token and not gemini_key:
            return web.json_response({"ok": False, "message": "Please enter a Telegram Bot Token (or Gemini API Key)."})

        if bot_token:
            controller.config.telegram_bot_token = bot_token
            controller.orchestrator.telegram = TelegramNotifier(controller.config)

        # Auto-detect chat_id via getUpdates if bot_token is provided but chat_id is blank
        if bot_token and not chat_id:
            data = await asyncio.to_thread(controller.orchestrator.telegram._api_call, "getUpdates")
            if not data.get("ok"):
                return web.json_response({"ok": False, "message": f"Telegram error: {data.get('description')}"})
            results = data.get("result", [])
            for upd in reversed(results):
                msg = upd.get("message") or upd.get("edited_message") or {}
                cid = msg.get("chat", {}).get("id")
                if cid:
                    chat_id = str(cid)
                    break

        # Persist to .env
        env_path = Path(__file__).resolve().parent / ".env"
        env_lines: Dict[str, str] = {}
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    env_lines[k.strip()] = v.strip()

        if bot_token:
            env_lines["TELEGRAM_BOT_TOKEN"] = bot_token
            controller.config.telegram_bot_token = bot_token
        if chat_id:
            env_lines["TELEGRAM_CHAT_ID"] = chat_id
            controller.config.telegram_chat_id = chat_id
        if gemini_key:
            env_lines["GEMINI_API_KEY"] = gemini_key
            controller.config.gemini_api_key = gemini_key

        env_content = "\n".join(f"{k}={v}" for k, v in env_lines.items()) + "\n"
        env_path.write_text(env_content)

        controller.orchestrator.telegram = TelegramNotifier(controller.config)
        controller.orchestrator.sentiment_agent = SentimentAnalystAgent(controller.config)

        if controller.orchestrator.telegram.enabled:
            sent = await asyncio.to_thread(
                controller.orchestrator.telegram.send_message,
                "✅ *BTCC AI Trading Agent Connected!*\n"
                f"• *Chat ID*: `{chat_id}`\n"
                "• Live entry recommendations & *Profit-Flatline Stall* exit alerts are now active.\n"
                "• Try replying `/status`, `/positions`, or `/scan`!",
            )
            if sent:
                return web.json_response({
                    "ok": True,
                    "message": f"Connected! Saved to .env (Chat ID: {chat_id}) and sent a test alert to your phone!",
                })
            return web.json_response({
                "ok": False,
                "message": "Saved token, but Telegram rejected sendMessage. Make sure you sent '/start' to your bot first!",
            })

        return web.json_response({"ok": True, "message": "Saved settings to .env!"})

    async def telegram_poller_task(app_inst: web.Application) -> None:
        while True:
            await asyncio.sleep(2.5)
            if controller.orchestrator.telegram.token:
                try:
                    processed = await asyncio.wait_for(
                        asyncio.to_thread(
                            controller.orchestrator.telegram.poll_commands,
                            controller.handle_telegram_command,
                        ),
                        timeout=15.0,
                    )
                    if processed:
                        controller._save_alert_cache()
                except asyncio.CancelledError:
                    break
                except Exception as tg_err:
                    print(f"[TELEGRAM POLL ERROR] {tg_err}", flush=True)

    async def background_scanner_task(app_inst: web.Application) -> None:
        await asyncio.sleep(1.0)
        try:
            await asyncio.wait_for(asyncio.to_thread(controller.run_single_scan), timeout=120.0)
        except Exception as init_err:
            controller.is_scanning = False
            print(f"[INITIAL SCAN ERROR] {init_err}", flush=True)

        while True:
            await asyncio.sleep(max(5, int(controller.poll_interval_sec)))
            if controller.auto_scan_enabled:
                try:
                    await asyncio.wait_for(asyncio.to_thread(controller.run_single_scan), timeout=120.0)
                except asyncio.CancelledError:
                    break
                except Exception as loop_err:
                    controller.is_scanning = False
                    print(f"[SCAN LOOP ERROR] {loop_err}", flush=True)

    async def start_bg(app_inst: web.Application) -> None:
        app_inst["scanner_task"] = asyncio.create_task(background_scanner_task(app_inst))
        if os.getenv("ENABLE_LOCAL_TG_POLLER", "true").lower() != "false":
            app_inst["tg_poller_task"] = asyncio.create_task(telegram_poller_task(app_inst))

    async def cleanup_bg(app_inst: web.Application) -> None:
        for k in ("scanner_task", "tg_poller_task"):
            task = app_inst.get(k)
            if task:
                task.cancel()

    app.on_startup.append(start_bg)
    app.on_cleanup.append(cleanup_bg)

    app.router.add_get("/", handle_index)
    app.router.add_get("/api/state", handle_state)
    app.router.add_post("/api/scan", handle_scan)
    app.router.add_post("/api/toggle-auto", handle_toggle_auto)
    app.router.add_post("/api/timeframe", handle_timeframe)
    app.router.add_post("/api/risk", handle_risk)
    app.router.add_post("/api/track", handle_track)
    app.router.add_post("/api/close", handle_close)
    app.router.add_post("/api/backtest", handle_backtest)
    app.router.add_post("/api/connect-telegram", handle_connect_telegram)
    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BTCC AI Trading Agent GUI Dashboard")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8765")), help="Port for GUI dashboard")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"), help="Bind host for GUI dashboard")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    args = parser.parse_args()

    controller = DashboardController(port=args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"🚀 BTCC AI Trading GUI Control Center starting at: {url}")

    if not args.no_browser and not os.getenv("PORT"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app = create_app(controller)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
