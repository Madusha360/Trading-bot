# pyright: reportMissingImports=false, reportPossiblyUnboundVariable=false
"""
Trade execution engine for Quotex.
Handles trade placement, expiration calculation, and risk management logging.
"""

import logging
from datetime import datetime, timezone, timedelta
IST = timezone(timedelta(hours=5, minutes=30))

from config import settings
from core.models import Directive, TradeRecord, TradeSignal

logger = logging.getLogger(__name__)

# Attempt to import pyquotex (optional dependency)
_QUOTEX_AVAILABLE = False
_Quotex = None
try:
    import importlib
    _quotex_module = importlib.import_module("quotexapi.stable_api")
    _Quotex = getattr(_quotex_module, "Quotex", None)
    _QUOTEX_AVAILABLE = _Quotex is not None
except (ImportError, ModuleNotFoundError):
    pass


class TradeExecutor:
    """
    Handles trade placement on Quotex and maintains a trade history log.
    Can operate in signal-only mode (no execution) or auto-execute mode.
    """

    def __init__(self, quotex_api=None, auto_execute: bool = False):
        """
        Args:
            quotex_api: An authenticated pyquotex API instance (optional)
            auto_execute: If True, automatically place trades on Quotex
        """
        self.api = quotex_api
        self.auto_execute = auto_execute and quotex_api is not None
        self.trade_history: list[TradeRecord] = []

        # Log file for persistent trade history
        self.log_file = settings.LOG_DIR / f"trades_{datetime.now(IST).strftime('%Y%m%d')}.jsonl"

        if self.auto_execute:
            logger.info("⚡ Trade executor initialized in AUTO-EXECUTE mode")
        else:
            logger.info("📋 Trade executor initialized in SIGNAL-ONLY mode")

    def process_signal(
        self,
        signal: TradeSignal,
        asset: str,
        timeframe: str,
        trade_amount: float | None = None,
    ) -> TradeRecord:
        """
        Process a validated trade signal.

        If auto_execute is True, places the trade on Quotex.
        Always logs the signal to trade history.

        Args:
            signal: Validated TradeSignal from the LLM
            asset: Asset pair (e.g., "EURUSD")
            timeframe: Timeframe code (e.g., "1m", "5m")
            trade_amount: Override trade amount (defaults to settings.TRADE_AMOUNT)

        Returns:
            TradeRecord with execution details
        """
        amount = trade_amount or settings.TRADE_AMOUNT
        expiration_minutes = self._calculate_expiration(
            signal.recommended_expiration_candles, timeframe
        )

        record = TradeRecord(
            timestamp=datetime.now(IST).isoformat(),
            asset=asset,
            timeframe=timeframe,
            directive=signal.directive,
            confidence=signal.confidence_percentage,
            expiration_candles=signal.recommended_expiration_candles,
            expiration_minutes=expiration_minutes,
            confluence_score=signal.strategy_confluence_score,
            market_phase=signal.market_phase,
            analysis_summary=signal.analysis_summary,
            invalidation_trigger=signal.invalidation_trigger,
            executed=False,
        )

        # Execute trade if auto-execute is enabled
        if self.auto_execute and signal.directive != Directive.NO_TRADE:
            success = self._place_trade(
                asset=asset,
                direction=signal.directive,
                amount=amount,
                expiration_minutes=expiration_minutes,
            )
            record.executed = success

        # Log and store
        self.trade_history.append(record)
        self._write_log(record)

        return record

    def _calculate_expiration(self, candles: int, timeframe: str) -> float:
        """
        Convert candle count to expiration minutes based on timeframe.

        Args:
            candles: Number of expiration candles recommended by LLM
            timeframe: Current timeframe code

        Returns:
            Expiration time in minutes
        """
        tf_seconds = settings.TIMEFRAME_MAP.get(timeframe, {}).get("seconds", 60)
        expiration_seconds = candles * tf_seconds
        expiration_minutes = expiration_seconds / 60

        # Quotex minimum expiration is usually 1 minute
        return max(1.0, expiration_minutes)

    def _place_trade(
        self,
        asset: str,
        direction: Directive,
        amount: float,
        expiration_minutes: float,
    ) -> bool:
        """
        Place a trade on Quotex.

        Args:
            asset: Asset pair
            direction: CALL or PUT
            amount: Trade amount in account currency
            expiration_minutes: Trade expiration in minutes

        Returns:
            True if trade was placed successfully
        """
        if not self.api or not _QUOTEX_AVAILABLE:
            logger.warning("Cannot execute trade: Quotex API not available")
            return False

        try:
            action = "call" if direction == Directive.CALL else "put"
            expiry = int(expiration_minutes)

            logger.info(
                f"🔥 EXECUTING TRADE: {action.upper()} {asset} "
                f"${amount:.2f} for {expiry}min"
            )

            # Build the trade coroutine once
            import asyncio
            buy_fn = getattr(self.api, "buy")
            coro = buy_fn(amount, asset, action, expiry)

            # Execute the coroutine with the appropriate async strategy
            try:
                result = asyncio.run(coro)
            except RuntimeError:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    future = asyncio.run_coroutine_threadsafe(coro, loop)
                    result = future.result()
                else:
                    result = loop.run_until_complete(coro)

            status, trade_id = result
            if status:
                logger.info(f"✅ Trade placed successfully! ID: {trade_id}")
                return True
            else:
                logger.error(f"❌ Trade placement failed for {asset}")
                return False

        except Exception as e:
            logger.error(f"❌ Trade execution error: {type(e).__name__}: {e}")
            return False

    def update_trade_result(self, record: TradeRecord, result: str):
        """
        Update the outcome of a trade in memory and rewrite log.
        """
        record.result = result
        # Note: rewriting the whole log file can be expensive if large, 
        # but for a daily log it's usually fine. Here we just update memory 
        # for stats purposes. The file log is append-only by default.

    def _write_log(self, record: TradeRecord):
        """Append a trade record to the JSONL log file."""
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(record.model_dump_json() + "\n")
        except Exception as e:
            logger.warning(f"Failed to write trade log: {e}")

    def get_session_stats(self) -> dict:
        """Calculate session statistics from trade history."""
        if not self.trade_history:
            return {
                "total_signals": 0,
                "executed": 0,
                "calls": 0,
                "puts": 0,
                "no_trades": 0,
                "wins": 0,
                "losses": 0,
                "avg_confidence": 0,
                "avg_confluence": 0,
            }

        executed = [t for t in self.trade_history if t.executed]
        calls = [t for t in self.trade_history if t.directive == Directive.CALL]
        puts = [t for t in self.trade_history if t.directive == Directive.PUT]
        no_trades = [t for t in self.trade_history if t.directive == Directive.NO_TRADE]
        wins = [t for t in self.trade_history if t.result == "WIN"]
        losses = [t for t in self.trade_history if t.result == "LOSS"]

        return {
            "total_signals": len(self.trade_history),
            "executed": len(executed),
            "calls": len(calls),
            "puts": len(puts),
            "no_trades": len(no_trades),
            "wins": len(wins),
            "losses": len(losses),
            "avg_confidence": (
                sum(t.confidence for t in self.trade_history) / len(self.trade_history)
            ),
            "avg_confluence": (
                sum(t.confluence_score for t in self.trade_history) / len(self.trade_history)
            ),
        }
