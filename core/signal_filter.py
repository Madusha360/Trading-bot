"""
Pre-LLM and post-LLM signal filtering.
Saves API credits by blocking dead-range markets before calling the LLM,
and enforces confidence thresholds after the LLM responds.
"""

import time
import logging
from typing import Dict

from config import settings
from core.models import Directive, TechnicalPayload, TradeSignal, VolumeProfile

logger = logging.getLogger(__name__)


class SignalFilter:
    """
    Two-phase signal filtering:
    1. Pre-LLM: Block unprofitable market conditions before wasting API calls
    2. Post-LLM: Enforce confidence thresholds and cooldown periods
    """

    def __init__(self):
        # Track last trade time per asset for cooldown enforcement
        self._last_trade_time: Dict[str, float] = {}

        # Track consecutive losses for circuit breaker
        self._consecutive_losses: int = 0
        self._daily_loss: float = 0.0
        self._day_start: float = time.time()

    # ══════════════════════════════════════════
    # PRE-LLM FILTERS (save API credits)
    # ══════════════════════════════════════════

    def should_skip_llm(self, payload: TechnicalPayload, asset: str) -> tuple[bool, str]:
        """
        Evaluate whether the market conditions are worth sending to the LLM.

        Args:
            payload: Computed technical indicators
            asset: Asset pair identifier

        Returns:
            Tuple of (should_skip: bool, reason: str)
        """
        # Check 1: Dead range — BB width too narrow
        if self.is_dead_range(payload):
            reason = (
                f"DEAD RANGE detected: BB width {payload.bollinger_width:.6f} "
                f"< threshold {settings.BB_DEAD_RANGE_THRESHOLD}. "
                f"Market is flat — skipping LLM call."
            )
            logger.info(f"🚫 Pre-filter BLOCKED: {reason}")
            return True, reason

        # Check 2: Dead volume
        if payload.relative_volume == VolumeProfile.DEAD:
            reason = (
                f"DEAD VOLUME detected: volume ratio {payload.volume_ratio:.2f} "
                f"is critically low. No market participation — skipping LLM call."
            )
            logger.info(f"🚫 Pre-filter BLOCKED: {reason}")
            return True, reason

        # Check 3: Cooldown — recently traded this asset
        if self.is_on_cooldown(asset):
            elapsed = time.time() - self._last_trade_time.get(asset, 0)
            remaining = settings.TRADE_COOLDOWN_SECONDS - elapsed
            reason = (
                f"COOLDOWN active for {asset}: {remaining:.0f}s remaining. "
                f"Skipping to avoid overtrading."
            )
            logger.info(f"⏸️ Pre-filter BLOCKED: {reason}")
            return True, reason

        # Check 4: Circuit breaker — too many consecutive losses
        if self._consecutive_losses >= settings.MAX_CONSECUTIVE_LOSSES:
            reason = (
                f"CIRCUIT BREAKER: {self._consecutive_losses} consecutive losses "
                f"(max: {settings.MAX_CONSECUTIVE_LOSSES}). Trading paused."
            )
            logger.warning(f"🛑 Pre-filter BLOCKED: {reason}")
            return True, reason

        # Check 5: Daily loss limit
        if self._daily_loss >= settings.MAX_DAILY_LOSS:
            reason = (
                f"DAILY LOSS LIMIT reached: ${self._daily_loss:.2f} "
                f"(max: ${settings.MAX_DAILY_LOSS:.2f}). Trading halted for today."
            )
            logger.warning(f"🛑 Pre-filter BLOCKED: {reason}")
            return True, reason

        return False, ""

    def is_dead_range(self, payload: TechnicalPayload) -> bool:
        """Check if the market is in a dead range (extremely low volatility)."""
        return payload.bollinger_width < settings.BB_DEAD_RANGE_THRESHOLD

    def is_on_cooldown(self, asset: str) -> bool:
        """Check if an asset is on trade cooldown."""
        last_time = self._last_trade_time.get(asset, 0)
        return (time.time() - last_time) < settings.TRADE_COOLDOWN_SECONDS

    # ══════════════════════════════════════════
    # POST-LLM FILTERS (validate signal quality)
    # ══════════════════════════════════════════

    def validate_signal(self, signal: TradeSignal) -> tuple[bool, str]:
        """
        Validate a trade signal after LLM generation.

        Args:
            signal: The TradeSignal returned by the LLM

        Returns:
            Tuple of (is_valid: bool, reason: str)
        """
        # Filter 1: NO-TRADE directive
        if signal.directive == Directive.NO_TRADE:
            reason = (
                f"LLM returned NO-TRADE directive. "
                f"Reason: {signal.analysis_summary}"
            )
            logger.info(f"⚪ Post-filter: {reason}")
            return False, reason
            
        # Filter 1b: BUY-ONLY restriction
        if signal.directive == Directive.PUT:
            reason = (
                f"Signal is a SELL (PUT) but bot is restricted to BUY-ONLY. "
                f"Rejecting trade."
            )
            logger.info(f"🚫 Post-filter: {reason}")
            return False, reason

        # Filter 2: Confidence below threshold
        if signal.confidence_percentage < settings.CONFIDENCE_THRESHOLD:
            reason = (
                f"Confidence {signal.confidence_percentage}% is below "
                f"threshold {settings.CONFIDENCE_THRESHOLD}%. "
                f"Signal: {signal.directive.value} — REJECTED."
            )
            logger.info(f"⚠️ Post-filter: {reason}")
            return False, reason

        # Filter 3: Low confluence score
        if signal.strategy_confluence_score < 6:
            reason = (
                f"Confluence score {signal.strategy_confluence_score}/10 is too low. "
                f"A minimum of 6 is required for high-accuracy entry."
            )
            logger.info(f"⚠️ Post-filter: {reason}")
            return False, reason

        logger.info(
            f"✅ Signal VALIDATED: {signal.directive.value} "
            f"(confidence: {signal.confidence_percentage}%, "
            f"confluence: {signal.strategy_confluence_score}/10)"
        )
        return True, "Signal passed all post-LLM filters"

    # ══════════════════════════════════════════
    # STATE MANAGEMENT
    # ══════════════════════════════════════════

    def record_trade(self, asset: str):
        """Record that a trade was placed on an asset (starts cooldown)."""
        self._last_trade_time[asset] = time.time()

    def record_result(self, won: bool, amount: float = 0.0):
        """Record a trade result for circuit breaker tracking."""
        if won:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            self._daily_loss += amount

        # Reset daily counter at midnight
        now = time.time()
        if now - self._day_start > 86400:
            self._daily_loss = 0.0
            self._day_start = now

    def reset_circuit_breaker(self):
        """Manually reset the circuit breaker (e.g., after a pause)."""
        self._consecutive_losses = 0
        logger.info("🔄 Circuit breaker reset manually")

    def get_status(self) -> dict:
        """Return current filter state for dashboard display."""
        return {
            "consecutive_losses": self._consecutive_losses,
            "daily_loss": round(self._daily_loss, 2),
            "max_consecutive_losses": settings.MAX_CONSECUTIVE_LOSSES,
            "max_daily_loss": settings.MAX_DAILY_LOSS,
            "assets_on_cooldown": [
                asset for asset, t in self._last_trade_time.items()
                if (time.time() - t) < settings.TRADE_COOLDOWN_SECONDS
            ],
            "circuit_breaker_active": self._consecutive_losses >= settings.MAX_CONSECUTIVE_LOSSES,
            "daily_limit_reached": self._daily_loss >= settings.MAX_DAILY_LOSS,
        }
