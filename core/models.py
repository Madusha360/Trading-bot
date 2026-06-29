"""
Pydantic models for the trading bot's data structures.
Used for type safety, validation, and Gemini structured output schema.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class Directive(str, Enum):
    """Trading signal direction."""
    CALL = "CALL"
    PUT = "PUT"
    NO_TRADE = "NO-TRADE"


class TimeframeMode(str, Enum):
    """Strategic persona mode based on timeframe."""
    SCALPING_EXHAUSTION = "SCALPING EXHAUSTION"
    CONFLUENCE_INTRADAY = "CONFLUENCE INTRADAY"
    MACRO_STRUCTURE = "MACRO STRUCTURE"


class MarketPhase(str, Enum):
    """Current market condition classification."""
    TRENDING_BULLISH = "Trending Bullish"
    TRENDING_BEARISH = "Trending Bearish"
    AGGRESSIVE_RANGE = "Aggressive Range"
    DEAD_RANGE = "Dead Range"


class VolumeProfile(str, Enum):
    """Relative volume classification."""
    EXPANDING = "expanding"
    STABLE = "stable"
    DECREASING = "decreasing"
    DEAD = "dead"


class CandleType(str, Enum):
    """Candle direction."""
    BULLISH = "bullish"
    BEARISH = "bearish"
    DOJI = "doji"


class BodySize(str, Enum):
    """Candle body size classification."""
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class WickSize(str, Enum):
    """Candle wick size classification."""
    NONE = "none"
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


# ──────────────────────────────────────────────
# Candle Data
# ──────────────────────────────────────────────

class CandlePattern(BaseModel):
    """Simplified candle pattern descriptor for LLM consumption."""
    type: CandleType = Field(description="Bullish, bearish, or doji candle")
    body_size: BodySize = Field(description="Size of the candle body relative to recent candles")
    upper_wick: WickSize = Field(description="Size of the upper wick/shadow")
    lower_wick: WickSize = Field(description="Size of the lower wick/shadow")
    pattern_name: Optional[str] = Field(
        default=None,
        description="Detected pattern name if any (e.g., 'pinbar', 'shooting_star', 'engulfing', 'hammer')"
    )


class OHLCVCandle(BaseModel):
    """Raw OHLCV candle data."""
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


# ──────────────────────────────────────────────
# Technical Indicator Payload (sent to LLM)
# ──────────────────────────────────────────────

class TechnicalPayload(BaseModel):
    """
    Complete technical indicator snapshot sent to the LLM.
    Computed by the indicators engine from raw OHLCV data.
    """
    current_price: float = Field(description="Latest closing price")
    ema_20: float = Field(description="20-period Exponential Moving Average")
    ema_50: float = Field(description="50-period Exponential Moving Average")
    ema_200: float = Field(description="200-period Exponential Moving Average")

    # Momentum
    rsi_14: float = Field(description="14-period RSI value (0-100)")
    stochastic_k: float = Field(description="Stochastic %K value (0-100)")
    stochastic_d: float = Field(description="Stochastic %D value (0-100)")

    # Volatility
    bollinger_upper: float = Field(description="Upper Bollinger Band value")
    bollinger_middle: float = Field(description="Middle Bollinger Band (20 SMA)")
    bollinger_lower: float = Field(description="Lower Bollinger Band value")
    bollinger_width: float = Field(description="Bollinger Band width as percentage of middle band")

    # Candlestick analysis
    recent_candles: List[CandlePattern] = Field(
        description="Last 3-5 candles analyzed for patterns"
    )

    # Volume
    relative_volume: VolumeProfile = Field(
        description="Current volume relative to 20-bar average"
    )
    volume_ratio: float = Field(
        description="Numeric ratio of current volume to 20-bar average volume"
    )

    # Trend context
    trend_ema_alignment: str = Field(
        description="EMA stack alignment description (e.g., 'Bullish: Price > EMA20 > EMA50 > EMA200')"
    )
    price_vs_bb: str = Field(
        description="Price position relative to Bollinger Bands (e.g., 'Breaching Upper Band', 'Inside Middle Zone')"
    )


# ──────────────────────────────────────────────
# Trade Signal (LLM output — Gemini response schema)
# ──────────────────────────────────────────────

class TradeSignal(BaseModel):
    """
    The exact JSON output schema returned by the LLM.
    Used as response_schema for Gemini structured output.
    """
    timeframe_mode_applied: TimeframeMode = Field(
        description="Which strategic persona was applied: SCALPING EXHAUSTION, CONFLUENCE INTRADAY, or MACRO STRUCTURE"
    )
    market_phase: MarketPhase = Field(
        description="Current market condition classification"
    )
    strategy_confluence_score: int = Field(
        ge=1, le=10,
        description="Score from 1-10 based on how many strategies align"
    )
    analysis_summary: str = Field(
        description="Short 2-sentence breakdown of indicator and price action alignment"
    )
    directive: Directive = Field(
        description="Trading direction: CALL, PUT, or NO-TRADE"
    )
    recommended_expiration_candles: int = Field(
        ge=1, le=10,
        description="Number of candles for trade expiration (e.g., 1, 2, 3, or 5)"
    )
    confidence_percentage: int = Field(
        ge=0, le=100,
        description="Confidence level. Never output CALL/PUT if under 78 percent"
    )
    invalidation_trigger: str = Field(
        description="Exact technical condition or price point that voids this analysis"
    )


# ──────────────────────────────────────────────
# Session & Trade Tracking
# ──────────────────────────────────────────────

class TradeRecord(BaseModel):
    """Record of a single executed or generated trade signal."""
    timestamp: str
    asset: str
    timeframe: str
    directive: Directive
    confidence: int
    expiration_candles: int
    expiration_minutes: float
    confluence_score: int
    market_phase: MarketPhase
    analysis_summary: str
    invalidation_trigger: str
    executed: bool = False
    result: Optional[str] = None  # "win", "loss", or None if pending
