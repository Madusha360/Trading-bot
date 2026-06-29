# pyright: reportArgumentType=false
"""
Technical indicator computation engine.
Uses the 'ta' (Technical Analysis) library to calculate all indicators
from raw OHLCV data and returns a TechnicalPayload ready for LLM injection.

Note: We use 'ta' instead of 'pandas-ta' for Python 3.14+ compatibility
(pandas-ta requires numba which doesn't support Python 3.14).
"""

from typing import List

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands
from ta.trend import EMAIndicator

from config import settings
from core.models import (
    BodySize,
    CandlePattern,
    CandleType,
    TechnicalPayload,
    VolumeProfile,
    WickSize,
)


def compute_indicators(df: pd.DataFrame) -> TechnicalPayload:
    """
    Compute all technical indicators from a DataFrame of OHLCV data.

    Args:
        df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
            indexed by timestamp. Must have at least 50 rows.

    Returns:
        TechnicalPayload with all computed indicator values.
    """
    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ── EMAs ──────────────────────────────────
    ema_20_indicator = EMAIndicator(close=close, window=settings.EMA_FAST)
    ema_50_indicator = EMAIndicator(close=close, window=settings.EMA_MEDIUM)
    ema_200_indicator = EMAIndicator(close=close, window=settings.EMA_SLOW)

    df["ema_20"] = ema_20_indicator.ema_indicator()
    df["ema_50"] = ema_50_indicator.ema_indicator()
    df["ema_200"] = ema_200_indicator.ema_indicator()

    # ── RSI ───────────────────────────────────
    rsi_indicator = RSIIndicator(close=close, window=settings.RSI_PERIOD)
    df["rsi_14"] = rsi_indicator.rsi()

    # ── Stochastic Oscillator ─────────────────
    stoch_indicator = StochasticOscillator(
        high=high,
        low=low,
        close=close,
        window=settings.STOCHASTIC_K,
        smooth_window=settings.STOCHASTIC_D,
    )
    df["stoch_k"] = stoch_indicator.stoch()
    df["stoch_d"] = stoch_indicator.stoch_signal()

    # ── Bollinger Bands ───────────────────────
    bb_indicator = BollingerBands(
        close=close,
        window=settings.BB_PERIOD,
        window_dev=int(settings.BB_STD_DEV),
    )
    df["bb_upper"] = bb_indicator.bollinger_hband()
    df["bb_middle"] = bb_indicator.bollinger_mavg()
    df["bb_lower"] = bb_indicator.bollinger_lband()
    df["bb_width"] = bb_indicator.bollinger_wband()

    # ── Extract latest values ─────────────────
    latest = df.iloc[-1]
    current_price = float(latest["close"])

    ema_20 = _safe_float(latest.get("ema_20"), current_price)
    ema_50 = _safe_float(latest.get("ema_50"), current_price)
    ema_200 = _safe_float(latest.get("ema_200"), current_price)

    rsi_14 = _safe_float(latest.get("rsi_14"), 50.0)
    stochastic_k = _safe_float(latest.get("stoch_k"), 50.0)
    stochastic_d = _safe_float(latest.get("stoch_d"), 50.0)

    bb_upper = _safe_float(latest.get("bb_upper"), current_price + 0.001)
    bb_middle = _safe_float(latest.get("bb_middle"), current_price)
    bb_lower = _safe_float(latest.get("bb_lower"), current_price - 0.001)

    # Bollinger Band width as percentage of middle band
    _safe_float(latest.get("bb_width"), 0.0)
    # The ta library's wband() returns (upper - lower) / middle already
    # but let's compute it ourselves for consistency
    bb_width = (bb_upper - bb_lower) / bb_middle if bb_middle != 0 else 0.0

    # ── Volume Analysis ───────────────────────
    volume_ratio, volume_profile = _compute_volume_profile(df)

    # ── Candle Pattern Analysis ───────────────
    recent_candles = _analyze_recent_candles(df, num_candles=5)

    # ── Trend Alignment ───────────────────────
    trend_alignment = _describe_trend_alignment(current_price, ema_20, ema_50, ema_200)
    price_vs_bb = _describe_price_vs_bb(current_price, bb_upper, bb_middle, bb_lower)

    return TechnicalPayload(
        current_price=round(current_price, 5),
        ema_20=round(ema_20, 5),
        ema_50=round(ema_50, 5),
        ema_200=round(ema_200, 5),
        rsi_14=round(rsi_14, 2),
        stochastic_k=round(stochastic_k, 2),
        stochastic_d=round(stochastic_d, 2),
        bollinger_upper=round(bb_upper, 5),
        bollinger_middle=round(bb_middle, 5),
        bollinger_lower=round(bb_lower, 5),
        bollinger_width=round(bb_width, 6),
        recent_candles=recent_candles,
        relative_volume=volume_profile,
        volume_ratio=round(volume_ratio, 2),
        trend_ema_alignment=trend_alignment,
        price_vs_bb=price_vs_bb,
    )


def _safe_float(value, default: float) -> float:
    """Safely convert a value to float, handling NaN and None."""
    if value is None:
        return default
    try:
        result = float(value)
        if np.isnan(result):
            return default
        return result
    except (ValueError, TypeError):
        return default


def _compute_volume_profile(df: pd.DataFrame) -> tuple[float, VolumeProfile]:
    """Classify current volume relative to the 20-bar average."""
    if "volume" not in df.columns or df["volume"].sum() == 0:
        return 0.0, VolumeProfile.STABLE

    avg_volume_20 = df["volume"].iloc[-20:].mean()
    current_volume = float(df["volume"].iloc[-1])

    if avg_volume_20 == 0:
        return 0.0, VolumeProfile.DEAD

    ratio = current_volume / avg_volume_20

    if ratio < 0.3:
        profile = VolumeProfile.DEAD
    elif ratio < 0.7:
        profile = VolumeProfile.DECREASING
    elif ratio < 1.3:
        profile = VolumeProfile.STABLE
    else:
        profile = VolumeProfile.EXPANDING

    return ratio, profile


def _classify_wick(wick_ratio: float) -> WickSize:
    """Classify wick size based on ratio to total candle range."""
    if wick_ratio < 0.05:
        return WickSize.NONE
    elif wick_ratio < 0.25:
        return WickSize.SHORT
    elif wick_ratio < 0.50:
        return WickSize.MEDIUM
    else:
        return WickSize.LONG


def _classify_body(body_ratio: float) -> BodySize:
    """Classify body size based on ratio to recent average range."""
    if body_ratio < 0.33:
        return BodySize.SMALL
    elif body_ratio < 0.66:
        return BodySize.MEDIUM
    else:
        return BodySize.LARGE


def _detect_pattern(
    candle_type: CandleType,
    body_size: BodySize,
    upper_wick: WickSize,
    lower_wick: WickSize,
) -> str | None:
    """Detect common candlestick patterns from body/wick characteristics."""
    # Pinbar / Hammer — small body, one very long wick
    if body_size == BodySize.SMALL:
        if lower_wick == WickSize.LONG and upper_wick in (WickSize.NONE, WickSize.SHORT):
            return "hammer" if candle_type == CandleType.BULLISH else "pinbar_bullish"
        if upper_wick == WickSize.LONG and lower_wick in (WickSize.NONE, WickSize.SHORT):
            return "shooting_star" if candle_type == CandleType.BEARISH else "pinbar_bearish"
        if upper_wick in (WickSize.MEDIUM, WickSize.LONG) and lower_wick in (WickSize.MEDIUM, WickSize.LONG):
            return "doji_long_legged"

    # Marubozu — large body, no wicks
    if body_size == BodySize.LARGE:
        if upper_wick == WickSize.NONE and lower_wick == WickSize.NONE:
            return "marubozu"

    return None


def _analyze_recent_candles(df: pd.DataFrame, num_candles: int = 5) -> List[CandlePattern]:
    """Analyze the last N candles for patterns and characteristics."""
    recent = df.iloc[-num_candles:]
    avg_range = (df["high"] - df["low"]).iloc[-20:].mean()
    if avg_range == 0:
        avg_range = 1e-10

    patterns: List[CandlePattern] = []

    for row in recent.itertuples():
        o, h, low_val, c = float(row.open), float(row.high), float(row.low), float(row.close)
        total_range = h - low_val

        if total_range == 0:
            total_range = 1e-10

        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - low_val

        # Direction
        if abs(c - o) / total_range < 0.05:
            candle_type = CandleType.DOJI
        elif c >= o:
            candle_type = CandleType.BULLISH
        else:
            candle_type = CandleType.BEARISH

        body_size = _classify_body(body / avg_range)
        upper_wick_size = _classify_wick(upper_wick / total_range)
        lower_wick_size = _classify_wick(lower_wick / total_range)

        pattern_name = _detect_pattern(candle_type, body_size, upper_wick_size, lower_wick_size)

        patterns.append(CandlePattern(
            type=candle_type,
            body_size=body_size,
            upper_wick=upper_wick_size,
            lower_wick=lower_wick_size,
            pattern_name=pattern_name,
        ))

    # Check for engulfing pattern (last 2 candles)
    if len(patterns) >= 2:
        prev, curr = patterns[-2], patterns[-1]
        if (prev.type == CandleType.BEARISH and curr.type == CandleType.BULLISH
                and curr.body_size == BodySize.LARGE and prev.body_size in (BodySize.SMALL, BodySize.MEDIUM)):
            patterns[-1].pattern_name = "bullish_engulfing"
        elif (prev.type == CandleType.BULLISH and curr.type == CandleType.BEARISH
              and curr.body_size == BodySize.LARGE and prev.body_size in (BodySize.SMALL, BodySize.MEDIUM)):
            patterns[-1].pattern_name = "bearish_engulfing"

    return patterns


def _describe_trend_alignment(price: float, ema20: float, ema50: float, ema200: float) -> str:
    """Describe the EMA stack alignment for the LLM."""
    above_20 = price > ema20
    above_50 = price > ema50
    above_200 = price > ema200

    if above_20 and above_50 and above_200:
        if ema20 > ema50 > ema200:
            return "Strong Bullish: Price > EMA20 > EMA50 > EMA200 (perfect bull stack)"
        return "Bullish: Price above all EMAs but stack not perfectly aligned"
    elif not above_20 and not above_50 and not above_200:
        if ema20 < ema50 < ema200:
            return "Strong Bearish: Price < EMA20 < EMA50 < EMA200 (perfect bear stack)"
        return "Bearish: Price below all EMAs but stack not perfectly aligned"
    elif above_200 and not above_20:
        return "Pullback in Uptrend: Price below EMA20 but above EMA200"
    elif not above_200 and above_20:
        return "Rally in Downtrend: Price above EMA20 but below EMA200"
    else:
        return f"Mixed/Transitional: Price vs EMA20={'Above' if above_20 else 'Below'}, EMA50={'Above' if above_50 else 'Below'}, EMA200={'Above' if above_200 else 'Below'}"


def _describe_price_vs_bb(price: float, upper: float, middle: float, lower: float) -> str:
    """Describe price position relative to Bollinger Bands."""
    if price >= upper:
        return "Breaching Upper Band (overbought zone — potential reversal or breakout)"
    elif price <= lower:
        return "Breaching Lower Band (oversold zone — potential reversal or breakout)"
    elif price > middle:
        bb_range = upper - middle
        if bb_range > 0 and (price - middle) / bb_range > 0.8:
            return "Near Upper Band (approaching overbought)"
        return "Upper Half (above middle band, moderate bullish zone)"
    else:
        bb_range = middle - lower
        if bb_range > 0 and (middle - price) / bb_range > 0.8:
            return "Near Lower Band (approaching oversold)"
        return "Lower Half (below middle band, moderate bearish zone)"
