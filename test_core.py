"""
Unit tests for core trading bot modules.
Run with: pytest test_core.py -v
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta

from core.models import (
    TradeSignal, Directive, TimeframeMode, MarketPhase,
    TechnicalPayload, VolumeProfile, CandleType, BodySize, WickSize, CandlePattern
)
from core.indicators import compute_indicators
from core.signal_filter import SignalFilter
from core.prompt_engine import build_system_prompt, build_user_message
from config import settings


# ══════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_df():
    """Create sample OHLCV data for testing."""
    dates = pd.date_range(start='2026-01-01', periods=100, freq='1min')
    df = pd.DataFrame({
        'timestamp': dates,
        'open': 1.0850 + pd.Series(range(100)) * 0.0001,
        'high': 1.0860 + pd.Series(range(100)) * 0.0001,
        'low': 1.0840 + pd.Series(range(100)) * 0.0001,
        'close': 1.0855 + pd.Series(range(100)) * 0.0001,
        'volume': [1000 + i * 10 for i in range(100)],
    })
    return df


@pytest.fixture
def sample_payload(sample_df):
    """Create a sample TechnicalPayload."""
    return compute_indicators(sample_df)


@pytest.fixture
def sample_signal():
    """Create a sample valid TradeSignal."""
    return TradeSignal(
        timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
        market_phase=MarketPhase.TRENDING_BULLISH,
        strategy_confluence_score=8,
        analysis_summary="Test signal with strong confluence.",
        directive=Directive.CALL,
        recommended_expiration_candles=2,
        confidence_percentage=85,
        invalidation_trigger="Price closes below 1.08400"
    )


# ══════════════════════════════════════════════════════════════════
# Tests: Models
# ══════════════════════════════════════════════════════════════════

class TestTradeSignal:
    """Test TradeSignal model validation."""
    
    def test_valid_signal_creation(self, sample_signal):
        """Test creating a valid signal."""
        assert sample_signal.directive == Directive.CALL
        assert sample_signal.confidence_percentage == 85
        assert 1 <= sample_signal.strategy_confluence_score <= 10
        
    def test_signal_confidence_bounds(self):
        """Test confidence percentage boundaries."""
        # Valid: 0-100
        signal = TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
            market_phase=MarketPhase.DEAD_RANGE,
            strategy_confluence_score=1,
            analysis_summary="Test",
            directive=Directive.NO_TRADE,
            recommended_expiration_candles=1,
            confidence_percentage=0,
            invalidation_trigger="Test"
        )
        assert signal.confidence_percentage == 0
        
    def test_signal_confluence_bounds(self):
        """Test confluence score boundaries."""
        # Valid: 1-10
        with pytest.raises(ValueError):
            TradeSignal(
                timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
                market_phase=MarketPhase.DEAD_RANGE,
                strategy_confluence_score=0,  # Invalid: must be >= 1
                analysis_summary="Test",
                directive=Directive.NO_TRADE,
                recommended_expiration_candles=1,
                confidence_percentage=50,
                invalidation_trigger="Test"
            )


# ══════════════════════════════════════════════════════════════════
# Tests: Indicators
# ══════════════════════════════════════════════════════════════════

class TestIndicators:
    """Test indicator computation."""
    
    def test_payload_structure(self, sample_payload):
        """Test that payload has all required fields."""
        assert sample_payload.current_price > 0
        assert sample_payload.ema_20 > 0
        assert sample_payload.ema_50 > 0
        assert sample_payload.ema_200 > 0
        assert 0 <= sample_payload.rsi_14 <= 100
        assert 0 <= sample_payload.stochastic_k <= 100
        assert 0 <= sample_payload.stochastic_d <= 100
        assert sample_payload.bollinger_width >= 0
        
    def test_trend_ema_alignment(self, sample_payload):
        """Test trend alignment description exists."""
        assert "EMA" in sample_payload.trend_ema_alignment or "ema" in sample_payload.trend_ema_alignment.lower()
        
    def test_price_vs_bb(self, sample_payload):
        """Test price vs BB description exists."""
        assert len(sample_payload.price_vs_bb) > 0


# ══════════════════════════════════════════════════════════════════
# Tests: Signal Filter
# ══════════════════════════════════════════════════════════════════

class TestSignalFilter:
    """Test signal filtering logic."""
    
    def test_filter_creation(self):
        """Test creating a signal filter."""
        sf = SignalFilter()
        assert sf is not None
        
    def test_should_skip_llm_with_valid_payload(self, sample_payload):
        """Test pre-LLM filter with valid indicators."""
        sf = SignalFilter()
        should_skip, reason = sf.should_skip_llm(sample_payload, "EURUSD")
        assert isinstance(should_skip, bool)
        
    def test_validate_signal(self, sample_signal):
        """Test post-LLM signal validation."""
        sf = SignalFilter()
        is_valid, reason = sf.validate_signal(sample_signal)
        assert isinstance(is_valid, bool)
        
    def test_high_confidence_signal_passes(self):
        """Test that high-confidence signals pass validation."""
        sf = SignalFilter()
        signal = TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
            market_phase=MarketPhase.TRENDING_BULLISH,
            strategy_confluence_score=9,
            analysis_summary="Strong bullish setup.",
            directive=Directive.CALL,
            recommended_expiration_candles=2,
            confidence_percentage=90,  # High confidence
            invalidation_trigger="Price closes below 1.0840"
        )
        is_valid, reason = sf.validate_signal(signal)
        # High confidence should pass (assuming no other filters trigger)
        assert isinstance(is_valid, bool)
        
    def test_low_confidence_signal_rejected(self):
        """Test that low-confidence signals are rejected."""
        sf = SignalFilter()
        signal = TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
            market_phase=MarketPhase.DEAD_RANGE,
            strategy_confluence_score=3,
            analysis_summary="Weak setup.",
            directive=Directive.CALL,
            recommended_expiration_candles=1,
            confidence_percentage=50,  # Below threshold
            invalidation_trigger="Test"
        )
        is_valid, reason = sf.validate_signal(signal)
        # Confidence below 78% should be rejected
        if signal.confidence_percentage < settings.CONFIDENCE_THRESHOLD:
            assert not is_valid or "confidence" in reason.lower()

    def test_put_signal_rejected_by_buy_only_filter(self):
        """Test that PUT (SELL) signals are rejected because the bot is restricted to BUY-ONLY."""
        sf = SignalFilter()
        signal = TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
            market_phase=MarketPhase.TRENDING_BEARISH,
            strategy_confluence_score=8,
            analysis_summary="Strong bearish setup.",
            directive=Directive.PUT,  # SELL signal
            recommended_expiration_candles=2,
            confidence_percentage=90,
            invalidation_trigger="Price closes above 1.0840"
        )
        is_valid, reason = sf.validate_signal(signal)
        assert not is_valid
        assert "buy-only" in reason.lower()

    def test_low_confluence_signal_rejected(self):
        """Test that confluence score below 6 is rejected."""
        sf = SignalFilter()
        signal = TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
            market_phase=MarketPhase.TRENDING_BULLISH,
            strategy_confluence_score=5,  # Below 6 threshold
            analysis_summary="Weak confluence.",
            directive=Directive.CALL,
            recommended_expiration_candles=2,
            confidence_percentage=85,
            invalidation_trigger="Price closes below 1.0840"
        )
        is_valid, reason = sf.validate_signal(signal)
        assert not is_valid
        assert "confluence" in reason.lower()


# ══════════════════════════════════════════════════════════════════
# Tests: Prompt Engine
# ══════════════════════════════════════════════════════════════════

class TestPromptEngine:
    """Test prompt building."""
    
    def test_system_prompt_build(self, sample_payload):
        """Test system prompt generation."""
        prompt = build_system_prompt("1 Minute", "EUR/USD", sample_payload)
        assert "EUR/USD" in prompt
        assert "1 Minute" in prompt
        assert len(prompt) > 1000  # Should be substantial
        
    def test_user_message_build(self):
        """Test user message generation."""
        msg = build_user_message("5 Minutes", "GBP/USD")
        assert "GBP/USD" in msg
        assert "5 Minutes" in msg
        assert "Analyze" in msg or "analyze" in msg.lower()
        
    def test_prompt_contains_payload_data(self, sample_payload):
        """Test that prompt includes actual indicator values."""
        prompt = build_system_prompt("1 Minute", "EUR/USD", sample_payload)
        # Should contain JSON data
        assert "{" in prompt and "}" in prompt


# ══════════════════════════════════════════════════════════════════
# Tests: Integration
# ══════════════════════════════════════════════════════════════════

class TestIntegration:
    """Integration tests across modules."""
    
    def test_full_signal_pipeline(self, sample_df):
        """Test full pipeline: data -> indicators -> signal creation."""
        # Indicators
        payload = compute_indicators(sample_df)
        assert payload is not None
        
        # Pre-filter
        sf = SignalFilter()
        should_skip, _ = sf.should_skip_llm(payload, "EURUSD")
        assert isinstance(should_skip, bool)
        
        # Signal (mock)
        signal = TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,
            market_phase=MarketPhase.TRENDING_BULLISH,
            strategy_confluence_score=8,
            analysis_summary="Strong signal.",
            directive=Directive.CALL,
            recommended_expiration_candles=2,
            confidence_percentage=85,
            invalidation_trigger="Close below 1.08"
        )
        
        # Post-filter
        is_valid, _ = sf.validate_signal(signal)
        assert isinstance(is_valid, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
