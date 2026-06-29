"""
Gemini API client with structured JSON output via Pydantic schema.
Handles retries, error handling, and response validation.
Supports mock mode for testing without API quota exhaustion.
"""

import time
import logging
import random
import asyncio

from google import genai
from google.genai import types

from config import settings
from core.models import TradeSignal, TimeframeMode, MarketPhase, Directive, TechnicalPayload

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Wrapper around the Google Gemini API for structured trade signal generation.
    Uses Pydantic response_schema to guarantee valid JSON output.
    Supports mock mode for testing without API quota exhaustion.
    """

    def __init__(self, api_key: str | None = None):
        """
        Initialize the Gemini client.

        Args:
            api_key: Gemini API key. Falls back to settings.GEMINI_API_KEY if not provided.
                    Can be skipped if MOCK_LLM is enabled.
        """
        if not settings.MOCK_LLM:
            key = api_key or settings.GEMINI_API_KEY
            if not key:
                raise ValueError(
                    "GEMINI_API_KEY not set. Add it to your .env file or pass it directly. "
                    "Or set MOCK_LLM=true to use mock signals for testing."
                )
            self.client = genai.Client(api_key=key)
            self.model = settings.GEMINI_MODEL
            logger.info(f"LLM client initialized with model: {self.model}")
        else:
            self.client = None
            self.model = None
            logger.info("LLM client initialized in MOCK MODE (no API calls)")

    def _generate_mock_signal(self, payload: TechnicalPayload) -> TradeSignal:
        """
        Generate a realistic trade signal based on technical indicators.
        Used when mock mode is enabled to avoid API quota exhaustion.

        Args:
            payload: Technical indicator snapshot

        Returns:
            TradeSignal: A realistic signal based on indicator confluence
        """
        rsi = payload.rsi_14
        stoch_k = payload.stochastic_k
        bb_pos = payload.price_vs_bb.lower()
        trend = payload.trend_ema_alignment.lower()
        volume = payload.relative_volume.value

        # Determine directive based on indicator confluence
        is_bullish = "bullish" in trend or "above" in bb_pos
        is_bearish = "bearish" in trend or "below" in bb_pos

        confluence = 0
        directive = Directive.NO_TRADE

        # RSI signals
        if rsi > 70:
            confluence += 2
            is_bearish = True
        elif rsi < 30:
            confluence += 2
            is_bullish = True
        elif 40 < rsi < 60:
            confluence += 1

        # Stochastic signals
        if stoch_k > 80:
            confluence += 1
            is_bearish = True
        elif stoch_k < 20:
            confluence += 1
            is_bullish = True

        # Volume confirmation
        if volume in ["expanding", "stable"]:
            confluence += 1
        elif volume == "dead":
            confluence = max(0, confluence - 1)

        # BB position
        if "breach" in bb_pos:
            confluence += 2
        elif "inside" in bb_pos or "middle" in bb_pos:
            confluence += 1

        # Trend alignment
        if is_bullish and is_bearish:
            confluence = max(1, confluence - 1)  # Conflicting signals
        elif is_bullish:
            confluence += 1
            directive = Directive.CALL if confluence >= 4 else Directive.NO_TRADE
        elif is_bearish:
            confluence += 1
            directive = Directive.PUT if confluence >= 4 else Directive.NO_TRADE

        # Market phase classification
        if "dead" in trend or payload.bollinger_width < 0.002:
            market_phase = MarketPhase.DEAD_RANGE
            if directive != Directive.NO_TRADE:
                directive = Directive.NO_TRADE
        elif "trending bullish" in trend:
            market_phase = MarketPhase.TRENDING_BULLISH
        elif "trending bearish" in trend:
            market_phase = MarketPhase.TRENDING_BEARISH
        else:
            market_phase = MarketPhase.AGGRESSIVE_RANGE

        # Confidence calculation
        base_confidence = min(95, max(60, 60 + (confluence * 5)))
        if directive == Directive.NO_TRADE:
            base_confidence = max(0, base_confidence - 20)
        confidence = int(base_confidence + random.randint(-5, 5))
        confidence = max(0, min(100, confidence))

        # Expiration recommendation (1-3 candles)
        if confluence >= 7:
            expiration = 1
        elif confluence >= 5:
            expiration = 2
        else:
            expiration = 3

        # Analysis summary
        summaries = {
            Directive.CALL: [
                f"RSI {rsi:.0f} in bullish zone with EMA alignment. Volume {volume}.",
                f"Price above EMAs with Stochastic K {stoch_k:.0f}. Trend continuation setup.",
                f"Bollinger Band support intact. Bullish confluence {confluence}/10.",
            ],
            Directive.PUT: [
                f"RSI {rsi:.0f} in bearish zone with downtrend structure. Volume {volume}.",
                f"Price below EMAs with Stochastic K {stoch_k:.0f}. Reversal potential high.",
                f"Upper BB rejection detected. Bearish confluence {confluence}/10.",
            ],
            Directive.NO_TRADE: [
                f"Market in {market_phase.value}. Insufficient confluence ({confluence}/10).",
                f"Conflicting signals: RSI {rsi:.0f}, Vol {volume}, BB {bb_pos}.",
                f"Waiting for clearer directional setup.",
            ],
        }
        analysis = random.choice(summaries[directive])

        return TradeSignal(
            timeframe_mode_applied=TimeframeMode.SCALPING_EXHAUSTION,  # Mock always uses this
            market_phase=market_phase,
            strategy_confluence_score=min(10, max(1, confluence)),
            analysis_summary=analysis,
            directive=directive,
            recommended_expiration_candles=expiration,
            confidence_percentage=confidence,
            invalidation_trigger=f"Price closes beyond 2x ATR or volume spike >3x average",
        )

    async def analyze_market(
        self,
        system_prompt: str,
        user_message: str,
        payload: TechnicalPayload | None = None,
    ) -> TradeSignal:
        """
        Send the analysis request to Gemini and return a validated TradeSignal.
        If MOCK_LLM is enabled, generates a realistic mock signal instead.

        Args:
            system_prompt: The fully formatted multi-timeframe system prompt
            user_message: The user-facing analysis request
            payload: Technical indicator payload (required if using mock mode)

        Returns:
            TradeSignal: Validated Pydantic model of the LLM's trading signal

        Raises:
            RuntimeError: If all retry attempts are exhausted (or if mock mode lacks payload)
        """
        # Use mock signal if enabled
        if settings.MOCK_LLM:
            if payload is None:
                raise ValueError("payload is required when MOCK_LLM is enabled")
            signal = self._generate_mock_signal(payload)
            logger.info(
                f"[MOCK] LLM signal generated: {signal.directive.value} "
                f"(confidence: {signal.confidence_percentage}%, "
                f"confluence: {signal.strategy_confluence_score}/10)"
            )
            return signal

        # Real API call
        last_error: Exception | None = None

        for attempt in range(1, settings.LLM_MAX_RETRIES + 1):
            try:
                logger.info(f"LLM API call attempt {attempt}/{settings.LLM_MAX_RETRIES}")

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=[
                        types.Content(
                            role="user",
                            parts=[types.Part(text=user_message)],
                        ),
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=TradeSignal,
                        temperature=0.1,  # Low temperature for deterministic analysis
                    ),
                )

                # Parse the structured response
                if hasattr(response, "parsed") and response.parsed is not None:
                    from typing import cast
                    signal = cast(TradeSignal, response.parsed)
                    logger.info(
                        f"LLM signal received: {signal.directive.value} "
                        f"(confidence: {signal.confidence_percentage}%, "
                        f"mode: {signal.timeframe_mode_applied.value})"
                    )
                    return signal

                # Fallback: manually parse the text response
                if response.text:
                    logger.error(f"RAW LLM RESPONSE TEXT:\n{response.text}")
                    import json
                    raw = json.loads(response.text)
                    signal = TradeSignal(**raw)
                    logger.info(
                        f"LLM signal parsed from text: {signal.directive.value} "
                        f"(confidence: {signal.confidence_percentage}%)"
                    )
                    return signal

                raise ValueError("Empty response from Gemini API")

            except Exception as e:
                last_error = e
                delay = settings.LLM_RETRY_DELAY * attempt
                
                # Check for 429 rate limit and apply longer backoff
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if "limit: 0" in error_str:
                        # Hard quota exhaustion, waiting won't help. Auto fallback.
                        logger.error("Gemini API Quota Exhausted (limit: 0). Automatically falling back to MOCK signal generation.")
                        if payload is not None:
                            return self._generate_mock_signal(payload)
                        else:
                            raise RuntimeError("API Quota Exhausted and no payload available for MOCK fallback.")
                    delay = 60.0  # Gemini API usually resets after a minute
                    logger.warning(
                        f"LLM attempt {attempt} failed: 429 Rate Limit hit. "
                        f"Backing off for {delay:.1f}s..."
                    )
                else:
                    logger.warning(
                        f"LLM attempt {attempt} failed: {type(e).__name__}: {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    
                if attempt < settings.LLM_MAX_RETRIES:
                    await asyncio.sleep(delay)

        raise RuntimeError(
            f"LLM analysis failed after {settings.LLM_MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        )
