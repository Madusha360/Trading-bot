"""
Backtesting engine for validating trading signals against historical data.
Replays candle history, generates signals, and scores performance metrics.
"""

import logging
from datetime import datetime
from typing import List, Optional
import pandas as pd

from core.indicators import compute_indicators
from core.llm_client import LLMClient
from core.models import TradeSignal, Directive, MarketPhase
from core.prompt_engine import build_system_prompt, build_user_message
from core.signal_filter import SignalFilter
from config import settings

logger = logging.getLogger(__name__)


class BacktestResult:
    """Holds the results of a backtest run."""
    
    def __init__(self):
        self.signals_generated: List[TradeSignal] = []
        self.valid_signals: List[TradeSignal] = []
        self.calls: int = 0
        self.puts: int = 0
        self.no_trades: int = 0
        self.avg_confidence: float = 0.0
        self.avg_confluence: float = 0.0
        self.win_rate: float = 0.0  # Requires actual execution data
        
    def summary(self) -> str:
        """Return a formatted summary of backtest results."""
        return f"""
BACKTEST RESULTS
════════════════════════════════════════════
Total Signals Generated:     {len(self.signals_generated)}
Valid Signals (post-filter): {len(self.valid_signals)}
  ├─ CALLS:    {self.calls}
  ├─ PUTs:     {self.puts}
  └─ NO-TRADE: {self.no_trades}

Signal Quality:
  ├─ Avg Confidence:  {self.avg_confidence:.1f}%
  └─ Avg Confluence:  {self.avg_confluence:.1f}/10

Filter Effectiveness:
  └─ Pass Rate: {(len(self.valid_signals) / max(1, len(self.signals_generated)) * 100):.1f}%
════════════════════════════════════════════
"""


class Backtester:
    """Run backtests on historical candle data."""
    
    def __init__(self, timeframe_label: str, asset_pair: str):
        """
        Initialize backtester.
        
        Args:
            timeframe_label: Human-readable timeframe (e.g., "1 Minute")
            asset_pair: Asset pair (e.g., "EUR/USD")
        """
        self.timeframe_label = timeframe_label
        self.asset_pair = asset_pair
        self.llm = LLMClient()
        self.signal_filter = SignalFilter()
        self.result = BacktestResult()
        
    def run(self, df: pd.DataFrame) -> BacktestResult:
        """
        Run backtest on historical candle data.
        
        Args:
            df: DataFrame with OHLCV data (open, high, low, close, volume)
            
        Returns:
            BacktestResult with metrics
        """
        if len(df) < 50:
            logger.warning(f"Insufficient data: {len(df)} candles (need 50+)")
            return self.result
            
        self.result = BacktestResult()
        logger.info(f"Starting backtest: {self.asset_pair} @ {self.timeframe_label} ({len(df)} candles)")
        
        # Use a rolling window to simulate real-time analysis
        for i in range(50, len(df)):
            # Get historical slice up to current point
            hist_df = df.iloc[:i+1].copy()
            
            # Compute indicators
            payload = compute_indicators(hist_df)
            
            # Pre-filter check
            should_skip, _ = self.signal_filter.should_skip_llm(payload, self.asset_pair)
            if should_skip:
                continue
            
            # Generate signal
            try:
                system_prompt = build_system_prompt(self.timeframe_label, self.asset_pair, payload)
                user_message = build_user_message(self.timeframe_label, self.asset_pair)
                signal = self.llm.analyze_market(system_prompt, user_message, payload)
                
                self.result.signals_generated.append(signal)
                
                # Post-filter check
                is_valid, _ = self.signal_filter.validate_signal(signal)
                if is_valid:
                    self.result.valid_signals.append(signal)
                    
                    # Count directives
                    if signal.directive == Directive.CALL:
                        self.result.calls += 1
                    elif signal.directive == Directive.PUT:
                        self.result.puts += 1
                    else:
                        self.result.no_trades += 1
                        
            except Exception as e:
                logger.debug(f"Signal generation failed at candle {i}: {e}")
                continue
        
        # Calculate averages
        if self.result.signals_generated:
            self.result.avg_confidence = sum(s.confidence_percentage for s in self.result.signals_generated) / len(self.result.signals_generated)
            self.result.avg_confluence = sum(s.strategy_confluence_score for s in self.result.signals_generated) / len(self.result.signals_generated)
        
        logger.info(f"Backtest complete: {len(self.result.signals_generated)} signals, {len(self.result.valid_signals)} valid")
        return self.result
