"""
Simulated market data feed for offline testing and demo mode.
Generates realistic OHLCV data using random walk with configurable drift.
No external dependencies required beyond numpy and pandas.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════
# Default parameters for realistic forex simulation
# ══════════════════════════════════════════════════

ASSET_PROFILES = {
    "EURUSD": {"base_price": 1.0845, "volatility": 0.00015, "spread": 0.00001},
    "GBPUSD": {"base_price": 1.2720, "volatility": 0.00020, "spread": 0.00001},
    "USDJPY": {"base_price": 149.50,  "volatility": 0.015,   "spread": 0.001},
    "AUDUSD": {"base_price": 0.6580, "volatility": 0.00012, "spread": 0.00001},
    "USDCAD": {"base_price": 1.3650, "volatility": 0.00013, "spread": 0.00001},
    "EURGBP": {"base_price": 0.8520, "volatility": 0.00010, "spread": 0.00001},
    "EURJPY": {"base_price": 162.10, "volatility": 0.020,   "spread": 0.001},
    "GBPJPY": {"base_price": 190.30, "volatility": 0.025,   "spread": 0.001},
    "NZDUSD": {"base_price": 0.6140, "volatility": 0.00012, "spread": 0.00001},
    "USDCHF": {"base_price": 0.8890, "volatility": 0.00012, "spread": 0.00001},
}

# Map timeframe to seconds
TIMEFRAME_SECONDS = {
    "1m": 60,
    "2m": 120,
    "5m": 300,
    "15m": 900,
}


class DemoFeed:
    """
    Generates realistic simulated OHLCV market data for offline testing.
    Supports all four timeframes and includes:
    - Random walk with mean-reversion tendency
    - Realistic volume patterns (higher at opens, random spikes)
    - Trend injection (gradual drift to create tradeable conditions)
    - Volatility clustering (periods of high and low volatility)
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Args:
            seed: Optional random seed for reproducible simulations
        """
        self.rng = np.random.default_rng(seed)
        self._candle_buffers: dict[str, pd.DataFrame] = {}
        logger.info(f"Demo feed initialized (seed: {seed or 'random'})")

    def get_candles(
        self,
        asset: str,
        timeframe: str,
        count: int = 250,
    ) -> pd.DataFrame:
        """
        Generate or extend simulated candle data.

        On first call, generates `count` historical candles.
        On subsequent calls, appends new candles to simulate live data.

        Args:
            asset: Asset pair (e.g., "EURUSD")
            timeframe: Timeframe code (e.g., "1m", "5m")
            count: Number of candles to generate/maintain

        Returns:
            DataFrame with columns: ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        """
        buffer_key = f"{asset}_{timeframe}"

        if buffer_key not in self._candle_buffers:
            # Generate initial historical data
            df = self._generate_candles(asset, timeframe, count)
            self._candle_buffers[buffer_key] = df
            logger.info(f"Generated {count} demo candles for {asset} @ {timeframe}")
        else:
            # Append a new candle to simulate live feed
            existing = self._candle_buffers[buffer_key]
            new_candle = self._generate_next_candle(existing, asset, timeframe)
            self._candle_buffers[buffer_key] = pd.concat(
                [existing, new_candle], ignore_index=True
            ).tail(count)

        return self._candle_buffers[buffer_key].copy()

    def load_from_csv(self, filepath: str | Path) -> pd.DataFrame:
        """
        Load OHLCV data from a CSV file.

        Expected columns: timestamp, open, high, low, close, volume

        Args:
            filepath: Path to the CSV file

        Returns:
            DataFrame with standardized columns
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {filepath}")

        df = pd.read_csv(path)

        # Normalize column names
        col_map = {}
        for col in df.columns:
            lower = col.lower().strip()
            if lower in ("timestamp", "time", "date", "datetime"):
                col_map[col] = "timestamp"
            elif lower in ("open", "o"):
                col_map[col] = "open"
            elif lower in ("high", "h", "max"):
                col_map[col] = "high"
            elif lower in ("low", "l", "min"):
                col_map[col] = "low"
            elif lower in ("close", "c"):
                col_map[col] = "close"
            elif lower in ("volume", "vol", "v"):
                col_map[col] = "volume"

        df = df.rename(columns=col_map)

        required = ["open", "high", "low", "close"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"CSV missing required column: {col}")

        if "volume" not in df.columns:
            df["volume"] = 0.0

        if "timestamp" not in df.columns:
            df["timestamp"] = range(len(df))

        logger.info(f"Loaded {len(df)} candles from CSV: {filepath}")
        return df

    def _generate_candles(
        self,
        asset: str,
        timeframe: str,
        count: int,
    ) -> pd.DataFrame:
        """Generate a full batch of historical candle data."""
        profile = ASSET_PROFILES.get(asset, ASSET_PROFILES["EURUSD"])
        base_price = profile["base_price"]
        volatility = profile["volatility"]

        tf_seconds = TIMEFRAME_SECONDS.get(timeframe, 60)
        now = time.time()
        start_time = now - (count * tf_seconds)

        records = []
        price = base_price

        # Create volatility clustering (regime changes)
        vol_regime = self.rng.choice([0.5, 1.0, 1.5, 2.0], size=count, p=[0.2, 0.4, 0.3, 0.1])

        # Create trend drift (small bias over time)
        drift_direction = self.rng.choice([-1, 0, 1], p=[0.3, 0.3, 0.4])
        drift = drift_direction * volatility * 0.05

        for i in range(count):
            timestamp = start_time + (i * tf_seconds)
            local_vol = volatility * vol_regime[i]

            # Random returns with drift and mean reversion
            mean_reversion = (base_price - price) * 0.001
            returns = self.rng.normal(drift + mean_reversion, local_vol)

            open_price = price
            close_price = open_price + returns

            # Generate realistic high/low using intra-candle volatility
            intra_range = abs(returns) + self.rng.exponential(local_vol * 0.5)
            high_price = max(open_price, close_price) + abs(self.rng.normal(0, intra_range * 0.3))
            low_price = min(open_price, close_price) - abs(self.rng.normal(0, intra_range * 0.3))

            # Ensure OHLC consistency
            high_price = max(high_price, open_price, close_price)
            low_price = min(low_price, open_price, close_price)

            # Volume with realistic patterns
            base_volume = 1000 + self.rng.exponential(500)
            volume_spike = 1.0 + self.rng.exponential(0.3) if self.rng.random() < 0.15 else 1.0
            volume = base_volume * vol_regime[i] * volume_spike

            records.append({
                "timestamp": timestamp,
                "open": round(open_price, 5),
                "high": round(high_price, 5),
                "low": round(low_price, 5),
                "close": round(close_price, 5),
                "volume": round(volume, 2),
            })

            price = close_price

        return pd.DataFrame(records)

    def _generate_next_candle(
        self,
        existing: pd.DataFrame,
        asset: str,
        timeframe: str,
    ) -> pd.DataFrame:
        """Generate a single new candle based on the last known state."""
        profile = ASSET_PROFILES.get(asset, ASSET_PROFILES["EURUSD"])
        volatility = profile["volatility"]

        tf_seconds = TIMEFRAME_SECONDS.get(timeframe, 60)
        last_row = existing.iloc[-1]

        price = float(last_row["close"])
        timestamp = float(last_row["timestamp"]) + tf_seconds

        vol_regime = self.rng.choice([0.5, 1.0, 1.5, 2.0], p=[0.2, 0.4, 0.3, 0.1])
        local_vol = volatility * vol_regime

        # Apply some trend continuation bias
        recent_trend = float(existing["close"].iloc[-5:].diff().mean()) if len(existing) >= 5 else 0
        trend_bias = np.sign(recent_trend) * local_vol * 0.2

        returns = self.rng.normal(trend_bias, local_vol)
        open_price = price
        close_price = open_price + returns

        intra_range = abs(returns) + self.rng.exponential(local_vol * 0.5)
        high_price = max(open_price, close_price) + abs(self.rng.normal(0, intra_range * 0.3))
        low_price = min(open_price, close_price) - abs(self.rng.normal(0, intra_range * 0.3))

        volume = (1000 + self.rng.exponential(500)) * vol_regime

        return pd.DataFrame([{
            "timestamp": timestamp,
            "open": round(open_price, 5),
            "high": round(high_price, 5),
            "low": round(low_price, 5),
            "close": round(close_price, 5),
            "volume": round(volume, 2),
        }])
