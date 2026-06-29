# pyright: reportMissingImports=false, reportPossiblyUnboundVariable=false
"""
Live market data feed via pyquotex WebSockets.
Provides historical candle fetching and real-time streaming.
Falls back gracefully if pyquotex is not installed.
"""

import logging
import asyncio
from typing import Callable, Optional

import pandas as pd

from config import settings

logger = logging.getLogger(__name__)

# Attempt to import pyquotex — it's optional
_QUOTEX_AVAILABLE = False
try:
    from quotexapi.stable_api import Quotex
    _QUOTEX_AVAILABLE = True
    logger.info("pyquotex library loaded successfully")
except ImportError:
    logger.warning(
        "pyquotex not installed. Live market feed unavailable. "
        "Install with: pip install git+https://github.com/cleitonleonel/pyquotex.git"
    )


# Map our timeframe codes to pyquotex timeframe values (seconds)
TIMEFRAME_TO_SECONDS = {
    "1m": 60,
    "2m": 120,
    "5m": 300,
    "15m": 900,
}


class MarketFeed:
    """
    Live market data provider using pyquotex.
    Handles connection, authentication, candle fetching, and streaming.
    """

    def __init__(
        self,
        email: str | None = None,
        password: str | None = None,
    ):
        if not _QUOTEX_AVAILABLE:
            raise RuntimeError(
                "pyquotex is not installed. Cannot use live market feed. "
                "Either install pyquotex or use --mode demo."
            )

        self.email = email or settings.QUOTEX_EMAIL
        self.password = password or settings.QUOTEX_PASSWORD

        if not self.email or not self.password:
            raise ValueError(
                "Quotex credentials not set. "
                "Add QUOTEX_EMAIL and QUOTEX_PASSWORD to your .env file."
            )

        self.api = Quotex(email=self.email, password=self.password)
        self._connected = False

    async def connect(self) -> bool:
        """
        Establish connection to Quotex platform.

        Returns:
            True if connection was successful
        """
        try:
            logger.info("Connecting to Quotex...")
            status = await self.api.connect()

            if status:
                self._connected = True
                balance = await self.api.get_balance()
                logger.info(f"✅ Connected to Quotex. Balance: ${balance:.2f}")
                return True
            else:
                logger.error("❌ Failed to connect to Quotex")
                return False

        except Exception as e:
            logger.error(f"❌ Quotex connection error: {type(e).__name__}: {e}")
            return False

    async def disconnect(self):
        """Disconnect from Quotex."""
        if self._connected:
            try:
                self.api.close()
                self._connected = False
                logger.info("Disconnected from Quotex")
            except Exception as e:
                logger.warning(f"Error during disconnect: {e}")

    async def get_candles(
        self,
        asset: str,
        timeframe: str,
        count: int = 250,
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV candles from Quotex.

        Args:
            asset: Asset pair (e.g., "EURUSD")
            timeframe: Timeframe code (e.g., "1m", "5m")
            count: Number of candles to fetch

        Returns:
            DataFrame with columns: ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        """
        if not self._connected:
            raise RuntimeError("Not connected to Quotex. Call connect() first.")

        tf_seconds = TIMEFRAME_TO_SECONDS.get(timeframe, 60)

        try:
            logger.info(f"Fetching {count} candles for {asset} @ {timeframe}...")
            candles = await self.api.get_candles(asset, tf_seconds, count)

            if not candles:
                logger.warning(f"No candle data received for {asset}")
                return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

            # Convert to DataFrame
            records = []
            for candle in candles:
                records.append({
                    "timestamp": candle.get("time", candle.get("from", 0)),
                    "open": float(candle.get("open", 0)),
                    "high": float(candle.get("max", candle.get("high", 0))),
                    "low": float(candle.get("min", candle.get("low", 0))),
                    "close": float(candle.get("close", 0)),
                    "volume": float(candle.get("volume", 0)),
                })

            df = pd.DataFrame(records)
            df = df.sort_values("timestamp").reset_index(drop=True)
            logger.info(f"Loaded {len(df)} candles for {asset}")
            return df

        except Exception as e:
            logger.error(f"Error fetching candles: {type(e).__name__}: {e}")
            raise

    async def get_realtime_price(self, asset: str) -> Optional[float]:
        """Get the current real-time price for an asset."""
        if not self._connected:
            return None

        try:
            price = await self.api.get_realtime_price(asset)
            return float(price) if price else None
        except Exception:
            return None

    async def stream_candles(
        self,
        asset: str,
        timeframe: str,
        callback: Callable[[pd.DataFrame], None],
        count: int = 250,
    ):
        """
        Stream candles by polling at the timeframe interval.
        Fetches fresh candle data and invokes callback with updated DataFrame.

        Args:
            asset: Asset pair to stream
            timeframe: Timeframe code
            callback: Function called with updated DataFrame on each new candle
            count: Number of historical candles to maintain in the buffer
        """
        tf_seconds = TIMEFRAME_TO_SECONDS.get(timeframe, 60)

        logger.info(f"Starting candle stream for {asset} @ {timeframe} (poll every {tf_seconds}s)")

        while self._connected:
            try:
                df = await self.get_candles(asset, timeframe, count)
                if not df.empty:
                    callback(df)
                await asyncio.sleep(tf_seconds)

            except asyncio.CancelledError:
                logger.info("Candle stream cancelled")
                break
            except Exception as e:
                logger.error(f"Stream error: {e}. Reconnecting in 5s...")
                await asyncio.sleep(5)
                # Attempt reconnect
                if not self._connected:
                    await self.connect()
