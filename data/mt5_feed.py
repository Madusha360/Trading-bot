# pyright: reportPossiblyUnboundVariable=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportReturnType=false
"""
MetaTrader 5 live market data feed.
Provides high-fidelity, real-time candles for Forex symbols.
Runs fully on Windows via the MT5 local terminal.
"""

import logging
from typing import Optional

import pandas as pd

from config import settings

logger = logging.getLogger(__name__)

# Conditional MT5 import
_MT5_AVAILABLE = False
try:
    import MetaTrader5 as mt5
    _MT5_AVAILABLE = True
    logger.info("MetaTrader5 library loaded successfully")
except ImportError:
    logger.warning("MetaTrader5 library not installed or not supported on this platform")


class MT5Feed:
    """
    MT5 live market data provider.
    Initializes/connects to a local MetaTrader 5 terminal, resolves symbols,
    and pulls historical rates matching our standardized OHLCV structure.
    """

    def __init__(self):
        if not _MT5_AVAILABLE:
            raise RuntimeError(
                "MetaTrader5 is not installed or not supported. "
                "Ensure you are running on Windows with 'MetaTrader5' installed."
            )
        self._connected = False

    def connect(self) -> bool:
        """
        Establish connection to the local MetaTrader 5 terminal.
        Launches the MT5 terminal if it is not already running.
        """
        try:
            logger.info("Connecting to MetaTrader 5 terminal...")
            
            # Initialize connection to MT5
            if not mt5.initialize():
                logger.error(f"❌ MT5 initialization failed: {mt5.last_error()}")
                return False
            
            terminal_info = mt5.terminal_info()
            if terminal_info is not None:
                logger.info(
                    f"✅ Connected to MT5. Broker: {terminal_info.company} | "
                    f"Account: {terminal_info.name} (Demo={terminal_info.trade_mode == mt5.TERMINAL_TRADE_MODE_DEMO})"
                )
            
            self._connected = True
            return True
            
        except Exception as e:
            logger.error(f"❌ MT5 connection exception: {e}")
            return False

    def disconnect(self):
        """Shutdown the MT5 connection."""
        if self._connected:
            try:
                mt5.shutdown()
                self._connected = False
                logger.info("Disconnected from MetaTrader 5")
            except Exception as e:
                logger.warning(f"Error disconnecting MT5: {e}")

    def _resolve_symbol(self, asset: str) -> Optional[str]:
        """
        Verify and locate the broker-specific symbol name.
        Accounts for suffixes like EURUSD.any, EURUSD.ecn, etc.
        """
        if not self._connected:
            return None

        # Check standard name first
        symbol_info = mt5.symbol_info(asset)
        if symbol_info is not None:
            # Check if selected/active in Market Watch
            if not symbol_info.visible:
                mt5.symbol_select(asset, True)
            return asset

        # Try to find symbol matches with common suffixes
        all_symbols = mt5.symbols_get()
        if all_symbols:
            for sym in all_symbols:
                name = sym.name
                # If symbol starts with asset name (e.g. 'EURUSD_i' or 'EURUSD.pro')
                if name.upper().startswith(asset.upper()):
                    logger.info(f"Resolved asset {asset} to broker symbol: {name}")
                    if not sym.visible:
                        mt5.symbol_select(name, True)
                    return name

        logger.warning(f"⚠️ Could not resolve MT5 symbol for: {asset}")
        return None

    def get_candles(
        self,
        asset: str,
        timeframe: str,
        count: int = 250,
    ) -> pd.DataFrame:
        """
        Fetch rates from MT5 and format to standardized OHLCV DataFrame.

        Args:
            asset: Base symbol (e.g. "EURUSD")
            timeframe: Timeframe code (e.g. "1m", "5m")
            count: Number of historical candles to fetch

        Returns:
            DataFrame with columns: ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        """
        if not self._connected:
            raise RuntimeError("Not connected to MetaTrader 5. Call connect() first.")

        # Resolve symbol name with broker suffix
        symbol = self._resolve_symbol(asset)
        if not symbol:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        # Map timeframe
        mt5_tf = settings.MT5_TIMEFRAME_MAP.get(timeframe)
        if mt5_tf is None:
            raise ValueError(f"Unsupported MT5 timeframe: {timeframe}")

        try:
            logger.debug(f"Copying rates for {symbol} ({timeframe})...")
            # Fetch latest rates from position 0 (the current live candle)
            rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, count)

            if rates is None or len(rates) == 0:
                logger.warning(f"No rates returned for symbol {symbol}")
                return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

            # Convert to structured DataFrame
            df = pd.DataFrame(rates)
            
            # Format and select columns
            df["timestamp"] = df["time"].astype(float)
            df["open"] = df["open"].astype(float)
            df["high"] = df["high"].astype(float)
            df["low"] = df["low"].astype(float)
            df["close"] = df["close"].astype(float)
            # Use real_volume if available, otherwise tick_volume
            df["volume"] = df["real_volume"].astype(float)
            if df["volume"].sum() == 0:
                df["volume"] = df["tick_volume"].astype(float)

            # Keep only required columns
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            # Ensure chronological order
            df.sort_values(by="timestamp", inplace=True)
            df.reset_index(drop=True, inplace=True)
            
            return df

        except Exception as e:
            logger.error(f"Error fetching candles from MT5: {e}")
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
