"""
Centralized configuration and constants for the trading bot.
Loads environment variables and defines all tunable parameters.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ──────────────────────────────────────────────
# Load environment variables
# ──────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# ──────────────────────────────────────────────
# API Keys & Credentials
# ──────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
QUOTEX_EMAIL: str = os.getenv("QUOTEX_EMAIL", "")
QUOTEX_PASSWORD: str = os.getenv("QUOTEX_PASSWORD", "")

# ──────────────────────────────────────────────
# Bot Mode
# ──────────────────────────────────────────────
TRADE_MODE: str = os.getenv("TRADE_MODE", "demo")  # "demo" or "live"
AUTO_TRADE: bool = os.getenv("AUTO_TRADE", "false").lower() == "true"
MOCK_LLM: bool = os.getenv("MOCK_LLM", "false").lower() == "true"  # Use mock signals instead of Gemini API

# ──────────────────────────────────────────────
# Default Trading Parameters
# ──────────────────────────────────────────────
DEFAULT_TIMEFRAME: str = os.getenv("DEFAULT_TIMEFRAME", "1m")
DEFAULT_ASSET: str = os.getenv("DEFAULT_ASSET", "ALL")
TRADE_AMOUNT: float = float(os.getenv("TRADE_AMOUNT", "1.0"))

# ──────────────────────────────────────────────
# Timeframe Configuration
# ──────────────────────────────────────────────
TIMEFRAME_MAP = {
    "1m":  {"label": "1 Minute",   "seconds": 60,   "persona": "SCALPING EXHAUSTION"},
    "2m":  {"label": "2 Minutes",  "seconds": 120,  "persona": "SCALPING EXHAUSTION"},
    "5m":  {"label": "5 Minutes",  "seconds": 300,  "persona": "CONFLUENCE INTRADAY"},
    "15m": {"label": "15 Minutes", "seconds": 900,  "persona": "MACRO STRUCTURE"},
}

VALID_TIMEFRAMES = list(TIMEFRAME_MAP.keys())

# ──────────────────────────────────────────────
# MetaTrader 5 Timeframe Mapping
# ──────────────────────────────────────────────
# We map our timeframes to MT5 timeframe constants dynamically if MetaTrader5 is installed
MT5_TIMEFRAME_MAP = {}
try:
    import MetaTrader5 as mt5
    MT5_TIMEFRAME_MAP = {
        "1m": mt5.TIMEFRAME_M1,
        "2m": mt5.TIMEFRAME_M2,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
    }
except ImportError:
    pass


# ──────────────────────────────────────────────
# Supported Asset Pairs
# ──────────────────────────────────────────────
SUPPORTED_ASSETS = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
    "EURGBP", "EURJPY", "GBPJPY", "NZDUSD", "USDCHF",
    "EURUSD_otc", "GBPUSD_otc", "USDJPY_otc", "AUDUSD_otc",
]

# ──────────────────────────────────────────────
# Technical Indicator Parameters
# ──────────────────────────────────────────────
EMA_FAST: int = 20
EMA_MEDIUM: int = 50
EMA_SLOW: int = 200
RSI_PERIOD: int = 14
STOCHASTIC_K: int = 14
STOCHASTIC_D: int = 3
STOCHASTIC_SMOOTH: int = 3
BB_PERIOD: int = 20
BB_STD_DEV: float = 2.0

# Number of historical candles to fetch for indicator warm-up
WARMUP_CANDLES: int = 250

# ──────────────────────────────────────────────
# Signal Filtering Thresholds
# ──────────────────────────────────────────────
CONFIDENCE_THRESHOLD: int = int(os.getenv("CONFIDENCE_THRESHOLD", "78"))

# Bollinger Band width threshold — below this, market is "dead range"
# Expressed as percentage of middle band
BB_DEAD_RANGE_THRESHOLD: float = 0.001  # 0.1%

# Minimum relative volume ratio (current vs 20-bar avg)
MIN_VOLUME_RATIO: float = 0.3

# RSI overbought / oversold boundaries
RSI_OVERBOUGHT: float = 70.0
RSI_OVERSOLD: float = 30.0

# Stochastic overbought / oversold boundaries
STOCH_OVERBOUGHT: float = 80.0
STOCH_OVERSOLD: float = 20.0

# ──────────────────────────────────────────────
# Risk Management
# ──────────────────────────────────────────────
MAX_DAILY_LOSS: float = float(os.getenv("MAX_DAILY_LOSS", "50.0"))
MAX_CONSECUTIVE_LOSSES: int = int(os.getenv("MAX_CONSECUTIVE_LOSSES", "3"))

# Cooldown between trades on same asset (seconds)
TRADE_COOLDOWN_SECONDS: int = 30

# ──────────────────────────────────────────────
# LLM Configuration
# ──────────────────────────────────────────────
GEMINI_MODEL: str = "gemini-2.0-flash"
LLM_MAX_RETRIES: int = 3
LLM_RETRY_DELAY: float = 2.0  # seconds, will be multiplied by attempt number

# ──────────────────────────────────────────────
# Webhook Configuration (for signal alerts)
# ──────────────────────────────────────────────
DISCORD_WEBHOOK: str = os.getenv("DISCORD_WEBHOOK", "")
SLACK_WEBHOOK: str = os.getenv("SLACK_WEBHOOK", "")
WEBHOOK_URL: str = os.getenv("WEBHOOK_URL", "")

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_DIR: Path = ROOT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
