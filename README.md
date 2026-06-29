# ⚡ Multi-Timeframe LLM Trading Bot

A production-grade Python trading bot for the Quotex platform that uses **Google Gemini AI** with dynamic multi-timeframe analysis. The bot automatically adjusts its trading strategy based on the chart timeframe using three strategic persona modes.

## ✨ New Features

- 🔄 **Backtesting Engine** – Validate strategy on historical data
- ✅ **Unit Tests** – Comprehensive pytest coverage for core modules
- 🔔 **Webhook Alerts** – Send signals to Discord, Slack, or custom endpoints
- 🎭 **Mock LLM Mode** – Test without API quota exhaustion

## 🎭 Strategic Persona Modes

| Timeframe | Persona Mode | Primary Focus |
|-----------|-------------|---------------|
| **1m / 2m** | `SCALPING EXHAUSTION` | BB breaches, RSI/Stoch extremes, rejection wicks, mean-reversion |
| **5m** | `CONFLUENCE INTRADAY` | EMA pullbacks, trend continuations, volume-confirmed breaks |
| **15m** | `MACRO STRUCTURE` | S/R zones, chart patterns, EMA crossovers, institutional reversals |

## 🏗️ Architecture

```
python trading bot/
├── config/settings.py        # All configuration & constants
├── core/
│   ├── models.py             # Pydantic schemas (signals, candles, payloads)
│   ├── indicators.py         # pandas-ta indicator engine
│   ├── prompt_engine.py      # Dynamic multi-timeframe system prompt
│   ├── llm_client.py         # Gemini API with structured output
│   └── signal_filter.py      # Pre/post-LLM signal filtering
├── data/
│   ├── market_feed.py        # Live Quotex WebSocket feed
│   └── demo_feed.py          # Simulated data for offline testing
├── execution/
│   └── trade_executor.py     # Trade placement & risk management
├── logs/                     # Trade history & session logs
└── main.py                   # CLI entry point
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd "python trading bot"
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
```

Edit `.env` and add your **Gemini API key**:
```
GEMINI_API_KEY=your_actual_api_key_here
```

### 3. Run in Demo Mode (No Quotex/MT5 Needed)

```bash
# 1-minute scalping mode
python main.py --mode demo --timeframe 1m --asset EURUSD
```

### 4. Run in MetaTrader 5 Mode (Safe Real-Time Forex Data Feed)

```bash
# Ensure MetaTrader 5 terminal is installed and open on your Windows PC
# Run with MT5 data feed:
python main.py --mode mt5 --timeframe 5m --asset EURUSD
```

### 5. Run in Live Mode (Requires Quotex WebSocket connection)

```bash
# Install pyquotex first
pip install git+https://github.com/cleitonleonel/pyquotex.git

# Run with auto-execution
python main.py --mode live --timeframe 1m --asset EURUSD --auto-trade
```

### 6. Run Backtest on Historical Data

```bash
# Backtest 500 candles of 1m EURUSD
python backtest.py --timeframe 1m --asset EURUSD --candles 500
```

### 7. Run Unit Tests

```bash
pip install pytest
pytest test_core.py -v
```

## 📋 CLI Options

| Flag | Description | Default |
|------|-------------|---------|
| `--mode`, `-m` | Data source: `demo` (simulated), `mt5` (MetaTrader 5), or `live` (Quotex) | `demo` |
| `--timeframe`, `-t` | `1m`, `2m`, `5m`, `15m` | `1m` |
| `--asset`, `-a` | Asset pair (e.g., `EURUSD`) | `EURUSD` |
| `--amount` | Trade amount ($) | `1.0` |
| `--auto-trade` | Enable auto-execution | Disabled |
| `--seed` | Demo mode random seed | `42` |

## 🛡️ Safety Features

- **Pre-LLM Filters**: Dead range detection, volume validation, cooldown timers → saves API credits
- **Post-LLM Filters**: Confidence threshold (78%), confluence score minimum, NO-TRADE enforcement
- **Circuit Breaker**: Pauses after N consecutive losses
- **Daily Loss Limit**: Halts trading after reaching maximum daily loss
- **Graceful Shutdown**: Ctrl+C stops cleanly with session summary

## 🔔 Webhook Alerts

Send trade signals to Discord, Slack, or custom webhooks. Add to `.env`:

```bash
# Discord
DISCORD_WEBHOOK=https://discordapp.com/api/webhooks/YOUR_ID/YOUR_TOKEN

# Slack
SLACK_WEBHOOK=https://hooks.slack.com/services/YOUR/WEBHOOK/URL

# Generic webhook
WEBHOOK_URL=https://example.com/webhook
```

Webhooks only fire for high-confidence signals (default: ≥78%).

## 🔍 Backtesting

Validate your strategy on historical data:

```bash
# Backtest 500 candles
python backtest.py -t 1m -a EURUSD -c 500

# Output:
# BACKTEST RESULTS
# ════════════════════════════════════════════
# Total Signals Generated:     127
# Valid Signals (post-filter): 34
#   ├─ CALLS:    18
#   ├─ PUTs:     14
#   └─ NO-TRADE: 92
# 
# Signal Quality:
#   ├─ Avg Confidence:  81.2%
#   └─ Avg Confluence:  6.8/10
```

## ✅ Testing

Run the comprehensive test suite:

```bash
pip install pytest
pytest test_core.py -v

# Output:
# test_core.py::TestTradeSignal::test_valid_signal_creation PASSED
# test_core.py::TestIndicators::test_payload_structure PASSED
# test_core.py::TestSignalFilter::test_validate_signal PASSED
# ... (more tests)
```

## 📊 Signal Output Format

The LLM returns structured JSON via Pydantic schema:

```json
{
  "timeframe_mode_applied": "SCALPING EXHAUSTION",
  "market_phase": "Trending Bearish",
  "strategy_confluence_score": 8,
  "analysis_summary": "RSI at 74.2 in overbought zone with shooting star rejection at upper BB...",
  "directive": "PUT",
  "recommended_expiration_candles": 2,
  "confidence_percentage": 85,
  "invalidation_trigger": "Price closes above 1.08460 with expanding volume"
}
```

## ⚠️ Disclaimer

This bot is for **educational and demo purposes only**. Binary options trading carries extreme financial risk. Always test on a demo account. The developers are not responsible for any financial losses.
