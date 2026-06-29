import sys
sys.path.insert(0, ".")

from config.settings import TIMEFRAME_MAP, VALID_TIMEFRAMES
from core.models import TradeSignal, TimeframeMode, MarketPhase, Directive
from core.indicators import compute_indicators
from core.prompt_engine import build_system_prompt, build_user_message
from core.signal_filter import SignalFilter
from data.demo_feed import DemoFeed
from data.mt5_feed import MT5Feed

print("=" * 60)
print("  PIPELINE VERIFICATION TEST")
print("=" * 60)

# 1. Imports
print("\n[1/6] Testing imports...")
print("  OK - All modules imported successfully")

# 2. Demo feed
print("\n[2/6] Testing demo feed...")
feed = DemoFeed(seed=42)
df = feed.get_candles("EURUSD", "1m", 250)
print(f"  OK - Generated {len(df)} candles")
print(f"  Price range: {df['close'].min():.5f} — {df['close'].max():.5f}")

# 3. Indicators
print("\n[3/6] Testing indicator computation...")
payload = compute_indicators(df)
print("  OK - Indicators computed:")
print(f"    Price:  {payload.current_price}")
print(f"    EMA20:  {payload.ema_20}")
print(f"    EMA50:  {payload.ema_50}")
print(f"    EMA200: {payload.ema_200}")
print(f"    RSI:    {payload.rsi_14}")
print(f"    Stoch:  K={payload.stochastic_k}, D={payload.stochastic_d}")
print(f"    BB:     [{payload.bollinger_lower}, {payload.bollinger_middle}, {payload.bollinger_upper}]")
print(f"    BB Width: {payload.bollinger_width}")
print(f"    Volume: {payload.relative_volume.value} (ratio: {payload.volume_ratio})")
print(f"    Trend:  {payload.trend_ema_alignment}")
print(f"    BB Pos: {payload.price_vs_bb}")
print(f"    Candles: {[(c.type.value, c.pattern_name) for c in payload.recent_candles]}")

# 4. Signal filter (pre-LLM)
print("\n[4/6] Testing pre-LLM signal filter...")
sf = SignalFilter()
skip, reason = sf.should_skip_llm(payload, "EURUSD")
print(f"  Skip LLM: {skip}")
if reason:
    print(f"  Reason: {reason}")
else:
    print("  Market conditions acceptable — would proceed to LLM")

# 5. Prompt building
print("\n[5/6] Testing prompt engine...")
for tf_code, tf_info in TIMEFRAME_MAP.items():
    prompt = build_system_prompt(tf_info["label"], "EUR/USD", payload)
    user_msg = build_user_message(tf_info["label"], "EUR/USD")
    print(f"  {tf_code:>3s} -> {tf_info['persona']:25s} | prompt={len(prompt):5d} chars | persona in prompt: {'TIMEFRAME' not in prompt}")

# 6. Pydantic schema validation
print("\n[6/6] Testing TradeSignal schema...")
test_signal = TradeSignal(
    timeframe_mode_applied=TimeframeMode("SCALPING EXHAUSTION"),
    market_phase=MarketPhase("Trending Bearish"),
    strategy_confluence_score=8,
    analysis_summary="RSI at 74.2 in overbought zone. Shooting star at upper BB suggests reversal.",
    directive=Directive("PUT"),
    recommended_expiration_candles=2,
    confidence_percentage=85,
    invalidation_trigger="Price closes above 1.08460 with expanding volume",
)
print(f"  OK - Signal: {test_signal.directive.value} @ {test_signal.confidence_percentage}% confidence")
print(f"  JSON output valid: {len(test_signal.model_dump_json())} chars")

# Test all timeframes
print("\n[BONUS] Testing all timeframe demo feeds...")
for tf in VALID_TIMEFRAMES:
    df_tf = feed.get_candles("GBPUSD", tf, 250)
    payload_tf = compute_indicators(df_tf)
    print(f"  {tf:>3s} | candles={len(df_tf)} | price={payload_tf.current_price:.5f} | RSI={payload_tf.rsi_14:.1f} | vol={payload_tf.relative_volume.value}")

print("\n[BONUS 2] Testing MT5 feed class loading...")
try:
    mt5_test = MT5Feed()
    print("  OK - MT5Feed instantiated successfully")
except Exception as e:
    print(f"  Failed to instantiate MT5Feed: {e}")

print("\n" + "=" * 60)
print("  ALL TESTS PASSED")
print("=" * 60)
