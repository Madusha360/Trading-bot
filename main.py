"""
Multi-Timeframe LLM-Powered Binary Options Trading Bot
======================================================
Entry point - orchestrates the full analysis pipeline:
  1. Fetch market data (live or demo)
  2. Compute technical indicators
  3. Pre-filter dead ranges (save API credits)
  4. Build dynamic prompt & query Gemini
  5. Post-filter signal quality
  6. Display results & optionally execute trades
"""

import os
import sys

# Force UTF-8 output on Windows to prevent encoding errors with Rich
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
    except Exception:
        pass

import argparse
import asyncio
import logging
import signal
import sys
import time
from datetime import datetime, timezone, timedelta
IST = timezone(timedelta(hours=5, minutes=30))

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box
# pyright: reportAttributeAccessIssue=false, reportArgumentType=false

from config import settings
from core.indicators import compute_indicators
from core.llm_client import LLMClient
from core.models import Directive, TradeSignal
from core.prompt_engine import build_system_prompt, build_user_message
from core.signal_filter import SignalFilter
from core.webhook import WebhookClient
from data.demo_feed import DemoFeed
from execution.trade_executor import TradeExecutor

# -------------------------------------------------
# Console & Logging Setup
# -------------------------------------------------

console = Console(force_terminal=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[
        RichHandler(
            console=console,
            rich_tracebacks=True,
            show_path=False,
        ),
        logging.FileHandler(
            settings.LOG_DIR / f"bot_{datetime.now(IST).strftime('%Y%m%d_%H%M%S')}.log",
            encoding="utf-8",
        ),
    ],
)

logger = logging.getLogger(__name__)

# ----------------------------------------------
# Graceful shutdown
# ----------------------------------------------

_running = True

def _signal_handler(sig, frame):
    global _running
    _running = False
    console.print("\n[bold yellow]⚠ Shutdown signal received. Finishing current cycle...[/]")

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ----------------------------------------------
# Display Functions
# ----------------------------------------------

def display_banner():
    """Show the startup banner."""
    banner = """
+==============================================================+
|      MULTI-TIMEFRAME LLM TRADING BOT                         |
|      Powered by Gemini AI + Technical Analysis               |
|      Dynamic Persona Engine: SCALP | INTRADAY | MACRO        |
+==============================================================+"""
    console.print(banner, style="bold cyan")


def display_config(args):
    """Show current configuration."""
    tf_info = settings.TIMEFRAME_MAP.get(args.timeframe, {})

    table = Table(
        title="⚙️  Bot Configuration",
        box=box.ROUNDED,
        title_style="bold white",
        border_style="dim cyan",
    )
    table.add_column("Parameter", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")

    table.add_row("Mode", args.mode.upper())
    table.add_row("Asset", args.asset)
    table.add_row("Timeframe", f"{args.timeframe} ({tf_info.get('label', '?')})")
    table.add_row("Persona", f"🎭 {tf_info.get('persona', '?')}")
    table.add_row("Trade Amount", f"${args.amount:.2f}")
    table.add_row("Auto-Execute", "🔥 YES" if args.auto_trade else "📋 Signal Only")
    table.add_row("Confidence Min", f"{settings.CONFIDENCE_THRESHOLD}%")
    table.add_row("Model", settings.GEMINI_MODEL)

    console.print(table)
    console.print()


def display_signal(signal_obj: TradeSignal, cycle: int, asset: str, timeframe: str):
    """Display a trade signal in a rich formatted panel."""
    # Color based on directive
    if signal_obj.directive == Directive.CALL:
        directive_color = "bold green"
        directive_emoji = "🟢"
        border_color = "green"
        action_text = "BUY (CALL)"
    elif signal_obj.directive == Directive.PUT:
        directive_color = "bold red"
        directive_emoji = "🔴"
        border_color = "red"
        action_text = "SELL (PUT)"
    else:
        directive_color = "bold yellow"
        directive_emoji = "⚪"
        border_color = "yellow"
        action_text = "NO TRADE"

    # Confidence color
    conf = signal_obj.confidence_percentage
    if conf >= 85:
        conf_style = "bold green"
    elif conf >= 78:
        conf_style = "bold yellow"
    else:
        conf_style = "bold red"

    # Build the signal display
    content = Text()
    content.append(f"\n  {directive_emoji} Action: ", style="white")
    content.append(f"{action_text}\n", style=directive_color)
    content.append("  🪙 Coin: ", style="white")
    content.append(f"{asset}\n", style="bold cyan")
    content.append("  ⏰ Time: ", style="white")
    content.append(f"{datetime.now(IST).strftime('%H:%M:%S')}\n", style="bold cyan")
    content.append("  🎯 Confidence: ", style="white")
    content.append(f"{conf}%\n", style=conf_style)
    content.append("  📊 Confluence: ", style="white")
    content.append(f"{signal_obj.strategy_confluence_score}/10\n", style="cyan")
    content.append("  🎭 Mode: ", style="white")
    content.append(f"{signal_obj.timeframe_mode_applied.value}\n", style="magenta")
    content.append("  📈 Phase: ", style="white")
    content.append(f"{signal_obj.market_phase.value}\n", style="blue")
    content.append("  ⏱️  Expiry: ", style="white")
    content.append(f"{signal_obj.recommended_expiration_candles} candle(s)\n", style="white")
    content.append("\n  📝 ", style="white")
    content.append(f"{signal_obj.analysis_summary}\n", style="dim white")
    content.append("\n  🚫 Invalidation: ", style="white")
    content.append(f"{signal_obj.invalidation_trigger}\n", style="dim red")

    panel = Panel(
        content,
        title=f"[bold]Signal #{cycle} | {asset} | {timeframe}[/]",
        subtitle=f"[dim]{datetime.now(IST).strftime('%H:%M:%S')}[/]",
        border_style=border_color,
        box=box.DOUBLE_EDGE,
        padding=(0, 2),
    )
    console.print(panel)


def display_skip(reason: str, cycle: int):
    """Display a skipped cycle."""
    console.print(
        Panel(
            f"  {reason}",
            title=f"[dim]Cycle #{cycle} - Skipped[/]",
            border_style="dim",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def display_session_stats(executor: TradeExecutor, signal_filter: SignalFilter):
    """Display session summary statistics."""
    stats = executor.get_session_stats()
    filter_status = signal_filter.get_status()

    table = Table(
        title="📊 Session Summary",
        box=box.ROUNDED,
        border_style="dim cyan",
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white", justify="right")

    table.add_row("Total Signals", str(stats["total_signals"]))
    table.add_row("Executed Trades", str(stats["executed"]))
    table.add_row("CALLs", f"🟢 {stats['calls']}")
    table.add_row("PUTs", f"🔴 {stats['puts']}")
    table.add_row("NO-TRADEs", f"⚪ {stats['no_trades']}")
    table.add_row("Wins", f"🏆 [bold green]{stats.get('wins', 0)}[/]")
    table.add_row("Losses", f"💀 [bold red]{stats.get('losses', 0)}[/]")
    if stats["total_signals"] > 0:
        table.add_row("Avg Confidence", f"{stats['avg_confidence']:.1f}%")
        table.add_row("Avg Confluence", f"{stats['avg_confluence']:.1f}/10")
    table.add_row("-" * 15, "-" * 10)
    table.add_row("Consecutive Losses", str(filter_status["consecutive_losses"]))
    table.add_row("Daily Loss", f"${filter_status['daily_loss']:.2f}")

    console.print()
    console.print(table)


# ----------------------------------------------
# Main Analysis Loop
# ----------------------------------------------

async def track_trade_outcome(record, entry_price, feed, executor, console, cycle):
    """Wait for trade expiration and determine WIN/LOSS in the background."""
    try:
        # Sleep for expiration duration
        await asyncio.sleep(record.expiration_minutes * 60)
        
        # Fetch the latest price to evaluate the trade
        if asyncio.iscoroutinefunction(feed.get_candles):
            candles = await feed.get_candles(record.asset, record.timeframe, 1)
        else:
            # Sync fetch (e.g. DemoFeed, MT5Feed)
            candles = await asyncio.to_thread(feed.get_candles, record.asset, record.timeframe, 1)
            
        if len(candles) == 0:
            return
            
        exit_price = candles.iloc[-1]['close']
        
        # Evaluate outcome
        result = "TIE"
        if record.directive == Directive.CALL:
            result = "WIN" if exit_price > entry_price else "LOSS"
        elif record.directive == Directive.PUT:
            result = "WIN" if exit_price < entry_price else "LOSS"
            
        # Update internal stats
        executor.update_trade_result(record, result)
        
        # Display alert
        if result == "WIN":
            console.print(f"\n  [bold green]🏆 WIN: Signal #{cycle} {record.asset} {record.directive.value} (Entry: {entry_price:.5f}, Exit: {exit_price:.5f})[/]")
        elif result == "LOSS":
            console.print(f"\n  [bold red]💀 LOSS: Signal #{cycle} {record.asset} {record.directive.value} (Entry: {entry_price:.5f}, Exit: {exit_price:.5f})[/]")
        else:
            console.print(f"\n  [bold yellow]⚪ TIE: Signal #{cycle} {record.asset} {record.directive.value} (Entry: {entry_price:.5f}, Exit: {exit_price:.5f})[/]")
            
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"Error tracking outcome for Signal #{cycle}: {e}")

async def run_bot(args):
    """Main bot execution loop."""
    display_banner()
    display_config(args)

    # -- Resolve timeframe config --------------
    tf_config = settings.TIMEFRAME_MAP.get(args.timeframe)
    if not tf_config:
        console.print(f"[red]Invalid timeframe: {args.timeframe}[/]")
        console.print(f"Valid options: {', '.join(settings.VALID_TIMEFRAMES)}")
        sys.exit(1)

    timeframe_label = tf_config["label"]
    cycle_seconds = tf_config["seconds"]

    # -- Parse Assets --------------------------
    raw_assets = [a.strip().upper() for a in args.asset.split(",") if a.strip()]
    if "ALL" in raw_assets:
        raw_assets = settings.SUPPORTED_ASSETS
    if not raw_assets:
        console.print("[red]No valid assets provided![/]")
        sys.exit(1)

    # -- Initialize components -----------------
    console.print("[dim]Initializing components...[/]")

    # Data feed
    if args.mode == "demo":
        feed = DemoFeed(seed=42)
        console.print("  📡 Data feed: [yellow]DEMO MODE[/] (simulated data)")
    elif args.mode == "mt5":
        try:
            from data.mt5_feed import MT5Feed
            feed = MT5Feed()
            if feed.connect():
                console.print("  📡 Data feed: [green]METATRADER 5[/] (real forex feed)")
            else:
                console.print("  [red]Failed to connect to MetaTrader 5 terminal.[/]")
                console.print("  [yellow]Falling back to demo mode...[/]")
                feed = DemoFeed(seed=42)
                args.mode = "demo"
        except Exception as e:
            console.print(f"  [red]Failed to initialize MT5 feed: {e}[/]")
            console.print("  [yellow]Falling back to demo mode...[/]")
            feed = DemoFeed(seed=42)
            args.mode = "demo"
    else:
        try:
            from data.market_feed import MarketFeed
            feed = MarketFeed()
            if await feed.connect():
                console.print("  📡 Data feed: [green]LIVE MODE[/] (Quotex WebSocket)")
            else:
                console.print("  [red]Failed to connect to live feed.[/]")
                console.print("  [yellow]Falling back to demo mode...[/]")
                feed = DemoFeed(seed=42)
                args.mode = "demo"
        except Exception as e:
            console.print(f"  [red]Failed to initialize live feed: {e}[/]")
            console.print("  [yellow]Falling back to demo mode...[/]")
            feed = DemoFeed(seed=42)
            args.mode = "demo"

    # LLM Client
    try:
        llm = LLMClient()
        console.print(f"  🧠 LLM engine: [green]{settings.GEMINI_MODEL}[/]")
    except ValueError as e:
        console.print(f"  [red]LLM initialization failed: {e}[/]")
        if args.mode == "mt5":
            feed.disconnect()
        sys.exit(1)

    # Signal filter & executor
    signal_filter = SignalFilter()
    executor = TradeExecutor(auto_execute=args.auto_trade)

    # Initialize webhooks
    webhook = WebhookClient()
    if settings.DISCORD_WEBHOOK:
        webhook.set_discord_webhook(settings.DISCORD_WEBHOOK)
        console.print("  🔔 Discord webhook enabled")
    if settings.SLACK_WEBHOOK:
        webhook.set_slack_webhook(settings.SLACK_WEBHOOK)
        console.print("  🔔 Slack webhook enabled")
    if settings.WEBHOOK_URL:
        webhook.set_generic_webhook(settings.WEBHOOK_URL)
        console.print("  🔔 Generic webhook enabled")

    console.print()
    console.rule("[bold cyan]Starting Analysis Loop[/]")
    console.print(
        f"[dim]Analyzing {len(raw_assets)} assets on {timeframe_label} timeframe. "
        f"Cycle every {cycle_seconds}s. Press Ctrl+C to stop.[/]\n"
    )

    # -- Main loop -----------------------------
    cycle = 0

    while _running:
        cycle += 1
        cycle_start = time.time()

        for asset in raw_assets:
            if not _running:
                break
                
            asset_display = f"{asset[:3]}/{asset[3:]}" if len(asset) == 6 else asset

            try:
                # Step 1: Fetch candle data
                logger.debug(f"Cycle #{cycle}: Fetching candles for {asset}...")

                if args.mode == "demo":
                    df = feed.get_candles(asset, args.timeframe, settings.WARMUP_CANDLES)
                elif args.mode == "mt5":
                    df = feed.get_candles(asset, args.timeframe, settings.WARMUP_CANDLES)
                else:
                    df = await feed.get_candles(asset, args.timeframe, settings.WARMUP_CANDLES)  # type: ignore

                if df.empty or len(df) < 50:
                    display_skip(f"Insufficient data for {asset_display}", cycle)
                    continue

                # Step 2: Compute indicators
                logger.debug(f"Cycle #{cycle}: Computing indicators for {asset}...")
                payload = compute_indicators(df)

                # Step 3: Pre-LLM filters
                should_skip, skip_reason = signal_filter.should_skip_llm(payload, asset)
                if should_skip:
                    display_skip(f"[{asset_display}] {skip_reason}", cycle)
                    continue

                # Step 4: Build prompt & query LLM
                console.print(f"[dim]Cycle #{cycle} ({asset_display}): Querying {settings.GEMINI_MODEL}...[/]")

                system_prompt = build_system_prompt(timeframe_label, asset_display, payload)
                user_message = build_user_message(timeframe_label, asset_display)

                trade_signal = await llm.analyze_market(system_prompt, user_message, payload)

                # Step 5: Post-LLM validation
                is_valid, validation_reason = signal_filter.validate_signal(trade_signal)

                # Step 6: Display signal
                display_signal(trade_signal, cycle, asset_display, args.timeframe)

                if not is_valid:
                    console.print(f"  [yellow]⚠ Signal filtered: {validation_reason}[/]\n")
                else:
                    # Send to webhooks
                    webhook.send_signal(trade_signal, asset, args.timeframe, settings.CONFIDENCE_THRESHOLD)
                    
                    # Step 7: Execute or log
                    record = executor.process_signal(
                        trade_signal, asset, args.timeframe, args.amount
                    )

                    if record.executed:
                        console.print(
                            f"  [bold green]✅ Trade executed: {record.directive.value} "
                            f"${args.amount:.2f} for {record.expiration_minutes:.0f}min[/]\n"
                        )
                        signal_filter.record_trade(asset)
                    else:
                        console.print(
                            "  [dim]📋 Signal logged (auto-execute disabled)[/]\n"
                        )
                        
                    # Track the outcome in the background
                    if trade_signal.directive in (Directive.CALL, Directive.PUT):
                        asyncio.create_task(
                            track_trade_outcome(
                                record=record,
                                entry_price=payload.current_price,
                                feed=feed,
                                executor=executor,
                                console=console,
                                cycle=cycle,
                            )
                        )

            except KeyboardInterrupt:
                break
            except Exception as e:
                if "Gemini API Quota Exhausted" in str(e):
                    console.print(f"[bold red]  ❌ Error in cycle #{cycle} ({asset_display}): {e}[/]\n")
                    logger.error(f"Cycle #{cycle} error ({asset}): {e}")
                else:
                    logger.error(f"Cycle #{cycle} error ({asset}): {type(e).__name__}: {e}", exc_info=True)
                    console.print(f"[red]  ❌ Error in cycle #{cycle} ({asset_display}): {e}[/]\n")
                if args.mode == "live" and hasattr(feed, "connect"):
                    console.print("[yellow]  Attempting to reconnect live feed...[/]")
                    await feed.connect()
                elif args.mode == "mt5" and hasattr(feed, "connect"):
                    console.print("[yellow]  Attempting to reconnect MT5 feed...[/]")
                    feed.connect()
                    
            # Small delay between assets to avoid spamming
            await asyncio.sleep(1.0)

        # Wait for next cycle (align to next timeframe boundary)
        now = time.time()
        next_boundary = ((int(now) // cycle_seconds) + 1) * cycle_seconds
        wait_time = max(0, (next_boundary - now) + 1.0)  # +1s offset to let candle fully close

        if _running and wait_time > 0:
            console.print(
                f"[dim]  ⏳ Next analysis in {wait_time:.1f}s "
                f"(synced to candle close)...[/]"
            )
            try:
                await asyncio.sleep(wait_time)
            except asyncio.CancelledError:
                break

    # -- Shutdown ------------------------------
    if hasattr(feed, "disconnect"):
        if asyncio.iscoroutinefunction(feed.disconnect):
            await feed.disconnect()
        else:
            feed.disconnect()

    console.print()
    console.rule("[bold yellow]Bot Stopped[/]")
    display_session_stats(executor, signal_filter)
    console.print(
        f"\n[dim]Trade log saved to: {executor.log_file}[/]\n"
    )


# ----------------------------------------------
# CLI Entry Point
# ----------------------------------------------

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Timeframe LLM-Powered Binary Options Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode demo --timeframe 1m --asset EURUSD
  python main.py --mode mt5 --timeframe 5m --asset GBPUSD
  python main.py --mode live --timeframe 1m --asset EURUSD --auto-trade
        """,
    )

    parser.add_argument(
        "--mode", "-m",
        choices=["demo", "live", "mt5"],
        default=settings.TRADE_MODE,
        help="Data source mode: demo (simulated), live (Quotex), or mt5 (MetaTrader 5) (default: from .env or 'demo')",
    )

    parser.add_argument(
        "--timeframe", "-t",
        choices=settings.VALID_TIMEFRAMES,
        default=settings.DEFAULT_TIMEFRAME,
        help="Chart timeframe (default: from .env or '1m')",
    )

    parser.add_argument(
        "--asset", "-a",
        default=settings.DEFAULT_ASSET,
        help="Asset pair to analyze (default: from .env or 'EURUSD')",
    )

    parser.add_argument(
        "--amount",
        type=float,
        default=settings.TRADE_AMOUNT,
        help="Trade amount in account currency (default: from .env or 1.0)",
    )

    parser.add_argument(
        "--auto-trade",
        action="store_true",
        default=settings.AUTO_TRADE,
        help="Enable auto-execution of trades on Quotex",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for demo mode (default: 42)",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run_bot(args))
