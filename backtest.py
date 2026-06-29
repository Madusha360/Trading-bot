"""
Backtest CLI - Run historical backtests to validate trading strategy.

Usage:
  python backtest.py --timeframe 1m --asset EURUSD --candles 500
  python backtest.py -t 5m -a GBPUSD
"""

import sys
import argparse
import logging
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from config import settings
from core.backtest import Backtester
from data.demo_feed import DemoFeed

console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Backtest trading strategy on historical data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python backtest.py --timeframe 1m --asset EURUSD --candles 500
  python backtest.py -t 5m -a GBPUSD -c 250
        """,
    )

    parser.add_argument(
        "--timeframe", "-t",
        choices=settings.VALID_TIMEFRAMES,
        default="1m",
        help="Timeframe for backtest (default: 1m)",
    )

    parser.add_argument(
        "--asset", "-a",
        default="EURUSD",
        help="Asset pair (default: EURUSD)",
    )

    parser.add_argument(
        "--candles", "-c",
        type=int,
        default=250,
        help="Number of historical candles (default: 250)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for demo data (default: 42)",
    )

    args = parser.parse_args()

    # Display banner
    console.print("[bold cyan]🔍 BACKTEST ENGINE[/]")
    console.print()

    # Get timeframe info
    tf_info = settings.TIMEFRAME_MAP.get(args.timeframe)
    if not tf_info:
        console.print(f"[red]Invalid timeframe: {args.timeframe}[/]")
        sys.exit(1)

    timeframe_label = tf_info["label"]
    asset_display = f"{args.asset[:3]}/{args.asset[3:]}" if len(args.asset) == 6 else args.asset

    # Display config
    config_panel = Panel(
        f"[cyan]Timeframe:[/] {timeframe_label}\n"
        f"[cyan]Asset:[/] {asset_display}\n"
        f"[cyan]Candles:[/] {args.candles}\n"
        f"[cyan]Mode:[/] Mock LLM {'[green]ENABLED[/]' if settings.MOCK_LLM else '[yellow]Disabled[/]'}"
    )
    console.print(config_panel)
    console.print()

    # Fetch historical data
    console.print("[dim]Fetching historical data...[/]")
    feed = DemoFeed(seed=args.seed)
    df = feed.get_candles(args.asset, args.timeframe, args.candles)

    if df.empty:
        console.print("[red]Failed to fetch data[/]")
        sys.exit(1)

    console.print(f"[green]✓ Loaded {len(df)} candles[/]")
    console.print(f"  Price range: {df['close'].min():.5f} — {df['close'].max():.5f}")
    console.print()

    # Run backtest
    console.print("[dim]Running backtest...[/]")
    console.print()

    backtester = Backtester(timeframe_label, asset_display)
    result = backtester.run(df)

    # Display results
    console.print(result.summary())

    # More detailed breakdown
    if result.valid_signals:
        console.print("\n[bold]Signal Details:[/]")
        console.print(f"  High Confidence (≥85%): {sum(1 for s in result.valid_signals if s.confidence_percentage >= 85)}")
        console.print(f"  Medium Confidence (78-84%): {sum(1 for s in result.valid_signals if 78 <= s.confidence_percentage < 85)}")
        console.print(f"  Strong Confluence (≥7/10): {sum(1 for s in result.valid_signals if s.strategy_confluence_score >= 7)}")

    sys.exit(0)


if __name__ == "__main__":
    main()
