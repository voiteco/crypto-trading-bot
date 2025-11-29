#!/usr/bin/env python3
"""
Crypto Trading Bot - Main Entry Point

Educational trading bot for cryptocurrency markets.

Usage:
    python main.py --mode paper --strategy ema_crossover --symbol BTCUSDT
    python main.py --mode backtest --strategy rsi_reversion --symbol ETHUSDT
    python main.py --mode live --strategy bollinger_breakout --symbol BTCUSDT

WARNING: Live trading involves real money and substantial risk.
         Always paper trade first!
"""

import argparse
import os
import sys
import time
import signal
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.logger import setup_logger, get_logger, trading_logger
from src.exchanges import get_exchange
from src.strategies import get_strategy
from src.risk.manager import RiskManager, RiskStatus
from src.execution.executor import OrderExecutor, ExecutionMode
from src.data.fetcher import DataFetcher
from src.backtest.engine import BacktestEngine


# Global flag for graceful shutdown
_shutdown_requested = False


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    global _shutdown_requested
    print("\n⚠️  Shutdown requested. Finishing current operation...")
    _shutdown_requested = True


def load_config(config_path: str = "config/settings.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_strategy_config(config_path: str = "config/strategies.yaml") -> dict:
    """Load strategy configurations."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class TradingBot:
    """
    Main trading bot orchestrator.

    Coordinates between:
        - Exchange connector
        - Strategy engine
        - Risk manager
        - Order executor
        - Data fetcher
    """

    def __init__(
        self,
        exchange_name: str,
        strategy_name: str,
        symbol: str,
        timeframe: str = "1h",
        mode: str = "paper",
        config: dict = None,
        strategy_config: dict = None
    ):
        """
        Initialize the trading bot.

        Args:
            exchange_name: Exchange to use ('binance' or 'bybit')
            strategy_name: Strategy to use
            symbol: Trading pair
            timeframe: Candle timeframe
            mode: 'paper', 'live', or 'backtest'
            config: Main configuration dict
            strategy_config: Strategy configuration dict
        """
        self.logger = get_logger("TradingBot")
        self.config = config or {}
        self.strategy_config = strategy_config or {}
        self.mode = mode
        self.symbol = symbol
        self.timeframe = timeframe

        # Determine if using testnet
        is_paper = mode in ['paper', 'backtest']
        use_testnet = is_paper or self.config.get('exchanges', {}).get(exchange_name, {}).get('testnet', True)

        # Initialize components
        self.logger.info(f"Initializing {mode.upper()} mode on {exchange_name}")

        # Exchange
        api_key = os.getenv(f"{exchange_name.upper()}_API_KEY", "")
        api_secret = os.getenv(f"{exchange_name.upper()}_API_SECRET", "")

        self.exchange = get_exchange(
            exchange_name=exchange_name,
            api_key=api_key,
            api_secret=api_secret,
            testnet=use_testnet,
            market_type=self.config.get('exchanges', {}).get(exchange_name, {}).get('market_type', 'spot')
        )

        # Strategy
        strat_config = self.strategy_config.get(strategy_name, {})
        self.strategy = get_strategy(strategy_name, strat_config)

        # Risk manager
        risk_config = self.config.get('risk', {})
        self.risk_manager = RiskManager(risk_config)

        # Order executor
        exec_config = self.config.get('execution', {})
        self.executor = OrderExecutor(
            exchange=self.exchange,
            risk_manager=self.risk_manager,
            mode='paper' if is_paper else 'live',
            config=exec_config
        )

        # Data fetcher
        self.data_fetcher = DataFetcher(
            exchange=self.exchange,
            cache_enabled=True
        )

        # State
        self.is_running = False
        self.last_signal_time: Optional[datetime] = None

    def start(self) -> None:
        """Start the trading bot."""
        self.logger.info("=" * 60)
        self.logger.info(f"Starting Trading Bot")
        self.logger.info(f"  Mode: {self.mode}")
        self.logger.info(f"  Strategy: {self.strategy.name}")
        self.logger.info(f"  Symbol: {self.symbol}")
        self.logger.info(f"  Timeframe: {self.timeframe}")
        self.logger.info("=" * 60)

        # Connect to exchange
        if not self.exchange.connect():
            self.logger.error("Failed to connect to exchange!")
            return

        # Set initial paper balance
        if self.mode == 'paper':
            initial_balance = self.config.get('execution', {}).get('paper_trading', {}).get('initial_balance', 10000)
            self.executor.set_paper_balance('USDT', initial_balance)
            self.risk_manager.peak_portfolio_value = initial_balance

        self.is_running = True
        self._run_loop()

    def _run_loop(self) -> None:
        """Main trading loop."""
        global _shutdown_requested

        # Get poll interval from config
        poll_interval = self.config.get('data', {}).get('polling_interval_seconds', 60)

        self.logger.info(f"Entering trading loop (poll every {poll_interval}s)")

        while self.is_running and not _shutdown_requested:
            try:
                # Run one iteration
                self._trading_iteration()

                # Sleep until next iteration
                time.sleep(poll_interval)

            except KeyboardInterrupt:
                self.logger.info("Keyboard interrupt received")
                break

            except Exception as e:
                self.logger.error(f"Error in trading loop: {e}")
                time.sleep(10)  # Wait before retry

        self._shutdown()

    def _trading_iteration(self) -> None:
        """Execute one trading iteration."""
        # Check risk status
        if not self.risk_manager.can_trade():
            self.logger.warning(f"Trading halted: {self.risk_manager.status.value}")
            return

        try:
            # Fetch latest data
            df = self.data_fetcher.get_candles(
                symbol=self.symbol,
                timeframe=self.timeframe,
                limit=self.config.get('data', {}).get('lookback_periods', 200)
            )

            if df.empty or len(df) < 50:
                self.logger.warning("Insufficient data")
                return

            # Get current price
            current_price = self.data_fetcher.get_current_price(self.symbol)

            # Update position prices and check stops
            if self.symbol in self.risk_manager.open_positions:
                self.executor.check_and_execute_stops(self.symbol, current_price)

            # Determine current position
            current_position = None
            if self.symbol in self.risk_manager.open_positions:
                current_position = self.risk_manager.open_positions[self.symbol].side

            # Generate signal
            signal = self.strategy.generate_signal(df, self.symbol, current_position)

            # Log signal
            if signal.signal_type.value != 'hold':
                trading_logger.signal_generated(
                    symbol=self.symbol,
                    signal=signal.signal_type.value,
                    strategy=self.strategy.name,
                    strength=signal.strength,
                    indicators=signal.metadata
                )

            # Execute signal
            if signal.is_entry() or signal.is_exit():
                order = self.executor.execute_signal(signal)
                if order:
                    self.logger.info(f"Order executed: {order.order_id}")

            # Log portfolio status periodically
            portfolio_value = self.executor.get_portfolio_value()
            self.risk_manager.update_drawdown(portfolio_value)

        except Exception as e:
            self.logger.error(f"Trading iteration error: {e}")
            raise

    def _shutdown(self) -> None:
        """Gracefully shut down the bot."""
        self.logger.info("Shutting down trading bot...")

        # Close any open positions (optional - depends on strategy)
        # for symbol, position in self.risk_manager.open_positions.items():
        #     self.executor._close_position(symbol, position.side)

        # Disconnect from exchange
        self.exchange.disconnect()

        # Log final summary
        summary = self.risk_manager.get_risk_summary()
        self.logger.info(f"Final status: {summary}")

        self.is_running = False
        self.logger.info("Trading bot stopped")

    def stop(self) -> None:
        """Request bot to stop."""
        self.is_running = False


def run_backtest(
    strategy_name: str,
    symbol: str,
    timeframe: str,
    exchange_name: str,
    config: dict,
    strategy_config: dict,
    start_date: str = None,
    end_date: str = None
) -> None:
    """
    Run a backtest.

    Args:
        strategy_name: Strategy to test
        symbol: Trading pair
        timeframe: Candle interval
        exchange_name: Exchange for data
        config: Main config
        strategy_config: Strategy config
        start_date: Backtest start (YYYY-MM-DD)
        end_date: Backtest end (YYYY-MM-DD)
    """
    logger = get_logger("Backtest")
    logger.info(f"Starting backtest: {strategy_name} on {symbol}")

    # Initialize exchange (for data only)
    exchange = get_exchange(
        exchange_name=exchange_name,
        testnet=True  # Don't need API keys for historical data
    )
    exchange.connect()

    # Data fetcher
    data_fetcher = DataFetcher(exchange=exchange)

    # Get historical data
    bt_config = config.get('backtesting', {})
    start = start_date or bt_config.get('start_date', '2023-01-01')
    end = end_date or bt_config.get('end_date', '2024-01-01')

    logger.info(f"Fetching historical data: {start} to {end}")
    data = data_fetcher.get_historical_data(symbol, timeframe, start, end)

    if data.empty:
        logger.error("No historical data available")
        return

    logger.info(f"Loaded {len(data)} candles")

    # Initialize strategy
    strat_config = strategy_config.get(strategy_name, {})
    strategy = get_strategy(strategy_name, strat_config)

    # Initialize backtest engine
    engine = BacktestEngine(
        initial_capital=bt_config.get('initial_capital', 10000),
        commission_pct=bt_config.get('commission_pct', 0.1),
        slippage_pct=bt_config.get('slippage_pct', 0.05)
    )

    # Run backtest
    result = engine.run(strategy, data, symbol, timeframe)

    # Print results
    print(result.summary())

    # Save detailed results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{strategy_name}_{symbol}_{timestamp}.csv"

    # Save trades
    if result.trades:
        trades_df = []
        for t in result.trades:
            trades_df.append({
                'entry_time': t.entry_time,
                'exit_time': t.exit_time,
                'symbol': t.symbol,
                'side': t.side,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'quantity': t.quantity,
                'pnl': t.pnl,
                'pnl_pct': t.pnl_pct,
                'exit_reason': t.exit_reason
            })
        import pandas as pd
        pd.DataFrame(trades_df).to_csv(results_dir / filename, index=False)
        logger.info(f"Trades saved to results/{filename}")

    exchange.disconnect()


def main():
    """Main entry point."""
    # Load environment variables
    load_dotenv()

    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Crypto Trading Bot - Educational Trading Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Paper trading:
    python main.py --mode paper --strategy ema_crossover --symbol BTCUSDT

  Backtesting:
    python main.py --mode backtest --strategy rsi_reversion --symbol ETHUSDT

  Live trading (USE WITH CAUTION):
    python main.py --mode live --strategy ema_crossover --symbol BTCUSDT

Strategies:
  - ema_crossover: Trend following using EMA crossovers
  - rsi_reversion: Mean reversion using RSI
  - bollinger_breakout: Volatility breakout using Bollinger Bands

WARNING: This is educational software. Trading cryptocurrencies involves
         substantial risk of loss. Never trade with money you cannot afford
         to lose. Always paper trade first!
        """
    )

    parser.add_argument(
        '--mode',
        choices=['paper', 'live', 'backtest'],
        default='paper',
        help='Trading mode (default: paper)'
    )
    parser.add_argument(
        '--strategy',
        default='ema_crossover',
        help='Strategy to use (default: ema_crossover)'
    )
    parser.add_argument(
        '--symbol',
        default='BTCUSDT',
        help='Trading pair (default: BTCUSDT)'
    )
    parser.add_argument(
        '--timeframe',
        default='1h',
        help='Timeframe (default: 1h)'
    )
    parser.add_argument(
        '--exchange',
        default='binance',
        choices=['binance', 'bybit'],
        help='Exchange to use (default: binance)'
    )
    parser.add_argument(
        '--config',
        default='config/settings.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--start-date',
        help='Backtest start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end-date',
        help='Backtest end date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )

    args = parser.parse_args()

    # Setup logging
    log_level = 'DEBUG' if args.debug else 'INFO'
    setup_logger(log_level=log_level)

    # Load configuration
    try:
        config = load_config(args.config)
        strategy_config = load_strategy_config("config/strategies.yaml")
    except FileNotFoundError as e:
        print(f"Configuration file not found: {e}")
        sys.exit(1)

    # Safety warning for live mode
    if args.mode == 'live':
        print("\n" + "=" * 60)
        print("⚠️  WARNING: LIVE TRADING MODE")
        print("=" * 60)
        print("You are about to trade with REAL MONEY.")
        print("This software is for EDUCATIONAL purposes only.")
        print("Make sure you have:")
        print("  - Thoroughly backtested your strategy")
        print("  - Paper traded for at least 2 weeks")
        print("  - Set appropriate risk limits")
        print("  - API keys with withdrawal DISABLED")
        print("=" * 60)
        confirm = input("\nType 'I UNDERSTAND THE RISKS' to continue: ")
        if confirm != 'I UNDERSTAND THE RISKS':
            print("Live trading cancelled.")
            sys.exit(0)

    # Setup signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Run appropriate mode
    if args.mode == 'backtest':
        run_backtest(
            strategy_name=args.strategy,
            symbol=args.symbol,
            timeframe=args.timeframe,
            exchange_name=args.exchange,
            config=config,
            strategy_config=strategy_config,
            start_date=args.start_date,
            end_date=args.end_date
        )
    else:
        # Paper or Live trading
        bot = TradingBot(
            exchange_name=args.exchange,
            strategy_name=args.strategy,
            symbol=args.symbol,
            timeframe=args.timeframe,
            mode=args.mode,
            config=config,
            strategy_config=strategy_config
        )
        bot.start()


if __name__ == "__main__":
    main()
