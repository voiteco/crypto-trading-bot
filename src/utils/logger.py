"""
Logging Configuration Module

Provides structured logging with rotation, rich formatting,
and multiple output targets (console, file).
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger


def setup_logger(
    log_level: str = "INFO",
    log_file: Optional[str] = "logs/trading.log",
    rotation: str = "10 MB",
    retention: str = "30 days",
    format_string: Optional[str] = None
) -> logger:
    """
    Configure the application logger.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file (None to disable file logging)
        rotation: When to rotate log files (e.g., "10 MB", "1 day")
        retention: How long to keep old log files
        format_string: Custom format string for log messages

    Returns:
        Configured loguru logger instance

    Example:
        >>> logger = setup_logger(log_level="DEBUG")
        >>> logger.info("Bot started")
    """
    # Remove default handler
    logger.remove()

    # Default format
    if format_string is None:
        format_string = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        )

    # Console handler with colors
    logger.add(
        sys.stdout,
        format=format_string,
        level=log_level,
        colorize=True,
        backtrace=True,
        diagnose=True
    )

    # File handler (if specified)
    if log_file:
        # Create log directory
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Simpler format for file (no colors)
        file_format = (
            "{time:YYYY-MM-DD HH:mm:ss} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        )

        logger.add(
            log_file,
            format=file_format,
            level=log_level,
            rotation=rotation,
            retention=retention,
            compression="zip",
            backtrace=True,
            diagnose=True
        )

    return logger


def get_logger(name: str = "trading_bot") -> logger:
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name (typically module name)

    Returns:
        Logger instance bound to the given name

    Example:
        >>> log = get_logger(__name__)
        >>> log.info("Processing signal")
    """
    return logger.bind(name=name)


# Trading-specific log helpers
class TradingLogger:
    """
    Specialized logger for trading events with structured output.

    Provides methods for logging trades, signals, and risk events
    with consistent formatting and metadata.
    """

    def __init__(self):
        self.logger = get_logger("trading")

    def trade_opened(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        strategy: str,
        order_id: str
    ) -> None:
        """Log when a new trade is opened."""
        self.logger.info(
            f"TRADE OPENED | {symbol} | {side.upper()} | "
            f"Qty: {quantity} | Price: {price:.4f} | "
            f"Strategy: {strategy} | Order: {order_id}"
        )

    def trade_closed(
        self,
        symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
        reason: str
    ) -> None:
        """Log when a trade is closed."""
        pnl_emoji = "+" if pnl >= 0 else ""
        self.logger.info(
            f"TRADE CLOSED | {symbol} | {side.upper()} | "
            f"Entry: {entry_price:.4f} | Exit: {exit_price:.4f} | "
            f"PnL: {pnl_emoji}{pnl:.2f} ({pnl_emoji}{pnl_pct:.2f}%) | "
            f"Reason: {reason}"
        )

    def signal_generated(
        self,
        symbol: str,
        signal: str,
        strategy: str,
        strength: float,
        indicators: dict
    ) -> None:
        """Log when a trading signal is generated."""
        self.logger.info(
            f"SIGNAL | {symbol} | {signal.upper()} | "
            f"Strategy: {strategy} | Strength: {strength:.2f} | "
            f"Indicators: {indicators}"
        )

    def risk_warning(
        self,
        warning_type: str,
        current_value: float,
        threshold: float,
        action: str
    ) -> None:
        """Log risk management warnings."""
        self.logger.warning(
            f"RISK WARNING | {warning_type} | "
            f"Current: {current_value:.2f} | Threshold: {threshold:.2f} | "
            f"Action: {action}"
        )

    def order_error(
        self,
        symbol: str,
        order_type: str,
        error: str,
        details: dict
    ) -> None:
        """Log order execution errors."""
        self.logger.error(
            f"ORDER ERROR | {symbol} | Type: {order_type} | "
            f"Error: {error} | Details: {details}"
        )

    def daily_summary(
        self,
        date: str,
        total_trades: int,
        winning_trades: int,
        total_pnl: float,
        drawdown: float
    ) -> None:
        """Log daily trading summary."""
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        pnl_emoji = "+" if total_pnl >= 0 else ""
        self.logger.info(
            f"DAILY SUMMARY | {date} | "
            f"Trades: {total_trades} | Win Rate: {win_rate:.1f}% | "
            f"PnL: {pnl_emoji}{total_pnl:.2f} | Drawdown: {drawdown:.2f}%"
        )


# Global trading logger instance
trading_logger = TradingLogger()
