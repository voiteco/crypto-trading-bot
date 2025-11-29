"""
Crypto Trading Bot - Educational Trading Framework

A modular cryptocurrency trading bot for educational and paper trading purposes.

Modules:
    exchanges: Exchange connectors (Binance, Bybit)
    strategies: Trading strategies (EMA, RSI, Bollinger)
    risk: Risk management
    execution: Order execution
    data: Data fetching and processing
    backtest: Backtesting engine
    utils: Utilities and helpers
"""

__version__ = "1.0.0"
__author__ = "Educational Purposes Only"

from src.utils.logger import setup_logger

# Initialize logging
logger = setup_logger()
