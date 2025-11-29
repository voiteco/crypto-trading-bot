"""
Trading Strategies Module

Contains strategy implementations and the base strategy interface.
Available strategies:
    - EMA Crossover (trend following)
    - RSI Mean Reversion (mean reversion)
    - Bollinger Breakout (volatility breakout)
"""

from src.strategies.base import StrategyBase, Signal, SignalType
from src.strategies.ema_crossover import EMACrossoverStrategy
from src.strategies.rsi_reversion import RSIReversionStrategy
from src.strategies.bollinger_breakout import BollingerBreakoutStrategy


def get_strategy(strategy_name: str, config: dict = None) -> StrategyBase:
    """
    Factory function to create strategy instances.

    Args:
        strategy_name: Name of strategy ('ema_crossover', 'rsi_reversion', 'bollinger_breakout')
        config: Strategy configuration parameters

    Returns:
        Strategy instance implementing StrategyBase interface

    Raises:
        ValueError: If strategy_name is not supported

    Example:
        >>> strategy = get_strategy('ema_crossover', {'fast_period': 12, 'slow_period': 26})
        >>> signal = strategy.generate_signal(df)
    """
    strategies = {
        'ema_crossover': EMACrossoverStrategy,
        'rsi_reversion': RSIReversionStrategy,
        'bollinger_breakout': BollingerBreakoutStrategy,
    }

    strategy_name = strategy_name.lower()
    if strategy_name not in strategies:
        raise ValueError(
            f"Unsupported strategy: {strategy_name}. "
            f"Available: {list(strategies.keys())}"
        )

    return strategies[strategy_name](config or {})


__all__ = [
    'StrategyBase',
    'Signal',
    'SignalType',
    'EMACrossoverStrategy',
    'RSIReversionStrategy',
    'BollingerBreakoutStrategy',
    'get_strategy'
]
