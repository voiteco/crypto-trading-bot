"""
Exchange Connectors Module

Provides unified interface to cryptocurrency exchanges.
Currently supports: Binance, Bybit
"""

from src.exchanges.base import ExchangeBase, MarketType
from src.exchanges.binance import BinanceExchange
from src.exchanges.bybit import BybitExchange


def get_exchange(
    exchange_name: str,
    api_key: str = "",
    api_secret: str = "",
    testnet: bool = True,
    market_type: str = "spot"
) -> ExchangeBase:
    """
    Factory function to create exchange instances.

    Args:
        exchange_name: Name of exchange ('binance' or 'bybit')
        api_key: API key (empty for public endpoints only)
        api_secret: API secret
        testnet: Use testnet/sandbox mode
        market_type: Market type ('spot' or 'margin')

    Returns:
        Exchange instance implementing ExchangeBase interface

    Raises:
        ValueError: If exchange_name is not supported

    Example:
        >>> exchange = get_exchange('binance', testnet=True)
        >>> price = exchange.get_ticker('BTCUSDT')
    """
    exchanges = {
        'binance': BinanceExchange,
        'bybit': BybitExchange,
    }

    exchange_name = exchange_name.lower()
    if exchange_name not in exchanges:
        raise ValueError(
            f"Unsupported exchange: {exchange_name}. "
            f"Available: {list(exchanges.keys())}"
        )

    return exchanges[exchange_name](
        api_key=api_key,
        api_secret=api_secret,
        testnet=testnet,
        market_type=market_type
    )


__all__ = [
    'ExchangeBase',
    'MarketType',
    'BinanceExchange',
    'BybitExchange',
    'get_exchange'
]
