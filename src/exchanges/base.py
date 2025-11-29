"""
Base Exchange Interface

Abstract base class defining the interface that all exchange
implementations must follow. Ensures consistency across
different exchange integrations.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any
import pandas as pd


class MarketType(Enum):
    """Supported market types."""
    SPOT = "spot"
    MARGIN = "margin"
    FUTURES = "futures"


class OrderSide(Enum):
    """Order side (buy/sell)."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    STOP_LIMIT = "stop_limit"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "pending"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class Ticker:
    """Current price ticker data."""
    symbol: str
    last_price: float
    bid_price: float
    ask_price: float
    high_24h: float
    low_24h: float
    volume_24h: float
    timestamp: datetime


@dataclass
class Candle:
    """OHLCV candle data."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Balance:
    """Account balance for an asset."""
    asset: str
    free: float
    locked: float
    total: float = field(init=False)

    def __post_init__(self):
        self.total = self.free + self.locked


@dataclass
class Order:
    """Order information."""
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: Optional[float]
    status: OrderStatus
    filled_quantity: float
    average_price: Optional[float]
    created_at: datetime
    updated_at: Optional[datetime] = None
    stop_price: Optional[float] = None
    client_order_id: Optional[str] = None


@dataclass
class Position:
    """Open position information (for margin/futures)."""
    symbol: str
    side: OrderSide
    quantity: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    leverage: int = 1
    liquidation_price: Optional[float] = None


class ExchangeBase(ABC):
    """
    Abstract base class for exchange implementations.

    All exchange connectors must implement these methods to ensure
    a consistent interface throughout the trading bot.

    Attributes:
        name: Exchange name
        api_key: API key for authentication
        api_secret: API secret for authentication
        testnet: Whether to use testnet/sandbox
        market_type: Type of market (spot, margin, futures)
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = True,
        market_type: str = "spot"
    ):
        """
        Initialize exchange connection.

        Args:
            api_key: API key (empty for public endpoints)
            api_secret: API secret
            testnet: Use testnet/sandbox mode (recommended for testing)
            market_type: Market type ('spot', 'margin', 'futures')
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.market_type = MarketType(market_type)
        self._connected = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Return exchange name."""
        pass

    @abstractmethod
    def connect(self) -> bool:
        """
        Establish connection to the exchange.

        Returns:
            True if connection successful, False otherwise
        """
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection to the exchange."""
        pass

    @property
    def is_connected(self) -> bool:
        """Check if connected to exchange."""
        return self._connected

    # ==========================================
    # MARKET DATA METHODS
    # ==========================================

    @abstractmethod
    def get_ticker(self, symbol: str) -> Ticker:
        """
        Get current ticker data for a symbol.

        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')

        Returns:
            Ticker object with current price data
        """
        pass

    @abstractmethod
    def get_orderbook(
        self,
        symbol: str,
        limit: int = 100
    ) -> Dict[str, List[List[float]]]:
        """
        Get order book for a symbol.

        Args:
            symbol: Trading pair
            limit: Number of price levels (max varies by exchange)

        Returns:
            Dict with 'bids' and 'asks' as lists of [price, quantity]
        """
        pass

    @abstractmethod
    def get_candles(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 200,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get historical OHLCV candles.

        Args:
            symbol: Trading pair
            timeframe: Candle interval ('1m', '5m', '15m', '1h', '4h', '1d')
            limit: Number of candles to fetch
            start_time: Start time for historical data
            end_time: End time for historical data

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        pass

    @abstractmethod
    def get_symbols(self) -> List[str]:
        """
        Get all available trading symbols.

        Returns:
            List of symbol names
        """
        pass

    # ==========================================
    # ACCOUNT METHODS
    # ==========================================

    @abstractmethod
    def get_balance(self, asset: Optional[str] = None) -> Dict[str, Balance]:
        """
        Get account balances.

        Args:
            asset: Specific asset to query (None for all)

        Returns:
            Dict mapping asset name to Balance object
        """
        pass

    @abstractmethod
    def get_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """
        Get open positions (for margin/futures).

        Args:
            symbol: Specific symbol (None for all)

        Returns:
            List of Position objects
        """
        pass

    # ==========================================
    # ORDER METHODS
    # ==========================================

    @abstractmethod
    def place_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        time_in_force: str = "GTC",
        reduce_only: bool = False,
        client_order_id: Optional[str] = None
    ) -> Order:
        """
        Place a new order.

        Args:
            symbol: Trading pair
            side: 'buy' or 'sell'
            order_type: 'market', 'limit', 'stop_loss', etc.
            quantity: Order quantity
            price: Limit price (required for limit orders)
            stop_price: Stop trigger price
            time_in_force: 'GTC', 'IOC', 'FOK'
            reduce_only: Only reduce position (futures)
            client_order_id: Custom order ID

        Returns:
            Order object with order details
        """
        pass

    @abstractmethod
    def cancel_order(
        self,
        symbol: str,
        order_id: str
    ) -> bool:
        """
        Cancel an open order.

        Args:
            symbol: Trading pair
            order_id: Order ID to cancel

        Returns:
            True if cancellation successful
        """
        pass

    @abstractmethod
    def get_order(
        self,
        symbol: str,
        order_id: str
    ) -> Order:
        """
        Get order details.

        Args:
            symbol: Trading pair
            order_id: Order ID to query

        Returns:
            Order object with current status
        """
        pass

    @abstractmethod
    def get_open_orders(
        self,
        symbol: Optional[str] = None
    ) -> List[Order]:
        """
        Get all open orders.

        Args:
            symbol: Specific symbol (None for all)

        Returns:
            List of open Order objects
        """
        pass

    # ==========================================
    # MARGIN METHODS (Optional)
    # ==========================================

    def set_leverage(self, symbol: str, leverage: int) -> bool:
        """
        Set leverage for a symbol (margin/futures only).

        Args:
            symbol: Trading pair
            leverage: Leverage multiplier

        Returns:
            True if successful
        """
        raise NotImplementedError(
            f"{self.name} does not support leverage or method not implemented"
        )

    def borrow_margin(
        self,
        asset: str,
        amount: float
    ) -> bool:
        """
        Borrow asset for margin trading.

        Args:
            asset: Asset to borrow
            amount: Amount to borrow

        Returns:
            True if successful
        """
        raise NotImplementedError(
            f"{self.name} does not support margin borrowing or method not implemented"
        )

    def repay_margin(
        self,
        asset: str,
        amount: float
    ) -> bool:
        """
        Repay borrowed margin.

        Args:
            asset: Asset to repay
            amount: Amount to repay

        Returns:
            True if successful
        """
        raise NotImplementedError(
            f"{self.name} does not support margin repayment or method not implemented"
        )

    # ==========================================
    # UTILITY METHODS
    # ==========================================

    def get_min_order_size(self, symbol: str) -> float:
        """
        Get minimum order size for a symbol.

        Args:
            symbol: Trading pair

        Returns:
            Minimum order quantity
        """
        # Default implementation - subclasses should override
        return 0.0

    def get_price_precision(self, symbol: str) -> int:
        """
        Get price decimal precision for a symbol.

        Args:
            symbol: Trading pair

        Returns:
            Number of decimal places for price
        """
        # Default implementation - subclasses should override
        return 8

    def get_quantity_precision(self, symbol: str) -> int:
        """
        Get quantity decimal precision for a symbol.

        Args:
            symbol: Trading pair

        Returns:
            Number of decimal places for quantity
        """
        # Default implementation - subclasses should override
        return 8

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"market_type={self.market_type.value}, "
            f"testnet={self.testnet})"
        )
