"""
Binance Exchange Connector

Implements the ExchangeBase interface for Binance exchange.
Supports spot and margin trading via ccxt library.
"""

import time
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import ccxt

from src.exchanges.base import (
    ExchangeBase,
    MarketType,
    OrderSide,
    OrderType,
    OrderStatus,
    Ticker,
    Balance,
    Order,
    Position,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BinanceExchange(ExchangeBase):
    """
    Binance exchange connector using ccxt library.

    Supports:
        - Spot trading
        - Margin trading (cross and isolated)
        - Market and limit orders
        - Stop-loss and take-profit orders

    Example:
        >>> exchange = BinanceExchange(
        ...     api_key="your_key",
        ...     api_secret="your_secret",
        ...     testnet=True
        ... )
        >>> exchange.connect()
        >>> ticker = exchange.get_ticker("BTCUSDT")
        >>> print(f"BTC Price: {ticker.last_price}")
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = True,
        market_type: str = "spot"
    ):
        """
        Initialize Binance connection.

        Args:
            api_key: Binance API key
            api_secret: Binance API secret
            testnet: Use testnet (paper trading) - RECOMMENDED for testing
            market_type: 'spot' or 'margin'
        """
        super().__init__(api_key, api_secret, testnet, market_type)

        # Initialize ccxt exchange
        exchange_class = ccxt.binance

        config = {
            'apiKey': api_key,
            'secret': api_secret,
            'sandbox': testnet,
            'enableRateLimit': True,
            'options': {
                'defaultType': market_type,
                'adjustForTimeDifference': True,
            }
        }

        # Use testnet URLs if enabled
        if testnet:
            config['urls'] = {
                'api': {
                    'public': 'https://testnet.binance.vision/api',
                    'private': 'https://testnet.binance.vision/api',
                }
            }
            logger.info("Using Binance TESTNET (paper trading mode)")

        self._exchange = exchange_class(config)
        self._symbol_info: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "binance"

    def connect(self) -> bool:
        """
        Establish connection and load market data.

        Returns:
            True if connection successful
        """
        try:
            # Load markets
            self._exchange.load_markets()

            # Cache symbol info for precision
            for symbol, market in self._exchange.markets.items():
                self._symbol_info[symbol] = {
                    'min_qty': market.get('limits', {}).get('amount', {}).get('min', 0),
                    'min_notional': market.get('limits', {}).get('cost', {}).get('min', 0),
                    'price_precision': market.get('precision', {}).get('price', 8),
                    'qty_precision': market.get('precision', {}).get('amount', 8),
                }

            # Test connection with a simple request
            self._exchange.fetch_ticker('BTC/USDT')

            self._connected = True
            logger.info(f"Connected to Binance ({self.market_type.value})")
            return True

        except ccxt.AuthenticationError as e:
            logger.error(f"Binance authentication failed: {e}")
            return False
        except ccxt.NetworkError as e:
            logger.error(f"Binance network error: {e}")
            return False
        except Exception as e:
            logger.error(f"Binance connection failed: {e}")
            return False

    def disconnect(self) -> None:
        """Close connection."""
        self._connected = False
        logger.info("Disconnected from Binance")

    # ==========================================
    # MARKET DATA
    # ==========================================

    def get_ticker(self, symbol: str) -> Ticker:
        """Get current price ticker."""
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)
            data = self._exchange.fetch_ticker(ccxt_symbol)

            return Ticker(
                symbol=symbol,
                last_price=float(data['last']),
                bid_price=float(data['bid'] or data['last']),
                ask_price=float(data['ask'] or data['last']),
                high_24h=float(data['high'] or 0),
                low_24h=float(data['low'] or 0),
                volume_24h=float(data['quoteVolume'] or 0),
                timestamp=datetime.fromtimestamp(data['timestamp'] / 1000)
            )

        except Exception as e:
            logger.error(f"Failed to get ticker for {symbol}: {e}")
            raise

    def get_orderbook(
        self,
        symbol: str,
        limit: int = 100
    ) -> Dict[str, List[List[float]]]:
        """Get order book depth."""
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)
            data = self._exchange.fetch_order_book(ccxt_symbol, limit)

            return {
                'bids': data['bids'],  # [[price, qty], ...]
                'asks': data['asks'],
            }

        except Exception as e:
            logger.error(f"Failed to get orderbook for {symbol}: {e}")
            raise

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
            symbol: Trading pair (e.g., 'BTCUSDT')
            timeframe: '1m', '5m', '15m', '30m', '1h', '4h', '1d'
            limit: Number of candles (max 1000)
            start_time: Start timestamp
            end_time: End timestamp

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)

            # Convert timestamps to milliseconds
            since = None
            if start_time:
                since = int(start_time.timestamp() * 1000)

            # Fetch OHLCV data
            ohlcv = self._exchange.fetch_ohlcv(
                ccxt_symbol,
                timeframe=timeframe,
                since=since,
                limit=limit
            )

            # Convert to DataFrame
            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )

            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

            # Filter by end_time if provided
            if end_time:
                df = df[df['timestamp'] <= end_time]

            logger.debug(f"Fetched {len(df)} candles for {symbol} {timeframe}")
            return df

        except Exception as e:
            logger.error(f"Failed to get candles for {symbol}: {e}")
            raise

    def get_symbols(self) -> List[str]:
        """Get all available trading symbols."""
        try:
            if not self._exchange.markets:
                self._exchange.load_markets()

            symbols = []
            for symbol, market in self._exchange.markets.items():
                if market['active'] and market['type'] == self.market_type.value:
                    # Convert from ccxt format (BTC/USDT) to exchange format (BTCUSDT)
                    symbols.append(symbol.replace('/', ''))

            return sorted(symbols)

        except Exception as e:
            logger.error(f"Failed to get symbols: {e}")
            raise

    # ==========================================
    # ACCOUNT
    # ==========================================

    def get_balance(self, asset: Optional[str] = None) -> Dict[str, Balance]:
        """Get account balances."""
        try:
            data = self._exchange.fetch_balance()

            balances = {}
            for currency, balance in data['total'].items():
                if balance > 0 or currency == asset:
                    balances[currency] = Balance(
                        asset=currency,
                        free=float(data['free'].get(currency, 0)),
                        locked=float(data['used'].get(currency, 0))
                    )

            if asset:
                return {asset: balances.get(asset, Balance(asset, 0, 0))}

            return balances

        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
            raise

    def get_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """Get open positions (margin/futures only)."""
        if self.market_type == MarketType.SPOT:
            logger.warning("Positions not available for spot trading")
            return []

        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol) if symbol else None
            positions = self._exchange.fetch_positions([ccxt_symbol] if ccxt_symbol else None)

            result = []
            for pos in positions:
                if float(pos['contracts'] or 0) > 0:
                    result.append(Position(
                        symbol=pos['symbol'].replace('/', ''),
                        side=OrderSide.BUY if pos['side'] == 'long' else OrderSide.SELL,
                        quantity=float(pos['contracts']),
                        entry_price=float(pos['entryPrice'] or 0),
                        current_price=float(pos['markPrice'] or 0),
                        unrealized_pnl=float(pos['unrealizedPnl'] or 0),
                        leverage=int(pos['leverage'] or 1),
                        liquidation_price=float(pos['liquidationPrice'] or 0) if pos['liquidationPrice'] else None
                    ))

            return result

        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            raise

    # ==========================================
    # ORDERS
    # ==========================================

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
            symbol: Trading pair (e.g., 'BTCUSDT')
            side: 'buy' or 'sell'
            order_type: 'market', 'limit', 'stop_loss', 'take_profit'
            quantity: Order quantity
            price: Limit price (required for limit orders)
            stop_price: Stop trigger price
            time_in_force: 'GTC' (Good Till Cancel), 'IOC', 'FOK'
            reduce_only: Only reduce position (futures)
            client_order_id: Custom order ID

        Returns:
            Order object with order details
        """
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)

            # Build order parameters
            params = {}
            if stop_price:
                params['stopPrice'] = stop_price
            if client_order_id:
                params['clientOrderId'] = client_order_id
            if reduce_only:
                params['reduceOnly'] = True
            if time_in_force:
                params['timeInForce'] = time_in_force

            # Map order type
            ccxt_order_type = self._map_order_type(order_type, stop_price)

            # Place order
            if order_type == 'market':
                result = self._exchange.create_order(
                    ccxt_symbol, 'market', side, quantity, None, params
                )
            else:
                result = self._exchange.create_order(
                    ccxt_symbol, ccxt_order_type, side, quantity, price, params
                )

            order = self._parse_order(result)
            logger.info(
                f"Order placed: {side.upper()} {quantity} {symbol} "
                f"@ {price or 'market'} | ID: {order.order_id}"
            )
            return order

        except ccxt.InsufficientFunds as e:
            logger.error(f"Insufficient funds for order: {e}")
            raise
        except ccxt.InvalidOrder as e:
            logger.error(f"Invalid order: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel an open order."""
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)
            self._exchange.cancel_order(order_id, ccxt_symbol)
            logger.info(f"Order cancelled: {order_id}")
            return True

        except ccxt.OrderNotFound:
            logger.warning(f"Order not found: {order_id}")
            return False
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            raise

    def get_order(self, symbol: str, order_id: str) -> Order:
        """Get order details."""
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)
            result = self._exchange.fetch_order(order_id, ccxt_symbol)
            return self._parse_order(result)

        except Exception as e:
            logger.error(f"Failed to get order {order_id}: {e}")
            raise

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all open orders."""
        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol) if symbol else None
            results = self._exchange.fetch_open_orders(ccxt_symbol)
            return [self._parse_order(r) for r in results]

        except Exception as e:
            logger.error(f"Failed to get open orders: {e}")
            raise

    # ==========================================
    # MARGIN
    # ==========================================

    def set_leverage(self, symbol: str, leverage: int) -> bool:
        """Set leverage for margin trading."""
        if self.market_type == MarketType.SPOT:
            logger.warning("Leverage not available for spot trading")
            return False

        try:
            ccxt_symbol = self._to_ccxt_symbol(symbol)
            self._exchange.set_leverage(leverage, ccxt_symbol)
            logger.info(f"Leverage set to {leverage}x for {symbol}")
            return True

        except Exception as e:
            logger.error(f"Failed to set leverage: {e}")
            return False

    # ==========================================
    # HELPERS
    # ==========================================

    def _to_ccxt_symbol(self, symbol: str) -> str:
        """Convert BTCUSDT to BTC/USDT format."""
        # Common quote currencies
        quotes = ['USDT', 'USDC', 'BUSD', 'BTC', 'ETH', 'BNB']

        for quote in quotes:
            if symbol.endswith(quote):
                base = symbol[:-len(quote)]
                return f"{base}/{quote}"

        # If no match, return as-is
        return symbol

    def _map_order_type(self, order_type: str, stop_price: Optional[float]) -> str:
        """Map order type to ccxt format."""
        if stop_price:
            if order_type in ['stop_loss', 'stop']:
                return 'STOP_LOSS_LIMIT'
            elif order_type in ['take_profit', 'tp']:
                return 'TAKE_PROFIT_LIMIT'
        return order_type

    def _parse_order(self, data: dict) -> Order:
        """Parse ccxt order response to Order object."""
        return Order(
            order_id=str(data['id']),
            symbol=data['symbol'].replace('/', ''),
            side=OrderSide(data['side']),
            order_type=OrderType(data['type']) if data['type'] in [e.value for e in OrderType] else OrderType.LIMIT,
            quantity=float(data['amount']),
            price=float(data['price']) if data['price'] else None,
            status=self._map_order_status(data['status']),
            filled_quantity=float(data['filled'] or 0),
            average_price=float(data['average']) if data['average'] else None,
            created_at=datetime.fromtimestamp(data['timestamp'] / 1000) if data['timestamp'] else datetime.now(),
            stop_price=float(data.get('stopPrice')) if data.get('stopPrice') else None,
            client_order_id=data.get('clientOrderId')
        )

    def _map_order_status(self, status: str) -> OrderStatus:
        """Map ccxt order status to OrderStatus enum."""
        status_map = {
            'open': OrderStatus.OPEN,
            'closed': OrderStatus.FILLED,
            'canceled': OrderStatus.CANCELLED,
            'expired': OrderStatus.EXPIRED,
            'rejected': OrderStatus.REJECTED,
        }
        return status_map.get(status, OrderStatus.PENDING)

    def get_min_order_size(self, symbol: str) -> float:
        """Get minimum order size for a symbol."""
        ccxt_symbol = self._to_ccxt_symbol(symbol)
        return self._symbol_info.get(ccxt_symbol, {}).get('min_qty', 0)

    def get_price_precision(self, symbol: str) -> int:
        """Get price decimal precision."""
        ccxt_symbol = self._to_ccxt_symbol(symbol)
        return self._symbol_info.get(ccxt_symbol, {}).get('price_precision', 8)

    def get_quantity_precision(self, symbol: str) -> int:
        """Get quantity decimal precision."""
        ccxt_symbol = self._to_ccxt_symbol(symbol)
        return self._symbol_info.get(ccxt_symbol, {}).get('qty_precision', 8)
