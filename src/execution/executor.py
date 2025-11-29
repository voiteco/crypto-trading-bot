"""
Order Execution Module

Handles order placement, management, and paper trading simulation.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Dict, Optional, Any
import uuid

from src.exchanges.base import ExchangeBase, Order, OrderStatus
from src.strategies.base import Signal, SignalType
from src.risk.manager import RiskManager
from src.utils.logger import get_logger, trading_logger

logger = get_logger(__name__)


class ExecutionMode(Enum):
    """Trading execution modes."""
    PAPER = "paper"      # Simulated trading
    LIVE = "live"        # Real trading


@dataclass
class PaperOrder:
    """Simulated order for paper trading."""
    order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    order_type: str
    status: str
    filled_quantity: float
    created_at: datetime


class OrderExecutor:
    """
    Handles order execution for both paper and live trading.

    Paper trading mode simulates order fills without connecting
    to a real exchange. Live mode executes real orders.

    Example:
        >>> executor = OrderExecutor(exchange, risk_manager, mode='paper')
        >>> executor.set_paper_balance('USDT', 10000)
        >>> order = executor.execute_signal(signal)
    """

    def __init__(
        self,
        exchange: ExchangeBase,
        risk_manager: RiskManager,
        mode: str = "paper",
        config: Dict[str, Any] = None
    ):
        """
        Initialize order executor.

        Args:
            exchange: Exchange connector
            risk_manager: Risk manager instance
            mode: 'paper' or 'live'
            config: Execution configuration
        """
        self.exchange = exchange
        self.risk_manager = risk_manager
        self.mode = ExecutionMode(mode)
        self.config = config or {}

        # Execution settings
        self.order_type = self.config.get('order_type', 'market')
        self.limit_offset_pct = self.config.get('limit_offset_pct', 0.05)
        self.max_slippage_pct = self.config.get('max_slippage_pct', 0.5)
        self.retry_attempts = self.config.get('retry_attempts', 3)

        # Paper trading state
        self.paper_balance: Dict[str, float] = {}
        self.paper_orders: Dict[str, PaperOrder] = {}
        self.paper_positions: Dict[str, Dict] = {}
        self.paper_fee_pct = self.config.get('paper_trading', {}).get('fee_pct', 0.1)

        logger.info(f"Order Executor initialized in {self.mode.value} mode")

    def set_paper_balance(self, asset: str, amount: float) -> None:
        """
        Set paper trading balance.

        Args:
            asset: Asset symbol (e.g., 'USDT')
            amount: Balance amount
        """
        self.paper_balance[asset] = amount
        logger.info(f"Paper balance set: {amount} {asset}")

    def get_balance(self, asset: str = "USDT") -> float:
        """
        Get current balance.

        Args:
            asset: Asset to check

        Returns:
            Balance amount
        """
        if self.mode == ExecutionMode.PAPER:
            return self.paper_balance.get(asset, 0.0)
        else:
            balance = self.exchange.get_balance(asset)
            return balance.get(asset, {}).free if balance else 0.0

    def get_portfolio_value(self, quote_asset: str = "USDT") -> float:
        """
        Calculate total portfolio value.

        Args:
            quote_asset: Quote currency for valuation

        Returns:
            Total portfolio value
        """
        if self.mode == ExecutionMode.PAPER:
            total = self.paper_balance.get(quote_asset, 0.0)

            # Add value of positions
            for symbol, pos in self.paper_positions.items():
                try:
                    ticker = self.exchange.get_ticker(symbol)
                    position_value = pos['quantity'] * ticker.last_price
                    total += position_value
                except Exception:
                    pass

            return total
        else:
            # Live mode - get from exchange
            balances = self.exchange.get_balance()
            total = 0.0

            for asset, balance in balances.items():
                if asset == quote_asset:
                    total += balance.total
                elif balance.total > 0:
                    try:
                        symbol = f"{asset}{quote_asset}"
                        ticker = self.exchange.get_ticker(symbol)
                        total += balance.total * ticker.last_price
                    except Exception:
                        pass

            return total

    def execute_signal(
        self,
        signal: Signal,
        quantity: Optional[float] = None
    ) -> Optional[Order]:
        """
        Execute a trading signal.

        Args:
            signal: Trading signal to execute
            quantity: Position size (if None, calculated by risk manager)

        Returns:
            Order object or None if execution failed
        """
        if signal.signal_type == SignalType.HOLD:
            return None

        symbol = signal.symbol
        price = signal.price

        # Determine action
        if signal.signal_type == SignalType.BUY:
            return self._execute_buy(symbol, price, quantity, signal)

        elif signal.signal_type == SignalType.SELL:
            return self._execute_sell(symbol, price, quantity, signal)

        elif signal.signal_type in [SignalType.CLOSE, SignalType.CLOSE_LONG]:
            return self._close_position(symbol, 'long')

        elif signal.signal_type == SignalType.CLOSE_SHORT:
            return self._close_position(symbol, 'short')

        return None

    def _execute_buy(
        self,
        symbol: str,
        price: float,
        quantity: Optional[float],
        signal: Signal
    ) -> Optional[Order]:
        """Execute a buy order."""
        portfolio_value = self.get_portfolio_value()

        # Calculate position size if not provided
        if quantity is None:
            quantity = self.risk_manager.calculate_position_size(
                portfolio_value=portfolio_value,
                entry_price=price,
                stop_loss_price=signal.stop_loss
            )

        # Validate trade
        if not self.risk_manager.validate_trade(symbol, quantity, price, portfolio_value):
            logger.warning(f"Trade validation failed for {symbol}")
            return None

        # Execute order
        if self.mode == ExecutionMode.PAPER:
            order = self._paper_buy(symbol, quantity, price)
        else:
            order = self._live_buy(symbol, quantity, price)

        if order and order.status in [OrderStatus.FILLED, OrderStatus.OPEN]:
            # Record with risk manager
            self.risk_manager.record_trade_open(
                symbol=symbol,
                side='long',
                quantity=quantity,
                entry_price=order.average_price or price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit
            )

            trading_logger.trade_opened(
                symbol=symbol,
                side='BUY',
                quantity=quantity,
                price=order.average_price or price,
                strategy=signal.strategy,
                order_id=order.order_id
            )

        return order

    def _execute_sell(
        self,
        symbol: str,
        price: float,
        quantity: Optional[float],
        signal: Signal
    ) -> Optional[Order]:
        """Execute a sell order (open short or sell existing)."""
        # Check if we have a long position to close
        if symbol in self.risk_manager.open_positions:
            return self._close_position(symbol, 'long')

        # Otherwise, open a short position
        portfolio_value = self.get_portfolio_value()

        if quantity is None:
            quantity = self.risk_manager.calculate_position_size(
                portfolio_value=portfolio_value,
                entry_price=price,
                stop_loss_price=signal.stop_loss
            )

        if not self.risk_manager.validate_trade(symbol, quantity, price, portfolio_value):
            logger.warning(f"Trade validation failed for {symbol}")
            return None

        if self.mode == ExecutionMode.PAPER:
            order = self._paper_sell(symbol, quantity, price)
        else:
            order = self._live_sell(symbol, quantity, price)

        if order and order.status in [OrderStatus.FILLED, OrderStatus.OPEN]:
            self.risk_manager.record_trade_open(
                symbol=symbol,
                side='short',
                quantity=quantity,
                entry_price=order.average_price or price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit
            )

            trading_logger.trade_opened(
                symbol=symbol,
                side='SELL',
                quantity=quantity,
                price=order.average_price or price,
                strategy=signal.strategy,
                order_id=order.order_id
            )

        return order

    def _close_position(
        self,
        symbol: str,
        side: str
    ) -> Optional[Order]:
        """Close an existing position."""
        if symbol not in self.risk_manager.open_positions:
            logger.warning(f"No position to close for {symbol}")
            return None

        position = self.risk_manager.open_positions[symbol]
        quantity = position.quantity
        current_price = position.current_price

        # Execute closing order
        if self.mode == ExecutionMode.PAPER:
            if side == 'long':
                order = self._paper_sell(symbol, quantity, current_price)
            else:
                order = self._paper_buy(symbol, quantity, current_price)
        else:
            if side == 'long':
                order = self._live_sell(symbol, quantity, current_price)
            else:
                order = self._live_buy(symbol, quantity, current_price)

        if order and order.status in [OrderStatus.FILLED, OrderStatus.OPEN]:
            exit_price = order.average_price or current_price
            self.risk_manager.record_trade_close(
                symbol=symbol,
                exit_price=exit_price,
                exit_reason='signal'
            )

        return order

    def _paper_buy(
        self,
        symbol: str,
        quantity: float,
        price: float
    ) -> Order:
        """Simulate a buy order in paper trading."""
        order_id = f"PAPER-{uuid.uuid4().hex[:8]}"

        # Extract quote currency
        quote = 'USDT' if 'USDT' in symbol else 'USDC'
        base = symbol.replace(quote, '')

        # Calculate cost with fee
        cost = quantity * price
        fee = cost * (self.paper_fee_pct / 100)
        total_cost = cost + fee

        # Check balance
        if self.paper_balance.get(quote, 0) < total_cost:
            logger.error(f"Insufficient paper balance for buy")
            return Order(
                order_id=order_id,
                symbol=symbol,
                side='buy',
                order_type='market',
                quantity=quantity,
                price=price,
                status=OrderStatus.REJECTED,
                filled_quantity=0,
                average_price=None,
                created_at=datetime.now()
            )

        # Execute paper trade
        self.paper_balance[quote] -= total_cost
        self.paper_balance[base] = self.paper_balance.get(base, 0) + quantity

        # Track position
        self.paper_positions[symbol] = {
            'side': 'long',
            'quantity': quantity,
            'entry_price': price
        }

        logger.info(f"Paper BUY: {quantity} {symbol} @ {price} (fee: {fee:.4f})")

        return Order(
            order_id=order_id,
            symbol=symbol,
            side='buy',
            order_type='market',
            quantity=quantity,
            price=price,
            status=OrderStatus.FILLED,
            filled_quantity=quantity,
            average_price=price,
            created_at=datetime.now()
        )

    def _paper_sell(
        self,
        symbol: str,
        quantity: float,
        price: float
    ) -> Order:
        """Simulate a sell order in paper trading."""
        order_id = f"PAPER-{uuid.uuid4().hex[:8]}"

        quote = 'USDT' if 'USDT' in symbol else 'USDC'
        base = symbol.replace(quote, '')

        # Check if we have the asset (for spot selling)
        if self.paper_balance.get(base, 0) < quantity:
            # Allow short selling in paper mode
            logger.debug("Paper short sell (no asset held)")

        # Calculate proceeds with fee
        proceeds = quantity * price
        fee = proceeds * (self.paper_fee_pct / 100)
        net_proceeds = proceeds - fee

        # Execute paper trade
        self.paper_balance[base] = self.paper_balance.get(base, 0) - quantity
        self.paper_balance[quote] = self.paper_balance.get(quote, 0) + net_proceeds

        # Update position
        if symbol in self.paper_positions:
            del self.paper_positions[symbol]

        logger.info(f"Paper SELL: {quantity} {symbol} @ {price} (fee: {fee:.4f})")

        return Order(
            order_id=order_id,
            symbol=symbol,
            side='sell',
            order_type='market',
            quantity=quantity,
            price=price,
            status=OrderStatus.FILLED,
            filled_quantity=quantity,
            average_price=price,
            created_at=datetime.now()
        )

    def _live_buy(
        self,
        symbol: str,
        quantity: float,
        price: float
    ) -> Optional[Order]:
        """Execute a real buy order."""
        try:
            if self.order_type == 'market':
                order = self.exchange.place_order(
                    symbol=symbol,
                    side='buy',
                    order_type='market',
                    quantity=quantity
                )
            else:
                # Limit order slightly above market
                limit_price = price * (1 + self.limit_offset_pct / 100)
                order = self.exchange.place_order(
                    symbol=symbol,
                    side='buy',
                    order_type='limit',
                    quantity=quantity,
                    price=limit_price
                )

            return order

        except Exception as e:
            logger.error(f"Live buy failed: {e}")
            trading_logger.order_error(symbol, 'buy', str(e), {})
            return None

    def _live_sell(
        self,
        symbol: str,
        quantity: float,
        price: float
    ) -> Optional[Order]:
        """Execute a real sell order."""
        try:
            if self.order_type == 'market':
                order = self.exchange.place_order(
                    symbol=symbol,
                    side='sell',
                    order_type='market',
                    quantity=quantity
                )
            else:
                limit_price = price * (1 - self.limit_offset_pct / 100)
                order = self.exchange.place_order(
                    symbol=symbol,
                    side='sell',
                    order_type='limit',
                    quantity=quantity,
                    price=limit_price
                )

            return order

        except Exception as e:
            logger.error(f"Live sell failed: {e}")
            trading_logger.order_error(symbol, 'sell', str(e), {})
            return None

    def check_and_execute_stops(
        self,
        symbol: str,
        current_price: float
    ) -> Optional[Order]:
        """
        Check and execute stop loss / take profit.

        Args:
            symbol: Trading pair
            current_price: Current market price

        Returns:
            Order if stop was triggered, None otherwise
        """
        # Update position price
        self.risk_manager.update_position_price(symbol, current_price)

        # Check stop loss
        if self.risk_manager.check_stop_loss(symbol, current_price):
            logger.info(f"Stop loss triggered for {symbol} @ {current_price}")
            position = self.risk_manager.open_positions.get(symbol)
            if position:
                order = self._close_position(symbol, position.side)
                if order:
                    self.risk_manager.record_trade_close(
                        symbol, current_price, 'stop_loss'
                    )
                return order

        # Check take profit
        if self.risk_manager.check_take_profit(symbol, current_price):
            logger.info(f"Take profit triggered for {symbol} @ {current_price}")
            position = self.risk_manager.open_positions.get(symbol)
            if position:
                order = self._close_position(symbol, position.side)
                if order:
                    self.risk_manager.record_trade_close(
                        symbol, current_price, 'take_profit'
                    )
                return order

        return None
