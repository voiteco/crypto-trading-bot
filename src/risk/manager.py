"""
Risk Management Module

Provides position sizing, risk limits, and safety controls.
This is the most critical component for protecting capital.
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
from typing import Dict, List, Optional, Any
import pandas as pd

from src.utils.logger import get_logger, trading_logger

logger = get_logger(__name__)


class RiskStatus(Enum):
    """Risk manager status."""
    NORMAL = "normal"              # Trading allowed
    CAUTION = "caution"            # Warning threshold reached
    HALTED = "halted"              # Trading stopped
    EMERGENCY_STOP = "emergency"   # Emergency shutdown


@dataclass
class PositionInfo:
    """Information about an open position."""
    symbol: str
    side: str  # 'long' or 'short'
    quantity: float
    entry_price: float
    current_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    opened_at: datetime = field(default_factory=datetime.now)

    @property
    def unrealized_pnl(self) -> float:
        """Calculate unrealized P&L."""
        if self.side == 'long':
            return (self.current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - self.current_price) * self.quantity

    @property
    def unrealized_pnl_pct(self) -> float:
        """Calculate unrealized P&L percentage."""
        if self.entry_price == 0:
            return 0.0
        notional = self.entry_price * self.quantity
        return (self.unrealized_pnl / notional) * 100


@dataclass
class TradeRecord:
    """Record of a completed trade."""
    symbol: str
    side: str
    quantity: float
    entry_price: float
    exit_price: float
    pnl: float
    pnl_pct: float
    entry_time: datetime
    exit_time: datetime
    exit_reason: str  # 'signal', 'stop_loss', 'take_profit', 'manual'


class PositionSizer:
    """
    Calculate position sizes based on risk parameters.

    Supports multiple sizing methods:
        - Fixed percentage of portfolio
        - Kelly criterion (optimal growth)
        - Volatility-adjusted (ATR-based)
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize position sizer.

        Args:
            config: Risk configuration dict
        """
        self.max_position_pct = config.get('max_position_pct', 5.0)
        self.method = config.get('position_sizing_method', 'fixed')
        self.max_leverage = config.get('max_leverage', 1)

    def calculate_position_size(
        self,
        portfolio_value: float,
        entry_price: float,
        stop_loss_price: Optional[float] = None,
        volatility: Optional[float] = None,
        win_rate: Optional[float] = None,
        avg_win_loss_ratio: Optional[float] = None
    ) -> float:
        """
        Calculate position size based on configured method.

        Args:
            portfolio_value: Total portfolio value
            entry_price: Entry price
            stop_loss_price: Stop loss price (for risk-based sizing)
            volatility: Asset volatility (ATR or std dev)
            win_rate: Historical win rate (for Kelly)
            avg_win_loss_ratio: Average win/loss ratio (for Kelly)

        Returns:
            Position size (quantity of asset)
        """
        if self.method == 'fixed':
            return self._fixed_position_size(portfolio_value, entry_price)

        elif self.method == 'risk_based':
            return self._risk_based_position_size(
                portfolio_value, entry_price, stop_loss_price
            )

        elif self.method == 'volatility':
            return self._volatility_position_size(
                portfolio_value, entry_price, volatility
            )

        elif self.method == 'kelly':
            return self._kelly_position_size(
                portfolio_value, entry_price, win_rate, avg_win_loss_ratio
            )

        else:
            # Default to fixed
            return self._fixed_position_size(portfolio_value, entry_price)

    def _fixed_position_size(
        self,
        portfolio_value: float,
        entry_price: float
    ) -> float:
        """
        Fixed percentage position sizing.

        Args:
            portfolio_value: Total portfolio value
            entry_price: Entry price

        Returns:
            Position size
        """
        position_value = portfolio_value * (self.max_position_pct / 100)
        quantity = position_value / entry_price
        return quantity

    def _risk_based_position_size(
        self,
        portfolio_value: float,
        entry_price: float,
        stop_loss_price: Optional[float]
    ) -> float:
        """
        Risk-based sizing (risk fixed percentage per trade).

        Args:
            portfolio_value: Total portfolio value
            entry_price: Entry price
            stop_loss_price: Stop loss price

        Returns:
            Position size
        """
        if not stop_loss_price:
            return self._fixed_position_size(portfolio_value, entry_price)

        # Risk 1% per trade by default
        risk_per_trade_pct = 1.0
        risk_amount = portfolio_value * (risk_per_trade_pct / 100)

        # Risk per share
        risk_per_unit = abs(entry_price - stop_loss_price)

        if risk_per_unit == 0:
            return self._fixed_position_size(portfolio_value, entry_price)

        quantity = risk_amount / risk_per_unit

        # Cap at max position percentage
        max_quantity = self._fixed_position_size(portfolio_value, entry_price)
        return min(quantity, max_quantity)

    def _volatility_position_size(
        self,
        portfolio_value: float,
        entry_price: float,
        volatility: Optional[float]
    ) -> float:
        """
        Volatility-adjusted position sizing.

        Lower volatility = larger position
        Higher volatility = smaller position

        Args:
            portfolio_value: Total portfolio value
            entry_price: Entry price
            volatility: ATR or standard deviation

        Returns:
            Position size
        """
        if not volatility or volatility == 0:
            return self._fixed_position_size(portfolio_value, entry_price)

        # Target volatility contribution
        target_volatility_pct = 0.5  # Target 0.5% portfolio volatility

        # Position value based on volatility
        volatility_pct = (volatility / entry_price) * 100
        position_value = portfolio_value * (target_volatility_pct / volatility_pct)

        # Cap at max position
        max_position_value = portfolio_value * (self.max_position_pct / 100)
        position_value = min(position_value, max_position_value)

        return position_value / entry_price

    def _kelly_position_size(
        self,
        portfolio_value: float,
        entry_price: float,
        win_rate: Optional[float],
        avg_win_loss_ratio: Optional[float]
    ) -> float:
        """
        Kelly criterion position sizing.

        Kelly % = W - (1-W)/R
        Where W = win rate, R = win/loss ratio

        Args:
            portfolio_value: Total portfolio value
            entry_price: Entry price
            win_rate: Historical win rate (0-1)
            avg_win_loss_ratio: Average win / average loss

        Returns:
            Position size
        """
        if not win_rate or not avg_win_loss_ratio:
            return self._fixed_position_size(portfolio_value, entry_price)

        # Kelly formula
        kelly_pct = win_rate - ((1 - win_rate) / avg_win_loss_ratio)

        # Use half Kelly for safety
        half_kelly = kelly_pct * 0.5

        # Ensure positive and cap at max
        position_pct = max(0, min(half_kelly * 100, self.max_position_pct))

        position_value = portfolio_value * (position_pct / 100)
        return position_value / entry_price


class RiskManager:
    """
    Central risk management controller.

    Enforces:
        - Maximum position sizes
        - Daily loss limits
        - Maximum drawdown limits
        - Consecutive loss limits
        - Emergency stops

    Example:
        >>> risk_mgr = RiskManager(config)
        >>> if risk_mgr.can_trade():
        ...     size = risk_mgr.calculate_position_size(10000, 50000)
        ...     if risk_mgr.validate_trade('BTCUSDT', size, 50000):
        ...         # Execute trade
        ...         risk_mgr.record_trade_open(...)
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize risk manager.

        Args:
            config: Risk configuration dictionary
        """
        self.config = config

        # Risk limits
        self.max_position_pct = config.get('max_position_pct', 5.0)
        self.max_daily_loss_pct = config.get('max_daily_loss_pct', 3.0)
        self.max_drawdown_pct = config.get('max_drawdown_pct', 10.0)
        self.max_consecutive_losses = config.get('max_consecutive_losses', 5)
        self.max_open_positions = config.get('max_open_positions', 3)
        self.max_leverage = config.get('max_leverage', 1)

        # Position sizer
        self.position_sizer = PositionSizer(config)

        # State tracking
        self.status = RiskStatus.NORMAL
        self.open_positions: Dict[str, PositionInfo] = {}
        self.trade_history: List[TradeRecord] = []
        self.daily_pnl: float = 0.0
        self.daily_trades: int = 0
        self.consecutive_losses: int = 0
        self.peak_portfolio_value: float = 0.0
        self.current_drawdown: float = 0.0
        self.last_reset_date: date = date.today()

        logger.info(
            f"Risk Manager initialized: "
            f"max_pos={self.max_position_pct}%, "
            f"max_daily_loss={self.max_daily_loss_pct}%, "
            f"max_dd={self.max_drawdown_pct}%"
        )

    def can_trade(self) -> bool:
        """
        Check if trading is currently allowed.

        Returns:
            True if trading is allowed
        """
        # Reset daily counters if new day
        self._check_daily_reset()

        if self.status in [RiskStatus.HALTED, RiskStatus.EMERGENCY_STOP]:
            logger.warning(f"Trading halted: {self.status.value}")
            return False

        return True

    def validate_trade(
        self,
        symbol: str,
        quantity: float,
        entry_price: float,
        portfolio_value: float
    ) -> bool:
        """
        Validate if a trade meets risk requirements.

        Args:
            symbol: Trading pair
            quantity: Position size
            entry_price: Entry price
            portfolio_value: Current portfolio value

        Returns:
            True if trade is valid
        """
        # Check if trading is allowed
        if not self.can_trade():
            return False

        # Check max open positions
        if len(self.open_positions) >= self.max_open_positions:
            logger.warning(
                f"Max open positions reached ({self.max_open_positions})"
            )
            return False

        # Check if already have position in symbol
        if symbol in self.open_positions:
            logger.warning(f"Already have position in {symbol}")
            return False

        # Check position size limit
        position_value = quantity * entry_price
        position_pct = (position_value / portfolio_value) * 100

        if position_pct > self.max_position_pct:
            logger.warning(
                f"Position size too large: {position_pct:.1f}% > {self.max_position_pct}%"
            )
            return False

        return True

    def calculate_position_size(
        self,
        portfolio_value: float,
        entry_price: float,
        stop_loss_price: Optional[float] = None,
        volatility: Optional[float] = None
    ) -> float:
        """
        Calculate appropriate position size.

        Args:
            portfolio_value: Current portfolio value
            entry_price: Entry price
            stop_loss_price: Stop loss price
            volatility: Asset volatility

        Returns:
            Position size (quantity)
        """
        # Get historical stats for Kelly sizing
        stats = self._calculate_trade_stats()

        size = self.position_sizer.calculate_position_size(
            portfolio_value=portfolio_value,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            volatility=volatility,
            win_rate=stats.get('win_rate'),
            avg_win_loss_ratio=stats.get('avg_win_loss_ratio')
        )

        # Apply leverage cap
        max_size = (portfolio_value * self.max_leverage * self.max_position_pct / 100) / entry_price
        return min(size, max_size)

    def record_trade_open(
        self,
        symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> None:
        """
        Record opening of a new position.

        Args:
            symbol: Trading pair
            side: 'long' or 'short'
            quantity: Position size
            entry_price: Entry price
            stop_loss: Stop loss price
            take_profit: Take profit price
        """
        position = PositionInfo(
            symbol=symbol,
            side=side,
            quantity=quantity,
            entry_price=entry_price,
            current_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit
        )

        self.open_positions[symbol] = position
        self.daily_trades += 1

        logger.info(
            f"Position opened: {side.upper()} {quantity} {symbol} @ {entry_price}"
        )

    def record_trade_close(
        self,
        symbol: str,
        exit_price: float,
        exit_reason: str
    ) -> Optional[TradeRecord]:
        """
        Record closing of a position.

        Args:
            symbol: Trading pair
            exit_price: Exit price
            exit_reason: Reason for exit

        Returns:
            TradeRecord or None if position not found
        """
        if symbol not in self.open_positions:
            logger.warning(f"No open position found for {symbol}")
            return None

        position = self.open_positions[symbol]

        # Calculate P&L
        if position.side == 'long':
            pnl = (exit_price - position.entry_price) * position.quantity
        else:
            pnl = (position.entry_price - exit_price) * position.quantity

        notional = position.entry_price * position.quantity
        pnl_pct = (pnl / notional) * 100 if notional > 0 else 0

        # Create trade record
        record = TradeRecord(
            symbol=symbol,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            entry_time=position.opened_at,
            exit_time=datetime.now(),
            exit_reason=exit_reason
        )

        # Update tracking
        self.trade_history.append(record)
        self.daily_pnl += pnl

        # Track consecutive losses
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        # Remove position
        del self.open_positions[symbol]

        # Log the trade
        trading_logger.trade_closed(
            symbol=symbol,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            reason=exit_reason
        )

        # Check risk limits
        self._check_risk_limits(self._estimate_portfolio_value())

        return record

    def update_position_price(
        self,
        symbol: str,
        current_price: float
    ) -> None:
        """
        Update current price for a position.

        Args:
            symbol: Trading pair
            current_price: Current market price
        """
        if symbol in self.open_positions:
            self.open_positions[symbol].current_price = current_price

    def check_stop_loss(
        self,
        symbol: str,
        current_price: float
    ) -> bool:
        """
        Check if stop loss is hit for a position.

        Args:
            symbol: Trading pair
            current_price: Current price

        Returns:
            True if stop loss is hit
        """
        if symbol not in self.open_positions:
            return False

        position = self.open_positions[symbol]
        if not position.stop_loss:
            return False

        if position.side == 'long':
            return current_price <= position.stop_loss
        else:
            return current_price >= position.stop_loss

    def check_take_profit(
        self,
        symbol: str,
        current_price: float
    ) -> bool:
        """
        Check if take profit is hit for a position.

        Args:
            symbol: Trading pair
            current_price: Current price

        Returns:
            True if take profit is hit
        """
        if symbol not in self.open_positions:
            return False

        position = self.open_positions[symbol]
        if not position.take_profit:
            return False

        if position.side == 'long':
            return current_price >= position.take_profit
        else:
            return current_price <= position.take_profit

    def update_drawdown(self, portfolio_value: float) -> float:
        """
        Update and return current drawdown.

        Args:
            portfolio_value: Current portfolio value

        Returns:
            Current drawdown percentage
        """
        # Update peak
        if portfolio_value > self.peak_portfolio_value:
            self.peak_portfolio_value = portfolio_value

        # Calculate drawdown
        if self.peak_portfolio_value > 0:
            self.current_drawdown = (
                (self.peak_portfolio_value - portfolio_value) /
                self.peak_portfolio_value
            ) * 100
        else:
            self.current_drawdown = 0.0

        return self.current_drawdown

    def _check_risk_limits(self, portfolio_value: float) -> None:
        """Check all risk limits and update status."""
        # Update drawdown
        drawdown = self.update_drawdown(portfolio_value)

        # Check daily loss
        if portfolio_value > 0:
            daily_loss_pct = abs(min(0, self.daily_pnl)) / portfolio_value * 100
        else:
            daily_loss_pct = 0

        # Emergency stop on severe drawdown
        if drawdown >= self.max_drawdown_pct * 1.5:
            self.status = RiskStatus.EMERGENCY_STOP
            trading_logger.risk_warning(
                "EMERGENCY_STOP",
                drawdown,
                self.max_drawdown_pct * 1.5,
                "All trading halted"
            )
            return

        # Halt on max drawdown
        if drawdown >= self.max_drawdown_pct:
            self.status = RiskStatus.HALTED
            trading_logger.risk_warning(
                "MAX_DRAWDOWN",
                drawdown,
                self.max_drawdown_pct,
                "Trading halted"
            )
            return

        # Halt on daily loss limit
        if daily_loss_pct >= self.max_daily_loss_pct:
            self.status = RiskStatus.HALTED
            trading_logger.risk_warning(
                "DAILY_LOSS_LIMIT",
                daily_loss_pct,
                self.max_daily_loss_pct,
                "Trading halted for today"
            )
            return

        # Halt on consecutive losses
        if self.consecutive_losses >= self.max_consecutive_losses:
            self.status = RiskStatus.HALTED
            trading_logger.risk_warning(
                "CONSECUTIVE_LOSSES",
                self.consecutive_losses,
                self.max_consecutive_losses,
                "Trading halted - review strategy"
            )
            return

        # Caution status
        if drawdown >= self.max_drawdown_pct * 0.7 or daily_loss_pct >= self.max_daily_loss_pct * 0.7:
            self.status = RiskStatus.CAUTION
        else:
            self.status = RiskStatus.NORMAL

    def _check_daily_reset(self) -> None:
        """Reset daily counters if new day."""
        today = date.today()
        if today > self.last_reset_date:
            logger.info("New trading day - resetting daily counters")
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset_date = today

            # Don't auto-recover from HALTED, only from daily limits
            if self.status == RiskStatus.HALTED:
                # Check if we can resume
                if self.current_drawdown < self.max_drawdown_pct:
                    self.status = RiskStatus.NORMAL
                    logger.info("Trading resumed after daily reset")

    def _calculate_trade_stats(self) -> Dict[str, float]:
        """Calculate historical trade statistics."""
        if len(self.trade_history) < 10:
            return {}

        wins = [t for t in self.trade_history if t.pnl > 0]
        losses = [t for t in self.trade_history if t.pnl < 0]

        if not wins or not losses:
            return {}

        win_rate = len(wins) / len(self.trade_history)
        avg_win = sum(t.pnl for t in wins) / len(wins)
        avg_loss = abs(sum(t.pnl for t in losses) / len(losses))

        return {
            'win_rate': win_rate,
            'avg_win_loss_ratio': avg_win / avg_loss if avg_loss > 0 else 1.0
        }

    def _estimate_portfolio_value(self) -> float:
        """Estimate current portfolio value (for internal checks)."""
        # This should ideally get the real value from exchange
        # For now, use peak minus drawdown estimate
        return self.peak_portfolio_value * (1 - self.current_drawdown / 100)

    def get_risk_summary(self) -> Dict[str, Any]:
        """Get current risk status summary."""
        return {
            'status': self.status.value,
            'open_positions': len(self.open_positions),
            'daily_pnl': round(self.daily_pnl, 2),
            'daily_trades': self.daily_trades,
            'current_drawdown_pct': round(self.current_drawdown, 2),
            'consecutive_losses': self.consecutive_losses,
            'peak_value': round(self.peak_portfolio_value, 2),
        }

    def reset_status(self) -> None:
        """Manually reset risk status to normal (use with caution)."""
        logger.warning("Manual risk status reset")
        self.status = RiskStatus.NORMAL
        self.consecutive_losses = 0
