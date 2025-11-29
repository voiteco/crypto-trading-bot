"""
Backtesting Engine

Simulates trading strategy performance on historical data.
Provides performance metrics and analysis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from src.strategies.base import StrategyBase, Signal, SignalType
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestTrade:
    """Record of a backtested trade."""
    entry_time: datetime
    exit_time: Optional[datetime]
    symbol: str
    side: str
    entry_price: float
    exit_price: Optional[float]
    quantity: float
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    """
    Results from a backtest run.

    Contains performance metrics and trade history.
    """
    # Basic info
    symbol: str
    strategy: str
    timeframe: str
    start_date: datetime
    end_date: datetime

    # Capital
    initial_capital: float
    final_capital: float

    # Performance
    total_return_pct: float = 0.0
    annual_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_duration_days: int = 0

    # Trade statistics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    largest_win_pct: float = 0.0
    largest_loss_pct: float = 0.0
    avg_trade_duration_hours: float = 0.0

    # Trade history
    trades: List[BacktestTrade] = field(default_factory=list)

    # Equity curve
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> str:
        """Generate a text summary of results."""
        return f"""
╔══════════════════════════════════════════════════════════════╗
║                    BACKTEST RESULTS                          ║
╠══════════════════════════════════════════════════════════════╣
║ Strategy: {self.strategy:<49} ║
║ Symbol: {self.symbol:<51} ║
║ Timeframe: {self.timeframe:<48} ║
║ Period: {str(self.start_date.date())} to {str(self.end_date.date()):<33} ║
╠══════════════════════════════════════════════════════════════╣
║ PERFORMANCE                                                  ║
╠──────────────────────────────────────────────────────────────╣
║ Initial Capital:     ${self.initial_capital:>12,.2f}                       ║
║ Final Capital:       ${self.final_capital:>12,.2f}                       ║
║ Total Return:        {self.total_return_pct:>12.2f}%                       ║
║ Annual Return:       {self.annual_return_pct:>12.2f}%                       ║
║ Sharpe Ratio:        {self.sharpe_ratio:>12.2f}                         ║
║ Max Drawdown:        {self.max_drawdown_pct:>12.2f}%                       ║
╠──────────────────────────────────────────────────────────────╣
║ TRADE STATISTICS                                             ║
╠──────────────────────────────────────────────────────────────╣
║ Total Trades:        {self.total_trades:>12}                         ║
║ Win Rate:            {self.win_rate:>12.1f}%                       ║
║ Profit Factor:       {self.profit_factor:>12.2f}                         ║
║ Avg Win:             {self.avg_win_pct:>12.2f}%                       ║
║ Avg Loss:            {self.avg_loss_pct:>12.2f}%                       ║
║ Largest Win:         {self.largest_win_pct:>12.2f}%                       ║
║ Largest Loss:        {self.largest_loss_pct:>12.2f}%                       ║
╚══════════════════════════════════════════════════════════════╝
"""


class BacktestEngine:
    """
    Backtest trading strategies on historical data.

    Simulates strategy execution with realistic conditions:
        - Commission/fees
        - Slippage
        - Position sizing
        - Stop loss / take profit

    Example:
        >>> engine = BacktestEngine(initial_capital=10000)
        >>> result = engine.run(
        ...     strategy=ema_strategy,
        ...     data=historical_df,
        ...     symbol='BTCUSDT'
        ... )
        >>> print(result.summary())
    """

    def __init__(
        self,
        initial_capital: float = 10000,
        commission_pct: float = 0.1,
        slippage_pct: float = 0.05,
        position_size_pct: float = 95.0
    ):
        """
        Initialize backtest engine.

        Args:
            initial_capital: Starting capital
            commission_pct: Trading commission (0.1 = 0.1%)
            slippage_pct: Simulated slippage
            position_size_pct: Max position as % of capital
        """
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct / 100
        self.slippage_pct = slippage_pct / 100
        self.position_size_pct = position_size_pct / 100

        # State
        self.capital = initial_capital
        self.position: Optional[BacktestTrade] = None
        self.trades: List[BacktestTrade] = []
        self.equity_curve: List[dict] = []

    def run(
        self,
        strategy: StrategyBase,
        data: pd.DataFrame,
        symbol: str,
        timeframe: str = "1h"
    ) -> BacktestResult:
        """
        Run backtest on historical data.

        Args:
            strategy: Strategy instance
            data: Historical OHLCV DataFrame
            symbol: Trading pair
            timeframe: Data timeframe

        Returns:
            BacktestResult with performance metrics
        """
        logger.info(
            f"Starting backtest: {strategy.name} on {symbol} "
            f"({len(data)} candles)"
        )

        # Reset state
        self.capital = self.initial_capital
        self.position = None
        self.trades = []
        self.equity_curve = []

        # Need minimum data for indicators
        min_periods = 200
        if len(data) < min_periods:
            logger.error(f"Insufficient data: {len(data)} < {min_periods}")
            raise ValueError(f"Need at least {min_periods} candles")

        # Iterate through data
        for i in range(min_periods, len(data)):
            # Get data up to current point
            current_data = data.iloc[:i+1].copy()
            current_bar = data.iloc[i]
            current_price = float(current_bar['close'])
            current_time = current_bar['timestamp']

            # Update equity curve
            equity = self._calculate_equity(current_price)
            self.equity_curve.append({
                'timestamp': current_time,
                'equity': equity,
                'price': current_price
            })

            # Check stops first
            if self.position:
                self._check_stops(current_bar, current_time)

            # Generate signal
            try:
                position_type = 'long' if self.position and self.position.side == 'long' else None
                signal = strategy.generate_signal(current_data, symbol, position_type)
            except Exception as e:
                logger.debug(f"Signal generation error at {i}: {e}")
                continue

            # Execute signal
            self._process_signal(signal, current_bar, current_time)

        # Close any remaining position
        if self.position:
            final_bar = data.iloc[-1]
            self._close_position(
                float(final_bar['close']),
                final_bar['timestamp'],
                'end_of_data'
            )

        # Calculate results
        result = self._calculate_results(strategy, symbol, timeframe, data)

        logger.info(
            f"Backtest complete: {result.total_trades} trades, "
            f"{result.total_return_pct:.2f}% return, "
            f"{result.win_rate:.1f}% win rate"
        )

        return result

    def _process_signal(
        self,
        signal: Signal,
        bar: pd.Series,
        timestamp: datetime
    ) -> None:
        """Process a trading signal."""
        if signal.signal_type == SignalType.HOLD:
            return

        current_price = float(bar['close'])

        # Entry signals
        if signal.signal_type == SignalType.BUY and not self.position:
            self._open_position(
                side='long',
                price=current_price,
                timestamp=timestamp,
                signal=signal
            )

        elif signal.signal_type == SignalType.SELL and not self.position:
            self._open_position(
                side='short',
                price=current_price,
                timestamp=timestamp,
                signal=signal
            )

        # Exit signals
        elif signal.signal_type in [SignalType.CLOSE, SignalType.CLOSE_LONG]:
            if self.position and self.position.side == 'long':
                self._close_position(current_price, timestamp, 'signal')

        elif signal.signal_type == SignalType.CLOSE_SHORT:
            if self.position and self.position.side == 'short':
                self._close_position(current_price, timestamp, 'signal')

        # Reverse signals
        elif signal.signal_type == SignalType.SELL and self.position:
            if self.position.side == 'long':
                self._close_position(current_price, timestamp, 'signal')

        elif signal.signal_type == SignalType.BUY and self.position:
            if self.position.side == 'short':
                self._close_position(current_price, timestamp, 'signal')

    def _open_position(
        self,
        side: str,
        price: float,
        timestamp: datetime,
        signal: Signal
    ) -> None:
        """Open a new position."""
        # Apply slippage
        if side == 'long':
            entry_price = price * (1 + self.slippage_pct)
        else:
            entry_price = price * (1 - self.slippage_pct)

        # Calculate position size
        position_value = self.capital * self.position_size_pct
        commission = position_value * self.commission_pct
        effective_capital = position_value - commission

        quantity = effective_capital / entry_price

        # Create position
        self.position = BacktestTrade(
            entry_time=timestamp,
            exit_time=None,
            symbol=signal.symbol,
            side=side,
            entry_price=entry_price,
            exit_price=None,
            quantity=quantity
        )

        # Store stop/take profit from signal
        if signal.stop_loss:
            self.position._stop_loss = signal.stop_loss
        if signal.take_profit:
            self.position._take_profit = signal.take_profit

        logger.debug(
            f"Opened {side} @ {entry_price:.4f}, qty: {quantity:.6f}"
        )

    def _close_position(
        self,
        price: float,
        timestamp: datetime,
        reason: str
    ) -> None:
        """Close current position."""
        if not self.position:
            return

        # Apply slippage
        if self.position.side == 'long':
            exit_price = price * (1 - self.slippage_pct)
        else:
            exit_price = price * (1 + self.slippage_pct)

        # Calculate P&L
        if self.position.side == 'long':
            pnl = (exit_price - self.position.entry_price) * self.position.quantity
        else:
            pnl = (self.position.entry_price - exit_price) * self.position.quantity

        # Subtract commission
        trade_value = exit_price * self.position.quantity
        commission = trade_value * self.commission_pct
        pnl -= commission

        pnl_pct = (pnl / (self.position.entry_price * self.position.quantity)) * 100

        # Update position
        self.position.exit_time = timestamp
        self.position.exit_price = exit_price
        self.position.pnl = pnl
        self.position.pnl_pct = pnl_pct
        self.position.exit_reason = reason

        # Update capital
        self.capital += pnl

        # Store trade
        self.trades.append(self.position)

        logger.debug(
            f"Closed {self.position.side} @ {exit_price:.4f}, "
            f"PnL: {pnl:.2f} ({pnl_pct:.2f}%), reason: {reason}"
        )

        self.position = None

    def _check_stops(self, bar: pd.Series, timestamp: datetime) -> None:
        """Check stop loss and take profit."""
        if not self.position:
            return

        high = float(bar['high'])
        low = float(bar['low'])

        stop_loss = getattr(self.position, '_stop_loss', None)
        take_profit = getattr(self.position, '_take_profit', None)

        if self.position.side == 'long':
            # Stop loss
            if stop_loss and low <= stop_loss:
                self._close_position(stop_loss, timestamp, 'stop_loss')
                return
            # Take profit
            if take_profit and high >= take_profit:
                self._close_position(take_profit, timestamp, 'take_profit')
                return
        else:
            # Stop loss (short)
            if stop_loss and high >= stop_loss:
                self._close_position(stop_loss, timestamp, 'stop_loss')
                return
            # Take profit (short)
            if take_profit and low <= take_profit:
                self._close_position(take_profit, timestamp, 'take_profit')
                return

    def _calculate_equity(self, current_price: float) -> float:
        """Calculate current equity value."""
        if not self.position:
            return self.capital

        if self.position.side == 'long':
            unrealized = (current_price - self.position.entry_price) * self.position.quantity
        else:
            unrealized = (self.position.entry_price - current_price) * self.position.quantity

        return self.capital + unrealized

    def _calculate_results(
        self,
        strategy: StrategyBase,
        symbol: str,
        timeframe: str,
        data: pd.DataFrame
    ) -> BacktestResult:
        """Calculate backtest performance metrics."""
        # Convert equity curve to DataFrame
        equity_df = pd.DataFrame(self.equity_curve)

        # Basic stats
        total_return_pct = ((self.capital - self.initial_capital) / self.initial_capital) * 100

        # Date range
        start_date = data.iloc[0]['timestamp']
        end_date = data.iloc[-1]['timestamp']
        days = (end_date - start_date).days or 1

        # Annualized return
        years = days / 365
        if years > 0:
            annual_return_pct = ((self.capital / self.initial_capital) ** (1/years) - 1) * 100
        else:
            annual_return_pct = total_return_pct

        # Trade statistics
        total_trades = len(self.trades)
        winning_trades = len([t for t in self.trades if t.pnl > 0])
        losing_trades = len([t for t in self.trades if t.pnl < 0])
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        # Profit factor
        gross_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0

        # Average win/loss
        wins = [t.pnl_pct for t in self.trades if t.pnl > 0]
        losses = [t.pnl_pct for t in self.trades if t.pnl < 0]
        avg_win_pct = np.mean(wins) if wins else 0
        avg_loss_pct = np.mean(losses) if losses else 0
        largest_win_pct = max(wins) if wins else 0
        largest_loss_pct = min(losses) if losses else 0

        # Sharpe ratio
        if len(equity_df) > 1:
            equity_df['returns'] = equity_df['equity'].pct_change()
            mean_return = equity_df['returns'].mean()
            std_return = equity_df['returns'].std()
            sharpe_ratio = (mean_return / std_return * np.sqrt(252)) if std_return > 0 else 0

            # Sortino ratio (downside deviation)
            downside_returns = equity_df['returns'][equity_df['returns'] < 0]
            downside_std = downside_returns.std()
            sortino_ratio = (mean_return / downside_std * np.sqrt(252)) if downside_std > 0 else 0
        else:
            sharpe_ratio = 0
            sortino_ratio = 0

        # Max drawdown
        if len(equity_df) > 0:
            equity_df['peak'] = equity_df['equity'].cummax()
            equity_df['drawdown'] = (equity_df['peak'] - equity_df['equity']) / equity_df['peak'] * 100
            max_drawdown_pct = equity_df['drawdown'].max()

            # Drawdown duration
            in_drawdown = equity_df['drawdown'] > 0
            drawdown_groups = (in_drawdown != in_drawdown.shift()).cumsum()
            if in_drawdown.any():
                drawdown_lengths = equity_df[in_drawdown].groupby(drawdown_groups[in_drawdown]).size()
                max_drawdown_duration = drawdown_lengths.max() if len(drawdown_lengths) > 0 else 0
            else:
                max_drawdown_duration = 0
        else:
            max_drawdown_pct = 0
            max_drawdown_duration = 0

        # Average trade duration
        durations = []
        for t in self.trades:
            if t.exit_time:
                duration = (t.exit_time - t.entry_time).total_seconds() / 3600
                durations.append(duration)
        avg_trade_duration = np.mean(durations) if durations else 0

        return BacktestResult(
            symbol=symbol,
            strategy=strategy.name,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date,
            initial_capital=self.initial_capital,
            final_capital=self.capital,
            total_return_pct=total_return_pct,
            annual_return_pct=annual_return_pct,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown_pct=max_drawdown_pct,
            max_drawdown_duration_days=int(max_drawdown_duration),
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win_pct=avg_win_pct,
            avg_loss_pct=avg_loss_pct,
            largest_win_pct=largest_win_pct,
            largest_loss_pct=largest_loss_pct,
            avg_trade_duration_hours=avg_trade_duration,
            trades=self.trades,
            equity_curve=equity_df
        )
