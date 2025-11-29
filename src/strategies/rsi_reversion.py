"""
RSI Mean Reversion Strategy

Mean reversion strategy using Relative Strength Index (RSI).
Buys when RSI indicates oversold conditions and sells when
RSI indicates overbought conditions.

Recommended for: Range-bound/sideways markets
Complexity: Low
Risk: High in strong trends (can catch falling knives)
"""

from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd

from src.strategies.base import (
    StrategyBase,
    Signal,
    SignalType,
    calculate_rsi,
    calculate_ema,
    calculate_atr
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RSIReversionStrategy(StrategyBase):
    """
    RSI Mean Reversion strategy.

    Entry Rules:
        - BUY: RSI < oversold_level (default 30)
        - SELL: RSI > overbought_level (default 70)

    Optional Filters:
        - Trend filter (only trade with overall trend)
        - Price/RSI divergence confirmation
        - Wait for RSI to turn before entry

    Default Parameters:
        - RSI Period: 14
        - Oversold Level: 30
        - Overbought Level: 70
        - Neutral Level: 50

    WARNING: This strategy can suffer significant losses in strong
    trending markets. Use trend filters or combine with other indicators.

    Example:
        >>> strategy = RSIReversionStrategy({
        ...     'rsi_period': 14,
        ...     'oversold_level': 30,
        ...     'overbought_level': 70
        ... })
        >>> signal = strategy.generate_signal(df, 'BTCUSDT')
    """

    DEFAULT_CONFIG = {
        'rsi_period': 14,
        'oversold_level': 30,
        'overbought_level': 70,
        'entry': {
            'require_divergence': False,
            'confirmation_candles': 1,
            'entry_rsi_threshold': 35,  # Enter when RSI bounces to this
        },
        'exit': {
            'exit_at_neutral': True,
            'neutral_level': 50,
            'exit_on_opposite_signal': True,
        },
        'filters': {
            'trend_filter_enabled': True,
            'trend_ema_period': 200,
            'avoid_strong_trends': True,
            'max_trend_deviation_pct': 5.0,
        },
        'risk': {
            'stop_loss_pct': 3.0,
            'take_profit_pct': 3.0,
            'risk_reward_ratio': 1.0,
        }
    }

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize RSI Mean Reversion strategy.

        Args:
            config: Strategy configuration (merged with defaults)
        """
        merged_config = self._merge_config(self.DEFAULT_CONFIG, config or {})
        super().__init__(merged_config)

        self.rsi_period = self.config['rsi_period']
        self.oversold = self.config['oversold_level']
        self.overbought = self.config['overbought_level']

        logger.info(
            f"Initialized RSI Reversion: "
            f"period={self.rsi_period}, OS={self.oversold}, OB={self.overbought}"
        )

    def _merge_config(self, default: dict, override: dict) -> dict:
        """Deep merge configuration dictionaries."""
        result = default.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_config(result[key], value)
            else:
                result[key] = value
        return result

    @property
    def name(self) -> str:
        return "rsi_reversion"

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate RSI and supporting indicators.

        Adds columns:
            - rsi: Relative Strength Index
            - rsi_ma: RSI moving average (for smoothing)
            - trend_ema: Long-term EMA for trend filter
            - trend_deviation: % deviation from trend EMA
            - atr: Average True Range

        Args:
            df: OHLCV DataFrame

        Returns:
            DataFrame with indicator columns added
        """
        df = df.copy()

        # RSI
        df['rsi'] = calculate_rsi(df['close'], self.rsi_period)

        # RSI moving average for smoothing
        df['rsi_ma'] = df['rsi'].rolling(window=3).mean()

        # RSI previous values for divergence/confirmation
        df['rsi_prev'] = df['rsi'].shift(1)
        df['rsi_prev2'] = df['rsi'].shift(2)

        # Trend EMA
        trend_period = self.config['filters']['trend_ema_period']
        df['trend_ema'] = calculate_ema(df['close'], trend_period)

        # Deviation from trend
        df['trend_deviation'] = ((df['close'] - df['trend_ema']) / df['trend_ema']) * 100

        # ATR
        df['atr'] = calculate_atr(df['high'], df['low'], df['close'])
        df['atr_pct'] = (df['atr'] / df['close']) * 100

        # RSI zones
        df['rsi_zone'] = 'neutral'
        df.loc[df['rsi'] < self.oversold, 'rsi_zone'] = 'oversold'
        df.loc[df['rsi'] > self.overbought, 'rsi_zone'] = 'overbought'

        # Store indicators
        self.indicators = {
            'rsi': df['rsi'],
            'trend_ema': df['trend_ema'],
            'trend_deviation': df['trend_deviation'],
        }

        return df

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        current_position: Optional[str] = None
    ) -> Signal:
        """
        Generate trading signal based on RSI levels.

        Args:
            df: OHLCV DataFrame
            symbol: Trading pair
            current_position: Current position ('long', 'short', or None)

        Returns:
            Signal object with trading recommendation
        """
        # Validate data
        trend_period = self.config['filters']['trend_ema_period']
        min_periods = max(self.rsi_period + 10, trend_period + 10)
        self.validate_data(df, min_periods)

        # Calculate indicators
        df = self.calculate_indicators(df)

        # Get latest values
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        current_price = float(latest['close'])
        rsi = float(latest['rsi'])
        rsi_prev = float(latest['rsi_prev'])
        rsi_zone = str(latest['rsi_zone'])
        trend_ema = float(latest['trend_ema'])
        trend_deviation = float(latest['trend_deviation'])
        atr = float(latest['atr'])

        # Build metadata
        metadata = {
            'rsi': round(rsi, 2),
            'rsi_prev': round(rsi_prev, 2),
            'rsi_zone': rsi_zone,
            'trend_ema': round(trend_ema, 4),
            'trend_deviation': round(trend_deviation, 2),
            'atr_pct': round(float(latest['atr_pct']), 2),
        }

        # Default: HOLD
        signal_type = SignalType.HOLD
        strength = 0.0

        filters = self.config['filters']
        entry_config = self.config['entry']
        exit_config = self.config['exit']

        # ==========================================
        # FILTER CHECKS
        # ==========================================

        # Trend filter - avoid trading against strong trends
        trend_ok = True
        if filters['trend_filter_enabled'] and filters['avoid_strong_trends']:
            max_deviation = filters['max_trend_deviation_pct']
            if abs(trend_deviation) > max_deviation:
                logger.debug(
                    f"Strong trend detected: {trend_deviation:.2f}% from EMA"
                )
                trend_ok = False

        # Determine trend direction
        in_uptrend = current_price > trend_ema
        in_downtrend = current_price < trend_ema

        # ==========================================
        # ENTRY SIGNALS
        # ==========================================

        # Oversold - potential BUY
        if rsi_zone == 'oversold':
            # Check for RSI turning up (confirmation)
            rsi_turning_up = rsi > rsi_prev

            # Trend filter: only buy in uptrend or near EMA
            trend_allows_long = not filters['trend_filter_enabled'] or in_uptrend or trend_ok

            if rsi_turning_up and trend_allows_long:
                signal_type = SignalType.BUY
                # Strength based on how oversold and confirmation
                oversold_strength = (self.oversold - rsi) / self.oversold
                strength = min(0.5 + oversold_strength, 1.0)

                logger.info(
                    f"BUY signal: RSI oversold ({rsi:.1f}) and turning up"
                )

            elif not trend_allows_long:
                logger.debug(
                    f"Skipping oversold buy - downtrend (dev: {trend_deviation:.1f}%)"
                )

        # Overbought - potential SELL (or exit long)
        elif rsi_zone == 'overbought':
            # Check for RSI turning down
            rsi_turning_down = rsi < rsi_prev

            # Trend filter: only sell in downtrend or near EMA
            trend_allows_short = not filters['trend_filter_enabled'] or in_downtrend or trend_ok

            if rsi_turning_down and trend_allows_short:
                # If we're long, this is an exit
                if current_position == 'long':
                    signal_type = SignalType.CLOSE_LONG
                else:
                    signal_type = SignalType.SELL

                overbought_strength = (rsi - self.overbought) / (100 - self.overbought)
                strength = min(0.5 + overbought_strength, 1.0)

                logger.info(
                    f"SELL signal: RSI overbought ({rsi:.1f}) and turning down"
                )

        # ==========================================
        # EXIT SIGNALS (for existing positions)
        # ==========================================

        # Exit long when RSI reaches neutral
        if current_position == 'long' and exit_config['exit_at_neutral']:
            neutral = exit_config['neutral_level']
            if rsi >= neutral and rsi_prev < neutral:
                signal_type = SignalType.CLOSE_LONG
                strength = 0.6
                logger.info(f"Exit LONG: RSI reached neutral ({rsi:.1f})")

        # Exit long on overbought
        if current_position == 'long' and exit_config['exit_on_opposite_signal']:
            if rsi >= self.overbought:
                signal_type = SignalType.CLOSE_LONG
                strength = 0.8
                logger.info(f"Exit LONG: RSI overbought ({rsi:.1f})")

        # Exit short when RSI reaches neutral
        if current_position == 'short' and exit_config['exit_at_neutral']:
            neutral = exit_config['neutral_level']
            if rsi <= neutral and rsi_prev > neutral:
                signal_type = SignalType.CLOSE_SHORT
                strength = 0.6
                logger.info(f"Exit SHORT: RSI reached neutral ({rsi:.1f})")

        # Exit short on oversold
        if current_position == 'short' and exit_config['exit_on_opposite_signal']:
            if rsi <= self.oversold:
                signal_type = SignalType.CLOSE_SHORT
                strength = 0.8
                logger.info(f"Exit SHORT: RSI oversold ({rsi:.1f})")

        # Create and store signal
        signal = self._create_signal(
            signal_type, symbol, current_price, strength, metadata, atr
        )
        self._last_signal = signal

        return signal

    def _create_signal(
        self,
        signal_type: SignalType,
        symbol: str,
        price: float,
        strength: float,
        metadata: dict,
        atr: float = None
    ) -> Signal:
        """Create a Signal object with calculated stop loss and take profit."""
        stop_loss = None
        take_profit = None

        if signal_type == SignalType.BUY:
            stop_loss = self.get_stop_loss(price, 'buy', atr)
            take_profit = self.get_take_profit(price, 'buy', stop_loss)

        elif signal_type == SignalType.SELL:
            stop_loss = self.get_stop_loss(price, 'sell', atr)
            take_profit = self.get_take_profit(price, 'sell', stop_loss)

        return Signal(
            signal_type=signal_type,
            symbol=symbol,
            strategy=self.name,
            strength=strength,
            price=price,
            timestamp=datetime.now(),
            stop_loss=stop_loss,
            take_profit=take_profit,
            metadata=metadata
        )
