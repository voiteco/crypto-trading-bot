"""
EMA Crossover Strategy

Trend-following strategy based on Exponential Moving Average crossovers.
Generates BUY signals when fast EMA crosses above slow EMA, and SELL
signals on the reverse.

Recommended for: Trending markets
Complexity: Low
Risk: Medium (can whipsaw in ranging markets)
"""

from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd

from src.strategies.base import (
    StrategyBase,
    Signal,
    SignalType,
    calculate_ema,
    calculate_atr,
    calculate_rsi
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class EMACrossoverStrategy(StrategyBase):
    """
    EMA Crossover trend-following strategy.

    Entry Rules:
        - BUY: Fast EMA crosses above Slow EMA
        - SELL: Fast EMA crosses below Slow EMA

    Optional Filters:
        - Trend confirmation on higher timeframe
        - Minimum EMA spread requirement
        - Volume confirmation
        - RSI filter to avoid overbought/oversold entries

    Default Parameters:
        - Fast EMA: 12 periods
        - Slow EMA: 26 periods
        - Signal EMA: 9 periods (for MACD-like confirmation)

    Example:
        >>> strategy = EMACrossoverStrategy({
        ...     'fast_period': 12,
        ...     'slow_period': 26,
        ...     'risk': {'stop_loss_pct': 2.0, 'take_profit_pct': 4.0}
        ... })
        >>> signal = strategy.generate_signal(df, 'BTCUSDT')
        >>> if signal.signal_type == SignalType.BUY:
        ...     print(f"Buy at {signal.price}")
    """

    # Default configuration
    DEFAULT_CONFIG = {
        'fast_period': 12,
        'slow_period': 26,
        'signal_period': 9,
        'entry': {
            'require_trend_confirmation': False,
            'min_ema_spread_pct': 0.1,
            'volume_confirmation': False,
            'volume_multiplier': 1.5,
        },
        'exit': {
            'exit_on_reverse_cross': True,
            'use_trailing_stop': False,
            'trailing_stop_pct': 2.0,
        },
        'filters': {
            'min_atr_pct': 0.5,
            'max_atr_pct': 5.0,
            'rsi_filter_enabled': False,
            'rsi_oversold': 30,
            'rsi_overbought': 70,
        },
        'risk': {
            'stop_loss_pct': 2.0,
            'take_profit_pct': 4.0,
            'risk_reward_ratio': 2.0,
        }
    }

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize EMA Crossover strategy.

        Args:
            config: Strategy configuration (merged with defaults)
        """
        # Merge with defaults
        merged_config = self._merge_config(self.DEFAULT_CONFIG, config or {})
        super().__init__(merged_config)

        # Extract parameters
        self.fast_period = self.config['fast_period']
        self.slow_period = self.config['slow_period']
        self.signal_period = self.config['signal_period']

        logger.info(
            f"Initialized EMA Crossover: "
            f"fast={self.fast_period}, slow={self.slow_period}"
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
        return "ema_crossover"

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate EMA indicators.

        Adds columns:
            - ema_fast: Fast EMA
            - ema_slow: Slow EMA
            - ema_signal: Signal line
            - ema_spread: Spread between fast and slow EMA
            - atr: Average True Range
            - rsi: Relative Strength Index (if filter enabled)

        Args:
            df: OHLCV DataFrame

        Returns:
            DataFrame with indicator columns added
        """
        df = df.copy()

        # Calculate EMAs
        df['ema_fast'] = calculate_ema(df['close'], self.fast_period)
        df['ema_slow'] = calculate_ema(df['close'], self.slow_period)
        df['ema_signal'] = calculate_ema(df['close'], self.signal_period)

        # EMA spread (as percentage)
        df['ema_spread'] = ((df['ema_fast'] - df['ema_slow']) / df['ema_slow']) * 100

        # Crossover detection
        df['ema_cross'] = 0
        df.loc[(df['ema_fast'] > df['ema_slow']) &
               (df['ema_fast'].shift(1) <= df['ema_slow'].shift(1)), 'ema_cross'] = 1  # Bullish
        df.loc[(df['ema_fast'] < df['ema_slow']) &
               (df['ema_fast'].shift(1) >= df['ema_slow'].shift(1)), 'ema_cross'] = -1  # Bearish

        # ATR for volatility
        df['atr'] = calculate_atr(df['high'], df['low'], df['close'])
        df['atr_pct'] = (df['atr'] / df['close']) * 100

        # Volume moving average
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']

        # RSI (if filter enabled)
        if self.config['filters']['rsi_filter_enabled']:
            df['rsi'] = calculate_rsi(df['close'], 14)

        # Store indicators
        self.indicators = {
            'ema_fast': df['ema_fast'],
            'ema_slow': df['ema_slow'],
            'ema_spread': df['ema_spread'],
            'atr': df['atr'],
        }

        return df

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        current_position: Optional[str] = None
    ) -> Signal:
        """
        Generate trading signal based on EMA crossover.

        Args:
            df: OHLCV DataFrame with at least slow_period + 10 candles
            symbol: Trading pair
            current_position: Current position ('long', 'short', or None)

        Returns:
            Signal object with trading recommendation
        """
        # Validate data
        min_periods = self.slow_period + 10
        self.validate_data(df, min_periods)

        # Calculate indicators
        df = self.calculate_indicators(df)

        # Get latest values
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        current_price = float(latest['close'])
        ema_fast = float(latest['ema_fast'])
        ema_slow = float(latest['ema_slow'])
        ema_cross = int(latest['ema_cross'])
        ema_spread = float(latest['ema_spread'])
        atr = float(latest['atr'])
        atr_pct = float(latest['atr_pct'])
        volume_ratio = float(latest['volume_ratio'])

        # Build metadata
        metadata = {
            'ema_fast': round(ema_fast, 4),
            'ema_slow': round(ema_slow, 4),
            'ema_spread': round(ema_spread, 4),
            'atr': round(atr, 4),
            'atr_pct': round(atr_pct, 4),
            'volume_ratio': round(volume_ratio, 2),
        }

        # Default: HOLD
        signal_type = SignalType.HOLD
        strength = 0.0

        # Check filters
        filters = self.config['filters']
        entry_config = self.config['entry']
        exit_config = self.config['exit']

        # Volatility filter
        if atr_pct < filters['min_atr_pct']:
            logger.debug(f"ATR too low ({atr_pct:.2f}% < {filters['min_atr_pct']}%)")
            return self._create_signal(
                signal_type, symbol, current_price, strength, metadata
            )

        if atr_pct > filters['max_atr_pct']:
            logger.debug(f"ATR too high ({atr_pct:.2f}% > {filters['max_atr_pct']}%)")
            return self._create_signal(
                signal_type, symbol, current_price, strength, metadata
            )

        # RSI filter
        if filters['rsi_filter_enabled'] and 'rsi' in latest:
            rsi = float(latest['rsi'])
            metadata['rsi'] = round(rsi, 2)

        # ==========================================
        # ENTRY SIGNALS
        # ==========================================

        # Bullish crossover - BUY signal
        if ema_cross == 1:
            # Check minimum spread
            if abs(ema_spread) >= entry_config['min_ema_spread_pct']:
                # Check volume confirmation
                volume_ok = (
                    not entry_config['volume_confirmation'] or
                    volume_ratio >= entry_config['volume_multiplier']
                )

                # Check RSI filter (not overbought for buy)
                rsi_ok = True
                if filters['rsi_filter_enabled'] and 'rsi' in metadata:
                    rsi_ok = metadata['rsi'] < filters['rsi_overbought']

                if volume_ok and rsi_ok:
                    signal_type = SignalType.BUY
                    # Strength based on spread and volume
                    strength = min(0.5 + (abs(ema_spread) * 0.1) + (volume_ratio * 0.1), 1.0)
                    logger.info(
                        f"BUY signal: EMA bullish cross | "
                        f"Spread: {ema_spread:.2f}% | Volume: {volume_ratio:.2f}x"
                    )

        # Bearish crossover - SELL signal (or close long)
        elif ema_cross == -1:
            if abs(ema_spread) >= entry_config['min_ema_spread_pct']:
                volume_ok = (
                    not entry_config['volume_confirmation'] or
                    volume_ratio >= entry_config['volume_multiplier']
                )

                rsi_ok = True
                if filters['rsi_filter_enabled'] and 'rsi' in metadata:
                    rsi_ok = metadata['rsi'] > filters['rsi_oversold']

                if volume_ok and rsi_ok:
                    # If we're long, this is an exit signal
                    if current_position == 'long' and exit_config['exit_on_reverse_cross']:
                        signal_type = SignalType.CLOSE_LONG
                    else:
                        signal_type = SignalType.SELL

                    strength = min(0.5 + (abs(ema_spread) * 0.1) + (volume_ratio * 0.1), 1.0)
                    logger.info(
                        f"SELL signal: EMA bearish cross | "
                        f"Spread: {ema_spread:.2f}% | Volume: {volume_ratio:.2f}x"
                    )

        # ==========================================
        # EXIT SIGNALS (for existing positions)
        # ==========================================

        # Exit long on reverse cross
        if current_position == 'long' and exit_config['exit_on_reverse_cross']:
            if ema_fast < ema_slow and prev['ema_fast'] >= prev['ema_slow']:
                signal_type = SignalType.CLOSE_LONG
                strength = 0.7
                logger.info("Exit LONG: Reverse EMA cross")

        # Exit short on reverse cross
        elif current_position == 'short' and exit_config['exit_on_reverse_cross']:
            if ema_fast > ema_slow and prev['ema_fast'] <= prev['ema_slow']:
                signal_type = SignalType.CLOSE_SHORT
                strength = 0.7
                logger.info("Exit SHORT: Reverse EMA cross")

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
