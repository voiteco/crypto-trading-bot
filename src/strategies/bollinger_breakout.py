"""
Bollinger Band Breakout Strategy

Volatility-based strategy using Bollinger Bands.
Can be configured for breakout (momentum) or reversal (fade) trading.

Recommended for: Volatile markets
Complexity: Medium
Risk: Medium-High
"""

from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd

from src.strategies.base import (
    StrategyBase,
    Signal,
    SignalType,
    calculate_bollinger_bands,
    calculate_rsi,
    calculate_atr
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BollingerBreakoutStrategy(StrategyBase):
    """
    Bollinger Band strategy with breakout and reversal modes.

    Breakout Mode (default):
        - BUY: Price breaks above upper band (momentum continuation)
        - SELL: Price breaks below lower band

    Reversal Mode:
        - BUY: Price touches/wicks off lower band (fade the move)
        - SELL: Price touches/wicks off upper band

    Special Features:
        - Squeeze detection: Low volatility periods (bands narrow)
        - Band width for volatility measurement
        - RSI confirmation for reversal trades

    Default Parameters:
        - BB Period: 20
        - BB Std Dev: 2.0
        - Mode: breakout

    Example:
        >>> strategy = BollingerBreakoutStrategy({
        ...     'mode': 'breakout',
        ...     'bb_period': 20,
        ...     'bb_std_dev': 2.0
        ... })
        >>> signal = strategy.generate_signal(df, 'BTCUSDT')
    """

    DEFAULT_CONFIG = {
        'bb_period': 20,
        'bb_std_dev': 2.0,
        'mode': 'breakout',  # 'breakout' or 'reversal'
        'breakout_entry': {
            'require_close_outside': True,
            'min_breakout_pct': 0.5,
            'volume_confirmation': True,
            'volume_multiplier': 1.5,
        },
        'reversal_entry': {
            'require_wick_rejection': True,
            'min_wick_pct': 0.3,
            'rsi_confirmation': True,
            'rsi_oversold': 25,
            'rsi_overbought': 75,
        },
        'exit': {
            'exit_at_middle_band': True,
            'exit_at_opposite_band': False,
            'use_trailing_stop': True,
            'trailing_stop_pct': 1.5,
        },
        'squeeze': {
            'enabled': True,
            'squeeze_threshold': 0.8,
            'trade_squeeze_breakout': True,
        },
        'risk': {
            'stop_loss_pct': 2.5,
            'take_profit_pct': 5.0,
            'risk_reward_ratio': 2.0,
        }
    }

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize Bollinger Breakout strategy.

        Args:
            config: Strategy configuration (merged with defaults)
        """
        merged_config = self._merge_config(self.DEFAULT_CONFIG, config or {})
        super().__init__(merged_config)

        self.bb_period = self.config['bb_period']
        self.bb_std_dev = self.config['bb_std_dev']
        self.mode = self.config['mode']

        logger.info(
            f"Initialized Bollinger {self.mode.title()}: "
            f"period={self.bb_period}, std={self.bb_std_dev}"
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
        return "bollinger_breakout"

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Bollinger Bands and supporting indicators.

        Adds columns:
            - bb_upper: Upper Bollinger Band
            - bb_middle: Middle Band (SMA)
            - bb_lower: Lower Bollinger Band
            - bb_width: Band width (volatility measure)
            - bb_pct: Price position within bands (0-1)
            - squeeze: True if bands are narrowing
            - rsi: RSI for reversal confirmation

        Args:
            df: OHLCV DataFrame

        Returns:
            DataFrame with indicator columns added
        """
        df = df.copy()

        # Bollinger Bands
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = calculate_bollinger_bands(
            df['close'], self.bb_period, self.bb_std_dev
        )

        # Band width (as percentage of middle)
        df['bb_width'] = ((df['bb_upper'] - df['bb_lower']) / df['bb_middle']) * 100

        # Band width percentile (for squeeze detection)
        lookback = 100
        df['bb_width_percentile'] = df['bb_width'].rolling(window=lookback).apply(
            lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min()) if x.max() != x.min() else 0.5
        )

        # Squeeze detection
        squeeze_threshold = self.config['squeeze']['squeeze_threshold']
        df['squeeze'] = df['bb_width_percentile'] < (1 - squeeze_threshold)

        # Price position within bands (0 = lower, 1 = upper)
        df['bb_pct'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

        # Breakout detection
        df['above_upper'] = df['close'] > df['bb_upper']
        df['below_lower'] = df['close'] < df['bb_lower']

        # Wick analysis for reversals
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        df['body'] = abs(df['close'] - df['open'])
        df['candle_range'] = df['high'] - df['low']

        # Wick ratios
        df['upper_wick_ratio'] = df['upper_wick'] / df['candle_range'].replace(0, 1)
        df['lower_wick_ratio'] = df['lower_wick'] / df['candle_range'].replace(0, 1)

        # RSI for confirmation
        df['rsi'] = calculate_rsi(df['close'], 14)

        # ATR
        df['atr'] = calculate_atr(df['high'], df['low'], df['close'])
        df['atr_pct'] = (df['atr'] / df['close']) * 100

        # Volume
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']

        # Store indicators
        self.indicators = {
            'bb_upper': df['bb_upper'],
            'bb_middle': df['bb_middle'],
            'bb_lower': df['bb_lower'],
            'bb_width': df['bb_width'],
        }

        return df

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        current_position: Optional[str] = None
    ) -> Signal:
        """
        Generate trading signal based on Bollinger Bands.

        Args:
            df: OHLCV DataFrame
            symbol: Trading pair
            current_position: Current position ('long', 'short', or None)

        Returns:
            Signal object with trading recommendation
        """
        # Validate data
        min_periods = max(self.bb_period + 50, 100)
        self.validate_data(df, min_periods)

        # Calculate indicators
        df = self.calculate_indicators(df)

        # Get latest values
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        current_price = float(latest['close'])
        bb_upper = float(latest['bb_upper'])
        bb_middle = float(latest['bb_middle'])
        bb_lower = float(latest['bb_lower'])
        bb_width = float(latest['bb_width'])
        bb_pct = float(latest['bb_pct'])
        squeeze = bool(latest['squeeze'])
        rsi = float(latest['rsi'])
        volume_ratio = float(latest['volume_ratio'])
        atr = float(latest['atr'])

        # Build metadata
        metadata = {
            'bb_upper': round(bb_upper, 4),
            'bb_middle': round(bb_middle, 4),
            'bb_lower': round(bb_lower, 4),
            'bb_width': round(bb_width, 2),
            'bb_pct': round(bb_pct, 2),
            'squeeze': squeeze,
            'rsi': round(rsi, 2),
            'volume_ratio': round(volume_ratio, 2),
        }

        # Default: HOLD
        signal_type = SignalType.HOLD
        strength = 0.0

        exit_config = self.config['exit']

        # Route to appropriate mode
        if self.mode == 'breakout':
            signal_type, strength = self._check_breakout_signals(
                latest, prev, current_position, metadata
            )
        else:
            signal_type, strength = self._check_reversal_signals(
                latest, prev, current_position, metadata
            )

        # ==========================================
        # SQUEEZE BREAKOUT (Both modes)
        # ==========================================

        squeeze_config = self.config['squeeze']
        if squeeze_config['enabled'] and squeeze_config['trade_squeeze_breakout']:
            # Was in squeeze, now breaking out
            was_squeeze = bool(prev['squeeze'])
            now_breakout = not squeeze and was_squeeze

            if now_breakout:
                # Direction of breakout
                if current_price > bb_upper:
                    signal_type = SignalType.BUY
                    strength = 0.9  # High strength for squeeze breakout
                    metadata['squeeze_breakout'] = 'bullish'
                    logger.info("BUY signal: Squeeze breakout (bullish)")

                elif current_price < bb_lower:
                    signal_type = SignalType.SELL
                    strength = 0.9
                    metadata['squeeze_breakout'] = 'bearish'
                    logger.info("SELL signal: Squeeze breakout (bearish)")

        # ==========================================
        # EXIT SIGNALS
        # ==========================================

        # Exit at middle band
        if exit_config['exit_at_middle_band']:
            if current_position == 'long':
                # Price crosses down through middle band
                crossed_middle = (
                    current_price <= bb_middle and
                    float(prev['close']) > float(prev['bb_middle'])
                )
                if crossed_middle:
                    signal_type = SignalType.CLOSE_LONG
                    strength = 0.7
                    logger.info("Exit LONG: Price crossed below middle band")

            elif current_position == 'short':
                # Price crosses up through middle band
                crossed_middle = (
                    current_price >= bb_middle and
                    float(prev['close']) < float(prev['bb_middle'])
                )
                if crossed_middle:
                    signal_type = SignalType.CLOSE_SHORT
                    strength = 0.7
                    logger.info("Exit SHORT: Price crossed above middle band")

        # Create and store signal
        signal = self._create_signal(
            signal_type, symbol, current_price, strength, metadata, atr
        )
        self._last_signal = signal

        return signal

    def _check_breakout_signals(
        self,
        latest: pd.Series,
        prev: pd.Series,
        current_position: Optional[str],
        metadata: dict
    ) -> tuple:
        """Check for breakout entry signals."""
        signal_type = SignalType.HOLD
        strength = 0.0

        config = self.config['breakout_entry']

        current_price = float(latest['close'])
        bb_upper = float(latest['bb_upper'])
        bb_lower = float(latest['bb_lower'])
        volume_ratio = float(latest['volume_ratio'])

        # Check volume confirmation
        volume_ok = (
            not config['volume_confirmation'] or
            volume_ratio >= config['volume_multiplier']
        )

        # Bullish breakout
        if config['require_close_outside']:
            broke_upper = current_price > bb_upper
        else:
            broke_upper = float(latest['high']) > bb_upper

        if broke_upper and volume_ok:
            # Calculate breakout strength
            breakout_pct = ((current_price - bb_upper) / bb_upper) * 100
            if breakout_pct >= config['min_breakout_pct']:
                signal_type = SignalType.BUY
                strength = min(0.5 + (breakout_pct * 0.1) + (volume_ratio * 0.1), 1.0)
                metadata['breakout_pct'] = round(breakout_pct, 2)
                logger.info(
                    f"BUY signal: Upper band breakout "
                    f"({breakout_pct:.2f}%, vol: {volume_ratio:.2f}x)"
                )

        # Bearish breakout
        if config['require_close_outside']:
            broke_lower = current_price < bb_lower
        else:
            broke_lower = float(latest['low']) < bb_lower

        if broke_lower and volume_ok:
            breakout_pct = ((bb_lower - current_price) / bb_lower) * 100
            if breakout_pct >= config['min_breakout_pct']:
                if current_position == 'long':
                    signal_type = SignalType.CLOSE_LONG
                else:
                    signal_type = SignalType.SELL
                strength = min(0.5 + (breakout_pct * 0.1) + (volume_ratio * 0.1), 1.0)
                metadata['breakout_pct'] = round(breakout_pct, 2)
                logger.info(
                    f"SELL signal: Lower band breakout "
                    f"({breakout_pct:.2f}%, vol: {volume_ratio:.2f}x)"
                )

        return signal_type, strength

    def _check_reversal_signals(
        self,
        latest: pd.Series,
        prev: pd.Series,
        current_position: Optional[str],
        metadata: dict
    ) -> tuple:
        """Check for reversal (fade) signals."""
        signal_type = SignalType.HOLD
        strength = 0.0

        config = self.config['reversal_entry']

        current_price = float(latest['close'])
        bb_upper = float(latest['bb_upper'])
        bb_lower = float(latest['bb_lower'])
        rsi = float(latest['rsi'])
        lower_wick_ratio = float(latest['lower_wick_ratio'])
        upper_wick_ratio = float(latest['upper_wick_ratio'])

        # RSI confirmation
        rsi_oversold_ok = not config['rsi_confirmation'] or rsi < config['rsi_oversold']
        rsi_overbought_ok = not config['rsi_confirmation'] or rsi > config['rsi_overbought']

        # Wick rejection check
        min_wick = config['min_wick_pct']

        # Bullish reversal at lower band
        touched_lower = float(latest['low']) <= bb_lower
        wick_rejection_bullish = lower_wick_ratio >= min_wick if config['require_wick_rejection'] else True
        bullish_close = current_price > float(latest['open'])  # Green candle

        if touched_lower and wick_rejection_bullish and rsi_oversold_ok and bullish_close:
            signal_type = SignalType.BUY
            strength = min(0.6 + (lower_wick_ratio * 0.2), 1.0)
            metadata['wick_rejection'] = 'lower'
            logger.info(
                f"BUY signal: Lower band reversal "
                f"(wick: {lower_wick_ratio:.2f}, RSI: {rsi:.1f})"
            )

        # Bearish reversal at upper band
        touched_upper = float(latest['high']) >= bb_upper
        wick_rejection_bearish = upper_wick_ratio >= min_wick if config['require_wick_rejection'] else True
        bearish_close = current_price < float(latest['open'])  # Red candle

        if touched_upper and wick_rejection_bearish and rsi_overbought_ok and bearish_close:
            if current_position == 'long':
                signal_type = SignalType.CLOSE_LONG
            else:
                signal_type = SignalType.SELL
            strength = min(0.6 + (upper_wick_ratio * 0.2), 1.0)
            metadata['wick_rejection'] = 'upper'
            logger.info(
                f"SELL signal: Upper band reversal "
                f"(wick: {upper_wick_ratio:.2f}, RSI: {rsi:.1f})"
            )

        return signal_type, strength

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
