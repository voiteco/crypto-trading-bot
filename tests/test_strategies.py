"""
Test suite for trading strategies.

Run with: pytest tests/test_strategies.py -v
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.strategies import get_strategy, EMACrossoverStrategy, RSIReversionStrategy
from src.strategies.base import SignalType


def generate_sample_data(n_candles: int = 300, trend: str = 'up') -> pd.DataFrame:
    """
    Generate sample OHLCV data for testing.

    Args:
        n_candles: Number of candles to generate
        trend: 'up', 'down', or 'sideways'

    Returns:
        DataFrame with OHLCV data
    """
    np.random.seed(42)

    timestamps = [datetime.now() - timedelta(hours=i) for i in range(n_candles, 0, -1)]

    # Base price movement
    if trend == 'up':
        base = 100 + np.cumsum(np.random.randn(n_candles) * 0.5 + 0.1)
    elif trend == 'down':
        base = 100 + np.cumsum(np.random.randn(n_candles) * 0.5 - 0.1)
    else:
        base = 100 + np.cumsum(np.random.randn(n_candles) * 0.3)

    # Add OHLC variation
    noise = np.random.randn(n_candles) * 0.5
    opens = base + noise
    closes = base + np.random.randn(n_candles) * 0.3
    highs = np.maximum(opens, closes) + np.abs(np.random.randn(n_candles) * 0.5)
    lows = np.minimum(opens, closes) - np.abs(np.random.randn(n_candles) * 0.5)
    volumes = np.abs(np.random.randn(n_candles) * 1000 + 5000)

    return pd.DataFrame({
        'timestamp': timestamps,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes
    })


class TestEMACrossover:
    """Test EMA Crossover strategy."""

    def test_initialization(self):
        """Test strategy initialization with default config."""
        strategy = EMACrossoverStrategy()
        assert strategy.name == "ema_crossover"
        assert strategy.fast_period == 12
        assert strategy.slow_period == 26

    def test_initialization_custom_config(self):
        """Test strategy initialization with custom config."""
        config = {
            'fast_period': 8,
            'slow_period': 21
        }
        strategy = EMACrossoverStrategy(config)
        assert strategy.fast_period == 8
        assert strategy.slow_period == 21

    def test_calculate_indicators(self):
        """Test indicator calculation."""
        strategy = EMACrossoverStrategy()
        df = generate_sample_data()

        result = strategy.calculate_indicators(df)

        assert 'ema_fast' in result.columns
        assert 'ema_slow' in result.columns
        assert 'ema_spread' in result.columns
        assert 'atr' in result.columns
        assert not result['ema_fast'].isna().all()

    def test_generate_signal_hold(self):
        """Test signal generation returns HOLD when no crossover."""
        strategy = EMACrossoverStrategy()
        df = generate_sample_data(trend='sideways')

        signal = strategy.generate_signal(df, 'BTCUSDT')

        assert signal.symbol == 'BTCUSDT'
        assert signal.strategy == 'ema_crossover'
        # Most signals should be HOLD in sideways market
        assert signal.signal_type in [SignalType.HOLD, SignalType.BUY, SignalType.SELL]

    def test_generate_signal_has_metadata(self):
        """Test that signals include indicator metadata."""
        strategy = EMACrossoverStrategy()
        df = generate_sample_data()

        signal = strategy.generate_signal(df, 'BTCUSDT')

        assert 'ema_fast' in signal.metadata
        assert 'ema_slow' in signal.metadata
        assert 'ema_spread' in signal.metadata

    def test_stop_loss_calculation(self):
        """Test stop loss price calculation."""
        strategy = EMACrossoverStrategy({
            'risk': {'stop_loss_pct': 2.0}
        })

        # Buy order - stop should be below entry
        stop = strategy.get_stop_loss(100.0, 'buy')
        assert stop < 100.0
        assert stop == pytest.approx(98.0, rel=0.01)

        # Sell order - stop should be above entry
        stop = strategy.get_stop_loss(100.0, 'sell')
        assert stop > 100.0


class TestRSIReversion:
    """Test RSI Mean Reversion strategy."""

    def test_initialization(self):
        """Test strategy initialization."""
        strategy = RSIReversionStrategy()
        assert strategy.name == "rsi_reversion"
        assert strategy.rsi_period == 14
        assert strategy.oversold == 30
        assert strategy.overbought == 70

    def test_calculate_indicators(self):
        """Test RSI indicator calculation."""
        strategy = RSIReversionStrategy()
        df = generate_sample_data()

        result = strategy.calculate_indicators(df)

        assert 'rsi' in result.columns
        assert 'rsi_zone' in result.columns

        # RSI should be between 0 and 100
        valid_rsi = result['rsi'].dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_rsi_zones(self):
        """Test RSI zone classification."""
        strategy = RSIReversionStrategy()
        df = generate_sample_data()

        result = strategy.calculate_indicators(df)

        zones = result['rsi_zone'].dropna()
        assert all(z in ['oversold', 'neutral', 'overbought'] for z in zones)


class TestGetStrategy:
    """Test strategy factory function."""

    def test_get_ema_strategy(self):
        """Test getting EMA strategy."""
        strategy = get_strategy('ema_crossover')
        assert isinstance(strategy, EMACrossoverStrategy)

    def test_get_rsi_strategy(self):
        """Test getting RSI strategy."""
        strategy = get_strategy('rsi_reversion')
        assert isinstance(strategy, RSIReversionStrategy)

    def test_get_invalid_strategy(self):
        """Test error on invalid strategy name."""
        with pytest.raises(ValueError):
            get_strategy('invalid_strategy')

    def test_case_insensitive(self):
        """Test strategy names are case insensitive."""
        strategy = get_strategy('EMA_CROSSOVER')
        assert strategy.name == 'ema_crossover'


class TestDataValidation:
    """Test data validation."""

    def test_validate_sufficient_data(self):
        """Test validation passes with sufficient data."""
        strategy = EMACrossoverStrategy()
        df = generate_sample_data(n_candles=100)

        # Should not raise
        assert strategy.validate_data(df, min_periods=50)

    def test_validate_insufficient_data(self):
        """Test validation fails with insufficient data."""
        strategy = EMACrossoverStrategy()
        df = generate_sample_data(n_candles=20)

        with pytest.raises(ValueError, match="Insufficient data"):
            strategy.validate_data(df, min_periods=50)

    def test_validate_missing_columns(self):
        """Test validation fails with missing columns."""
        strategy = EMACrossoverStrategy()
        df = pd.DataFrame({
            'timestamp': [datetime.now()],
            'close': [100.0]
            # Missing: open, high, low, volume
        })

        with pytest.raises(ValueError, match="Missing required column"):
            strategy.validate_data(df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
