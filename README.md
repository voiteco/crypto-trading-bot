# Crypto Trading Bot

A modular, educational cryptocurrency trading bot supporting Binance and Bybit exchanges with configurable strategies, risk management, and backtesting capabilities.

> ⚠️ **DISCLAIMER**: This software is for **educational and paper-trading purposes only**.
> Cryptocurrency trading involves substantial risk of loss. Never trade with money you cannot afford to lose.
> This is NOT financial advice.

## Features

- **Multi-Exchange Support**: Binance and Bybit (spot & margin)
- **Configurable Strategies**: EMA Crossover, RSI Mean Reversion, Bollinger Breakout
- **Risk Management**: Position sizing, stop-loss, take-profit, max drawdown limits
- **Backtesting**: Historical data testing with performance metrics
- **Paper Trading**: Test strategies without real money
- **Flexible Deployment**: Local machine or VPS (Hetzner-ready)

## Project Structure

```
crypto-trading-bot/
├── config/
│   ├── settings.yaml          # Main configuration
│   └── strategies.yaml        # Strategy parameters
├── src/
│   ├── __init__.py
│   ├── exchanges/             # Exchange connectors
│   │   ├── __init__.py
│   │   ├── base.py           # Abstract base class
│   │   ├── binance.py        # Binance implementation
│   │   └── bybit.py          # Bybit implementation
│   ├── strategies/            # Trading strategies
│   │   ├── __init__.py
│   │   ├── base.py           # Strategy interface
│   │   ├── ema_crossover.py  # Trend following
│   │   ├── rsi_reversion.py  # Mean reversion
│   │   └── bollinger_breakout.py
│   ├── risk/                  # Risk management
│   │   ├── __init__.py
│   │   └── manager.py
│   ├── execution/             # Order execution
│   │   ├── __init__.py
│   │   └── executor.py
│   ├── data/                  # Data handling
│   │   ├── __init__.py
│   │   └── fetcher.py
│   ├── backtest/              # Backtesting engine
│   │   ├── __init__.py
│   │   └── engine.py
│   └── utils/                 # Utilities
│       ├── __init__.py
│       └── logger.py
├── tests/                     # Unit tests
├── scripts/                   # Helper scripts
├── requirements.txt
├── .env.example
└── main.py                    # Entry point
```

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repo-url>
cd crypto-trading-bot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit with your API keys (paper trading recommended)
nano .env
```

### 3. Run Backtest First

```bash
# Always backtest before live trading
python main.py --mode backtest --strategy ema_crossover --symbol BTCUSDT
```

### 4. Paper Trading

```bash
# Run in paper trading mode
python main.py --mode paper --strategy ema_crossover --symbol BTCUSDT
```

### 5. Live Trading (Use with extreme caution)

```bash
# Only after extensive backtesting and paper trading
python main.py --mode live --strategy ema_crossover --symbol BTCUSDT
```

## Strategies

### 1. EMA Crossover (Trend Following) - **Recommended Starter**
- **Logic**: Buy when fast EMA crosses above slow EMA, sell on reverse
- **Best for**: Trending markets
- **Complexity**: Low
- **Risk**: Medium (can whipsaw in ranging markets)

### 2. RSI Mean Reversion
- **Logic**: Buy when RSI < 30 (oversold), sell when RSI > 70 (overbought)
- **Best for**: Range-bound markets
- **Complexity**: Low
- **Risk**: High in strong trends

### 3. Bollinger Breakout
- **Logic**: Trade breakouts from Bollinger Bands
- **Best for**: Volatile markets
- **Complexity**: Medium
- **Risk**: Medium-High

## Risk Management

The bot enforces multiple safety layers:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_position_pct` | 5% | Max % of portfolio per trade |
| `max_daily_loss_pct` | 3% | Stop trading if daily loss exceeds |
| `max_drawdown_pct` | 10% | Stop trading if drawdown exceeds |
| `stop_loss_pct` | 2% | Per-trade stop loss |
| `take_profit_pct` | 4% | Per-trade take profit |
| `max_open_positions` | 3 | Maximum concurrent positions |

## Deployment (Hetzner VPS)

```bash
# SSH to your VPS
ssh user@your-vps-ip

# Install dependencies
sudo apt update && sudo apt install python3-pip python3-venv

# Clone and setup
git clone <repo-url>
cd crypto-trading-bot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run with screen/tmux for persistence
screen -S trading-bot
python main.py --mode paper --strategy ema_crossover
# Ctrl+A, D to detach
```

## Pre-Live Trading Checklist

- [ ] Backtested strategy with >1 year of data
- [ ] Paper traded for at least 2 weeks
- [ ] Reviewed all risk parameters
- [ ] Set up monitoring/alerts
- [ ] Using API keys with withdrawal disabled
- [ ] Starting with minimum capital (<1% of portfolio)
- [ ] Have a manual kill switch ready
- [ ] Understand the strategy completely

## License

MIT License - Educational purposes only.

## Contributing

Contributions welcome! Please open an issue first to discuss changes.
