# 📈 Trading Signal Bot

A production-grade daily trading signal agent for US equities ($SPY, $NVDA, etc.)  
with a hard 20% max-loss guardrail and multi-channel alerts.

---

## Architecture

```
trading_bot/
├── main.py                   ← Entry point & scheduler
├── config/
│   └── settings.py           ← All config via .env
├── data/
│   ├── fetcher.py            ← yfinance + Polygon data layer
│   └── features.py           ← 40+ technical indicators
├── core/
│   ├── signal_engine.py      ← Full pipeline orchestrator
│   ├── regime.py             ← HMM + EMA regime detection
│   └── risk_manager.py       ← Position sizing + circuit breaker
├── models/
│   └── signal_model.py       ← XGBoost + rule-based scoring
├── alerts/
│   └── notifier.py           ← Slack + Telegram alerts
└── backtest/
    └── backtester.py         ← Walk-forward backtester
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run signals immediately
```bash
python main.py now
```

### 4. Run for specific tickers
```bash
python main.py now NVDA SPY AAPL MSFT
```

### 5. Start daily scheduler (runs at 9:45 AM ET Mon-Fri)
```bash
python main.py run
```

---

## Commands

| Command | Description |
|---|---|
| `python main.py run` | Start daily scheduler |
| `python main.py now` | Run signals immediately |
| `python main.py now NVDA SPY` | Run for specific tickers |
| `python main.py backtest` | Backtest watchlist |
| `python main.py train SPY` | Train ML model on ticker |

---

## Signal Pipeline

```
1. Fetch OHLCV + Options + Earnings + News
         ↓
2. Compute 40+ technical features
         ↓
3. Detect market regime (HMM + EMA)
         ↓
4. XGBoost / Rule-based prediction
         ↓
5. Regime confidence adjustment
         ↓
6. ATR-based position sizing
         ↓
7. Multi-rule trade validation
         ↓
8. Final signal + alerts
```

---

## Signal Output (JSON)

```json
{
  "ticker": "NVDA",
  "date": "2025-02-21",
  "signal": "BUY",
  "confidence": 0.78,
  "entry_price": 875.50,
  "stop_loss": 827.30,
  "target_price": 971.90,
  "risk_reward_ratio": 2.0,
  "max_loss_pct": 0.055,
  "position_size_pct": 0.036,
  "regime": "bullish",
  "spy_regime": "bullish",
  "high_risk_flag": false,
  "earnings_flag": false,
  "vix": 16.4,
  "sentiment_score": 0.35,
  "technical_scores": {
    "trend": 8.5,
    "momentum": 7.2,
    "volume": 6.8,
    "volatility": 6.0,
    "key_levels": 7.5,
    "total": 7.32
  },
  "reasoning": "NVDA shows a BUY signal with 78% confidence...",
  "invalidation": "Thesis fails if price closes below $827.30 on volume...",
  "is_actionable": true
}
```

---

## Risk Rules (Hard-Coded, Not Optional)

| Rule | Value |
|---|---|
| Max loss per trade | 20% (hard cap) |
| Stop loss method | ATR × 1.5, capped at 20% |
| Min risk/reward | 2:1 |
| Min confidence | 65% |
| Position size | 2% portfolio risk per trade |
| Max single position | 10% of portfolio |
| Circuit breaker | Halts ALL buys at -20% portfolio drawdown |
| Earnings flag | Position size halved within 5 days of earnings |
| Chase filter | No buy if up >3% on the day |
| Red day filter | No buy if down >5% without volume confirmation |

---

## Alerts Setup

### Slack
1. Create a Slack app at https://api.slack.com/apps
2. Add `chat:write` scope
3. Install to workspace, copy Bot Token
4. Set `SLACK_BOT_TOKEN` and `SLACK_CHANNEL` in `.env`

### Telegram
1. Message @BotFather → /newbot
2. Copy the bot token
3. Get your chat ID from @userinfobot
4. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`

---

## ML Model

The XGBoost model is trained on:
- 40+ technical indicator features
- Forward return labels (BUY if +2% in 5 days, SELL if -1%)
- Time-series split (no lookahead bias)
- Auto-retrains weekly (configurable)

**First run:** Falls back to rule-based scoring until trained.

To train:
```bash
python main.py train SPY
# or train on multiple tickers for more data
```

---

## Extending the Bot

### Add a new data source
Edit `data/fetcher.py` → add method → call in `get_full_snapshot()`

### Add a new feature
Edit `data/features.py` → add computation → add column name to `FEATURE_COLS` in `models/signal_model.py`

### Add a new alert channel (email, Discord, etc.)
Edit `alerts/notifier.py` → add `send_discord()` etc. → call in `send_all()`

### Switch to live trading (Alpaca)
Edit `config/settings.py` → set `dry_run = False`  
Add order execution in `core/signal_engine.py` using `alpaca-trade-api`

---

## Disclaimer

This software is for educational and research purposes only.  
It does not constitute financial advice. Trading involves substantial  
risk of loss. Past performance does not guarantee future results.  
Always consult a licensed financial advisor before trading.
