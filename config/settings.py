"""
config/settings.py
Central configuration — loads from .env and provides typed constants.
"""
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List

load_dotenv()


class RiskConfig(BaseModel):
    max_loss_pct: float = float(os.getenv("MAX_LOSS_PCT", 0.20))
    portfolio_risk_per_trade: float = float(os.getenv("PORTFOLIO_RISK_PER_TRADE", 0.02))
    min_confidence: float = float(os.getenv("MIN_CONFIDENCE", 0.65))
    min_risk_reward: float = float(os.getenv("MIN_RISK_REWARD", 2.0))
    max_portfolio_drawdown: float = float(os.getenv("MAX_PORTFOLIO_DRAWDOWN", 0.20))
    atr_stop_multiplier: float = 1.5
    atr_target_multiplier: float = 3.0
    max_chase_pct: float = 0.03        # Don't buy >3% above breakout
    avoid_red_day_pct: float = 0.05    # Avoid buy if down >5% without volume


class TechnicalConfig(BaseModel):
    ema_short: int = 9
    ema_mid: int = 21
    ema_long: int = 50
    ema_trend: int = 200
    rsi_period: int = 14
    rsi_oversold: int = 30
    rsi_overbought: int = 70
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    adx_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    volume_avg_period: int = 20
    volume_confirm_ratio: float = 1.2
    lookback_days: int = 200


class ModelConfig(BaseModel):
    model_path: str = os.getenv("MODEL_PATH", "models/saved/xgb_model.json")
    retrain_weekly: bool = os.getenv("RETRAIN_WEEKLY", "true").lower() == "true"
    train_test_split: float = 0.8
    min_train_samples: int = 500
    feature_importance_threshold: float = 0.01


class APIConfig(BaseModel):
    alpaca_key: str = os.getenv("ALPACA_API_KEY", "")
    alpaca_secret: str = os.getenv("ALPACA_SECRET_KEY", "")
    alpaca_url: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    polygon_key: str = os.getenv("POLYGON_API_KEY", "")


class AlertConfig(BaseModel):
    slack_token: str = os.getenv("SLACK_BOT_TOKEN", "")
    slack_channel: str = os.getenv("SLACK_CHANNEL", "#trading-signals")
    telegram_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")


class AppConfig(BaseModel):
    watchlist: List[str] = os.getenv("WATCHLIST", "SPY,NVDA,AAPL,MSFT").split(",")
    signal_time: str = os.getenv("SIGNAL_TIME", "09:45")
    timezone: str = os.getenv("TIMEZONE", "America/New_York")
    db_url: str = os.getenv("DB_URL", "sqlite:///trading_bot.db")
    log_level: str = "INFO"
    dry_run: bool = True   # Set False for live execution


class OptionsConfig(BaseModel):
    """Configuration for options strategy selection and sizing."""
    # Contract selection
    target_delta: float = float(os.getenv("OPT_TARGET_DELTA", 0.45))
    target_dte_min: int = int(os.getenv("OPT_DTE_MIN", 21))
    target_dte_max: int = int(os.getenv("OPT_DTE_MAX", 45))

    # Liquidity filters
    max_bid_ask_spread_pct: float = float(os.getenv("OPT_MAX_SPREAD_PCT", 0.10))
    min_volume: int = int(os.getenv("OPT_MIN_VOLUME", 10))
    min_open_interest: int = int(os.getenv("OPT_MIN_OI", 100))

    # IV regime thresholds (IV rank 0-100)
    iv_low_threshold: float = float(os.getenv("OPT_IV_LOW", 30.0))
    iv_high_threshold: float = float(os.getenv("OPT_IV_HIGH", 60.0))

    # Position sizing — premium risk per trade
    risk_pct_per_trade: float = float(os.getenv("OPT_RISK_PCT", 0.01))   # 1% of portfolio

    # Exit levels for long options
    long_stop_pct: float = 0.50    # Stop if option loses 50% of premium
    long_target_pct: float = 1.00  # Take profit at 100% premium gain (2× entry)


# ─── Singleton instances ──────────────────────────────────────
RISK = RiskConfig()
TECH = TechnicalConfig()
MODEL_CFG = ModelConfig()
API = APIConfig()
ALERTS = AlertConfig()
APP = AppConfig()
OPTIONS_CFG = OptionsConfig()

# ─── Signal score thresholds ──────────────────────────────────
BUY_THRESHOLD = 7.0
SELL_THRESHOLD = 3.0

# ─── Regime states ────────────────────────────────────────────
REGIME_BULLISH = "bullish"
REGIME_BEARISH = "bearish"
REGIME_SIDEWAYS = "sideways"

# ─── Confidence tier multipliers ──────────────────────────────
REGIME_CONFIDENCE_PENALTY = 0.15   # Reduce confidence by 15% in bearish regime
EARNINGS_SIZE_REDUCTION = 0.50     # Half position near earnings
