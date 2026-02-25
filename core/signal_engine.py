"""
core/signal_engine.py
Main orchestration: fetches data → computes features → regime check →
model predict → risk sizing → validate → produce final signal JSON.
"""
import json
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional, Dict, Any, List
from loguru import logger

from data.fetcher import MarketDataFetcher
from data.features import FeatureEngineer
from core.regime import RegimeDetector
from core.risk_manager import RiskManager, PortfolioState
from core.options_selector import OptionsSelector, OptionsStrategy
from models.signal_model import SignalModel
from config.settings import (
    RISK, TECH, APP,
    REGIME_BEARISH, REGIME_BULLISH, REGIME_SIDEWAYS,
    REGIME_CONFIDENCE_PENALTY, EARNINGS_SIZE_REDUCTION,
    BUY_THRESHOLD, SELL_THRESHOLD
)


@dataclass
class TradeSignal:
    ticker: str
    date: str
    signal: str                          # BUY | SELL | HOLD
    confidence: float
    entry_price: float
    stop_loss: float
    target_price: float
    risk_reward_ratio: float
    max_loss_pct: float
    position_size_pct: float
    regime: str
    spy_regime: str
    high_risk_flag: bool
    earnings_flag: bool
    vix: float
    sentiment_score: float
    technical_scores: Dict[str, float] = field(default_factory=dict)
    reasoning: str = ""
    invalidation: str = ""
    rejection_reasons: List[str] = field(default_factory=list)
    is_actionable: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_dict(self) -> dict:
        return asdict(self)


class SignalEngine:
    """
    Full pipeline: data → features → regime → model → risk → signal.
    """

    def __init__(
        self,
        portfolio: Optional[PortfolioState] = None,
        portfolio_value: float = 100_000.0,
    ):
        self.fetcher = MarketDataFetcher()
        self.engineer = FeatureEngineer()
        self.regime_detector = RegimeDetector()
        self.risk_manager = RiskManager(portfolio or PortfolioState(total_value=portfolio_value))
        self.signal_model = SignalModel()
        self.options_selector = OptionsSelector()
        self._spy_df = None
        self._portfolio_value = portfolio_value

    # ─── SPY REGIME (cached per session) ─────────────────────────
    def _get_spy_regime(self) -> str:
        if self._spy_df is None:
            self._spy_df = self.fetcher.get_ohlcv("SPY")
        if self._spy_df is not None and not self._spy_df.empty:
            return self.regime_detector.get_spy_regime(self._spy_df)
        return REGIME_SIDEWAYS

    # ─── MAIN SIGNAL GENERATION ──────────────────────────────────
    def generate_signal(self, ticker: str) -> TradeSignal:
        """
        Full pipeline for a single ticker.
        Returns a TradeSignal dataclass.
        """
        logger.info(f"\n{'='*50}\nGenerating signal for {ticker}\n{'='*50}")
        today = datetime.now().strftime("%Y-%m-%d")

        # ── Step 1: Fetch all data ──────────────────────────────
        snapshot = self.fetcher.get_full_snapshot(ticker)
        df = snapshot["ohlcv"]
        vix = snapshot["vix"]
        options = snapshot["options"]
        earnings = snapshot["earnings"]
        sentiment = snapshot["sentiment"]

        if df.empty:
            return self._error_signal(ticker, today, "No data available")

        # ── Step 2: Feature Engineering ────────────────────────
        enriched = self.engineer.compute_all(df)
        if enriched.empty:
            return self._error_signal(ticker, today, "Feature computation failed")

        latest = enriched.iloc[-1]
        features = latest.to_dict()

        current_price = float(latest["close"])
        prev_close = float(enriched.iloc[-2]["close"]) if len(enriched) >= 2 else current_price
        day_change_pct = (current_price - prev_close) / prev_close
        atr = float(latest.get("atr", current_price * 0.02))

        # ── Step 3: Regime Detection ────────────────────────────
        ticker_regime, regime_confidence = self.regime_detector.get_regime(enriched)
        spy_regime = self._get_spy_regime()

        # ── Step 4: ML / Rule-Based Signal ─────────────────────
        raw_signal, raw_confidence = self.signal_model.predict(features)
        technical_scores = self.signal_model._compute_technical_scores(features)

        # ── Step 5: Regime Adjustment ──────────────────────────
        adjusted_confidence = raw_confidence
        if ticker_regime == REGIME_BEARISH or spy_regime == REGIME_BEARISH:
            if raw_signal == "BUY":
                adjusted_confidence -= REGIME_CONFIDENCE_PENALTY
                logger.info(f"Bearish regime penalty applied: {raw_confidence:.2f} → {adjusted_confidence:.2f}")

        # Confidence threshold gate
        if adjusted_confidence < RISK.min_confidence:
            raw_signal = "HOLD"
            logger.info(f"Confidence {adjusted_confidence:.2f} below threshold {RISK.min_confidence} → HOLD")

        # ── Step 6: Risk Calculation ────────────────────────────
        earnings_flag = (
            earnings["has_upcoming_earnings"] and
            earnings["days_to_earnings"] <= 5 and
            options["iv_rank"] > 50
        )
        high_risk_flag = options["high_risk_flag"] or earnings_flag or vix > 30

        sizing = self.risk_manager.calculate_position_size(
            ticker=ticker,
            entry_price=current_price,
            atr=atr,
            portfolio_value=self.risk_manager.portfolio.total_value,
            direction="long" if raw_signal != "SELL" else "short",
            earnings_flag=earnings_flag,
        )

        # ── Step 7: Trade Validation ────────────────────────────
        is_valid, rejection_reasons = self.risk_manager.validate_trade(
            sizing=sizing,
            regime=ticker_regime if ticker_regime != REGIME_BULLISH else spy_regime,
            vix=vix,
            rel_volume=float(latest.get("rel_volume", 1.0)),
            day_change_pct=day_change_pct,
        )

        # Chase filter: don't buy >3% above breakout
        if raw_signal == "BUY" and day_change_pct > RISK.max_chase_pct:
            rejection_reasons.append(f"Chasing: up {day_change_pct:.1%} today (max {RISK.max_chase_pct:.0%})")
            is_valid = False

        # Portfolio heat check
        if raw_signal == "BUY" and not self.risk_manager.can_add_position():
            rejection_reasons.append("Portfolio at max heat — no new positions")
            is_valid = False

        # ── Step 8: Final signal (downgrade if invalid) ─────────
        final_signal = raw_signal
        if not is_valid and raw_signal == "BUY":
            final_signal = "HOLD"

        is_actionable = final_signal in ("BUY", "SELL") and is_valid

        # ── Step 9: Build reasoning ─────────────────────────────
        reasoning = self._build_reasoning(
            ticker, final_signal, ticker_regime, spy_regime,
            technical_scores, vix, sentiment, options, earnings,
            adjusted_confidence, sizing
        )

        invalidation = self._build_invalidation(
            final_signal, current_price, sizing.stop_loss, sizing.target_price,
            atr, ticker_regime
        )

        signal = TradeSignal(
            ticker=ticker,
            date=today,
            signal=final_signal,
            confidence=round(adjusted_confidence, 3),
            entry_price=round(current_price, 2),
            stop_loss=sizing.stop_loss,
            target_price=sizing.target_price,
            risk_reward_ratio=sizing.risk_reward,
            max_loss_pct=round(sizing.max_loss_pct, 4),
            position_size_pct=sizing.position_size_pct,
            regime=ticker_regime,
            spy_regime=spy_regime,
            high_risk_flag=high_risk_flag,
            earnings_flag=earnings_flag,
            vix=round(vix, 2),
            sentiment_score=round(sentiment, 3),
            technical_scores=technical_scores,
            reasoning=reasoning,
            invalidation=invalidation,
            rejection_reasons=rejection_reasons,
            is_actionable=is_actionable,
        )

        self._log_signal(signal)
        return signal

    # ─── BATCH GENERATION ───────────────────────────────────────
    def generate_all_signals(self, watchlist: list = None) -> List[TradeSignal]:
        """Run signal generation for all tickers in watchlist."""
        if watchlist is None:
            watchlist = APP.watchlist

        signals = []
        for ticker in watchlist:
            try:
                signal = self.generate_signal(ticker)
                signals.append(signal)
            except Exception as e:
                logger.error(f"Failed to generate signal for {ticker}: {e}")

        # Sort: BUY first, then SELL, then HOLD
        priority = {"BUY": 0, "SELL": 1, "HOLD": 2}
        signals.sort(key=lambda s: (priority.get(s.signal, 3), -s.confidence))

        return signals

    # ─── OPTIONS SIGNAL GENERATION ──────────────────────────────
    def generate_options_signal(
        self, ticker: str
    ) -> "tuple[TradeSignal, OptionsStrategy]":
        """
        Run the full stock signal pipeline, then layer options strategy
        selection on top using the stock signal + IV rank.
        Returns (TradeSignal, OptionsStrategy).
        """
        stock_signal = self.generate_signal(ticker)

        # Pull IV rank from already-fetched snapshot if available, else fetch
        try:
            snapshot = self.fetcher.get_full_snapshot(ticker)
            iv_rank = snapshot["options"].get("iv_rank", 50.0)
            underlying_price = stock_signal.entry_price if stock_signal.entry_price > 0 else 0
        except Exception:
            iv_rank = 50.0
            underlying_price = stock_signal.entry_price

        if underlying_price <= 0:
            options_strategy = self.options_selector._skip(
                ticker, "unknown", "No valid underlying price"
            )
            return stock_signal, options_strategy

        options_strategy = self.options_selector.select_strategy(
            ticker=ticker,
            underlying_price=underlying_price,
            stock_signal=stock_signal.signal,
            iv_rank=iv_rank,
            confidence=stock_signal.confidence,
            portfolio_value=self._portfolio_value,
        )

        logger.info(
            f"Options strategy for {ticker}: {options_strategy.strategy_name} "
            f"| IV rank: {iv_rank:.0f} | Actionable: {options_strategy.is_actionable}"
        )
        return stock_signal, options_strategy

    def generate_all_options_signals(
        self, watchlist: list = None
    ) -> "list[tuple[TradeSignal, OptionsStrategy]]":
        """Run options signal pipeline for all tickers in watchlist."""
        if watchlist is None:
            watchlist = APP.watchlist

        results = []
        for ticker in watchlist:
            try:
                pair = self.generate_options_signal(ticker)
                results.append(pair)
            except Exception as e:
                logger.error(f"Options signal failed for {ticker}: {e}")

        # Sort by actionability then confidence
        results.sort(
            key=lambda x: (
                0 if x[1].is_actionable else 1,
                -x[0].confidence,
            )
        )
        return results

    # ─── HELPERS ────────────────────────────────────────────────
    def _build_reasoning(self, ticker, signal, regime, spy_regime,
                          scores, vix, sentiment, options, earnings,
                          confidence, sizing) -> str:
        parts = [
            f"{ticker} shows a {signal} signal with {confidence:.0%} confidence.",
            f"Market regime is {regime} (SPY: {spy_regime}), "
            f"with trend score {scores['trend']:.1f}/10 and momentum {scores['momentum']:.1f}/10.",
            f"Volume confirmation: {scores['volume']:.1f}/10; "
            f"VIX at {vix:.1f} ({('elevated' if vix > 25 else 'normal')}).",
        ]
        if sentiment > 0.2:
            parts.append(f"News sentiment is positive ({sentiment:.2f}), supporting the thesis.")
        elif sentiment < -0.2:
            parts.append(f"News sentiment is negative ({sentiment:.2f}), adding caution.")
        if earnings["has_upcoming_earnings"]:
            parts.append(
                f"⚠️ Earnings in {earnings['days_to_earnings']} days — "
                f"position size reduced 50% (IV Rank: {options['iv_rank']:.0f})."
            )
        if signal == "BUY":
            parts.append(
                f"Entry at ${sizing.entry_price:.2f}, stop at ${sizing.stop_loss:.2f}, "
                f"target ${sizing.target_price:.2f} ({sizing.risk_reward:.1f}:1 R/R)."
            )
        return " ".join(parts)

    def _build_invalidation(self, signal, price, stop, target, atr, regime) -> str:
        if signal == "BUY":
            return (
                f"Thesis fails if price closes below ${stop:.2f} on volume, "
                f"if SPY enters confirmed bearish regime, "
                f"or if daily ATR expands beyond ${atr * 2:.2f} suggesting panic selling."
            )
        elif signal == "SELL":
            return (
                f"Short thesis fails if price reclaims ${target:.2f} on high volume "
                f"or if bullish macro reversal occurs on SPY."
            )
        return f"Continue monitoring — re-evaluate if price moves beyond ±{atr:.2f} (1 ATR)."

    def _error_signal(self, ticker, date, reason) -> TradeSignal:
        logger.error(f"Signal generation failed for {ticker}: {reason}")
        return TradeSignal(
            ticker=ticker, date=date, signal="HOLD", confidence=0.0,
            entry_price=0.0, stop_loss=0.0, target_price=0.0,
            risk_reward_ratio=0.0, max_loss_pct=0.0, position_size_pct=0.0,
            regime="unknown", spy_regime="unknown",
            high_risk_flag=True, earnings_flag=False, vix=0.0, sentiment_score=0.0,
            reasoning=f"Data error: {reason}", invalidation="N/A",
            rejection_reasons=[reason], is_actionable=False
        )

    def _log_signal(self, signal: TradeSignal):
        icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal.signal, "⚪")
        actionable = "✅ ACTIONABLE" if signal.is_actionable else "⛔ NOT ACTIONABLE"
        logger.info(
            f"\n{icon} {signal.ticker}: {signal.signal} | {signal.confidence:.0%} confidence | {actionable}\n"
            f"   Entry: ${signal.entry_price} | Stop: ${signal.stop_loss} | Target: ${signal.target_price}\n"
            f"   R/R: {signal.risk_reward_ratio:.1f}:1 | Size: {signal.position_size_pct:.1%} | "
            f"Regime: {signal.regime} | VIX: {signal.vix}\n"
            f"   {signal.reasoning}"
        )
