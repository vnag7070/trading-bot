"""
core/risk_manager.py
Position sizing, stop-loss calculation, and portfolio-level circuit breaker.
This is the ENFORCEMENT layer — rules applied in code, not just suggestions.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List
from datetime import datetime
from loguru import logger
from config.settings import RISK, TECH


@dataclass
class PositionSizing:
    ticker: str
    entry_price: float
    stop_loss: float
    target_price: float
    position_size_pct: float       # % of portfolio
    shares: Optional[int] = None   # computed if portfolio_value provided
    dollar_risk: float = 0.0
    risk_reward: float = 0.0
    max_loss_pct: float = 0.0


@dataclass
class PortfolioState:
    total_value: float = 100_000.0
    cash: float = 100_000.0
    peak_value: float = 100_000.0
    current_drawdown: float = 0.0
    open_positions: List[dict] = field(default_factory=list)
    trade_history: List[dict] = field(default_factory=list)
    circuit_breaker_active: bool = False
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())


class RiskManager:
    """
    Enforces all risk rules:
    - Per-trade stop-loss (ATR-based, capped at max_loss_pct)
    - Minimum 2:1 risk/reward
    - Portfolio heat limit
    - 20% drawdown circuit breaker
    """

    def __init__(self, portfolio: Optional[PortfolioState] = None):
        self.cfg = RISK
        self.portfolio = portfolio or PortfolioState()

    # ─── STOP LOSS CALCULATION ───────────────────────────────────
    def calculate_stop_loss(
        self,
        entry_price: float,
        atr: float,
        direction: str = "long"
    ) -> float:
        """
        ATR-based stop, capped at max_loss_pct.
        direction: 'long' or 'short'
        """
        atr_stop_distance = atr * self.cfg.atr_stop_multiplier

        if direction == "long":
            atr_stop = entry_price - atr_stop_distance
            max_loss_stop = entry_price * (1 - self.cfg.max_loss_pct)
            # Use the LESS aggressive (higher) stop
            stop_loss = max(atr_stop, max_loss_stop)
        else:
            atr_stop = entry_price + atr_stop_distance
            max_loss_stop = entry_price * (1 + self.cfg.max_loss_pct)
            stop_loss = min(atr_stop, max_loss_stop)

        return round(stop_loss, 2)

    # ─── TARGET CALCULATION ─────────────────────────────────────
    def calculate_target(
        self,
        entry_price: float,
        stop_loss: float,
        min_rr: float = None
    ) -> float:
        """Target = entry + (risk * min_risk_reward)."""
        if min_rr is None:
            min_rr = self.cfg.min_risk_reward

        risk = abs(entry_price - stop_loss)
        target = entry_price + (risk * min_rr)
        return round(target, 2)

    # ─── POSITION SIZING ─────────────────────────────────────────
    def calculate_position_size(
        self,
        ticker: str,
        entry_price: float,
        atr: float,
        portfolio_value: Optional[float] = None,
        direction: str = "long",
        earnings_flag: bool = False,
    ) -> PositionSizing:
        """
        Kelly-inspired fixed-fraction position sizing.
        Risk = portfolio_risk_per_trade % of portfolio.
        """
        if portfolio_value is None:
            portfolio_value = self.portfolio.total_value

        stop_loss = self.calculate_stop_loss(entry_price, atr, direction)
        target = self.calculate_target(entry_price, stop_loss)

        stop_distance = abs(entry_price - stop_loss)
        if stop_distance == 0:
            stop_distance = entry_price * 0.01

        risk_amount = portfolio_value * self.cfg.portfolio_risk_per_trade

        # Halve position near earnings
        if earnings_flag:
            risk_amount *= 0.50
            logger.info(f"{ticker}: Earnings flag — halving position size")

        # Position value = risk_amount / (stop_distance / entry_price)
        stop_pct = stop_distance / entry_price
        position_value = risk_amount / stop_pct
        position_size_pct = position_value / portfolio_value

        # Cap at 10% single-position max
        position_size_pct = min(position_size_pct, 0.10)

        shares = int(position_value / entry_price)
        max_loss_pct = stop_distance / entry_price
        rr = (target - entry_price) / stop_distance

        result = PositionSizing(
            ticker=ticker,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target,
            position_size_pct=round(position_size_pct, 4),
            shares=shares,
            dollar_risk=round(risk_amount, 2),
            risk_reward=round(rr, 2),
            max_loss_pct=round(max_loss_pct, 4),
        )

        logger.info(
            f"{ticker} | Entry: {entry_price} | Stop: {stop_loss} "
            f"| Target: {target} | R/R: {rr:.2f} | Size: {position_size_pct:.1%}"
        )
        return result

    # ─── VALIDATION CHECKS ──────────────────────────────────────
    def validate_trade(
        self,
        sizing: PositionSizing,
        regime: str,
        vix: float,
        rel_volume: float,
        day_change_pct: float,
    ) -> tuple[bool, list[str]]:
        """
        Returns (is_valid, list_of_rejection_reasons).
        """
        reasons = []

        # Circuit breaker
        if self.portfolio.circuit_breaker_active:
            reasons.append("CIRCUIT BREAKER ACTIVE — portfolio drawdown > 20%")
            return False, reasons

        # Risk/reward minimum
        if sizing.risk_reward < self.cfg.min_risk_reward:
            reasons.append(
                f"R/R {sizing.risk_reward:.2f} below minimum {self.cfg.min_risk_reward}"
            )

        # Max loss check
        if sizing.max_loss_pct > self.cfg.max_loss_pct:
            reasons.append(
                f"Max loss {sizing.max_loss_pct:.1%} exceeds {self.cfg.max_loss_pct:.0%} limit"
            )

        # Don't buy in bearish regime (unless oversold reversal)
        if regime == "bearish" and day_change_pct > -0.02:
            reasons.append("Bearish macro regime without oversold reversal signal")

        # Avoid big red day without volume
        if day_change_pct <= -self.cfg.avoid_red_day_pct and rel_volume < self.cfg.volume_confirm_ratio:
            reasons.append(
                f"Down {abs(day_change_pct):.1%} on the day without volume confirmation"
            )

        # High VIX caution
        if vix > 35:
            reasons.append(f"VIX at {vix:.1f} — extreme fear, reduce size 50%")

        is_valid = len(reasons) == 0
        return is_valid, reasons

    # ─── CIRCUIT BREAKER ─────────────────────────────────────────
    def update_portfolio_state(self, current_value: float):
        """Call daily to update drawdown and trip circuit breaker if needed."""
        self.portfolio.total_value = current_value
        self.portfolio.peak_value = max(self.portfolio.peak_value, current_value)

        drawdown = (current_value - self.portfolio.peak_value) / self.portfolio.peak_value
        self.portfolio.current_drawdown = drawdown

        if drawdown <= -self.cfg.max_portfolio_drawdown:
            self.portfolio.circuit_breaker_active = True
            logger.critical(
                f"🔴 CIRCUIT BREAKER TRIPPED: Portfolio drawdown at {drawdown:.1%}. "
                f"All BUY signals halted. Manual review required."
            )
        else:
            if self.portfolio.circuit_breaker_active and drawdown > -0.10:
                self.portfolio.circuit_breaker_active = False
                logger.info("✅ Circuit breaker reset — drawdown recovered above 10%")

        self.portfolio.last_updated = datetime.now().isoformat()

    # ─── PORTFOLIO HEAT ──────────────────────────────────────────
    def get_portfolio_heat(self) -> float:
        """Returns total risk exposure as % of portfolio."""
        total_risk = sum(
            p.get("risk_pct", 0) for p in self.portfolio.open_positions
        )
        return total_risk

    def can_add_position(self) -> bool:
        """Check if we have capacity for a new position (max 6% total heat)."""
        heat = self.get_portfolio_heat()
        max_heat = self.cfg.portfolio_risk_per_trade * 6   # 6 concurrent positions max
        if heat >= max_heat:
            logger.warning(f"Portfolio heat at {heat:.1%} — no capacity for new positions")
            return False
        return True
