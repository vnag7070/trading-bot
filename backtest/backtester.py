"""
backtest/backtester.py
Walk-forward backtesting of signal quality.
Simulates daily signal → entry → stop/target exit.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from loguru import logger

from data.fetcher import MarketDataFetcher
from data.features import FeatureEngineer
from models.signal_model import SignalModel
from core.regime import RegimeDetector
from config.settings import RISK, BUY_THRESHOLD, SELL_THRESHOLD


@dataclass
class BacktestTrade:
    ticker: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    stop_loss: float
    target_price: float
    signal: str
    outcome: str           # WIN | LOSS | STOP | TARGET
    pnl_pct: float
    pnl_dollars: float
    days_held: int
    position_size_pct: float


@dataclass
class BacktestResults:
    ticker: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    total_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    avg_days_held: float = 0.0
    trades: List[BacktestTrade] = field(default_factory=list)


class Backtester:
    """
    Walk-forward backtester.
    Generates signals on historical data and simulates trade outcomes.
    """

    def __init__(self):
        self.fetcher = MarketDataFetcher()
        self.engineer = FeatureEngineer()
        self.model = SignalModel()
        self.regime_detector = RegimeDetector()

    def run(
        self,
        ticker: str,
        lookback_years: int = 2,
        portfolio_value: float = 100_000.0,
        signal_every_n_days: int = 1,
    ) -> BacktestResults:
        """
        Run backtest for a ticker over lookback_years.
        """
        logger.info(f"Starting backtest: {ticker} ({lookback_years}yr)")

        days = lookback_years * 365 + 100
        df = self.fetcher.get_ohlcv(ticker, days=days)

        if df.empty or len(df) < 252:
            logger.error(f"Insufficient data for {ticker} backtest")
            return BacktestResults(ticker=ticker)

        enriched = self.engineer.compute_all(df)
        if enriched.empty:
            return BacktestResults(ticker=ticker)

        trades = []
        equity_curve = [portfolio_value]
        current_value = portfolio_value
        in_trade = False
        entry_idx = None
        entry_price = None
        stop_loss = None
        target = None
        entry_date = None
        position_size_pct = 0.0

        min_start = 200  # Need at least 200 bars of history

        for i in range(min_start, len(enriched)):
            row = enriched.iloc[i]
            current_price = float(row["close"])
            current_date = enriched.index[i].strftime("%Y-%m-%d")

            # ── Check exit on open trades ──────────────────────
            if in_trade:
                days_held = i - entry_idx
                exit_price = None
                outcome = None

                if current_price <= stop_loss:
                    exit_price = stop_loss
                    outcome = "STOP"
                elif current_price >= target:
                    exit_price = target
                    outcome = "TARGET"
                elif days_held >= 20:    # Force exit after 20 days
                    exit_price = current_price
                    outcome = "WIN" if current_price > entry_price else "LOSS"

                if exit_price is not None:
                    pnl_pct = (exit_price - entry_price) / entry_price
                    pnl_dollars = current_value * position_size_pct * pnl_pct
                    current_value += pnl_dollars
                    equity_curve.append(current_value)

                    trades.append(BacktestTrade(
                        ticker=ticker,
                        entry_date=entry_date,
                        exit_date=current_date,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        stop_loss=stop_loss,
                        target_price=target,
                        signal="BUY",
                        outcome=outcome,
                        pnl_pct=round(pnl_pct, 4),
                        pnl_dollars=round(pnl_dollars, 2),
                        days_held=days_held,
                        position_size_pct=position_size_pct,
                    ))

                    in_trade = False
                    continue

            # ── Generate signal (only when not in trade) ────────
            if not in_trade and i % signal_every_n_days == 0:
                hist_slice = enriched.iloc[:i]
                features = enriched.iloc[i].to_dict()

                signal, confidence = self.model.predict(features)

                if signal == "BUY" and confidence >= RISK.min_confidence:
                    atr = float(row.get("atr", current_price * 0.02))
                    stop_loss = max(
                        current_price - atr * RISK.atr_stop_multiplier,
                        current_price * (1 - RISK.max_loss_pct)
                    )
                    target = current_price + (current_price - stop_loss) * RISK.min_risk_reward

                    stop_dist = current_price - stop_loss
                    stop_pct = stop_dist / current_price
                    position_size_pct = min(
                        (current_value * RISK.portfolio_risk_per_trade) /
                        (stop_pct * current_value),
                        0.10
                    )

                    in_trade = True
                    entry_idx = i
                    entry_price = current_price
                    entry_date = current_date

        # ── Compute metrics ──────────────────────────────────────
        return self._compute_metrics(ticker, trades, equity_curve, portfolio_value)

    def _compute_metrics(
        self,
        ticker: str,
        trades: List[BacktestTrade],
        equity_curve: List[float],
        initial_value: float,
    ) -> BacktestResults:
        if not trades:
            return BacktestResults(ticker=ticker)

        wins = [t for t in trades if t.outcome in ("WIN", "TARGET")]
        losses = [t for t in trades if t.outcome in ("LOSS", "STOP")]

        win_rate = len(wins) / len(trades)
        avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
        avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0

        gross_profit = sum(t.pnl_dollars for t in wins)
        gross_loss = abs(sum(t.pnl_dollars for t in losses))
        profit_factor = gross_profit / max(gross_loss, 1)

        # Drawdown from equity curve
        eq = pd.Series(equity_curve)
        rolling_max = eq.cummax()
        dd = (eq - rolling_max) / rolling_max
        max_drawdown = float(dd.min())

        # Sharpe (simplified, assuming 252 trading days)
        daily_returns = pd.Series([t.pnl_pct for t in trades])
        sharpe = (
            daily_returns.mean() / daily_returns.std() * np.sqrt(252)
            if daily_returns.std() > 0 else 0
        )

        total_return = (equity_curve[-1] - initial_value) / initial_value

        results = BacktestResults(
            ticker=ticker,
            total_trades=len(trades),
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate=round(win_rate, 3),
            avg_win_pct=round(avg_win, 4),
            avg_loss_pct=round(avg_loss, 4),
            profit_factor=round(profit_factor, 2),
            max_drawdown=round(max_drawdown, 4),
            total_return_pct=round(total_return, 4),
            sharpe_ratio=round(sharpe, 2),
            avg_days_held=round(np.mean([t.days_held for t in trades]), 1),
            trades=trades,
        )

        logger.info(
            f"\n{'='*40}\nBacktest Results: {ticker}\n{'='*40}\n"
            f"Trades: {results.total_trades} | Win Rate: {results.win_rate:.0%}\n"
            f"Avg Win: {results.avg_win_pct:.1%} | Avg Loss: {results.avg_loss_pct:.1%}\n"
            f"Profit Factor: {results.profit_factor:.2f}\n"
            f"Max Drawdown: {results.max_drawdown:.1%}\n"
            f"Total Return: {results.total_return_pct:.1%}\n"
            f"Sharpe Ratio: {results.sharpe_ratio:.2f}\n"
            f"Avg Days Held: {results.avg_days_held:.0f}\n"
        )

        return results

    def run_all(self, watchlist: List[str]) -> Dict[str, BacktestResults]:
        """Backtest entire watchlist."""
        results = {}
        for ticker in watchlist:
            results[ticker] = self.run(ticker)
        return results

    def print_summary_table(self, results: Dict[str, BacktestResults]):
        """Print a comparison table of all tickers."""
        print(f"\n{'='*80}")
        print(f"{'TICKER':<8} {'TRADES':<8} {'WIN%':<8} {'PF':<8} {'RETURN':<10} {'SHARPE':<8} {'MaxDD':<8}")
        print(f"{'='*80}")
        for ticker, r in sorted(results.items(), key=lambda x: -x[1].total_return_pct):
            print(
                f"{ticker:<8} {r.total_trades:<8} {r.win_rate:<8.0%} "
                f"{r.profit_factor:<8.2f} {r.total_return_pct:<10.1%} "
                f"{r.sharpe_ratio:<8.2f} {r.max_drawdown:<8.1%}"
            )
        print(f"{'='*80}\n")
