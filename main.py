"""
main.py
Entry point for the Trading Signal Bot.
Runs on a daily schedule, generates signals, and sends alerts.

Usage:
    python main.py run       # Start the scheduler (runs daily at configured time)
    python main.py now       # Run signal generation immediately
    python main.py backtest  # Run backtests on watchlist
    python main.py train     # Retrain ML model
"""
import sys
import json
import time
from datetime import datetime
from loguru import logger
from typing import List

from core.signal_engine import SignalEngine, TradeSignal
from alerts.notifier import AlertNotifier
from backtest.backtester import Backtester
from config.settings import APP, RISK, TECH


# ─── Configure logging ──────────────────────────────────────
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO"
)
logger.add(
    "logs/trading_bot_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="DEBUG"
)


class TradingBot:
    """
    Main bot class. Orchestrates the full daily signal pipeline.
    """

    def __init__(self):
        self.engine = SignalEngine()
        self.notifier = AlertNotifier()
        logger.info("🤖 Trading Signal Bot initialized")
        logger.info(f"   Watchlist: {', '.join(APP.watchlist)}")
        logger.info(f"   Signal time: {APP.signal_time} {APP.timezone}")
        logger.info(f"   Max loss: {RISK.max_loss_pct:.0%}")
        logger.info(f"   Min confidence: {RISK.min_confidence:.0%}")
        logger.info(f"   Min R/R: {RISK.min_risk_reward:.1f}:1")

    # ─── MARKET HOURS CHECK ─────────────────────────────────────
    def is_market_open(self) -> bool:
        """Basic NYSE hours check (9:30-16:00 ET, Mon-Fri)."""
        try:
            import pytz
        except ImportError:
            logger.warning("pytz not installed; assuming market-open check is unavailable")
            return True

        tz = pytz.timezone("America/New_York")
        now = datetime.now(tz)

        if now.weekday() >= 5:   # Weekend
            return False

        market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)

        return market_open <= now <= market_close

    # ─── MAIN DAILY JOB ─────────────────────────────────────────
    def run_daily_signals(self):
        """
        Core daily job: generate signals for all tickers and send alerts.
        """
        logger.info("\n" + "="*60)
        logger.info("🔔 DAILY SIGNAL RUN STARTING")
        logger.info("="*60)

        if not self.is_market_open():
            logger.warning("Market is closed — skipping signal run")
            return

        # Generate signals for all tickers
        signals = self.engine.generate_all_signals(APP.watchlist)

        # Send individual alerts for actionable signals
        actionable = [s for s in signals if s.is_actionable]
        non_actionable = [s for s in signals if not s.is_actionable]

        logger.info(
            f"\n📊 RESULTS: {len(actionable)} actionable, "
            f"{len(non_actionable)} monitoring\n"
        )

        for signal in actionable:
            self._print_signal(signal)
            self.notifier.send_all(signal)

        # Send daily summary
        if signals:
            self.notifier.send_daily_summary(signals)

        # Print all to console
        self._print_summary_table(signals)

        logger.info("✅ Daily signal run complete")
        return signals

    # ─── IMMEDIATE RUN ──────────────────────────────────────────
    def run_now(self, tickers: List[str] = None):
        """Run signals immediately (ignores market hours check)."""
        if tickers is None:
            tickers = APP.watchlist

        logger.info(f"Running immediate signals for: {', '.join(tickers)}")
        signals = self.engine.generate_all_signals(tickers)

        for signal in signals:
            self._print_signal(signal)

        self._print_summary_table(signals)

        # Save results to JSON
        output = [s.to_dict() for s in signals]
        filename = f"logs/signals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, "w") as f:
            json.dump(output, f, indent=2)

        logger.info(f"Signals saved to {filename}")
        return signals

    # ─── TRAINING ───────────────────────────────────────────────
    def train_model(self, ticker: str = "SPY"):
        """Train/retrain the XGBoost model on historical data."""
        from data.fetcher import MarketDataFetcher
        from data.features import FeatureEngineer
        from models.signal_model import SignalModel

        logger.info(f"Training model on {ticker} data...")

        fetcher = MarketDataFetcher()
        engineer = FeatureEngineer()
        model = SignalModel()

        df = fetcher.get_ohlcv(ticker, days=730)   # 2 years
        if df.empty:
            logger.error("No data for training")
            return

        enriched = engineer.compute_all(df)
        train_report = model.train(enriched)
        if train_report:
            logger.info(f"Training diagnostics: {train_report}")

        # Show feature importance
        importance = model.get_feature_importance()
        if importance:
            top10 = list(importance.items())[:10]
            logger.info("Top 10 features:")
            for feat, imp in top10:
                logger.info(f"  {feat}: {imp:.4f}")

    # ─── OPTIONS NOW ─────────────────────────────────────────────
    def run_options_now(self, tickers: List[str] = None):
        """Run options signal pipeline immediately."""
        from colorama import Fore, Style, init
        init()

        if tickers is None:
            tickers = APP.watchlist

        logger.info(f"Running options signals for: {', '.join(tickers)}")
        results = self.engine.generate_all_options_signals(tickers)

        output = []
        for stock_signal, options_strategy in results:
            self._print_signal(stock_signal)
            self._print_options_strategy(options_strategy)
            output.append({
                "stock_signal": stock_signal.to_dict(),
                "options_strategy": options_strategy.to_dict(),
            })

        self._print_options_summary_table(results)

        filename = f"logs/options_signals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, "w") as f:
            json.dump(output, f, indent=2, default=str)

        logger.info(f"Options signals saved to {filename}")
        return results

    def _print_options_strategy(self, strategy):
        from colorama import Fore, Style, init
        init()

        if strategy.strategy_name == "SKIP":
            print(f"\n  💤 OPTIONS: SKIP — {'; '.join(strategy.rejection_reasons)}")
            return

        strategy_colors = {
            "LONG_CALL":       Fore.GREEN,
            "LONG_PUT":        Fore.RED,
            "BULL_CALL_SPREAD": Fore.GREEN,
            "BEAR_PUT_SPREAD":  Fore.RED,
            "BULL_PUT_SPREAD":  Fore.CYAN,
            "BEAR_CALL_SPREAD": Fore.MAGENTA,
            "IRON_CONDOR":     Fore.YELLOW,
        }
        c = strategy_colors.get(strategy.strategy_name, "")

        leg1 = strategy.leg1
        leg2 = strategy.leg2

        print(f"\n{c}  ┌── OPTIONS STRATEGY {'─'*40}")
        print(f"  │  {strategy.strategy_name}  [{strategy.iv_regime.upper()} IV]  "
              f"{'✅ ACTIONABLE' if strategy.is_actionable else '⛔ SKIP'}")
        print(f"  ├{'─'*48}")

        if leg1:
            leg_label = "Long" if strategy.strategy_name in (
                "LONG_CALL", "LONG_PUT", "BULL_CALL_SPREAD", "BEAR_PUT_SPREAD") else "Short"
            print(f"  │  Leg 1 ({leg_label}): ${leg1.strike} {leg1.option_type.upper()}  "
                  f"exp {leg1.dte} DTE  premium ${leg1.premium:.2f}")
            print(f"  │    Δ={leg1.delta:+.2f}  Γ={leg1.gamma:.4f}  "
                  f"Θ=${leg1.theta:.2f}/day  ν={leg1.vega:.3f}  IV={leg1.iv:.0%}")

        if leg2:
            leg_label2 = "Short" if strategy.strategy_name in (
                "BULL_CALL_SPREAD", "BEAR_PUT_SPREAD") else "Long"
            if strategy.strategy_name == "IRON_CONDOR":
                leg_label2 = "Short Call"
            print(f"  │  Leg 2 ({leg_label2}): ${leg2.strike} {leg2.option_type.upper()}  "
                  f"exp {leg2.dte} DTE  premium ${leg2.premium:.2f}")
            print(f"  │    Δ={leg2.delta:+.2f}  Γ={leg2.gamma:.4f}  "
                  f"Θ=${leg2.theta:.2f}/day  ν={leg2.vega:.3f}  IV={leg2.iv:.0%}")

        print(f"  ├{'─'*48}")

        if strategy.net_debit > 0:
            print(f"  │  Net Debit:   ${strategy.net_debit:.2f}/share")
        if strategy.net_credit > 0:
            print(f"  │  Net Credit:  ${strategy.net_credit:.2f}/share  (keep if expires worthless)")

        print(f"  │  Contracts:   {strategy.contracts}  "
              f"(${strategy.total_cost:,.0f} total  |  {strategy.portfolio_risk_pct:.1%} of portfolio)")
        print(f"  │  Max Profit:  ${strategy.max_profit:,.0f}")
        print(f"  │  Max Loss:    ${strategy.max_loss:,.0f}  |  R/R: {strategy.risk_reward:.1f}:1")

        if strategy.breakeven2 > 0:
            print(f"  │  Breakevens:  ${strategy.breakeven:.2f} — ${strategy.breakeven2:.2f}")
        else:
            print(f"  │  Breakeven:   ${strategy.breakeven:.2f}")

        if strategy.net_debit > 0:
            print(f"  │  Exit Rules:  Stop if premium < ${strategy.stop_premium:.2f}  "
                  f"| Target if premium > ${strategy.target_premium:.2f}")
        else:
            print(f"  │  Exit Rules:  Stop if spread worth ${strategy.stop_premium:.2f}  "
                  f"| Target if spread worth ${strategy.target_premium:.2f}")

        print(f"  ├{'─'*48}")
        print(f"  │  {strategy.reasoning[:120]}{'…' if len(strategy.reasoning) > 120 else ''}")
        print(f"  └{'─'*48}{Style.RESET_ALL}")

    def _print_options_summary_table(self, results):
        print(f"\n{'='*90}")
        print(f"  OPTIONS SIGNAL SUMMARY  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*90}")
        print(f"{'TICKER':<8} {'STOCK':<7} {'CONF':<6} {'STRATEGY':<20} {'IV':<7} "
              f"{'DEBIT/CREDIT':<14} {'MAX PROFIT':<12} {'MAX LOSS':<10} {'ACT?'}")
        print(f"{'-'*90}")

        for stock, opts in results:
            dc = (f"-${opts.net_debit:.2f}" if opts.net_debit > 0
                  else f"+${opts.net_credit:.2f}" if opts.net_credit > 0
                  else "N/A")
            mp = f"${opts.max_profit:,.0f}" if opts.max_profit > 0 else "—"
            ml = f"${opts.max_loss:,.0f}"   if opts.max_loss   > 0 else "—"
            act = "✅" if opts.is_actionable else "  "
            print(
                f"{stock.ticker:<8} {stock.signal:<7} {stock.confidence:<6.0%} "
                f"{opts.strategy_name:<20} {opts.iv_regime:<7} "
                f"{dc:<14} {mp:<12} {ml:<10} {act}"
            )
        print(f"{'='*90}\n")


    def _parse_build_model_args(self, args: List[str]):
        """Parse `build-model` args into tickers and ModelSpec kwargs."""
        tickers = []
        kwargs = {}
        for arg in args:
            if arg.startswith("--lookback="):
                kwargs["lookback_years"] = int(arg.split("=", 1)[1])
            elif arg.startswith("--forward-days="):
                kwargs["forward_days"] = int(arg.split("=", 1)[1])
            elif arg.startswith("--buy-threshold="):
                kwargs["buy_label_threshold"] = float(arg.split("=", 1)[1])
            elif arg.startswith("--sell-threshold="):
                kwargs["sell_label_threshold"] = float(arg.split("=", 1)[1])
            elif arg.startswith("--signal-step="):
                kwargs["signal_every_n_days"] = int(arg.split("=", 1)[1])
            elif arg.startswith("--max-hold="):
                kwargs["max_holding_days"] = int(arg.split("=", 1)[1])
            elif arg.startswith("--commission-bps="):
                kwargs["commission_bps"] = float(arg.split("=", 1)[1])
            elif arg.startswith("--slippage-bps="):
                kwargs["slippage_bps"] = float(arg.split("=", 1)[1])
            elif arg == "--allow-shorts":
                kwargs["allow_shorts"] = True
            else:
                tickers.append(arg)

        if not tickers:
            tickers = APP.watchlist
        return tickers, kwargs

    # ─── MODEL BUILDER ─────────────────────────────────────────
    def run_model_builder(self, args: List[str] = None):
        """Run customizable end-to-end model build workflow."""
        from core.model_workbench import ModelWorkbench, ModelSpec

        args = args or []
        tickers, spec_kwargs = self._parse_build_model_args(args)

        workbench = ModelWorkbench()
        spec = ModelSpec(tickers=tickers, **spec_kwargs)
        report = workbench.build(spec)

        print("\n" + "="*70)
        print("MODEL BUILD REPORT")
        print("="*70)
        print(f"Tickers: {', '.join(tickers)}")
        print(f"Training rows: {report['training_rows']}")
        print(f"Feature count: {report['feature_count']}")
        print(f"Leakage suspicious features: {len(report['leakage_report'].get('suspicious_features', []))}")
        print(f"Train macro-F1: {report['training_report'].get('macro_f1', 'n/a')}")
        print(f"Walk-forward folds: {report['walk_forward_validation'].get('fold_count', 0)}")
        print("Backtest summary:")
        for t, r in report['backtests'].items():
            print(f"  {t}: trades={r['trades']}, win_rate={r['win_rate']:.0%}, return={r['total_return_pct']:.1%}, sharpe={r['sharpe']:.2f}")
        print("="*70 + "\n")

    # ─── WEB RESEARCH SNAPSHOT ─────────────────────────────────
    def run_research_snapshot(self, query: str, symbols: List[str]):
        """Generate quick citation-heavy web-grounded research snapshot."""
        from research.web_snapshot import WebResearcher

        symbols = symbols or APP.watchlist
        researcher = WebResearcher()
        snapshot = researcher.build_snapshot(query=query, symbols=symbols)
        md = snapshot.to_markdown()

        filename = f"logs/research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(md)

        print(md)
        logger.info(f"Research snapshot saved to {filename}")

    # ─── BACKTEST ────────────────────────────────────────────────
    def run_backtest(self, watchlist: List[str] = None):
        """Run backtests on the watchlist."""
        if watchlist is None:
            watchlist = APP.watchlist

        backtester = Backtester()
        results = backtester.run_all(watchlist)
        backtester.print_summary_table(results)

        # Save results
        output = {}
        for ticker, r in results.items():
            output[ticker] = {
                "total_trades": r.total_trades,
                "win_rate": r.win_rate,
                "profit_factor": r.profit_factor,
                "total_return_pct": r.total_return_pct,
                "sharpe_ratio": r.sharpe_ratio,
                "max_drawdown": r.max_drawdown,
            }

        filename = f"logs/backtest_{datetime.now().strftime('%Y%m%d')}.json"
        with open(filename, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Backtest results saved to {filename}")

    # ─── DISPLAY HELPERS ─────────────────────────────────────────
    def _print_signal(self, signal: TradeSignal):
        from colorama import Fore, Style, init
        init()

        color_map = {
            "BUY": Fore.GREEN,
            "SELL": Fore.RED,
            "HOLD": Fore.YELLOW
        }
        c = color_map.get(signal.signal, "")

        print(f"\n{c}{'='*60}")
        print(f"  {signal.ticker}  —  {signal.signal}  "
              f"({'ACTIONABLE' if signal.is_actionable else 'MONITOR'})")
        print(f"{'='*60}{Style.RESET_ALL}")
        print(f"  Confidence:  {signal.confidence:.0%}")
        print(f"  Entry:       ${signal.entry_price:.2f}")
        print(f"  Stop:        ${signal.stop_loss:.2f}")
        print(f"  Target:      ${signal.target_price:.2f}")
        print(f"  R/R:         {signal.risk_reward_ratio:.1f}:1")
        print(f"  Size:        {signal.position_size_pct:.1%} of portfolio")
        print(f"  Max Loss:    {signal.max_loss_pct:.1%}")
        print(f"  Regime:      {signal.regime} (SPY: {signal.spy_regime})")
        print(f"  VIX:         {signal.vix:.1f}")
        print(f"  Scores:      {signal.technical_scores}")
        print(f"\n  {signal.reasoning}")
        print(f"\n  Invalidation: {signal.invalidation}")

        if signal.rejection_reasons:
            print(f"\n  ❌ Blocked: {'; '.join(signal.rejection_reasons)}")

    def _print_summary_table(self, signals: List[TradeSignal]):
        print(f"\n{'='*75}")
        print(f"  DAILY SIGNAL SUMMARY  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*75}")
        print(f"{'TICKER':<8} {'SIGNAL':<8} {'CONF':<7} {'ENTRY':<10} "
              f"{'STOP':<10} {'TARGET':<10} {'R/R':<6} {'SIZE':<7} {'ACT?'}")
        print(f"{'-'*75}")

        for s in signals:
            act = "✅" if s.is_actionable else "  "
            print(
                f"{s.ticker:<8} {s.signal:<8} {s.confidence:<7.0%} "
                f"${s.entry_price:<9.2f} ${s.stop_loss:<9.2f} ${s.target_price:<9.2f} "
                f"{s.risk_reward_ratio:<6.1f} {s.position_size_pct:<7.1%} {act}"
            )
        print(f"{'='*75}\n")

    # ─── SCHEDULER ──────────────────────────────────────────────
    def start_scheduler(self):
        """Start the daily scheduler."""
        try:
            import schedule
        except ImportError:
            logger.error("schedule package is required for `python main.py run`")
            return

        signal_time = APP.signal_time

        schedule.every().monday.at(signal_time).do(self.run_daily_signals)
        schedule.every().tuesday.at(signal_time).do(self.run_daily_signals)
        schedule.every().wednesday.at(signal_time).do(self.run_daily_signals)
        schedule.every().thursday.at(signal_time).do(self.run_daily_signals)
        schedule.every().friday.at(signal_time).do(self.run_daily_signals)

        # Weekly model retrain (Sunday midnight)
        if APP.__class__.__name__ == "AppConfig":
            schedule.every().sunday.at("00:00").do(lambda: self.train_model("SPY"))

        logger.info(f"⏰ Scheduler started — signals run at {signal_time} Mon-Fri")
        logger.info("   Press Ctrl+C to stop\n")

        try:
            while True:
                schedule.run_pending()
                time.sleep(30)
        except KeyboardInterrupt:
            logger.info("Bot stopped by user")


# ─── CLI Entry Point ────────────────────────────────────────
def main():
    import os
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models/saved", exist_ok=True)

    bot = TradingBot()

    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python main.py run        — Start daily scheduler")
        print("  python main.py now        — Run signals immediately")
        print("  python main.py options    — Run options signals immediately")
        print("  python main.py backtest   — Run backtests")
        print("  python main.py train      — Train ML model")
        print("  python main.py build-model [tickers...] [--lookback=3 --forward-days=5 --allow-shorts] — Build customizable model report")
        print("  python main.py research <query> [symbols...] — Web-grounded research snapshot")
        print("  python main.py now NVDA SPY AAPL     — Run for specific tickers")
        print("  python main.py options NVDA AAPL     — Options for specific tickers\n")
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "run":
        bot.start_scheduler()

    elif command == "now":
        tickers = sys.argv[2:] if len(sys.argv) > 2 else None
        bot.run_now(tickers)

    elif command == "options":
        tickers = sys.argv[2:] if len(sys.argv) > 2 else None
        bot.run_options_now(tickers)

    elif command == "backtest":
        tickers = sys.argv[2:] if len(sys.argv) > 2 else None
        bot.run_backtest(tickers)

    elif command == "train":
        ticker = sys.argv[2] if len(sys.argv) > 2 else "SPY"
        bot.train_model(ticker)

    elif command == "build-model":
        build_args = sys.argv[2:] if len(sys.argv) > 2 else []
        bot.run_model_builder(build_args)

    elif command == "research":
        if len(sys.argv) < 3:
            logger.error("Usage: python main.py research <query> [symbols...]")
            sys.exit(1)
        query = sys.argv[2]
        symbols = sys.argv[3:] if len(sys.argv) > 3 else APP.watchlist
        bot.run_research_snapshot(query, symbols)

    else:
        logger.error(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
