"""
core/options_selector.py
Options strategy selection: Black-Scholes Greeks + contract selection +
strategy auto-selection based on IV rank and directional signal.

Strategy logic:
  BUY  + IV rank < 30%  → Long Call
  BUY  + IV rank 30-60% → Bull Call Spread (debit)
  BUY  + IV rank > 60%  → Bull Put Spread  (credit)
  SELL + IV rank < 30%  → Long Put
  SELL + IV rank 30-60% → Bear Put Spread  (debit)
  SELL + IV rank > 60%  → Bear Call Spread (credit)
  HOLD + IV rank > 60%  → Iron Condor
  Otherwise             → SKIP
"""
import math
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import yfinance as yf
from loguru import logger

from config.settings import OPTIONS_CFG


# ─── BLACK-SCHOLES GREEKS ────────────────────────────────────────────────────

class BlackScholes:
    """Analytical Black-Scholes pricing and Greeks."""

    RISK_FREE_RATE = 0.053   # ~current Fed funds rate proxy

    @staticmethod
    def _d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
        return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))

    @staticmethod
    def _d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
        return BlackScholes._d1(S, K, T, r, sigma) - sigma * math.sqrt(T)

    @classmethod
    def price(cls, S: float, K: float, T: float, sigma: float,
              option_type: str = "call", r: float = None) -> float:
        """Theoretical price."""
        if r is None:
            r = cls.RISK_FREE_RATE
        if T <= 0:
            return max(0.0, (S - K) if option_type == "call" else (K - S))
        d1 = cls._d1(S, K, T, r, sigma)
        d2 = d1 - sigma * math.sqrt(T)
        if option_type == "call":
            return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
        else:
            return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @classmethod
    def delta(cls, S: float, K: float, T: float, sigma: float,
              option_type: str = "call", r: float = None) -> float:
        if r is None:
            r = cls.RISK_FREE_RATE
        if T <= 0:
            if option_type == "call":
                return 1.0 if S >= K else 0.0
            else:
                return -1.0 if S <= K else 0.0
        d1 = cls._d1(S, K, T, r, sigma)
        return norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1.0

    @classmethod
    def gamma(cls, S: float, K: float, T: float, sigma: float, r: float = None) -> float:
        if r is None:
            r = cls.RISK_FREE_RATE
        if T <= 0:
            return 0.0
        d1 = cls._d1(S, K, T, r, sigma)
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))

    @classmethod
    def theta(cls, S: float, K: float, T: float, sigma: float,
              option_type: str = "call", r: float = None) -> float:
        """Theta per calendar day (negative = time decay)."""
        if r is None:
            r = cls.RISK_FREE_RATE
        if T <= 0:
            return 0.0
        d1 = cls._d1(S, K, T, r, sigma)
        d2 = d1 - sigma * math.sqrt(T)
        decay = -(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T))
        if option_type == "call":
            return (decay - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            return (decay + r * K * math.exp(-r * T) * norm.cdf(-d2)) / 365

    @classmethod
    def vega(cls, S: float, K: float, T: float, sigma: float, r: float = None) -> float:
        """Vega per 1% change in IV."""
        if r is None:
            r = cls.RISK_FREE_RATE
        if T <= 0:
            return 0.0
        d1 = cls._d1(S, K, T, r, sigma)
        return S * norm.pdf(d1) * math.sqrt(T) * 0.01

    @classmethod
    def implied_vol(cls, market_price: float, S: float, K: float, T: float,
                    option_type: str = "call", r: float = None) -> float:
        """Compute IV via Brent's method. Falls back to 0.30 if unsolvable."""
        if r is None:
            r = cls.RISK_FREE_RATE
        if T <= 0 or market_price <= 0:
            return 0.30
        intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))
        if market_price <= intrinsic:
            return 0.30

        def objective(sigma):
            return cls.price(S, K, T, sigma, option_type, r) - market_price

        try:
            return brentq(objective, 1e-6, 10.0, maxiter=200, xtol=1e-6)
        except Exception:
            return 0.30

    @classmethod
    def compute_greeks(cls, S: float, K: float, dte: int, market_price: float,
                       option_type: str = "call") -> dict:
        """Return full Greeks dict given market mid-price."""
        T = max(dte, 0) / 365.0
        iv = cls.implied_vol(market_price, S, K, T, option_type)
        return {
            "delta": round(cls.delta(S, K, T, iv, option_type), 4),
            "gamma": round(cls.gamma(S, K, T, iv), 6),
            "theta": round(cls.theta(S, K, T, iv, option_type), 4),
            "vega":  round(cls.vega(S, K, T, iv), 4),
            "iv":    round(iv, 4),
        }


# ─── DATA STRUCTURES ─────────────────────────────────────────────────────────

@dataclass
class OptionsContract:
    """A single options leg."""
    ticker: str
    option_type: str          # "call" | "put"
    strike: float
    expiry: str               # "YYYY-MM-DD"
    dte: int
    premium: float            # mid-price per share
    bid: float
    ask: float
    spread_pct: float         # (ask - bid) / mid
    volume: int
    open_interest: int
    delta: float
    gamma: float
    theta: float
    vega: float
    iv: float


@dataclass
class OptionsStrategy:
    """Full options strategy recommendation."""
    ticker: str
    strategy_name: str        # LONG_CALL | LONG_PUT | BULL_CALL_SPREAD | …
    direction: str            # bullish | bearish | neutral
    iv_regime: str            # low | normal | high

    # Legs (leg2 = None for single-leg)
    leg1: Optional[OptionsContract] = None
    leg2: Optional[OptionsContract] = None

    # Net cost (positive = debit paid, negative = credit received per share)
    net_debit: float = 0.0
    net_credit: float = 0.0   # > 0 means you receive this

    # P&L
    max_profit: float = 0.0   # per contract (×100)
    max_loss: float = 0.0     # per contract (×100), positive number
    breakeven: float = 0.0    # underlying price at expiry to break even
    breakeven2: float = 0.0   # second breakeven for iron condors
    risk_reward: float = 0.0

    # Sizing
    contracts: int = 0
    total_cost: float = 0.0   # total premium outlay or margin requirement
    portfolio_risk_pct: float = 0.0

    # Exit triggers (premium values)
    stop_premium: float = 0.0    # stop if option/spread worth this
    target_premium: float = 0.0  # take-profit if worth this

    # Meta
    reasoning: str = ""
    is_actionable: bool = False
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        import dataclasses
        d = dataclasses.asdict(self)
        return d


# ─── OPTIONS SELECTOR ────────────────────────────────────────────────────────

class OptionsSelector:
    """
    Selects the optimal options strategy and contract given a directional
    stock signal and IV environment.
    """

    def __init__(self):
        self.cfg = OPTIONS_CFG

    # ── PUBLIC ENTRY POINT ───────────────────────────────────────────────────

    def select_strategy(
        self,
        ticker: str,
        underlying_price: float,
        stock_signal: str,       # "BUY" | "SELL" | "HOLD"
        iv_rank: float,          # 0–100
        confidence: float,       # 0–1
        portfolio_value: float = 100_000.0,
    ) -> OptionsStrategy:
        """
        Main entry point. Returns a fully-formed OptionsStrategy.
        """
        skip_base = OptionsStrategy(
            ticker=ticker,
            strategy_name="SKIP",
            direction="neutral",
            iv_regime=self._iv_regime(iv_rank),
        )

        # ── Confidence gate ──────────────────────────────────────────────────
        if confidence < 0.55:
            skip_base.rejection_reasons.append(
                f"Confidence {confidence:.0%} too low for options trade (min 55%)"
            )
            return skip_base

        # ── Pick strategy name ───────────────────────────────────────────────
        strategy_name, direction = self._choose_strategy(stock_signal, iv_rank)
        if strategy_name == "SKIP":
            skip_base.rejection_reasons.append(
                f"No suitable options strategy for signal={stock_signal}, IV rank={iv_rank:.0f}"
            )
            return skip_base

        iv_regime = self._iv_regime(iv_rank)

        # ── Fetch options chain ──────────────────────────────────────────────
        try:
            calls, puts, expirations = self._get_options_chain(ticker)
        except Exception as e:
            skip_base.rejection_reasons.append(f"Options chain fetch failed: {e}")
            return skip_base

        if not expirations:
            skip_base.rejection_reasons.append("No options expirations available")
            return skip_base

        # ── Select expiry ────────────────────────────────────────────────────
        expiry, dte = self._select_expiry(expirations)

        # ── Build the strategy ───────────────────────────────────────────────
        try:
            strategy = self._build_strategy(
                strategy_name, direction, iv_regime,
                ticker, underlying_price,
                calls, puts, expiry, dte,
                portfolio_value,
            )
        except Exception as e:
            logger.warning(f"Strategy build failed for {ticker}: {e}")
            skip_base.rejection_reasons.append(f"Strategy construction failed: {e}")
            return skip_base

        return strategy

    # ── STRATEGY SELECTION ───────────────────────────────────────────────────

    def _iv_regime(self, iv_rank: float) -> str:
        if iv_rank < self.cfg.iv_low_threshold:
            return "low"
        elif iv_rank < self.cfg.iv_high_threshold:
            return "normal"
        return "high"

    def _choose_strategy(self, signal: str, iv_rank: float) -> Tuple[str, str]:
        """Return (strategy_name, direction)."""
        if signal == "BUY":
            if iv_rank < self.cfg.iv_low_threshold:
                return "LONG_CALL", "bullish"
            elif iv_rank < self.cfg.iv_high_threshold:
                return "BULL_CALL_SPREAD", "bullish"
            else:
                return "BULL_PUT_SPREAD", "bullish"

        elif signal == "SELL":
            if iv_rank < self.cfg.iv_low_threshold:
                return "LONG_PUT", "bearish"
            elif iv_rank < self.cfg.iv_high_threshold:
                return "BEAR_PUT_SPREAD", "bearish"
            else:
                return "BEAR_CALL_SPREAD", "bearish"

        elif signal == "HOLD":
            if iv_rank >= self.cfg.iv_high_threshold:
                return "IRON_CONDOR", "neutral"

        return "SKIP", "neutral"

    # ── CHAIN FETCHING ───────────────────────────────────────────────────────

    def _get_options_chain(self, ticker: str):
        """Fetch calls + puts DataFrames and list of expiration strings."""
        t = yf.Ticker(ticker)
        expirations = list(t.options or [])
        if not expirations:
            return None, None, []
        # Fetch chain for the first 6 expirations (to let _select_expiry choose best DTE)
        return None, None, expirations   # lazy: chain fetched per-expiry below

    def _get_chain_for_expiry(self, ticker: str, expiry: str):
        """Fetch calls + puts for a specific expiry."""
        t = yf.Ticker(ticker)
        chain = t.option_chain(expiry)
        return chain.calls.copy(), chain.puts.copy()

    # ── EXPIRY SELECTION ─────────────────────────────────────────────────────

    def _select_expiry(self, expirations: List[str]) -> Tuple[str, int]:
        """Pick the expiry whose DTE is closest to target (30-45 days)."""
        target_dte = (self.cfg.target_dte_min + self.cfg.target_dte_max) // 2  # 33

        today = datetime.now().date()
        best_expiry = None
        best_dte = None
        best_diff = float("inf")

        for exp_str in expirations:
            try:
                exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
                dte = (exp_date - today).days
                if dte < self.cfg.target_dte_min:
                    continue   # too close
                diff = abs(dte - target_dte)
                if diff < best_diff:
                    best_diff = diff
                    best_expiry = exp_str
                    best_dte = dte
            except ValueError:
                continue

        # If nothing in range, fall back to nearest future expiry
        if best_expiry is None:
            for exp_str in expirations:
                try:
                    exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
                    dte = (exp_date - today).days
                    if dte > 7:
                        best_expiry = exp_str
                        best_dte = dte
                        break
                except ValueError:
                    continue

        return best_expiry, best_dte or 0

    # ── CONTRACT SELECTION ───────────────────────────────────────────────────

    def _find_best_contract(
        self,
        chain_df,
        underlying_price: float,
        option_type: str,   # "call" | "put"
        target_delta: float,
        dte: int,
    ) -> Optional[OptionsContract]:
        """
        Find the liquid contract whose BS delta is closest to target_delta.
        Applies liquidity filters: bid>0, bid-ask spread < 10%, vol>=10, OI>=100.
        """
        if chain_df is None or chain_df.empty:
            return None

        df = chain_df.copy()

        # Liquidity filters
        df = df[df["bid"] > 0]
        df = df[df["volume"].fillna(0) >= self.cfg.min_volume]
        df = df[df["openInterest"].fillna(0) >= self.cfg.min_open_interest]

        if df.empty:
            # Relax OI filter if nothing passes
            df = chain_df.copy()
            df = df[df["bid"] > 0]
            df = df[df["volume"].fillna(0) >= 5]
            if df.empty:
                return None

        T = max(dte, 1) / 365.0
        r = BlackScholes.RISK_FREE_RATE
        best_row = None
        best_diff = float("inf")

        for _, row in df.iterrows():
            K = float(row["strike"])
            bid = float(row.get("bid", 0))
            ask = float(row.get("ask", 0))
            mid = (bid + ask) / 2.0
            if mid <= 0:
                continue

            # Bid-ask spread filter
            spread_pct = (ask - bid) / mid if mid > 0 else 1.0
            if spread_pct > self.cfg.max_bid_ask_spread_pct:
                continue

            # Compute delta
            iv = float(row.get("impliedVolatility", 0.30))
            if iv <= 0 or iv > 5:
                iv = BlackScholes.implied_vol(mid, underlying_price, K, T, option_type)

            d = BlackScholes.delta(underlying_price, K, T, iv, option_type)
            abs_delta = abs(d)
            diff = abs(abs_delta - abs(target_delta))

            if diff < best_diff:
                best_diff = diff
                best_row = (row, K, bid, ask, mid, spread_pct, iv, d)

        if best_row is None:
            return None

        row, K, bid, ask, mid, spread_pct, iv, delta_val = best_row

        # Full Greeks
        T = max(dte, 1) / 365.0
        gamma  = BlackScholes.gamma(underlying_price, K, T, iv)
        theta  = BlackScholes.theta(underlying_price, K, T, iv, option_type)
        vega   = BlackScholes.vega(underlying_price, K, T, iv)

        return OptionsContract(
            ticker=chain_df.get("contractSymbol", [""])[0].split(option_type[0].upper())[0]
                   if hasattr(chain_df, "get") else "",
            option_type=option_type,
            strike=round(K, 2),
            expiry=str(row.get("contractSymbol", ""))[:10] or "N/A",
            dte=dte,
            premium=round(mid, 2),
            bid=round(bid, 2),
            ask=round(ask, 2),
            spread_pct=round(spread_pct, 4),
            volume=int(row.get("volume", 0) or 0),
            open_interest=int(row.get("openInterest", 0) or 0),
            delta=round(delta_val, 4),
            gamma=round(gamma, 6),
            theta=round(theta, 4),
            vega=round(vega, 4),
            iv=round(iv, 4),
        )

    # ── STRATEGY BUILDERS ────────────────────────────────────────────────────

    def _build_strategy(
        self, strategy_name: str, direction: str, iv_regime: str,
        ticker: str, underlying_price: float,
        calls, puts, expiry: str, dte: int,
        portfolio_value: float,
    ) -> OptionsStrategy:
        """Route to the correct builder."""

        # Fetch chain for selected expiry
        calls_df, puts_df = self._get_chain_for_expiry(ticker, expiry)

        if strategy_name == "LONG_CALL":
            return self._build_long_option(
                ticker, underlying_price, calls_df, "call",
                expiry, dte, iv_regime, direction, portfolio_value,
                target_delta=self.cfg.target_delta,
            )

        elif strategy_name == "LONG_PUT":
            return self._build_long_option(
                ticker, underlying_price, puts_df, "put",
                expiry, dte, iv_regime, direction, portfolio_value,
                target_delta=self.cfg.target_delta,
            )

        elif strategy_name == "BULL_CALL_SPREAD":
            long_leg = self._find_best_contract(
                calls_df, underlying_price, "call", 0.45, dte)
            short_leg = self._find_best_contract(
                calls_df, underlying_price, "call", 0.25, dte)
            if long_leg is None or short_leg is None or short_leg.strike <= long_leg.strike:
                return self._skip(ticker, iv_regime, "Could not find valid bull call spread legs")
            return self._build_debit_spread(
                ticker, long_leg, short_leg, "BULL_CALL_SPREAD",
                direction, iv_regime, portfolio_value, expiry,
            )

        elif strategy_name == "BEAR_PUT_SPREAD":
            long_leg = self._find_best_contract(
                puts_df, underlying_price, "put", -0.45, dte)
            short_leg = self._find_best_contract(
                puts_df, underlying_price, "put", -0.25, dte)
            if long_leg is None or short_leg is None or short_leg.strike >= long_leg.strike:
                return self._skip(ticker, iv_regime, "Could not find valid bear put spread legs")
            return self._build_debit_spread(
                ticker, long_leg, short_leg, "BEAR_PUT_SPREAD",
                direction, iv_regime, portfolio_value, expiry,
            )

        elif strategy_name == "BULL_PUT_SPREAD":
            short_leg = self._find_best_contract(
                puts_df, underlying_price, "put", -0.30, dte)
            long_leg = self._find_best_contract(
                puts_df, underlying_price, "put", -0.15, dte)
            if short_leg is None or long_leg is None or long_leg.strike >= short_leg.strike:
                return self._skip(ticker, iv_regime, "Could not find valid bull put spread legs")
            return self._build_credit_spread(
                ticker, short_leg, long_leg, "BULL_PUT_SPREAD",
                direction, iv_regime, portfolio_value, expiry,
            )

        elif strategy_name == "BEAR_CALL_SPREAD":
            short_leg = self._find_best_contract(
                calls_df, underlying_price, "call", 0.30, dte)
            long_leg = self._find_best_contract(
                calls_df, underlying_price, "call", 0.15, dte)
            if short_leg is None or long_leg is None or long_leg.strike <= short_leg.strike:
                return self._skip(ticker, iv_regime, "Could not find valid bear call spread legs")
            return self._build_credit_spread(
                ticker, short_leg, long_leg, "BEAR_CALL_SPREAD",
                direction, iv_regime, portfolio_value, expiry,
            )

        elif strategy_name == "IRON_CONDOR":
            return self._build_iron_condor(
                ticker, underlying_price, calls_df, puts_df,
                expiry, dte, iv_regime, portfolio_value,
            )

        return self._skip(ticker, iv_regime, f"Unknown strategy: {strategy_name}")

    # ── LONG OPTION ──────────────────────────────────────────────────────────

    def _build_long_option(
        self,
        ticker: str,
        underlying_price: float,
        chain_df,
        option_type: str,
        expiry: str,
        dte: int,
        iv_regime: str,
        direction: str,
        portfolio_value: float,
        target_delta: float = 0.45,
    ) -> OptionsStrategy:

        contract = self._find_best_contract(
            chain_df, underlying_price, option_type, target_delta, dte)

        if contract is None:
            return self._skip(ticker, iv_regime, f"No liquid {option_type} found for {expiry}")

        max_premium = portfolio_value * self.cfg.risk_pct_per_trade
        contracts = max(1, int(max_premium / (contract.premium * 100)))
        total_cost = round(contracts * contract.premium * 100, 2)
        portfolio_risk_pct = round(total_cost / portfolio_value, 4)

        strategy_name = "LONG_CALL" if option_type == "call" else "LONG_PUT"

        # P&L
        max_loss = round(contracts * contract.premium * 100, 2)
        if option_type == "call":
            breakeven = round(contract.strike + contract.premium, 2)
            max_profit = float("inf")   # theoretically unlimited
            max_profit_display = round(contracts * (underlying_price * 0.10) * 100, 2)
        else:
            breakeven = round(contract.strike - contract.premium, 2)
            max_profit = round(contracts * (contract.strike - 0) * 100, 2)  # to zero
            max_profit_display = round(contracts * contract.premium * 100 * 2, 2)

        # Stop/target premium levels
        stop_premium = round(contract.premium * (1 - self.cfg.long_stop_pct), 2)
        target_premium = round(contract.premium * (1 + self.cfg.long_target_pct), 2)

        reasoning = (
            f"{strategy_name.replace('_', ' ').title()} at ${contract.strike} strike, "
            f"expiring {expiry} ({dte} DTE). "
            f"Premium: ${contract.premium:.2f}/share (${total_cost:,.0f} total for {contracts} contract{'s' if contracts > 1 else ''}). "
            f"Delta: {contract.delta:.2f} | Theta: ${contract.theta:.2f}/day | "
            f"IV: {contract.iv:.0%}. "
            f"IV regime is {iv_regime} — debit strategy appropriate. "
            f"Breakeven at underlying ${breakeven:.2f}."
        )

        return OptionsStrategy(
            ticker=ticker,
            strategy_name=strategy_name,
            direction=direction,
            iv_regime=iv_regime,
            leg1=contract,
            net_debit=round(contract.premium, 2),
            max_profit=max_profit_display,
            max_loss=max_loss,
            breakeven=breakeven,
            risk_reward=round(max_profit_display / max_loss, 2) if max_loss > 0 else 0,
            contracts=contracts,
            total_cost=total_cost,
            portfolio_risk_pct=portfolio_risk_pct,
            stop_premium=stop_premium,
            target_premium=target_premium,
            reasoning=reasoning,
            is_actionable=True,
        )

    # ── DEBIT SPREAD ─────────────────────────────────────────────────────────

    def _build_debit_spread(
        self,
        ticker: str,
        long_leg: OptionsContract,
        short_leg: OptionsContract,
        strategy_name: str,
        direction: str,
        iv_regime: str,
        portfolio_value: float,
        expiry: str,
    ) -> OptionsStrategy:

        net_debit = round(long_leg.premium - short_leg.premium, 2)
        if net_debit <= 0:
            return self._skip(ticker, iv_regime, "Net debit is zero or negative — skipping spread")

        spread_width = round(abs(long_leg.strike - short_leg.strike), 2)
        max_profit_per_share = round(spread_width - net_debit, 2)
        max_loss_per_share = net_debit

        max_premium = portfolio_value * self.cfg.risk_pct_per_trade
        contracts = max(1, int(max_premium / (net_debit * 100)))
        total_cost = round(contracts * net_debit * 100, 2)
        portfolio_risk_pct = round(total_cost / portfolio_value, 4)

        max_profit = round(contracts * max_profit_per_share * 100, 2)
        max_loss   = round(contracts * max_loss_per_share * 100, 2)
        rr = round(max_profit / max_loss, 2) if max_loss > 0 else 0

        if "CALL" in strategy_name:
            breakeven = round(long_leg.strike + net_debit, 2)
        else:
            breakeven = round(long_leg.strike - net_debit, 2)

        # Stop at 75% of max loss, target at 50% of max profit
        stop_premium  = round(net_debit * 0.25, 2)   # spread worth this → stop
        target_premium = round(max_profit_per_share * 0.50 + net_debit, 2)

        reasoning = (
            f"{strategy_name.replace('_', ' ').title()}: "
            f"Buy ${long_leg.strike} / Sell ${short_leg.strike} {expiry} ({long_leg.dte} DTE). "
            f"Net debit: ${net_debit:.2f}/share (${total_cost:,.0f} for {contracts} spread{'s' if contracts > 1 else ''}). "
            f"Max profit: ${max_profit:,.0f} | Max loss: ${max_loss:,.0f} | R/R: {rr:.1f}:1. "
            f"Breakeven at underlying ${breakeven:.2f}. "
            f"IV regime is {iv_regime} — debit spread balances cost and leverage."
        )

        return OptionsStrategy(
            ticker=ticker,
            strategy_name=strategy_name,
            direction=direction,
            iv_regime=iv_regime,
            leg1=long_leg,
            leg2=short_leg,
            net_debit=net_debit,
            max_profit=max_profit,
            max_loss=max_loss,
            breakeven=breakeven,
            risk_reward=rr,
            contracts=contracts,
            total_cost=total_cost,
            portfolio_risk_pct=portfolio_risk_pct,
            stop_premium=stop_premium,
            target_premium=target_premium,
            reasoning=reasoning,
            is_actionable=True,
        )

    # ── CREDIT SPREAD ─────────────────────────────────────────────────────────

    def _build_credit_spread(
        self,
        ticker: str,
        short_leg: OptionsContract,
        long_leg: OptionsContract,
        strategy_name: str,
        direction: str,
        iv_regime: str,
        portfolio_value: float,
        expiry: str,
    ) -> OptionsStrategy:

        net_credit = round(short_leg.premium - long_leg.premium, 2)
        if net_credit <= 0:
            return self._skip(ticker, iv_regime, "Net credit is zero or negative — skipping credit spread")

        spread_width = round(abs(short_leg.strike - long_leg.strike), 2)
        max_loss_per_share  = round(spread_width - net_credit, 2)
        max_profit_per_share = net_credit

        max_premium = portfolio_value * self.cfg.risk_pct_per_trade
        contracts = max(1, int(max_premium / (max_loss_per_share * 100)))
        total_cost = round(contracts * max_loss_per_share * 100, 2)  # margin required
        portfolio_risk_pct = round(total_cost / portfolio_value, 4)

        max_profit = round(contracts * net_credit * 100, 2)
        max_loss   = round(contracts * max_loss_per_share * 100, 2)
        rr = round(max_profit / max_loss, 2) if max_loss > 0 else 0

        if "PUT" in strategy_name:
            breakeven = round(short_leg.strike - net_credit, 2)
        else:
            breakeven = round(short_leg.strike + net_credit, 2)

        # Credit spread exit: take profit at 50% of credit, stop at 200% of credit
        stop_premium   = round(net_credit * 3.0, 2)    # spread worth this → stop
        target_premium = round(net_credit * 0.50, 2)   # spread worth this → take profit

        reasoning = (
            f"{strategy_name.replace('_', ' ').title()} (credit spread): "
            f"Sell ${short_leg.strike} / Buy ${long_leg.strike} {expiry} ({short_leg.dte} DTE). "
            f"Net credit: ${net_credit:.2f}/share (${max_profit:,.0f} max profit for {contracts} spread{'s' if contracts > 1 else ''}). "
            f"Max loss: ${max_loss:,.0f} | R/R: {rr:.1f}:1. "
            f"Breakeven at underlying ${breakeven:.2f}. "
            f"High IV ({iv_regime}) regime — selling premium is advantageous."
        )

        return OptionsStrategy(
            ticker=ticker,
            strategy_name=strategy_name,
            direction=direction,
            iv_regime=iv_regime,
            leg1=short_leg,
            leg2=long_leg,
            net_credit=net_credit,
            max_profit=max_profit,
            max_loss=max_loss,
            breakeven=breakeven,
            risk_reward=rr,
            contracts=contracts,
            total_cost=total_cost,
            portfolio_risk_pct=portfolio_risk_pct,
            stop_premium=stop_premium,
            target_premium=target_premium,
            reasoning=reasoning,
            is_actionable=True,
        )

    # ── IRON CONDOR ──────────────────────────────────────────────────────────

    def _build_iron_condor(
        self,
        ticker: str,
        underlying_price: float,
        calls_df,
        puts_df,
        expiry: str,
        dte: int,
        iv_regime: str,
        portfolio_value: float,
    ) -> OptionsStrategy:
        """Iron condor = bull put spread + bear call spread."""

        # Put spread (below market)
        put_short = self._find_best_contract(puts_df, underlying_price, "put", -0.25, dte)
        put_long  = self._find_best_contract(puts_df, underlying_price, "put", -0.12, dte)

        # Call spread (above market)
        call_short = self._find_best_contract(calls_df, underlying_price, "call", 0.25, dte)
        call_long  = self._find_best_contract(calls_df, underlying_price, "call", 0.12, dte)

        if any(x is None for x in [put_short, put_long, call_short, call_long]):
            return self._skip(ticker, iv_regime, "Could not find all 4 iron condor legs")

        put_credit  = round(put_short.premium  - put_long.premium,  2)
        call_credit = round(call_short.premium - call_long.premium, 2)
        net_credit  = round(put_credit + call_credit, 2)

        if net_credit <= 0:
            return self._skip(ticker, iv_regime, "Iron condor net credit is zero")

        put_width  = round(abs(put_short.strike  - put_long.strike),  2)
        call_width = round(abs(call_short.strike - call_long.strike), 2)
        max_loss_per_share = round(max(put_width, call_width) - net_credit, 2)

        max_premium = portfolio_value * self.cfg.risk_pct_per_trade
        contracts = max(1, int(max_premium / (max_loss_per_share * 100)))
        total_cost = round(contracts * max_loss_per_share * 100, 2)
        portfolio_risk_pct = round(total_cost / portfolio_value, 4)

        max_profit = round(contracts * net_credit * 100, 2)
        max_loss   = round(contracts * max_loss_per_share * 100, 2)
        rr = round(max_profit / max_loss, 2) if max_loss > 0 else 0

        lower_be = round(put_short.strike  - net_credit, 2)
        upper_be = round(call_short.strike + net_credit, 2)

        # Stop at 200% of credit; target at 50% of credit
        stop_premium   = round(net_credit * 3.0,  2)
        target_premium = round(net_credit * 0.50, 2)

        reasoning = (
            f"Iron Condor: Put spread ${put_short.strike}/${put_long.strike} + "
            f"Call spread ${call_short.strike}/${call_long.strike}, expiry {expiry} ({dte} DTE). "
            f"Net credit: ${net_credit:.2f}/share (${max_profit:,.0f} max profit for {contracts} condor{'s' if contracts > 1 else ''}). "
            f"Max loss: ${max_loss:,.0f} | R/R: {rr:.1f}:1. "
            f"Profit range: ${lower_be:.2f} – ${upper_be:.2f} (± {round((upper_be - lower_be)/2/underlying_price*100, 1)}% from current price). "
            f"High IV ({iv_regime}) regime — selling volatility premium."
        )

        return OptionsStrategy(
            ticker=ticker,
            strategy_name="IRON_CONDOR",
            direction="neutral",
            iv_regime=iv_regime,
            leg1=put_short,    # put short leg (primary display)
            leg2=call_short,   # call short leg
            net_credit=net_credit,
            max_profit=max_profit,
            max_loss=max_loss,
            breakeven=lower_be,
            breakeven2=upper_be,
            risk_reward=rr,
            contracts=contracts,
            total_cost=total_cost,
            portfolio_risk_pct=portfolio_risk_pct,
            stop_premium=stop_premium,
            target_premium=target_premium,
            reasoning=reasoning,
            is_actionable=True,
        )

    # ── HELPERS ──────────────────────────────────────────────────────────────

    def _skip(self, ticker: str, iv_regime: str, reason: str) -> OptionsStrategy:
        return OptionsStrategy(
            ticker=ticker,
            strategy_name="SKIP",
            direction="neutral",
            iv_regime=iv_regime,
            is_actionable=False,
            rejection_reasons=[reason],
        )
