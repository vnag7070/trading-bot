"""
data/fetcher.py
Fetches OHLCV, options data, VIX, and earnings calendar.
Supports yfinance (free) and Polygon.io (paid/accurate).
"""
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from loguru import logger
from config.settings import API, TECH


class MarketDataFetcher:
    """Primary data fetcher using yfinance with Polygon fallback."""

    def __init__(self):
        self.polygon_key = API.polygon_key
        self.session_cache: Dict[str, pd.DataFrame] = {}

    # ─── OHLCV ──────────────────────────────────────────────────
    def get_ohlcv(self, ticker: str, days: int = None) -> pd.DataFrame:
        """Fetch daily OHLCV. Returns cleaned DataFrame."""
        if days is None:
            days = TECH.lookback_days + 50  # buffer

        cache_key = f"{ticker}_{days}"
        if cache_key in self.session_cache:
            return self.session_cache[cache_key]

        try:
            end = datetime.now() + timedelta(days=1)   # +1 so today's bar is included
            start = end - timedelta(days=int(days * 1.5))  # extra for holidays

            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(start=start.strftime("%Y-%m-%d"),
                                     end=end.strftime("%Y-%m-%d"),
                                     interval="1d")

            if df.empty:
                logger.warning(f"No data returned for {ticker}")
                return pd.DataFrame()

            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.columns = ["open", "high", "low", "close", "volume"]
            df.index = pd.to_datetime(df.index)
            df = df.dropna()
            df = df.tail(days)

            self.session_cache[cache_key] = df
            logger.info(f"Fetched {len(df)} rows for {ticker}")
            return df

        except Exception as e:
            logger.error(f"Failed to fetch OHLCV for {ticker}: {e}")
            return pd.DataFrame()

    # ─── VIX ────────────────────────────────────────────────────
    def get_vix(self) -> float:
        """Return current VIX level."""
        try:
            vix = yf.Ticker("^VIX")
            hist = vix.history(period="5d")
            if hist.empty:
                return 20.0
            return float(hist["Close"].iloc[-1])
        except Exception as e:
            logger.warning(f"VIX fetch failed: {e}. Defaulting to 20.")
            return 20.0

    # ─── OPTIONS DATA ────────────────────────────────────────────
    def get_options_data(self, ticker: str) -> Dict[str, Any]:
        """Fetch put/call ratio and IV rank."""
        result = {
            "put_call_ratio": 1.0,
            "iv_rank": 50.0,
            "implied_volatility": 0.30,
            "high_risk_flag": False,
        }
        try:
            ticker_obj = yf.Ticker(ticker)
            opts = ticker_obj.options

            if not opts:
                return result

            # Use a ~30-DTE expiry for representative IV (not nearest/0-DTE)
            today = datetime.now().date()
            target_exp = None
            for exp_str in opts:
                try:
                    exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
                    dte = (exp_date - today).days
                    if dte >= 20:
                        target_exp = exp_str
                        break
                except ValueError:
                    continue
            if target_exp is None:
                target_exp = opts[-1]   # fallback to furthest available

            chain = ticker_obj.option_chain(target_exp)

            call_vol = chain.calls["volume"].sum()
            put_vol = chain.puts["volume"].sum()
            result["put_call_ratio"] = round(put_vol / max(call_vol, 1), 3)

            # Rough IV from ATM options (use fast_info.last_price, not .get())
            try:
                current_price = ticker_obj.fast_info.last_price or 0
            except Exception:
                current_price = 0

            if current_price > 0:
                atm_calls = chain.calls[
                    (chain.calls["strike"] >= current_price * 0.98) &
                    (chain.calls["strike"] <= current_price * 1.02)
                ]
                if not atm_calls.empty:
                    result["implied_volatility"] = float(
                        atm_calls["impliedVolatility"].mean()
                    )

            # IV Rank: map annualized IV to 0-100 scale
            # (0.15 = 15% IV → rank 15, 0.40 = 40% → rank 40, capped at 100)
            hist_iv = result["implied_volatility"]
            result["iv_rank"] = min(100.0, hist_iv * 100)
            result["high_risk_flag"] = result["iv_rank"] > 50

            return result

        except Exception as e:
            logger.warning(f"Options fetch failed for {ticker}: {e}")
            return result

    # ─── EARNINGS CALENDAR ──────────────────────────────────────
    def get_earnings_info(self, ticker: str) -> Dict[str, Any]:
        """Check if earnings are within 10 days."""
        result = {
            "has_upcoming_earnings": False,
            "days_to_earnings": 999,
            "earnings_date": None,
        }
        try:
            ticker_obj = yf.Ticker(ticker)
            cal = ticker_obj.calendar

            if cal is None or cal.empty:
                return result

            # calendar is a DataFrame with columns as dates
            dates = cal.columns.tolist()
            if dates:
                next_earnings = pd.to_datetime(dates[0])
                days_away = (next_earnings - datetime.now()).days
                result["has_upcoming_earnings"] = 0 <= days_away <= 10
                result["days_to_earnings"] = max(0, days_away)
                result["earnings_date"] = next_earnings.strftime("%Y-%m-%d")

            return result

        except Exception as e:
            logger.warning(f"Earnings fetch failed for {ticker}: {e}")
            return result

    # ─── NEWS SENTIMENT (placeholder — hook in FinBERT) ─────────
    def get_news_sentiment(self, ticker: str) -> float:
        """
        Returns sentiment score -1.0 (very bearish) to 1.0 (very bullish).
        Replace with FinBERT pipeline for production.
        """
        try:
            ticker_obj = yf.Ticker(ticker)
            news = ticker_obj.news or []

            if not news:
                return 0.0

            # Naive sentiment: positive words in titles
            positive_words = {"beats", "surges", "record", "growth",
                               "up", "gain", "strong", "bullish", "buy"}
            negative_words = {"misses", "drops", "falls", "loss",
                               "down", "weak", "bearish", "sell", "cut"}

            score = 0.0
            count = len(news[:10])  # last 10 articles

            for article in news[:10]:
                title = article.get("title", "").lower()
                pos = sum(1 for w in positive_words if w in title)
                neg = sum(1 for w in negative_words if w in title)
                score += (pos - neg)

            return max(-1.0, min(1.0, score / max(count, 1)))

        except Exception as e:
            logger.warning(f"Sentiment fetch failed for {ticker}: {e}")
            return 0.0

    # ─── FULL SNAPSHOT ──────────────────────────────────────────
    def get_full_snapshot(self, ticker: str) -> Dict[str, Any]:
        """One-shot fetch of all data needed for signal generation."""
        logger.info(f"Fetching full snapshot for {ticker}")
        return {
            "ticker": ticker,
            "ohlcv": self.get_ohlcv(ticker),
            "vix": self.get_vix(),
            "options": self.get_options_data(ticker),
            "earnings": self.get_earnings_info(ticker),
            "sentiment": self.get_news_sentiment(ticker),
            "timestamp": datetime.now().isoformat(),
        }
