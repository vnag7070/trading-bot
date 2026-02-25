"""
data/features.py
Computes all technical features from OHLCV data.
Uses pandas-ta for indicator calculations.
"""
import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Optional
from loguru import logger
from config.settings import TECH


class FeatureEngineer:
    """Transforms raw OHLCV into ML-ready feature set."""

    def __init__(self):
        self.cfg = TECH

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute full feature set. Returns enriched DataFrame."""
        if df.empty or len(df) < 50:
            logger.warning("Insufficient data for feature computation")
            return df

        df = df.copy()

        df = self._add_ema_features(df)
        df = self._add_momentum_features(df)
        df = self._add_volatility_features(df)
        df = self._add_volume_features(df)
        df = self._add_structure_features(df)
        df = self._add_candle_features(df)
        df = self._add_lag_features(df)

        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        return df

    # ─── EMA / TREND ────────────────────────────────────────────
    def _add_ema_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df[f"ema_{self.cfg.ema_short}"] = ta.ema(df["close"], self.cfg.ema_short)
        df[f"ema_{self.cfg.ema_mid}"] = ta.ema(df["close"], self.cfg.ema_mid)
        df[f"ema_{self.cfg.ema_long}"] = ta.ema(df["close"], self.cfg.ema_long)
        df[f"ema_{self.cfg.ema_trend}"] = ta.ema(df["close"], self.cfg.ema_trend)

        # EMA stack alignment score (0-4: how many EMAs are in bullish order)
        df["ema_stack_score"] = (
            (df["close"] > df[f"ema_{self.cfg.ema_short}"]).astype(int) +
            (df[f"ema_{self.cfg.ema_short}"] > df[f"ema_{self.cfg.ema_mid}"]).astype(int) +
            (df[f"ema_{self.cfg.ema_mid}"] > df[f"ema_{self.cfg.ema_long}"]).astype(int) +
            (df[f"ema_{self.cfg.ema_long}"] > df[f"ema_{self.cfg.ema_trend}"]).astype(int)
        )

        # Distance from key EMAs (normalized)
        df["dist_ema50"] = (df["close"] - df[f"ema_{self.cfg.ema_long}"]) / df[f"ema_{self.cfg.ema_long}"]
        df["dist_ema200"] = (df["close"] - df[f"ema_{self.cfg.ema_trend}"]) / df[f"ema_{self.cfg.ema_trend}"]

        # Golden/Death cross
        df["golden_cross"] = (
            (df[f"ema_{self.cfg.ema_long}"] > df[f"ema_{self.cfg.ema_trend}"]) &
            (df[f"ema_{self.cfg.ema_long}"].shift(1) <= df[f"ema_{self.cfg.ema_trend}"].shift(1))
        ).astype(int)
        df["death_cross"] = (
            (df[f"ema_{self.cfg.ema_long}"] < df[f"ema_{self.cfg.ema_trend}"]) &
            (df[f"ema_{self.cfg.ema_long}"].shift(1) >= df[f"ema_{self.cfg.ema_trend}"].shift(1))
        ).astype(int)

        # ADX — trend strength
        adx = ta.adx(df["high"], df["low"], df["close"], self.cfg.adx_period)
        if adx is not None:
            df["adx"] = adx.iloc[:, 0]
            df["dmp"] = adx.iloc[:, 1]  # +DI
            df["dmn"] = adx.iloc[:, 2]  # -DI

        return df

    # ─── MOMENTUM ───────────────────────────────────────────────
    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # RSI
        df["rsi"] = ta.rsi(df["close"], self.cfg.rsi_period)
        df["rsi_oversold"] = (df["rsi"] < self.cfg.rsi_oversold).astype(int)
        df["rsi_overbought"] = (df["rsi"] > self.cfg.rsi_overbought).astype(int)

        # MACD
        macd = ta.macd(df["close"], self.cfg.macd_fast, self.cfg.macd_slow, self.cfg.macd_signal)
        if macd is not None:
            df["macd"] = macd.iloc[:, 0]
            df["macd_hist"] = macd.iloc[:, 1]
            df["macd_signal_line"] = macd.iloc[:, 2]

        # MACD cross signals
        df["macd_bullish_cross"] = (
            (df["macd"] > df["macd_signal_line"]) &
            (df["macd"].shift(1) <= df["macd_signal_line"].shift(1))
        ).astype(int)
        df["macd_bearish_cross"] = (
            (df["macd"] < df["macd_signal_line"]) &
            (df["macd"].shift(1) >= df["macd_signal_line"].shift(1))
        ).astype(int)

        # Rate of Change
        df["roc_5"] = ta.roc(df["close"], 5)
        df["roc_10"] = ta.roc(df["close"], 10)
        df["roc_20"] = ta.roc(df["close"], 20)

        # Stochastic
        stoch = ta.stoch(df["high"], df["low"], df["close"])
        if stoch is not None:
            df["stoch_k"] = stoch.iloc[:, 0]
            df["stoch_d"] = stoch.iloc[:, 1]

        return df

    # ─── VOLATILITY ─────────────────────────────────────────────
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # ATR
        df["atr"] = ta.atr(df["high"], df["low"], df["close"], self.cfg.atr_period)
        df["atr_pct"] = df["atr"] / df["close"]   # normalized ATR

        # ATR expansion (is today's ATR higher than 10-day avg?)
        df["atr_expanding"] = (df["atr"] > df["atr"].rolling(10).mean()).astype(int)

        # Bollinger Bands
        bb = ta.bbands(df["close"], self.cfg.bb_period, self.cfg.bb_std)
        if bb is not None:
            df["bb_lower"] = bb.iloc[:, 0]
            df["bb_mid"] = bb.iloc[:, 1]
            df["bb_upper"] = bb.iloc[:, 2]
            df["bb_pct"] = bb.iloc[:, 4]   # %B
            df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]

        # Historical volatility (20-day)
        df["hist_vol"] = df["close"].pct_change().rolling(20).std() * np.sqrt(252)

        return df

    # ─── VOLUME ─────────────────────────────────────────────────
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["vol_avg_20"] = df["volume"].rolling(self.cfg.volume_avg_period).mean()
        df["rel_volume"] = df["volume"] / df["vol_avg_20"]
        df["vol_confirmed"] = (df["rel_volume"] >= self.cfg.volume_confirm_ratio).astype(int)

        # OBV
        df["obv"] = ta.obv(df["close"], df["volume"])
        df["obv_ema"] = ta.ema(df["obv"], 20)
        df["obv_trend"] = (df["obv"] > df["obv_ema"]).astype(int)

        # VWAP approximation (daily)
        df["vwap"] = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()
        df["above_vwap"] = (df["close"] > df["vwap"]).astype(int)

        return df

    # ─── PRICE STRUCTURE ────────────────────────────────────────
    def _add_structure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # 52-week high/low proximity
        df["high_52w"] = df["close"].rolling(252, min_periods=1).max()
        df["low_52w"] = df["close"].rolling(252, min_periods=1).min()
        df["dist_52w_high"] = (df["close"] - df["high_52w"]) / df["high_52w"]
        df["dist_52w_low"] = (df["close"] - df["low_52w"]) / df["low_52w"]

        # Swing highs/lows (simple pivot detection)
        df["swing_high"] = (
            (df["high"] > df["high"].shift(1)) &
            (df["high"] > df["high"].shift(-1))
        ).astype(int)
        df["swing_low"] = (
            (df["low"] < df["low"].shift(1)) &
            (df["low"] < df["low"].shift(-1))
        ).astype(int)

        # Higher highs / higher lows trend
        rolling_max = df["high"].rolling(20).max()
        rolling_min = df["low"].rolling(20).min()
        df["trend_up"] = (
            (rolling_max > rolling_max.shift(10)) &
            (rolling_min > rolling_min.shift(10))
        ).astype(int)

        return df

    # ─── CANDLE PATTERNS ────────────────────────────────────────
    def _add_candle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["body"] = df["close"] - df["open"]
        df["body_pct"] = df["body"] / df["open"]
        df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
        df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
        df["total_range"] = df["high"] - df["low"]

        # Doji
        df["is_doji"] = (abs(df["body_pct"]) < 0.001).astype(int)

        # Engulfing patterns
        df["bull_engulf"] = (
            (df["body"] > 0) &
            (df["open"] < df["close"].shift(1)) &
            (df["close"] > df["open"].shift(1))
        ).astype(int)
        df["bear_engulf"] = (
            (df["body"] < 0) &
            (df["open"] > df["close"].shift(1)) &
            (df["close"] < df["open"].shift(1))
        ).astype(int)

        return df

    # ─── LAG FEATURES ───────────────────────────────────────────
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for lag in [1, 2, 3, 5]:
            df[f"return_{lag}d"] = df["close"].pct_change(lag)

        df["drawdown_from_peak"] = (
            (df["close"] - df["close"].rolling(20).max()) /
            df["close"].rolling(20).max()
        )

        return df

    # ─── GET LATEST ROW AS DICT ──────────────────────────────────
    def get_latest_features(self, df: pd.DataFrame) -> dict:
        """Return the most recent row as a flat feature dict."""
        enriched = self.compute_all(df)
        if enriched.empty:
            return {}
        return enriched.iloc[-1].to_dict()
