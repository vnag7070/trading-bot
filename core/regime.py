"""
core/regime.py
Market regime detection — bullish / bearish / sideways.
Uses EMA crossover + ADX for primary, HMM for secondary confirmation.
"""
import pandas as pd
import numpy as np
from typing import Tuple
from loguru import logger

try:
    from hmmlearn import hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    logger.warning("hmmlearn not available — using EMA-only regime detection")

from config.settings import TECH, REGIME_BULLISH, REGIME_BEARISH, REGIME_SIDEWAYS


class RegimeDetector:
    """Detects current market regime from SPY or any ticker."""

    def __init__(self):
        self.hmm_model = None

    # ─── PRIMARY: EMA + ADX ─────────────────────────────────────
    def detect_ema_regime(self, df: pd.DataFrame) -> str:
        """
        Rule-based regime using EMA crossover and ADX.
        Returns: 'bullish' | 'bearish' | 'sideways'
        """
        if df.empty or len(df) < TECH.ema_trend:
            return REGIME_SIDEWAYS

        latest = df.iloc[-1]

        ema_50 = df["close"].ewm(span=TECH.ema_long, adjust=False).mean().iloc[-1]
        ema_200 = df["close"].ewm(span=TECH.ema_trend, adjust=False).mean().iloc[-1]

        # ADX for trend strength
        try:
            adx_val = float(latest.get("adx", 20))
        except (TypeError, KeyError):
            adx_val = 20

        trending = adx_val >= 25

        if ema_50 > ema_200 and trending:
            return REGIME_BULLISH
        elif ema_50 < ema_200 and trending:
            return REGIME_BEARISH
        else:
            # Weak trend or crossover zone
            if ema_50 > ema_200:
                return REGIME_BULLISH   # Mild bullish
            elif ema_50 < ema_200:
                return REGIME_BEARISH
            return REGIME_SIDEWAYS

    # ─── SECONDARY: HMM ─────────────────────────────────────────
    def fit_hmm(self, df: pd.DataFrame, n_states: int = 3):
        """Fit a 3-state Gaussian HMM on log returns + volatility."""
        if not HMM_AVAILABLE or len(df) < 100:
            return

        returns = np.log(df["close"] / df["close"].shift(1)).dropna()
        vol = returns.rolling(5).std().dropna()
        min_len = min(len(returns), len(vol))
        X = np.column_stack([returns[-min_len:], vol[-min_len:]])

        try:
            model = hmm.GaussianHMM(
                n_components=n_states,
                covariance_type="diag",
                n_iter=200,
                random_state=42
            )
            model.fit(X)
            self.hmm_model = model
            logger.info("HMM fitted successfully")
        except Exception as e:
            logger.warning(f"HMM fit failed: {e}")

    def detect_hmm_regime(self, df: pd.DataFrame) -> str:
        """Use HMM to infer regime. Falls back to EMA if HMM unavailable."""
        if self.hmm_model is None:
            return self.detect_ema_regime(df)

        try:
            returns = np.log(df["close"] / df["close"].shift(1)).dropna()
            vol = returns.rolling(5).std().dropna()
            min_len = min(len(returns), len(vol))
            X = np.column_stack([returns[-min_len:], vol[-min_len:]])

            states = self.hmm_model.predict(X)
            current_state = states[-1]

            # Map state index to regime by mean return
            means = self.hmm_model.means_[:, 0]   # mean returns per state
            sorted_states = np.argsort(means)      # ascending by return

            if current_state == sorted_states[2]:   # highest mean return
                return REGIME_BULLISH
            elif current_state == sorted_states[0]:  # lowest mean return
                return REGIME_BEARISH
            else:
                return REGIME_SIDEWAYS

        except Exception as e:
            logger.warning(f"HMM predict failed: {e}")
            return self.detect_ema_regime(df)

    # ─── FULL REGIME ANALYSIS ────────────────────────────────────
    def get_regime(self, df: pd.DataFrame, use_hmm: bool = True) -> Tuple[str, float]:
        """
        Returns (regime_str, confidence_score).
        confidence_score: 0.0-1.0
        """
        ema_regime = self.detect_ema_regime(df)

        if use_hmm and HMM_AVAILABLE and len(df) >= 100:
            if self.hmm_model is None:
                self.fit_hmm(df)
            hmm_regime = self.detect_hmm_regime(df)

            # Agreement boosts confidence
            if ema_regime == hmm_regime:
                confidence = 0.85
                regime = ema_regime
            else:
                # Disagreement → lower confidence, trust EMA
                confidence = 0.55
                regime = ema_regime
        else:
            regime = ema_regime
            confidence = 0.70

        logger.info(f"Regime detected: {regime} (confidence: {confidence:.0%})")
        return regime, confidence

    # ─── SPY REGIME (market-wide filter) ─────────────────────────
    def get_spy_regime(self, spy_df: pd.DataFrame) -> str:
        """Simplified SPY regime for use as a macro filter."""
        regime, _ = self.get_regime(spy_df, use_hmm=False)
        return regime
