"""
models/signal_model.py
XGBoost ensemble model for trade signal generation.
Outputs: BUY / SELL / HOLD + confidence score.
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, Optional, List, Dict, Any
from loguru import logger

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score
from config.settings import MODEL_CFG, BUY_THRESHOLD, SELL_THRESHOLD


# ─── Feature columns used for ML ────────────────────────────
FEATURE_COLS = [
    "ema_stack_score", "dist_ema50", "dist_ema200",
    "adx", "dmp", "dmn",
    "rsi", "rsi_oversold", "rsi_overbought",
    "macd_hist", "macd_bullish_cross", "macd_bearish_cross",
    "roc_5", "roc_10", "roc_20",
    "stoch_k", "stoch_d",
    "atr_pct", "atr_expanding",
    "bb_pct", "bb_width",
    "hist_vol",
    "rel_volume", "vol_confirmed", "obv_trend", "above_vwap",
    "dist_52w_high", "dist_52w_low",
    "trend_up",
    "body_pct", "bull_engulf", "bear_engulf", "is_doji",
    "return_1d", "return_2d", "return_3d", "return_5d",
    "drawdown_from_peak",
    "golden_cross", "death_cross",
]


class SignalModel:
    """
    XGBoost classifier: predicts BUY=2, HOLD=1, SELL=0.
    Falls back to rule-based scoring if model not fitted.
    """

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = FEATURE_COLS
        self.is_trained = False

        if XGB_AVAILABLE and os.path.exists(MODEL_CFG.model_path):
            self._load_model()

    # ─── TRAINING ────────────────────────────────────────────────
    def prepare_labels(
        self,
        df: pd.DataFrame,
        forward_days: int = 5,
        buy_threshold: float = 0.02,
        sell_threshold: float = -0.01,
    ) -> pd.Series:
        """
        Generate labels from forward returns.
        BUY=2 if forward return > buy_threshold,
        SELL=0 if < sell_threshold, else HOLD=1.
        """
        fwd_return = df["close"].pct_change(forward_days).shift(-forward_days)

        labels = pd.Series(1, index=df.index)
        labels[fwd_return > buy_threshold] = 2
        labels[fwd_return < sell_threshold] = 0
        return labels

    def train(
        self,
        df: pd.DataFrame,
        forward_days: int = 5,
        buy_threshold: float = 0.02,
        sell_threshold: float = -0.01,
    ) -> Dict[str, Any]:
        """Train XGBoost on historical feature data and return diagnostics."""
        if not XGB_AVAILABLE:
            logger.warning("XGBoost not available — using rule-based scoring only")
            return {"trained": False, "reason": "xgboost_unavailable"}

        available_cols = [c for c in self.feature_cols if c in df.columns]
        if len(available_cols) < 10:
            logger.error("Insufficient feature columns for training")
            return {"trained": False, "reason": "insufficient_features"}

        labels = self.prepare_labels(
            df,
            forward_days=forward_days,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
        )
        X = df[available_cols].copy()
        y = labels

        # Align lengths
        valid_idx = X.dropna().index.intersection(y.dropna().index)
        X = X.loc[valid_idx]
        y = y.loc[valid_idx]

        if len(X) < MODEL_CFG.min_train_samples:
            logger.warning(f"Only {len(X)} samples — need {MODEL_CFG.min_train_samples}+")
            return {"trained": False, "reason": "insufficient_samples", "samples": int(len(X))}

        # Time-series split (no data leakage)
        split_idx = int(len(X) * MODEL_CFG.train_test_split)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )

        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=False,
        )

        y_pred = self.model.predict(X_test_scaled)
        report = classification_report(y_test, y_pred,
                                        target_names=["SELL", "HOLD", "BUY"])
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        logger.info(f"Model trained:\n{report}")

        self.feature_cols = available_cols
        self.is_trained = True
        self._save_model()

        return {
            "trained": True,
            "samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "forward_days": forward_days,
            "buy_threshold": buy_threshold,
            "sell_threshold": sell_threshold,
        }

    # ─── PREDICTION ──────────────────────────────────────────────
    def predict(self, features: dict) -> Tuple[str, float]:
        """
        Returns (signal, confidence) using ML model if available,
        else falls back to rule-based scoring.
        """
        if self.is_trained and XGB_AVAILABLE:
            return self._ml_predict(features)
        else:
            return self._rule_based_predict(features)

    def _ml_predict(self, features: dict) -> Tuple[str, float]:
        """XGBoost prediction."""
        try:
            row = pd.DataFrame([features])
            available = [c for c in self.feature_cols if c in row.columns]
            row = row[available].fillna(0)
            X = self.scaler.transform(row)

            proba = self.model.predict_proba(X)[0]
            pred_class = np.argmax(proba)
            confidence = float(proba[pred_class])

            signal_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
            signal = signal_map[pred_class]

            return signal, confidence

        except Exception as e:
            logger.warning(f"ML predict failed: {e} — falling back to rules")
            return self._rule_based_predict(features)

    def _rule_based_predict(self, features: dict) -> Tuple[str, float]:
        """
        Scoring engine: 0-10 per dimension.
        Returns signal + confidence based on composite score.
        """
        scores = self._compute_technical_scores(features)
        total = scores["total"]

        if total >= BUY_THRESHOLD:
            signal = "BUY"
            confidence = min(0.95, 0.55 + (total - BUY_THRESHOLD) * 0.08)
        elif total <= SELL_THRESHOLD:
            signal = "SELL"
            confidence = min(0.95, 0.55 + (SELL_THRESHOLD - total) * 0.08)
        else:
            signal = "HOLD"
            confidence = 0.60 + abs(total - 5.0) * 0.02

        return signal, round(confidence, 3)

    # ─── TECHNICAL SCORING ──────────────────────────────────────
    def _compute_technical_scores(self, f: dict) -> dict:
        """Score each technical dimension 0-10."""

        # 1. Trend alignment
        ema_stack = f.get("ema_stack_score", 2)
        trend_score = min(10, ema_stack * 2.5)

        # 2. Momentum
        rsi = f.get("rsi", 50)
        macd_cross = f.get("macd_bullish_cross", 0) * 3
        macd_hist = 1 if f.get("macd_hist", 0) > 0 else 0
        roc = f.get("roc_5", 0)
        momentum_score = min(10, max(0,
            (rsi - 30) / 70 * 5 +
            macd_cross +
            macd_hist * 2 +
            (1 if roc > 0 else -1)
        ))

        # 3. Volume confirmation
        rel_vol = f.get("rel_volume", 1.0)
        vol_conf = f.get("vol_confirmed", 0)
        obv_trend = f.get("obv_trend", 0)
        volume_score = min(10, max(0,
            (rel_vol - 0.5) * 4 +
            vol_conf * 2 +
            obv_trend * 2
        ))

        # 4. Volatility context
        atr_expanding = f.get("atr_expanding", 0)
        bb_pct = f.get("bb_pct", 0.5)
        hist_vol = f.get("hist_vol", 0.3)
        # Low volatility with expanding ATR is bullish setup
        vol_score = min(10, max(0,
            5 +
            atr_expanding * 2 +
            (1 - min(hist_vol, 1)) * 3
        ))

        # 5. Key level proximity
        dist_52w_high = f.get("dist_52w_high", -0.1)
        dist_52w_low = f.get("dist_52w_low", 0.2)
        above_vwap = f.get("above_vwap", 0)
        trend_up = f.get("trend_up", 0)
        key_level_score = min(10, max(0,
            5 +
            (1 + dist_52w_high) * 3 +   # closer to 52w high = better
            above_vwap * 2 +
            trend_up * 1.5
        ))

        total = (
            trend_score * 0.25 +
            momentum_score * 0.25 +
            volume_score * 0.20 +
            vol_score * 0.15 +
            key_level_score * 0.15
        )

        return {
            "trend": round(trend_score, 1),
            "momentum": round(momentum_score, 1),
            "volume": round(volume_score, 1),
            "volatility": round(vol_score, 1),
            "key_levels": round(key_level_score, 1),
            "total": round(total, 2),
        }

    def get_feature_importance(self) -> Optional[dict]:
        """Return top features by importance."""
        if not self.is_trained or self.model is None:
            return None
        importance = self.model.feature_importances_
        return dict(sorted(
            zip(self.feature_cols, importance),
            key=lambda x: x[1], reverse=True
        ))

    # ─── PERSISTENCE ─────────────────────────────────────────────
    def _save_model(self):
        os.makedirs(os.path.dirname(MODEL_CFG.model_path) or ".", exist_ok=True)
        if self.model:
            self.model.save_model(MODEL_CFG.model_path)
            # Save feature list alongside
            meta_path = MODEL_CFG.model_path.replace(".json", "_meta.json")
            with open(meta_path, "w") as f:
                json.dump({"feature_cols": self.feature_cols}, f)
            logger.info(f"Model saved to {MODEL_CFG.model_path}")

    def _load_model(self):
        try:
            self.model = xgb.XGBClassifier()
            self.model.load_model(MODEL_CFG.model_path)
            meta_path = MODEL_CFG.model_path.replace(".json", "_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                    self.feature_cols = meta.get("feature_cols", FEATURE_COLS)
            self.is_trained = True
            logger.info(f"Model loaded from {MODEL_CFG.model_path}")
        except Exception as e:
            logger.warning(f"Could not load model: {e}")
