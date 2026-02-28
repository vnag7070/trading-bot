"""
core/model_workbench.py
End-to-end model builder workflow with customization, diagnostics, and validation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import json
import numpy as np
import pandas as pd

from loguru import logger

from data.fetcher import MarketDataFetcher
from data.features import FeatureEngineer
from models.signal_model import SignalModel
from backtest.backtester import Backtester, BacktestConfig


@dataclass
class ModelSpec:
    tickers: List[str]
    lookback_years: int = 3
    forward_days: int = 5
    buy_label_threshold: float = 0.02
    sell_label_threshold: float = -0.01
    min_confidence: float = 0.65
    allow_shorts: bool = False
    signal_every_n_days: int = 1
    max_holding_days: int = 20
    commission_bps: float = 1.0
    slippage_bps: float = 2.0


class ModelWorkbench:
    """Builds, validates, and documents strategy models from repo components."""

    def __init__(self):
        self.fetcher = MarketDataFetcher()
        self.engineer = FeatureEngineer()
        self.model = SignalModel()
        self.backtester = Backtester()

    def _load_training_frame(self, tickers: List[str], lookback_years: int) -> pd.DataFrame:
        frames = []
        days = int(lookback_years * 365) + 120
        for ticker in tickers:
            raw = self.fetcher.get_ohlcv(ticker, days=days)
            if raw.empty:
                continue
            enriched = self.engineer.compute_all(raw)
            if enriched.empty:
                continue
            enriched["ticker"] = ticker
            frames.append(enriched)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames).sort_index()

    def _leakage_check(self, df: pd.DataFrame, feature_cols: List[str], forward_days: int) -> Dict[str, Any]:
        if df.empty:
            return {"ok": False, "reason": "empty_df", "suspicious_features": []}

        target = df["close"].pct_change(forward_days).shift(-forward_days)
        suspicious = []
        for col in feature_cols:
            if col not in df.columns:
                continue
            corr = df[col].corr(target)
            if corr is not None and abs(corr) > 0.35:
                suspicious.append({"feature": col, "abs_corr": round(abs(float(corr)), 4)})

        suspicious = sorted(suspicious, key=lambda x: x["abs_corr"], reverse=True)
        return {
            "ok": True,
            "rows": int(len(df)),
            "forward_days": forward_days,
            "suspicious_features": suspicious[:10],
        }


    def _walk_forward_validation(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        fold_size: int = 126,
        min_train_bars: int = 252,
        forward_days: int = 5,
        buy_threshold: float = 0.02,
        sell_threshold: float = -0.01,
    ) -> Dict[str, Any]:
        """Simple walk-forward validation on rule-based outcomes as a quick stability proxy."""
        if df.empty:
            return {"ok": False, "reason": "empty_df", "folds": []}

        folds = []
        start = min_train_bars
        while start + fold_size < len(df):
            train_df = df.iloc[:start]
            test_df = df.iloc[start:start + fold_size]

            if train_df.empty or test_df.empty:
                break

            fold_model = SignalModel()
            train_result = fold_model.train(
                train_df,
                forward_days=forward_days,
                buy_threshold=buy_threshold,
                sell_threshold=sell_threshold,
            )

            if not train_result.get("trained"):
                folds.append({"start": int(start), "trained": False, "reason": train_result.get("reason")})
                start += fold_size
                continue

            test_rows = test_df[feature_cols].replace([np.inf, -np.inf], np.nan).dropna()
            if test_rows.empty:
                folds.append({"start": int(start), "trained": True, "samples": 0})
                start += fold_size
                continue

            preds = []
            for _, row in test_rows.iterrows():
                signal, _ = fold_model.predict(row.to_dict())
                preds.append(signal)

            buy_rate = sum(1 for p in preds if p == "BUY") / max(len(preds), 1)
            sell_rate = sum(1 for p in preds if p == "SELL") / max(len(preds), 1)
            folds.append({
                "start": int(start),
                "trained": True,
                "samples": int(len(preds)),
                "buy_rate": round(buy_rate, 4),
                "sell_rate": round(sell_rate, 4),
                "train_macro_f1": train_result.get("macro_f1"),
            })
            start += fold_size

        return {"ok": True, "folds": folds, "fold_count": len(folds)}

    def build(self, spec: ModelSpec, output_path: str = "logs/model_build_report.json") -> Dict[str, Any]:
        logger.info(f"Building model with spec: {spec}")

        dataset = self._load_training_frame(spec.tickers, spec.lookback_years)
        if dataset.empty:
            raise RuntimeError("No training data was generated for requested tickers.")

        training_report = self.model.train(
            dataset,
            forward_days=spec.forward_days,
            buy_threshold=spec.buy_label_threshold,
            sell_threshold=spec.sell_label_threshold,
        )

        available_cols = [c for c in self.model.feature_cols if c in dataset.columns]
        leakage_report = self._leakage_check(dataset, available_cols, spec.forward_days)
        walk_forward = self._walk_forward_validation(
            dataset,
            available_cols,
            forward_days=spec.forward_days,
            buy_threshold=spec.buy_label_threshold,
            sell_threshold=spec.sell_label_threshold,
        )

        backtest_cfg = BacktestConfig(
            signal_every_n_days=spec.signal_every_n_days,
            max_holding_days=spec.max_holding_days,
            allow_shorts=spec.allow_shorts,
            commission_bps=spec.commission_bps,
            slippage_bps=spec.slippage_bps,
        )

        backtests: Dict[str, Any] = {}
        for ticker in spec.tickers:
            results = self.backtester.run(
                ticker=ticker,
                lookback_years=max(1, spec.lookback_years - 1),
                config=backtest_cfg,
            )
            backtests[ticker] = {
                "trades": results.total_trades,
                "win_rate": results.win_rate,
                "profit_factor": results.profit_factor,
                "total_return_pct": results.total_return_pct,
                "max_drawdown": results.max_drawdown,
                "sharpe": results.sharpe_ratio,
                "expectancy_pct": results.expectancy_pct,
                "tx_cost_drag_pct": results.transaction_cost_drag_pct,
            }

        report = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "spec": asdict(spec),
            "training_rows": int(len(dataset)),
            "feature_count": int(len(available_cols)),
            "leakage_report": leakage_report,
            "training_report": training_report,
            "walk_forward_validation": walk_forward,
            "feature_importance": self.model.get_feature_importance(),
            "backtests": backtests,
        }

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Model build report saved to {output_path}")
        return report
