from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from fiscast.evaluation.metrics import interval_coverage, mean_pinball_loss, pinball_loss, wape
from fiscast.models.baselines import EtsQuantileModel, SeasonalNaiveQuantileModel
from fiscast.models.lgbm_quantile import LightGBMQuantileConfig, LightGBMQuantileModel
from fiscast.models.tft_quantile import TFTQuantileConfig, TFTQuantileModel

ModelName = Literal["seasonal_naive", "ets", "lightgbm_quantile", "tft_quantile"]


class ModelBacktestMetrics(BaseModel):
    model_name: str
    series_evaluated: int
    total_predictions: int
    wape: float
    pinball_p10: float
    pinball_p50: float
    pinball_p90: float
    mean_pinball_loss: float
    coverage_80: float


class BacktestReport(BaseModel):
    n_folds: int
    horizon: int
    min_train_size: int
    models: list[ModelBacktestMetrics]


def _make_model(model_name: ModelName, horizon: int = 5):
    if model_name == "seasonal_naive":
        return SeasonalNaiveQuantileModel(season_length=5)
    if model_name == "ets":
        return EtsQuantileModel(seasonal_periods=5)
    if model_name == "lightgbm_quantile":
        return LightGBMQuantileModel(LightGBMQuantileConfig(max_horizon=horizon))
    if model_name == "tft_quantile":
        return TFTQuantileModel(TFTQuantileConfig(max_horizon=horizon))
    raise ValueError(f"Unsupported model: {model_name}")


def run_rolling_backtest(
    gold_df: pd.DataFrame,
    model_names: list[ModelName] | None = None,
    n_folds: int = 4,
    horizon: int = 5,
    min_train_size: int = 10,
) -> BacktestReport:
    """Expanding-window rolling-origin backtest across all (tax_bucket, transaction_type) series."""
    if gold_df.empty:
        raise ValueError("gold_df must not be empty")
    if n_folds <= 0 or horizon <= 0 or min_train_size <= 0:
        raise ValueError("n_folds, horizon, and min_train_size must be positive")

    selected_models: list[ModelName] = model_names or ["seasonal_naive", "ets"]
    df = gold_df.copy()
    df["record_date"] = pd.to_datetime(df["record_date"])
    df = df.sort_values(["tax_bucket", "transaction_type", "record_date"])
    all_reporting_dates = pd.DatetimeIndex(sorted(df["record_date"].unique()))

    results: list[ModelBacktestMetrics] = []
    for model_name in selected_models:
        all_true: list[np.ndarray] = []
        all_p10: list[np.ndarray] = []
        all_p50: list[np.ndarray] = []
        all_p90: list[np.ndarray] = []
        series_evaluated = 0

        for _, group in df.groupby(["tax_bucket", "transaction_type"], sort=True):
            # Reindex only across the series' active reporting span [first_date, last_date]
            # so missing reporting days become 0.0 without fabricating pre-reporting history
            # (e.g. before Treasury began reporting a tax category separately).
            first_date = group["record_date"].min()
            last_date = group["record_date"].max()
            series_dates = all_reporting_dates[
                (all_reporting_dates >= first_date) & (all_reporting_dates <= last_date)
            ]
            aligned = (
                group.set_index("record_date")["amount_usd_millions"]
                .reindex(series_dates, fill_value=0.0)
            )
            values = aligned.to_numpy(dtype=float)
            dates = aligned.index.to_numpy()
            n_obs = values.size
            max_folds = (n_obs - min_train_size) // horizon
            if max_folds <= 0:
                continue

            folds_for_series = min(n_folds, max_folds)
            series_evaluated += 1
            for fold_idx in range(folds_for_series):
                test_end = n_obs - (folds_for_series - 1 - fold_idx) * horizon
                test_start = test_end - horizon
                train_dates = dates[:test_start]
                test_dates = dates[test_start:test_end]
                if train_dates[-1] >= test_dates[0]:
                    raise RuntimeError("Temporal leakage detected: train_dates overlap test_dates")

                model = _make_model(model_name, horizon=horizon)
                if isinstance(model, (LightGBMQuantileModel, TFTQuantileModel)):
                    model.fit(values[:test_start], dates=train_dates)
                    fc = model.predict(horizon, future_dates=test_dates)
                else:
                    model.fit(values[:test_start])
                    fc = model.predict(horizon)

                all_true.append(values[test_start:test_end])
                all_p10.append(fc.p10)
                all_p50.append(fc.p50)
                all_p90.append(fc.p90)

        if not all_true:
            raise ValueError(
                f"No series had enough history (need >= {min_train_size + horizon} observations)."
            )

        y_true = np.concatenate(all_true)
        y_p10 = np.concatenate(all_p10)
        y_p50 = np.concatenate(all_p50)
        y_p90 = np.concatenate(all_p90)

        results.append(
            ModelBacktestMetrics(
                model_name=model_name,
                series_evaluated=series_evaluated,
                total_predictions=int(y_true.size),
                wape=round(wape(y_true, y_p50), 6),
                pinball_p10=round(pinball_loss(y_true, y_p10, 0.1), 6),
                pinball_p50=round(pinball_loss(y_true, y_p50, 0.5), 6),
                pinball_p90=round(pinball_loss(y_true, y_p90, 0.9), 6),
                mean_pinball_loss=round(mean_pinball_loss(y_true, y_p10, y_p50, y_p90), 6),
                coverage_80=round(interval_coverage(y_true, y_p10, y_p90), 6),
            )
        )

    return BacktestReport(
        n_folds=n_folds,
        horizon=horizon,
        min_train_size=min_train_size,
        models=results,
    )
