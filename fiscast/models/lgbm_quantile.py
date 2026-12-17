from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from fiscast.models.baselines import QuantileForecast, SeasonalNaiveQuantileModel

US_TREASURY_BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())

FEATURE_NAMES: tuple[str, ...] = (
    "horizon_step",
    "last_value",
    "same_dow_lag",
    "lag_1d",
    "lag_5d",
    "lag_20d",
    "rolling_mean_5d",
    "rolling_std_5d",
    "rolling_mean_20d",
    "rolling_std_20d",
    "day_of_week",
    "day_of_month",
    "month",
    "is_month_end_window",
    "is_quarter_end_window",
    "days_to_april_15",
    "is_quarterly_estimated_tax_window",
    "is_fiscal_year_end_window",
)


def _tax_calendar_features(dt: pd.Timestamp) -> tuple[float, ...]:
    day = int(dt.day)
    month = int(dt.month)
    dow = int(dt.dayofweek)
    is_month_end = 1.0 if (day >= 27 or day <= 2) else 0.0
    is_quarter_end = 1.0 if (month in (3, 6, 9, 12) and day >= 25) else 0.0
    apr_15 = pd.Timestamp(year=int(dt.year), month=4, day=15)
    days_to_apr15 = float((apr_15 - dt.normalize()).days)
    is_est_tax = 1.0 if (month in (1, 4, 6, 9) and 12 <= day <= 18) else 0.0
    is_fy_end = 1.0 if (month == 9 and day >= 20) else 0.0
    return (
        float(dow),
        float(day),
        float(month),
        is_month_end,
        is_quarter_end,
        days_to_apr15,
        is_est_tax,
        is_fy_end,
    )


def _origin_history_features(
    y_hist: np.ndarray,
    dates_hist: pd.DatetimeIndex,
    target_date: pd.Timestamp,
    horizon_step: int,
) -> tuple[float, ...]:
    """Extract point-in-time lag/rolling features strictly from y_hist (values <= origin)."""
    n = y_hist.size
    last_val = float(y_hist[-1])
    # Most recent historical observation on the same weekday as target_date (handles holidays/gaps)
    same_dow_matches = np.flatnonzero(dates_hist.dayofweek == target_date.dayofweek)
    same_dow_lag = float(y_hist[same_dow_matches[-1]]) if same_dow_matches.size > 0 else last_val

    lag_1d = float(y_hist[-2]) if n >= 2 else np.nan
    lag_5d = float(y_hist[-6]) if n >= 6 else np.nan
    lag_20d = float(y_hist[-21]) if n >= 21 else np.nan

    win5 = y_hist[-5:]
    roll_mean_5 = float(np.mean(win5))
    roll_std_5 = float(np.std(win5, ddof=1)) if win5.size >= 2 else 0.0

    win20 = y_hist[-20:]
    roll_mean_20 = float(np.mean(win20))
    roll_std_20 = float(np.std(win20, ddof=1)) if win20.size >= 2 else 0.0

    return (
        float(horizon_step),
        last_val,
        same_dow_lag,
        lag_1d,
        lag_5d,
        lag_20d,
        roll_mean_5,
        roll_std_5,
        roll_mean_20,
        roll_std_20,
    )


def _build_direct_supervised_matrix(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    max_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build direct multi-step (X, y) pairs with strict point-in-time origin features."""
    n = values.size
    min_origin = min(4, max(0, n - 2))
    rows: list[tuple[float, ...]] = []
    targets: list[float] = []

    for origin in range(min_origin, n - 1):
        y_hist = values[: origin + 1]
        dates_hist = dates[: origin + 1]
        max_h = min(max_horizon, n - 1 - origin)
        for h in range(1, max_h + 1):
            target_dt = dates[origin + h]
            feat = _origin_history_features(y_hist, dates_hist, target_dt, h) + (
                _tax_calendar_features(target_dt)
            )
            rows.append(feat)
            targets.append(float(values[origin + h]))

    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float), np.empty((0,), dtype=float)
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


@dataclass
class LightGBMQuantileConfig:
    max_horizon: int = 5
    num_boost_round: int = 60
    learning_rate: float = 0.06
    num_leaves: int = 15
    min_data_in_leaf: int = 5
    feature_fraction: float = 0.9
    bagging_fraction: float = 0.9
    bagging_freq: int = 1
    seed: int = 42


class LightGBMQuantileModel:
    """Direct multi-step LightGBM quantile forecaster optimizing P10, P50, and P90 Pinball Loss."""

    def __init__(self, config: LightGBMQuantileConfig | None = None) -> None:
        self.config = config or LightGBMQuantileConfig()
        self._boosters: dict[float, lgb.Booster] = {}
        self._fallback: SeasonalNaiveQuantileModel | None = None
        self._history: np.ndarray = np.array([], dtype=float)
        self._history_dates: pd.DatetimeIndex | None = None
        self._last_date: pd.Timestamp | None = None

    def fit(
        self,
        y: np.ndarray,
        dates: pd.DatetimeIndex | np.ndarray | None = None,
    ) -> LightGBMQuantileModel:
        arr = np.asarray(y, dtype=float)
        if arr.size == 0:
            raise ValueError("Cannot fit LightGBMQuantileModel on empty series")
        self._history = arr.copy()

        if dates is None:
            dt_index = pd.date_range("2025-01-02", periods=arr.size, freq=US_TREASURY_BDAY)
        else:
            dt_index = pd.DatetimeIndex(pd.to_datetime(dates))
            if len(dt_index) != arr.size:
                raise ValueError("dates length must match y length")
        self._history_dates = dt_index
        self._last_date = dt_index[-1]

        X, target = _build_direct_supervised_matrix(arr, dt_index, self.config.max_horizon)
        if X.shape[0] < max(12, self.config.min_data_in_leaf * 2):
            self._boosters = {}
            self._fallback = SeasonalNaiveQuantileModel(season_length=5).fit(arr)
            return self

        self._fallback = None
        self._boosters = {}
        min_leaf = min(self.config.min_data_in_leaf, max(2, X.shape[0] // 4))

        for alpha in (0.1, 0.5, 0.9):
            dataset = lgb.Dataset(
                X,
                label=target,
                feature_name=list(FEATURE_NAMES),
                free_raw_data=False,
            )
            params: dict[str, Any] = {
                "objective": "quantile",
                "alpha": alpha,
                "learning_rate": self.config.learning_rate,
                "num_leaves": self.config.num_leaves,
                "min_data_in_leaf": min_leaf,
                "feature_fraction": self.config.feature_fraction,
                "bagging_fraction": self.config.bagging_fraction,
                "bagging_freq": self.config.bagging_freq,
                "num_threads": 1,
                "seed": self.config.seed,
                "deterministic": True,
                "verbosity": -1,
            }
            self._boosters[alpha] = lgb.train(
                params,
                dataset,
                num_boost_round=self.config.num_boost_round,
            )
        return self

    def predict(
        self,
        horizon: int,
        future_dates: pd.DatetimeIndex | np.ndarray | None = None,
    ) -> QuantileForecast:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if self._history.size == 0 or self._last_date is None or self._history_dates is None:
            raise RuntimeError("Model must be fit before calling predict()")

        if self._fallback is not None or not self._boosters:
            fallback = self._fallback or SeasonalNaiveQuantileModel(season_length=5).fit(
                self._history
            )
            return fallback.predict(horizon)

        if future_dates is None:
            target_dates = pd.date_range(
                self._last_date + US_TREASURY_BDAY,
                periods=horizon,
                freq=US_TREASURY_BDAY,
            )
        else:
            target_dates = pd.DatetimeIndex(pd.to_datetime(future_dates))
            if len(target_dates) != horizon:
                raise ValueError("future_dates length must equal horizon")

        feat_rows = [
            _origin_history_features(self._history, self._history_dates, target_dates[h - 1], h)
            + _tax_calendar_features(target_dates[h - 1])
            for h in range(1, horizon + 1)
        ]
        X_pred = np.asarray(feat_rows, dtype=float)

        raw_p10 = np.asarray(self._boosters[0.1].predict(X_pred), dtype=float)
        raw_p50 = np.asarray(self._boosters[0.5].predict(X_pred), dtype=float)
        raw_p90 = np.asarray(self._boosters[0.9].predict(X_pred), dtype=float)

        stacked = np.maximum(0.0, np.vstack([raw_p10, raw_p50, raw_p90]))
        ordered = np.sort(stacked, axis=0)
        return QuantileForecast(p10=ordered[0], p50=ordered[1], p90=ordered[2])

    def export_model_strings(self) -> dict[str, str]:
        return {
            f"q{int(alpha * 100)}": booster.model_to_string()
            for alpha, booster in self._boosters.items()
        }
