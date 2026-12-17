from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing


@dataclass(frozen=True)
class QuantileForecast:
    p10: np.ndarray
    p50: np.ndarray
    p90: np.ndarray


def _apply_residual_quantiles(
    point_forecast: np.ndarray,
    residuals: np.ndarray,
    non_negative: bool = True,
) -> QuantileForecast:
    if residuals.size >= 3:
        q10 = float(np.quantile(residuals, 0.1))
        q50 = float(np.quantile(residuals, 0.5))
        q90 = float(np.quantile(residuals, 0.9))
    else:
        spread = float(np.std(point_forecast)) if point_forecast.size > 1 else 0.0
        q10, q50, q90 = -1.28 * spread, 0.0, 1.28 * spread

    p10 = point_forecast + q10
    p50 = point_forecast + q50
    p90 = point_forecast + q90

    if non_negative:
        p10 = np.maximum(0.0, p10)
        p50 = np.maximum(0.0, p50)
        p90 = np.maximum(0.0, p90)

    # Enforce monotonic quantile ordering: p10 <= p50 <= p90
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return QuantileForecast(p10=stacked[0], p50=stacked[1], p90=stacked[2])


class SeasonalNaiveQuantileModel:
    """5-business-day seasonal naive baseline with empirical residual P10/P50/P90 intervals."""

    name = "seasonal_naive"

    def __init__(self, season_length: int = 5, non_negative: bool = True) -> None:
        self.season_length = season_length
        self.non_negative = non_negative
        self._history: np.ndarray | None = None
        self._residuals: np.ndarray = np.array([], dtype=float)

    def fit(self, y_train: np.ndarray) -> SeasonalNaiveQuantileModel:
        arr = np.asarray(y_train, dtype=float)
        if arr.size == 0:
            raise ValueError("y_train must not be empty")
        self._history = arr
        if arr.size > self.season_length:
            self._residuals = arr[self.season_length :] - arr[: -self.season_length]
        elif arr.size > 1:
            self._residuals = arr[1:] - arr[:-1]
        else:
            self._residuals = np.array([0.0], dtype=float)
        return self

    def predict(self, horizon: int) -> QuantileForecast:
        if self._history is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        season = (
            self._history[-self.season_length :]
            if self._history.size >= self.season_length
            else self._history
        )
        reps = int(np.ceil(horizon / season.size))
        point = np.tile(season, reps)[:horizon].astype(float)
        return _apply_residual_quantiles(point, self._residuals, non_negative=self.non_negative)


class EtsQuantileModel:
    """Exponential Smoothing (ETS) baseline with empirical residual P10/P50/P90 intervals."""

    name = "ets"

    def __init__(self, seasonal_periods: int = 5, non_negative: bool = True) -> None:
        self.seasonal_periods = seasonal_periods
        self.non_negative = non_negative
        self._fitted_result: object | None = None
        self._fallback_level: float = 0.0
        self._residuals: np.ndarray = np.array([], dtype=float)

    def fit(self, y_train: np.ndarray) -> EtsQuantileModel:
        arr = np.asarray(y_train, dtype=float)
        if arr.size == 0:
            raise ValueError("y_train must not be empty")

        self._fallback_level = float(np.mean(arr[-min(arr.size, self.seasonal_periods) :]))
        self._fitted_result = None

        if arr.size < 4 or float(np.std(arr)) == 0.0:
            self._residuals = arr - self._fallback_level
            return self

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if arr.size >= 2 * self.seasonal_periods:
                    model = ExponentialSmoothing(
                        arr,
                        trend=None,
                        seasonal="add",
                        seasonal_periods=self.seasonal_periods,
                        initialization_method="estimated",
                    )
                else:
                    model = SimpleExpSmoothing(arr, initialization_method="estimated")
                res = model.fit(optimized=True)
                self._fitted_result = res
                self._residuals = np.asarray(res.resid, dtype=float)
            except Exception:
                self._residuals = arr - self._fallback_level
        return self

    def predict(self, horizon: int) -> QuantileForecast:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if self._fitted_result is not None:
            point = np.asarray(self._fitted_result.forecast(horizon), dtype=float)
        else:
            point = np.full(horizon, self._fallback_level, dtype=float)
        return _apply_residual_quantiles(point, self._residuals, non_negative=self.non_negative)
