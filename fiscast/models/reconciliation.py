from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from fiscast.models.baselines import QuantileForecast


class ReconciledSeriesForecast(BaseModel):
    level: str
    name: str
    transaction_type: str
    dates: list[str]
    p10: list[float]
    p50: list[float]
    p90: list[float]


class HierarchicalForecastBundle(BaseModel):
    reconciliation_method: str
    horizon: int
    dates: list[str]
    bottom_level: list[ReconciledSeriesForecast]
    transaction_totals: list[ReconciledSeriesForecast]
    net_cashflow: ReconciledSeriesForecast


def _aggregate_quantiles(
    forecasts: list[QuantileForecast],
    horizon: int,
    allow_negative: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bottom-up additive P50 with variance-preserving root-sum-of-squares quantile intervals."""
    if not forecasts:
        zeros = np.zeros(horizon, dtype=float)
        return zeros, zeros, zeros

    p50_sum = np.sum([fc.p50 for fc in forecasts], axis=0)
    lower_rss = np.sqrt(
        np.sum([np.square(np.maximum(0.0, fc.p50 - fc.p10)) for fc in forecasts], axis=0)
    )
    upper_rss = np.sqrt(
        np.sum([np.square(np.maximum(0.0, fc.p90 - fc.p50)) for fc in forecasts], axis=0)
    )

    p10 = p50_sum - lower_rss
    p90 = p50_sum + upper_rss
    if not allow_negative:
        p10 = np.maximum(0.0, p10)
        p50_sum = np.maximum(0.0, p50_sum)
        p90 = np.maximum(p50_sum, p90)
    return p10, p50_sum, p90


def reconcile_bottom_up(
    leaf_forecasts: dict[tuple[str, str], QuantileForecast],
    forecast_dates: list[str],
) -> HierarchicalForecastBundle:
    """Reconcile leaf (tax_bucket, transaction_type) forecasts into coherent Treasury totals.

    Hierarchy:
      Level 2 (bottom): (tax_bucket, transaction_type)
      Level 1 (transaction_type): total_Deposits, total_Withdrawals
      Level 0 (root): total_treasury_net_cashflow = total_Deposits - total_Withdrawals
    """
    if not leaf_forecasts:
        raise ValueError("leaf_forecasts must not be empty")
    horizon = len(forecast_dates)
    if horizon == 0:
        raise ValueError("forecast_dates must not be empty")

    bottom_items: list[ReconciledSeriesForecast] = []
    by_type: dict[str, list[QuantileForecast]] = {"Deposits": [], "Withdrawals": []}

    for (tax_bucket, transaction_type), fc in sorted(leaf_forecasts.items()):
        if fc.p50.size != horizon or fc.p10.size != horizon or fc.p90.size != horizon:
            raise ValueError(
                f"Forecast length mismatch for {(tax_bucket, transaction_type)}: expected {horizon}"
            )
        if transaction_type not in by_type:
            raise ValueError(f"Unsupported transaction_type for reconciliation: {transaction_type}")
        by_type[transaction_type].append(fc)
        bottom_items.append(
            ReconciledSeriesForecast(
                level="bottom",
                name=tax_bucket,
                transaction_type=transaction_type,
                dates=forecast_dates,
                p10=[round(float(v), 4) for v in fc.p10],
                p50=[round(float(v), 4) for v in fc.p50],
                p90=[round(float(v), 4) for v in fc.p90],
            )
        )

    dep_p10, dep_p50, dep_p90 = _aggregate_quantiles(
        by_type["Deposits"], horizon, allow_negative=False
    )
    wdr_p10, wdr_p50, wdr_p90 = _aggregate_quantiles(
        by_type["Withdrawals"], horizon, allow_negative=False
    )

    tx_totals = [
        ReconciledSeriesForecast(
            level="transaction_type",
            name="total_deposits",
            transaction_type="Deposits",
            dates=forecast_dates,
            p10=[round(float(v), 4) for v in dep_p10],
            p50=[round(float(v), 4) for v in dep_p50],
            p90=[round(float(v), 4) for v in dep_p90],
        ),
        ReconciledSeriesForecast(
            level="transaction_type",
            name="total_withdrawals",
            transaction_type="Withdrawals",
            dates=forecast_dates,
            p10=[round(float(v), 4) for v in wdr_p10],
            p50=[round(float(v), 4) for v in wdr_p50],
            p90=[round(float(v), 4) for v in wdr_p90],
        ),
    ]

    # Net cashflow = Deposits - Withdrawals; lower tail combines deposit downside & withdrawal risk
    net_p50 = dep_p50 - wdr_p50
    net_lower_rss = np.sqrt(np.square(dep_p50 - dep_p10) + np.square(wdr_p90 - wdr_p50))
    net_upper_rss = np.sqrt(np.square(dep_p90 - dep_p50) + np.square(wdr_p50 - wdr_p10))
    net_p10 = net_p50 - net_lower_rss
    net_p90 = net_p50 + net_upper_rss

    net_forecast = ReconciledSeriesForecast(
        level="root",
        name="total_treasury_net_cashflow",
        transaction_type="Net",
        dates=forecast_dates,
        p10=[round(float(v), 4) for v in net_p10],
        p50=[round(float(v), 4) for v in net_p50],
        p90=[round(float(v), 4) for v in net_p90],
    )

    return HierarchicalForecastBundle(
        reconciliation_method="bottom_up_variance_preserving",
        horizon=horizon,
        dates=forecast_dates,
        bottom_level=bottom_items,
        transaction_totals=tx_totals,
        net_cashflow=net_forecast,
    )
