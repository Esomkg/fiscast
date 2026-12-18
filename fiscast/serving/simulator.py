from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from fiscast.models.baselines import QuantileForecast
from fiscast.models.reconciliation import HierarchicalForecastBundle, reconcile_bottom_up


class TaxShockRequest(BaseModel):
    """What-if fiscal shock parameters applied to bottom-level tax buckets."""

    bucket_shocks_pct: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Fractional percentage shock per tax_bucket (e.g. -0.15 for -15% corporate receipts, "
            "+0.10 for +10% tax refunds)."
        ),
    )
    macro_shock_pct: float = Field(
        default=0.0,
        ge=-0.95,
        le=5.0,
        description="Uniform fractional shock applied to all tax buckets on top of bucket shocks.",
    )
    scenario_name: str = Field(default="custom_shock", min_length=1, max_length=100)


class CategoryDelta(BaseModel):
    tax_bucket: str
    transaction_type: str
    applied_multiplier: float
    baseline_p50_total: float
    shocked_p50_total: float
    delta_p50_total: float


class TaxShockResponse(BaseModel):
    scenario_name: str
    horizon: int
    dates: list[str]
    baseline_net_p50_total: float
    shocked_net_p50_total: float
    net_impact_usd_millions: float
    category_deltas: list[CategoryDelta]
    shocked_forecast: HierarchicalForecastBundle


def simulate_tax_shock(
    baseline: HierarchicalForecastBundle,
    request: TaxShockRequest,
) -> TaxShockResponse:
    """Apply percentage shocks to leaf categories and recompute reconciled Treasury totals."""
    for bucket, pct in request.bucket_shocks_pct.items():
        if pct < -0.95 or pct > 5.0:
            raise ValueError(
                f"Shock for '{bucket}' must be between -0.95 (-95%) and 5.0 (+500%), got {pct}"
            )

    shocked_leaves: dict[tuple[str, str], QuantileForecast] = {}
    deltas: list[CategoryDelta] = []

    for series in baseline.bottom_level:
        bucket_pct = request.bucket_shocks_pct.get(series.name, 0.0)
        multiplier = max(0.0, (1.0 + request.macro_shock_pct) * (1.0 + bucket_pct))

        base_p10 = np.asarray(series.p10, dtype=float)
        base_p50 = np.asarray(series.p50, dtype=float)
        base_p90 = np.asarray(series.p90, dtype=float)

        new_p10 = np.maximum(0.0, base_p10 * multiplier)
        new_p50 = np.maximum(new_p10, base_p50 * multiplier)
        new_p90 = np.maximum(new_p50, base_p90 * multiplier)

        shocked_leaves[(series.name, series.transaction_type)] = QuantileForecast(
            p10=new_p10, p50=new_p50, p90=new_p90
        )

        base_total = float(np.sum(base_p50))
        shocked_total = float(np.sum(new_p50))
        deltas.append(
            CategoryDelta(
                tax_bucket=series.name,
                transaction_type=series.transaction_type,
                applied_multiplier=round(multiplier, 6),
                baseline_p50_total=round(base_total, 4),
                shocked_p50_total=round(shocked_total, 4),
                delta_p50_total=round(shocked_total - base_total, 4),
            )
        )

    shocked_bundle = reconcile_bottom_up(shocked_leaves, baseline.dates)
    baseline_net_total = float(np.sum(baseline.net_cashflow.p50))
    shocked_net_total = float(np.sum(shocked_bundle.net_cashflow.p50))

    return TaxShockResponse(
        scenario_name=request.scenario_name,
        horizon=baseline.horizon,
        dates=list(baseline.dates),
        baseline_net_p50_total=round(baseline_net_total, 4),
        shocked_net_p50_total=round(shocked_net_total, 4),
        net_impact_usd_millions=round(shocked_net_total - baseline_net_total, 4),
        category_deltas=deltas,
        shocked_forecast=shocked_bundle,
    )
