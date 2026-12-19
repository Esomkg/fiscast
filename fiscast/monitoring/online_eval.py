from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from fiscast.config import FiscastSettings
from fiscast.evaluation.metrics import interval_coverage, mean_pinball_loss, wape
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import GOLD_TAX_FEATURES_TABLE, read_table_snapshot_as_pandas
from fiscast.models.reconciliation import HierarchicalForecastBundle
from fiscast.monitoring.drift import SeriesDriftResult, compute_series_drift
from fiscast.serving.cache import CachedForecastRecord, ForecastCache, build_forecast_cache

logger = logging.getLogger("fiscast.monitoring")


class DriftPolicy(BaseModel):
    warning_psi: float = 0.10
    critical_psi: float = 0.25
    max_realized_wape: float = 0.45
    min_coverage_80: float = 0.55
    max_coverage_80: float = 0.95
    reference_window: int = 40
    current_window: int = 10


class RealizedCategoryMetrics(BaseModel):
    tax_bucket: str
    transaction_type: str
    matched_observations: int
    wape: float
    mean_pinball_loss: float
    coverage_80: float


class RealizedAccuracySummary(BaseModel):
    status: Literal["scored", "pending_actuals", "no_forecast"]
    matched_observations: int
    wape: float | None = None
    mean_pinball_loss: float | None = None
    coverage_80: float | None = None
    categories: list[RealizedCategoryMetrics] = Field(default_factory=list)


class OnlineMonitoringReport(BaseModel):
    evaluated_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    gold_snapshot_id: int | None
    forecast_generated_at_utc: str | None = None
    realized_accuracy: RealizedAccuracySummary
    max_psi: float
    drift_results: list[SeriesDriftResult] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)
    retrain_recommended: bool
    retrain_reasons: list[str] = Field(default_factory=list)
    retrain_triggered: bool = False
    retrained_mlflow_run_id: str | None = None


def score_realized_forecasts(
    bundle: HierarchicalForecastBundle | None,
    actuals_df: pd.DataFrame,
) -> RealizedAccuracySummary:
    """Join cached forecast quantiles against realized Treasury actuals by category and date."""
    if bundle is None:
        return RealizedAccuracySummary(status="no_forecast", matched_observations=0)
    if actuals_df.empty:
        return RealizedAccuracySummary(status="pending_actuals", matched_observations=0)

    df = actuals_df.copy()
    df["date_iso"] = pd.to_datetime(df["record_date"]).dt.strftime("%Y-%m-%d")
    actual_lookup = {
        (str(r.tax_bucket), str(r.transaction_type), str(r.date_iso)): float(r.amount_usd_millions)
        for r in df.itertuples(index=False)
    }

    all_y: list[float] = []
    all_p10: list[float] = []
    all_p50: list[float] = []
    all_p90: list[float] = []
    cat_metrics: list[RealizedCategoryMetrics] = []

    for series in bundle.bottom_level:
        ys, p10s, p50s, p90s = [], [], [], []
        for dt_iso, q10, q50, q90 in zip(
            series.dates, series.p10, series.p50, series.p90, strict=True
        ):
            actual = actual_lookup.get((series.name, series.transaction_type, dt_iso))
            if actual is None:
                continue
            ys.append(actual)
            p10s.append(float(q10))
            p50s.append(float(q50))
            p90s.append(float(q90))

        if ys:
            y_arr = np.asarray(ys, dtype=float)
            q10_arr = np.asarray(p10s, dtype=float)
            q50_arr = np.asarray(p50s, dtype=float)
            q90_arr = np.asarray(p90s, dtype=float)
            cat_metrics.append(
                RealizedCategoryMetrics(
                    tax_bucket=series.name,
                    transaction_type=series.transaction_type,
                    matched_observations=int(y_arr.size),
                    wape=round(wape(y_arr, q50_arr), 6),
                    mean_pinball_loss=round(
                        mean_pinball_loss(y_arr, q10_arr, q50_arr, q90_arr), 6
                    ),
                    coverage_80=round(interval_coverage(y_arr, q10_arr, q90_arr), 6),
                )
            )
            all_y.extend(ys)
            all_p10.extend(p10s)
            all_p50.extend(p50s)
            all_p90.extend(p90s)

    if not all_y:
        return RealizedAccuracySummary(status="pending_actuals", matched_observations=0)

    y_all = np.asarray(all_y, dtype=float)
    p10_all = np.asarray(all_p10, dtype=float)
    p50_all = np.asarray(all_p50, dtype=float)
    p90_all = np.asarray(all_p90, dtype=float)
    return RealizedAccuracySummary(
        status="scored",
        matched_observations=int(y_all.size),
        wape=round(wape(y_all, p50_all), 6),
        mean_pinball_loss=round(mean_pinball_loss(y_all, p10_all, p50_all, p90_all), 6),
        coverage_80=round(interval_coverage(y_all, p10_all, p90_all), 6),
        categories=cat_metrics,
    )


def _emit_monitoring_emf(report: OnlineMonitoringReport) -> None:
    """Emit CloudWatch EMF JSON metrics for Always Free CloudWatch alarms & dashboards."""
    metrics_def = [
        {"Name": "MaxPSI", "Unit": "None"},
        {"Name": "RetrainRecommended", "Unit": "Count"},
        {"Name": "MatchedObservations", "Unit": "Count"},
    ]
    payload: dict[str, object] = {
        "MaxPSI": report.max_psi,
        "RetrainRecommended": 1 if report.retrain_recommended else 0,
        "MatchedObservations": report.realized_accuracy.matched_observations,
    }
    if report.realized_accuracy.wape is not None:
        metrics_def.append({"Name": "RealizedWAPE", "Unit": "None"})
        payload["RealizedWAPE"] = report.realized_accuracy.wape
    if report.realized_accuracy.coverage_80 is not None:
        metrics_def.append({"Name": "RealizedCoverage80", "Unit": "None"})
        payload["RealizedCoverage80"] = report.realized_accuracy.coverage_80

    emf = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": "Fiscast/Monitoring",
                    "Dimensions": [["Pipeline"]],
                    "Metrics": metrics_def,
                }
            ],
        },
        "Pipeline": "daily-online-loop",
        **payload,
    }
    logger.info(json.dumps(emf))


MONITORING_DYNAMODB_KEY = "monitoring_report_latest"


def monitoring_report_path(settings: FiscastSettings) -> Path:
    return settings._local_state_dir() / "monitoring_report.json"


def save_monitoring_report(
    report: OnlineMonitoringReport,
    settings: FiscastSettings,
    *,
    report_out: str | None = None,
    dynamodb_client: Any | None = None,
) -> None:
    payload_json = report.model_dump_json(indent=2)
    default_path = monitoring_report_path(settings)
    default_path.write_text(payload_json, encoding="utf-8")
    if report_out:
        out_path = Path(report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload_json, encoding="utf-8")

    if settings.dynamodb_table_name:
        client = dynamodb_client
        if client is None:
            import boto3

            client = boto3.client("dynamodb", region_name=settings.aws_region)
        client.put_item(
            TableName=settings.dynamodb_table_name,
            Item={
                "cache_key": {"S": MONITORING_DYNAMODB_KEY},
                "payload_json": {"S": payload_json},
                "generated_at_utc": {"S": report.evaluated_at_utc},
            },
        )


def load_latest_monitoring_report(
    settings: FiscastSettings,
    *,
    dynamodb_client: Any | None = None,
) -> dict[str, Any] | None:
    if settings.dynamodb_table_name:
        try:
            client = dynamodb_client
            if client is None:
                import boto3

                client = boto3.client("dynamodb", region_name=settings.aws_region)
            resp = client.get_item(
                TableName=settings.dynamodb_table_name,
                Key={"cache_key": {"S": MONITORING_DYNAMODB_KEY}},
                ConsistentRead=False,
            )
            item = resp.get("Item")
            if item and "payload_json" in item:
                return json.loads(item["payload_json"]["S"])
        except Exception as exc:
            logger.warning("Failed to load monitoring report from DynamoDB: %s", exc)

    path = monitoring_report_path(settings)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_online_monitoring(
    *,
    policy: DriftPolicy | None = None,
    auto_retrain: bool = False,
    use_ray: bool = False,
    n_folds: int = 4,
    horizon: int = 5,
    min_train_size: int = 20,
    report_out: str | None = None,
    settings: FiscastSettings | None = None,
    cache: ForecastCache | None = None,
) -> OnlineMonitoringReport:
    """Score realized actuals vs cached forecasts, detect PSI drift, and optionally retrain."""
    cfg = settings or FiscastSettings()
    pol = policy or DriftPolicy()
    forecast_cache = cache or build_forecast_cache(cfg)

    catalog = load_iceberg_catalog(cfg)
    gold_snapshot_id, gold_df = read_table_snapshot_as_pandas(catalog, GOLD_TAX_FEATURES_TABLE)
    cached_record = forecast_cache.get("latest")

    realized = score_realized_forecasts(
        cached_record.forecast_bundle if cached_record else None,
        gold_df,
    )
    drift_results = compute_series_drift(
        gold_df,
        reference_window=pol.reference_window,
        current_window=pol.current_window,
        warning_psi=pol.warning_psi,
        critical_psi=pol.critical_psi,
    )
    psi_values = [d.psi for d in drift_results if d.psi is not None]
    max_psi = max(psi_values) if psi_values else 0.0

    alerts: list[str] = []
    retrain_reasons: list[str] = []

    for d in drift_results:
        if d.severity == "critical":
            msg = (
                f"Critical distribution drift on {d.tax_bucket} ({d.transaction_type}): "
                f"PSI={d.psi:.4f} >= {pol.critical_psi}"
            )
            alerts.append(msg)
            retrain_reasons.append(msg)
        elif d.severity == "warning":
            alerts.append(
                f"Warning distribution drift on {d.tax_bucket} ({d.transaction_type}): "
                f"PSI={d.psi:.4f} >= {pol.warning_psi}"
            )

    if realized.status == "no_forecast":
        msg = "No cached forecast found; initial training and publication required."
        alerts.append(msg)
        retrain_reasons.append(msg)
    elif realized.status == "scored":
        if realized.wape is not None and realized.wape > pol.max_realized_wape:
            msg = f"Realized WAPE {realized.wape:.4f} exceeds ceiling {pol.max_realized_wape:.4f}"
            alerts.append(msg)
            retrain_reasons.append(msg)
        if realized.coverage_80 is not None and not (
            pol.min_coverage_80 <= realized.coverage_80 <= pol.max_coverage_80
        ):
            msg = (
                f"Realized 80% coverage {realized.coverage_80:.4f} outside "
                f"[{pol.min_coverage_80:.2f}, {pol.max_coverage_80:.2f}]"
            )
            alerts.append(msg)
            retrain_reasons.append(msg)

    if cached_record is not None and not gold_df.empty:
        forecast_dates = cached_record.forecast_bundle.dates
        if forecast_dates:
            latest_actual_date = pd.to_datetime(gold_df["record_date"]).max().date().isoformat()
            if max(forecast_dates) <= latest_actual_date:
                msg = (
                    f"Cached forecast horizon exhausted (last forecast date {max(forecast_dates)} "
                    f"<= latest realized date {latest_actual_date}); refresh required."
                )
                alerts.append(msg)
                retrain_reasons.append(msg)

    retrain_recommended = bool(retrain_reasons)
    retrain_triggered = False
    retrained_run_id: str | None = None

    if auto_retrain and retrain_recommended and not gold_df.empty:
        from fiscast.training.ray_trainer import run_ray_training

        train_report = run_ray_training(
            n_folds=n_folds,
            horizon=horizon,
            min_train_size=min_train_size,
            use_ray=use_ray,
            settings=cfg,
        )
        new_record = CachedForecastRecord(
            cache_key="latest",
            model_name="lightgbm_quantile",
            mlflow_run_id=train_report.mlflow_run_id,
            gold_snapshot_id=train_report.gold_snapshot_id,
            serving_variant=cfg.serving_variant,
            forecast_bundle=train_report.reconciled_forecasts,
        )
        forecast_cache.put(new_record, ttl_seconds=cfg.forecast_cache_ttl_seconds)
        retrain_triggered = True
        retrained_run_id = train_report.mlflow_run_id

    report = OnlineMonitoringReport(
        gold_snapshot_id=gold_snapshot_id,
        forecast_generated_at_utc=cached_record.generated_at_utc if cached_record else None,
        realized_accuracy=realized,
        max_psi=round(max_psi, 6),
        drift_results=drift_results,
        alerts=alerts,
        retrain_recommended=retrain_recommended,
        retrain_reasons=retrain_reasons,
        retrain_triggered=retrain_triggered,
        retrained_mlflow_run_id=retrained_run_id,
    )

    _emit_monitoring_emf(report)
    save_monitoring_report(report, cfg, report_out=report_out)

    return report
