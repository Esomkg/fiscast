from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from mangum import Mangum

from fiscast.config import FiscastSettings
from fiscast.serving.app import app

_http_handler = Mangum(app, lifespan="off")


def _dispatch_scheduled_task(task: str, event: dict[str, Any]) -> dict[str, Any]:
    """Handle Step Functions scheduled online-loop tasks on the same $0-idle Lambda image."""
    settings = FiscastSettings()

    if task == "ingest_and_features":
        from fiscast.features.build_features import run_feature_pipeline
        from fiscast.pipeline.ingest import run_ingestion

        initial_backfill_days = int(event.get("initial_backfill_days", 90))
        bootstrap_start = date.today() - timedelta(days=initial_backfill_days)
        ingest_report = run_ingestion(
            start_date=bootstrap_start, incremental=True, settings=settings
        )
        feature_report = run_feature_pipeline(settings=settings)
        return {
            "task": task,
            "ingest": ingest_report.model_dump(mode="json"),
            "features": feature_report.model_dump(mode="json"),
        }

    if task == "monitor":
        from fiscast.monitoring.online_eval import run_online_monitoring

        report = run_online_monitoring(auto_retrain=False, settings=settings)
        return report.model_dump(mode="json")

    if task == "retrain_and_publish":
        from fiscast.serving.cache import CachedForecastRecord, build_forecast_cache
        from fiscast.training.ray_trainer import run_ray_training

        train_report = run_ray_training(
            n_folds=int(event.get("n_folds", 4)),
            horizon=int(event.get("horizon", 5)),
            min_train_size=int(event.get("min_train_size", 20)),
            use_ray=False,
            settings=settings,
        )
        cache = build_forecast_cache(settings)
        record = CachedForecastRecord(
            cache_key="latest",
            model_name="lightgbm_quantile",
            mlflow_run_id=train_report.mlflow_run_id,
            gold_snapshot_id=train_report.gold_snapshot_id,
            serving_variant=settings.serving_variant,
            forecast_bundle=train_report.reconciled_forecasts,
        )
        cache.put(record, ttl_seconds=settings.forecast_cache_ttl_seconds)
        return {
            "task": task,
            "status": "published",
            "mlflow_run_id": train_report.mlflow_run_id,
            "gold_snapshot_id": train_report.gold_snapshot_id,
        }

    raise ValueError(f"Unsupported fiscast_task: {task}")


def handler(event: dict[str, Any], context: Any) -> Any:
    """AWS Lambda entrypoint supporting both Function URL HTTP events and Step Functions tasks."""
    task = event.get("fiscast_task") if isinstance(event, dict) else None
    if isinstance(task, str):
        return _dispatch_scheduled_task(task, event)
    return _http_handler(event, context)
