from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import typer

from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import ModelName, run_rolling_backtest
from fiscast.features.build_features import run_feature_pipeline
from fiscast.governance.gate import PromotionGatePolicy
from fiscast.governance.pipeline import run_governance_gate
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    GOLD_TAX_FEATURES_TABLE,
    get_warehouse_summary,
    read_table_as_pandas,
)
from fiscast.models.tft_quantile import TFTQuantileConfig
from fiscast.monitoring.online_eval import DriftPolicy, run_online_monitoring
from fiscast.pipeline.ingest import run_ingestion
from fiscast.serving.cache import CachedForecastRecord, build_forecast_cache
from fiscast.training.champion_challenger import run_champion_challenger
from fiscast.training.ray_trainer import run_ray_training

app = typer.Typer(help="Fiscast: Government Treasury & Tax Receipt Forecasting MLOps CLI.")


def _parse_iso_date(value: str | None) -> date | None:
    if value is None:
        return None
    return date.fromisoformat(value)


def _make_settings(
    warehouse_path: str | None,
    mlflow_tracking_uri: str | None = None,
) -> FiscastSettings:
    kwargs: dict[str, str] = {}
    if warehouse_path:
        kwargs["warehouse_path"] = warehouse_path
    if mlflow_tracking_uri:
        kwargs["mlflow_tracking_uri"] = mlflow_tracking_uri
    return FiscastSettings(**kwargs)


@app.command()
def ingest(
    start_date: str | None = typer.Option(
        None, "--start-date", help="Backfill start date (YYYY-MM-DD)."
    ),
    end_date: str | None = typer.Option(
        None, "--end-date", help="End date (YYYY-MM-DD). Defaults to today."
    ),
    incremental: bool = typer.Option(
        False,
        "--incremental",
        help="Ingest from the latest Iceberg watermark with lookback overlap.",
    ),
    check_freshness: bool = typer.Option(
        False, "--check-freshness", help="Fail if latest Treasury data exceeds max staleness."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Ingest U.S. Treasury Daily Statements into Apache Iceberg raw and silver tables."""
    settings = _make_settings(warehouse_path)
    report = run_ingestion(
        start_date=_parse_iso_date(start_date),
        end_date=_parse_iso_date(end_date),
        incremental=incremental,
        check_freshness=check_freshness,
        settings=settings,
    )
    typer.echo(report.model_dump_json(indent=2))


@app.command("build-features")
def build_features(
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Build zero-leakage point-in-time gold features from silver.daily_tax_cashflow."""
    settings = _make_settings(warehouse_path)
    report = run_feature_pipeline(settings=settings)
    typer.echo(report.model_dump_json(indent=2))


@app.command()
def backtest(
    model: str = typer.Option(
        "all",
        "--model",
        help="Model to evaluate: seasonal_naive, ets, lightgbm_quantile, tft_quantile, or all.",
    ),
    folds: int = typer.Option(4, "--folds", help="Number of rolling-origin folds per series."),
    horizon: int = typer.Option(5, "--horizon", help="Forecast horizon in business days."),
    min_train_size: int = typer.Option(
        10, "--min-train-size", help="Minimum training observations per series."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Run expanding-window rolling-origin backtesting on gold.daily_tax_features."""
    if model == "all":
        model_names: list[ModelName] = [
            "seasonal_naive",
            "ets",
            "lightgbm_quantile",
            "tft_quantile",
        ]
    elif model in ("seasonal_naive", "ets", "lightgbm_quantile", "tft_quantile"):
        model_names = [model]  # type: ignore[list-item]
    else:
        raise typer.BadParameter(
            "model must be one of: seasonal_naive, ets, lightgbm_quantile, tft_quantile, all"
        )

    settings = _make_settings(warehouse_path)
    catalog = load_iceberg_catalog(settings)
    gold_df = read_table_as_pandas(catalog, GOLD_TAX_FEATURES_TABLE)
    if gold_df.empty:
        raise typer.BadParameter(
            "gold.daily_tax_features is empty. Run `fiscast build-features` first."
        )

    report = run_rolling_backtest(
        gold_df,
        model_names=model_names,
        n_folds=folds,
        horizon=horizon,
        min_train_size=min_train_size,
    )
    typer.echo(report.model_dump_json(indent=2))


@app.command()
def train(
    folds: int = typer.Option(4, "--folds", help="Rolling-origin CV folds per series."),
    horizon: int = typer.Option(5, "--horizon", help="Forecast horizon in business days."),
    min_train_size: int = typer.Option(
        15, "--min-train-size", help="Minimum training observations per series."
    ),
    use_ray: bool = typer.Option(
        True, "--use-ray/--no-ray", help="Parallelize per-series training with Ray."
    ),
    num_cpus: int | None = typer.Option(
        None, "--num-cpus", help="Optional CPU cap for the local Ray runtime."
    ),
    mlflow_tracking_uri: str | None = typer.Option(
        None, "--mlflow-tracking-uri", help="Override MLflow tracking URI."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Train Ray-parallelized LightGBM Quantile models, reconcile hierarchy, and log to MLflow."""
    settings = _make_settings(warehouse_path, mlflow_tracking_uri=mlflow_tracking_uri)
    report = run_ray_training(
        n_folds=folds,
        horizon=horizon,
        min_train_size=min_train_size,
        use_ray=use_ray,
        num_cpus=num_cpus,
        settings=settings,
    )
    typer.echo(report.model_dump_json(indent=2))


@app.command("evaluate-gate")
def evaluate_gate(
    folds: int = typer.Option(4, "--folds", help="Rolling-origin CV folds per series."),
    horizon: int = typer.Option(5, "--horizon", help="Forecast horizon in business days."),
    min_train_size: int = typer.Option(
        20, "--min-train-size", help="Minimum training observations per series."
    ),
    use_ray: bool = typer.Option(
        False, "--use-ray/--no-ray", help="Parallelize per-series training with Ray."
    ),
    num_cpus: int | None = typer.Option(
        None, "--num-cpus", help="Optional CPU cap for the local Ray runtime."
    ),
    max_wape: float = typer.Option(0.65, "--max-wape", help="Maximum allowed candidate WAPE."),
    min_coverage_80: float = typer.Option(
        0.55, "--min-coverage-80", help="Minimum allowed 80% prediction interval coverage."
    ),
    max_coverage_80: float = typer.Option(
        0.98, "--max-coverage-80", help="Maximum allowed 80% prediction interval coverage."
    ),
    target_alias: str = typer.Option(
        "staging", "--target-alias", help="MLflow Model Registry alias assigned on gate pass."
    ),
    model_card_out: str | None = typer.Option(
        None,
        "--model-card-out",
        help="Optional output path for the generated Markdown Model Card.",
    ),
    synthetic_benchmark: bool = typer.Option(
        False,
        "--synthetic-benchmark",
        help="Seed a deterministic synthetic benchmark Iceberg warehouse (for offline CI gates).",
    ),
    mlflow_tracking_uri: str | None = typer.Option(
        None, "--mlflow-tracking-uri", help="Override MLflow tracking URI."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Run training, promotion gate checks, Model Card generation, and MLflow Staging promotion."""
    settings = _make_settings(warehouse_path, mlflow_tracking_uri=mlflow_tracking_uri)
    policy = PromotionGatePolicy(
        max_wape=max_wape,
        min_coverage_80=min_coverage_80,
        max_coverage_80=max_coverage_80,
    )
    report = run_governance_gate(
        n_folds=folds,
        horizon=horizon,
        min_train_size=min_train_size,
        use_ray=use_ray,
        num_cpus=num_cpus,
        policy=policy,
        target_alias=target_alias,
        model_card_out=Path(model_card_out) if model_card_out else None,
        synthetic_benchmark=synthetic_benchmark,
        settings=settings,
    )
    typer.echo(report.model_dump_json(indent=2))
    if not report.decision.passed:
        raise typer.Exit(code=1)


@app.command()
def compete(
    folds: int = typer.Option(4, "--folds", help="Rolling-origin CV folds per series."),
    horizon: int = typer.Option(5, "--horizon", help="Forecast horizon in business days."),
    min_train_size: int = typer.Option(
        20, "--min-train-size", help="Minimum training observations per series."
    ),
    tft_epochs: int = typer.Option(
        40, "--tft-epochs", help="Training epochs for PyTorch TFT challenger."
    ),
    use_ray: bool = typer.Option(
        False, "--use-ray/--no-ray", help="Parallelize per-series competition with Ray."
    ),
    num_cpus: int | None = typer.Option(
        None, "--num-cpus", help="Optional CPU cap for the local Ray runtime."
    ),
    synthetic_benchmark: bool = typer.Option(
        False,
        "--synthetic-benchmark",
        help="Seed a deterministic synthetic benchmark Iceberg warehouse.",
    ),
    mlflow_tracking_uri: str | None = typer.Option(
        None, "--mlflow-tracking-uri", help="Override MLflow tracking URI."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Run head-to-head LightGBM vs PyTorch TFT competition and select winner per tax category."""
    settings = _make_settings(warehouse_path, mlflow_tracking_uri=mlflow_tracking_uri)
    report = run_champion_challenger(
        n_folds=folds,
        horizon=horizon,
        min_train_size=min_train_size,
        use_ray=use_ray,
        num_cpus=num_cpus,
        tft_config=TFTQuantileConfig(max_horizon=horizon, epochs=tft_epochs),
        synthetic_benchmark=synthetic_benchmark,
        settings=settings,
    )
    typer.echo(report.model_dump_json(indent=2))


@app.command("publish-forecast")
def publish_forecast(
    folds: int = typer.Option(4, "--folds", help="Rolling-origin CV folds per series."),
    horizon: int = typer.Option(5, "--horizon", help="Forecast horizon in business days."),
    min_train_size: int = typer.Option(
        20, "--min-train-size", help="Minimum training observations per series."
    ),
    use_ray: bool = typer.Option(
        False, "--use-ray/--no-ray", help="Parallelize per-series training with Ray."
    ),
    synthetic_benchmark: bool = typer.Option(
        False,
        "--synthetic-benchmark",
        help="Seed a deterministic synthetic benchmark warehouse before publishing.",
    ),
    dynamodb_table: str | None = typer.Option(
        None, "--dynamodb-table", help="Optional AWS DynamoDB cache table name."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Train latest reconciled forecasts and write them to the local or DynamoDB serving cache."""
    settings = _make_settings(warehouse_path)
    if dynamodb_table:
        settings.dynamodb_table_name = dynamodb_table
    if synthetic_benchmark:
        from fiscast.governance.pipeline import seed_synthetic_benchmark_warehouse

        seed_synthetic_benchmark_warehouse(settings)

    report = run_ray_training(
        n_folds=folds,
        horizon=horizon,
        min_train_size=min_train_size,
        use_ray=use_ray,
        settings=settings,
    )
    cache = build_forecast_cache(settings)
    record = CachedForecastRecord(
        cache_key="latest",
        model_name="lightgbm_quantile",
        mlflow_run_id=report.mlflow_run_id,
        gold_snapshot_id=report.gold_snapshot_id,
        serving_variant=settings.serving_variant,
        forecast_bundle=report.reconciled_forecasts,
    )
    cache.put(record, ttl_seconds=settings.forecast_cache_ttl_seconds)
    typer.echo(
        json.dumps(
            {
                "status": "published",
                "cache_backend": cache.backend_name,
                "gold_snapshot_id": record.gold_snapshot_id,
                "mlflow_run_id": record.mlflow_run_id,
                "horizon": record.forecast_bundle.horizon,
                "dates": record.forecast_bundle.dates,
            },
            indent=2,
        )
    )


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host for the FastAPI server."),
    port: int = typer.Option(8000, "--port", help="Bind port for the FastAPI server."),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Start the FastAPI Treasury Forecast & Tax-Shock Simulation server locally."""
    import uvicorn

    from fiscast.serving.app import create_app

    settings = _make_settings(warehouse_path)
    uvicorn.run(create_app(settings=settings), host=host, port=port)


@app.command()
def monitor(
    auto_retrain: bool = typer.Option(
        False,
        "--auto-retrain/--no-auto-retrain",
        help="Automatically retrain and republish forecast cache when drift/degradation triggers.",
    ),
    max_psi: float = typer.Option(0.25, "--max-psi", help="Critical PSI drift threshold."),
    max_wape: float = typer.Option(0.45, "--max-wape", help="Maximum realized WAPE ceiling."),
    use_ray: bool = typer.Option(
        False, "--use-ray/--no-ray", help="Use Ray when auto-retrain triggers."
    ),
    dynamodb_table: str | None = typer.Option(
        None, "--dynamodb-table", help="Optional AWS DynamoDB cache table name."
    ),
    report_out: str | None = typer.Option(
        None, "--report-out", help="Optional path to write the JSON monitoring report."
    ),
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Score realized actuals vs cached forecasts, detect PSI drift, and trigger retrain."""
    settings = _make_settings(warehouse_path)
    if dynamodb_table:
        settings.dynamodb_table_name = dynamodb_table
    policy = DriftPolicy(critical_psi=max_psi, max_realized_wape=max_wape)
    report = run_online_monitoring(
        policy=policy,
        auto_retrain=auto_retrain,
        use_ray=use_ray,
        report_out=report_out,
        settings=settings,
    )
    typer.echo(report.model_dump_json(indent=2))


@app.command()
def status(
    warehouse_path: str | None = typer.Option(
        None, "--warehouse-path", help="Override local or S3 Iceberg warehouse path."
    ),
) -> None:
    """Print Iceberg table snapshot IDs, row counts, and date bounds via DuckDB."""
    settings = _make_settings(warehouse_path)
    catalog = load_iceberg_catalog(settings)
    summary = get_warehouse_summary(catalog)
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
