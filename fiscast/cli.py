from __future__ import annotations

import json
from datetime import date

import typer

from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import ModelName, run_rolling_backtest
from fiscast.features.build_features import run_feature_pipeline
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    GOLD_TAX_FEATURES_TABLE,
    get_warehouse_summary,
    read_table_as_pandas,
)
from fiscast.pipeline.ingest import run_ingestion

app = typer.Typer(help="Fiscast: Government Treasury & Tax Receipt Forecasting MLOps CLI.")


def _parse_iso_date(value: str | None) -> date | None:
    if value is None:
        return None
    return date.fromisoformat(value)


def _make_settings(warehouse_path: str | None) -> FiscastSettings:
    return FiscastSettings(**({"warehouse_path": warehouse_path} if warehouse_path else {}))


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
        "all", "--model", help="Baseline model to evaluate: seasonal_naive, ets, or all."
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
        model_names: list[ModelName] = ["seasonal_naive", "ets"]
    elif model in ("seasonal_naive", "ets"):
        model_names = [model]  # type: ignore[list-item]
    else:
        raise typer.BadParameter("model must be one of: seasonal_naive, ets, all")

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
