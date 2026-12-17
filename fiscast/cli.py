from __future__ import annotations

import json
from datetime import date

import typer

from fiscast.config import FiscastSettings
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import get_warehouse_summary
from fiscast.pipeline.ingest import run_ingestion

app = typer.Typer(help="Fiscast: Government Treasury & Tax Receipt Forecasting MLOps CLI.")


def _parse_iso_date(value: str | None) -> date | None:
    if value is None:
        return None
    return date.fromisoformat(value)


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
    settings = FiscastSettings(
        **({"warehouse_path": warehouse_path} if warehouse_path else {})
    )
    report = run_ingestion(
        start_date=_parse_iso_date(start_date),
        end_date=_parse_iso_date(end_date),
        incremental=incremental,
        check_freshness=check_freshness,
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
    settings = FiscastSettings(
        **({"warehouse_path": warehouse_path} if warehouse_path else {})
    )
    catalog = load_iceberg_catalog(settings)
    summary = get_warehouse_summary(catalog)
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
