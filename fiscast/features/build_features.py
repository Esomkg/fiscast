from __future__ import annotations

from datetime import date
from importlib import resources

import duckdb
import pandas as pd
from pydantic import BaseModel

from fiscast.config import FiscastSettings
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    GOLD_TAX_FEATURES_TABLE,
    SILVER_TAX_CASHFLOW_TABLE,
    overwrite_date_window,
    read_table_as_pandas,
)
from fiscast.quality.schemas import validate_gold_tax_features


def _load_gold_feature_sql() -> str:
    return (
        resources.files("fiscast.features.sql")
        .joinpath("daily_tax_features.sql")
        .read_text(encoding="utf-8")
    )


class FeatureBuildReport(BaseModel):
    source_silver_rows: int
    gold_feature_rows: int
    series_count: int
    min_date: date
    max_date: date
    gold_snapshot_id: int


def build_gold_features(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Execute the dbt gold SQL model in DuckDB to produce zero-leakage point-in-time features."""
    if silver_df.empty:
        raise ValueError("Cannot build gold features from an empty silver dataframe.")

    sql = _load_gold_feature_sql()
    con = duckdb.connect()
    try:
        con.register("silver_daily_tax_cashflow", silver_df)
        features_df = con.execute(sql).df()
        con.unregister("silver_daily_tax_cashflow")
    finally:
        con.close()

    return validate_gold_tax_features(features_df)


def run_feature_pipeline(settings: FiscastSettings | None = None) -> FeatureBuildReport:
    cfg = settings or FiscastSettings()
    catalog = load_iceberg_catalog(cfg)
    silver_df = read_table_as_pandas(catalog, SILVER_TAX_CASHFLOW_TABLE)
    if silver_df.empty:
        raise ValueError(
            "silver.daily_tax_cashflow is empty. Run `fiscast ingest` before building features."
        )

    gold_df = build_gold_features(silver_df)
    snap_id = overwrite_date_window(catalog, GOLD_TAX_FEATURES_TABLE, gold_df)
    dates = pd.to_datetime(gold_df["record_date"]).dt.date
    series_count = int(gold_df[["tax_bucket", "transaction_type"]].drop_duplicates().shape[0])

    return FeatureBuildReport(
        source_silver_rows=len(silver_df),
        gold_feature_rows=len(gold_df),
        series_count=series_count,
        min_date=dates.min(),
        max_date=dates.max(),
        gold_snapshot_id=snap_id,
    )
