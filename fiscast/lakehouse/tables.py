from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import duckdb
import pandas as pd
import pyarrow as pa
from pyiceberg.catalog import Catalog
from pyiceberg.exceptions import NamespaceAlreadyExistsError, NoSuchTableError
from pyiceberg.expressions import And, GreaterThanOrEqual, LessThanOrEqual
from pyiceberg.schema import Schema
from pyiceberg.types import (
    BooleanType,
    DateType,
    DoubleType,
    LongType,
    NestedField,
    StringType,
    TimestamptzType,
)

RAW_DEPOSITS_TABLE = "raw.dts_deposits_withdrawals"
RAW_OPERATING_CASH_TABLE = "raw.dts_operating_cash_balance"
SILVER_TAX_CASHFLOW_TABLE = "silver.daily_tax_cashflow"
GOLD_TAX_FEATURES_TABLE = "gold.daily_tax_features"

RAW_DEPOSITS_SCHEMA = Schema(
    NestedField(1, "record_date", DateType(), required=True),
    NestedField(2, "account_type", StringType(), required=True),
    NestedField(3, "transaction_type", StringType(), required=True),
    NestedField(4, "transaction_catg", StringType(), required=False),
    NestedField(5, "transaction_catg_desc", StringType(), required=False),
    NestedField(6, "transaction_today_amt", DoubleType(), required=False),
    NestedField(7, "transaction_mtd_amt", DoubleType(), required=False),
    NestedField(8, "transaction_fytd_amt", DoubleType(), required=False),
    NestedField(9, "src_line_nbr", LongType(), required=True),
    NestedField(10, "record_fiscal_year", LongType(), required=True),
    NestedField(11, "record_fiscal_quarter", LongType(), required=True),
    NestedField(12, "ingested_at_utc", TimestamptzType(), required=True),
)

RAW_OPERATING_CASH_SCHEMA = Schema(
    NestedField(1, "record_date", DateType(), required=True),
    NestedField(2, "account_type", StringType(), required=True),
    NestedField(3, "close_today_bal", DoubleType(), required=False),
    NestedField(4, "open_today_bal", DoubleType(), required=False),
    NestedField(5, "open_month_bal", DoubleType(), required=False),
    NestedField(6, "open_fiscal_year_bal", DoubleType(), required=False),
    NestedField(7, "src_line_nbr", LongType(), required=True),
    NestedField(8, "record_fiscal_year", LongType(), required=True),
    NestedField(9, "ingested_at_utc", TimestamptzType(), required=True),
)

SILVER_TAX_CASHFLOW_SCHEMA = Schema(
    NestedField(1, "record_date", DateType(), required=True),
    NestedField(2, "tax_bucket", StringType(), required=True),
    NestedField(3, "transaction_type", StringType(), required=True),
    NestedField(4, "amount_usd_millions", DoubleType(), required=True),
    NestedField(5, "net_cashflow_usd_millions", DoubleType(), required=True),
    NestedField(6, "record_fiscal_year", LongType(), required=True),
    NestedField(7, "record_fiscal_quarter", LongType(), required=True),
    NestedField(8, "ingested_at_utc", TimestamptzType(), required=True),
)

GOLD_TAX_FEATURES_SCHEMA = Schema(
    NestedField(1, "record_date", DateType(), required=True),
    NestedField(2, "tax_bucket", StringType(), required=True),
    NestedField(3, "transaction_type", StringType(), required=True),
    NestedField(4, "amount_usd_millions", DoubleType(), required=True),
    NestedField(5, "net_cashflow_usd_millions", DoubleType(), required=True),
    NestedField(6, "record_fiscal_year", LongType(), required=True),
    NestedField(7, "record_fiscal_quarter", LongType(), required=True),
    NestedField(8, "lag_1d", DoubleType(), required=False),
    NestedField(9, "lag_5d", DoubleType(), required=False),
    NestedField(10, "lag_20d", DoubleType(), required=False),
    NestedField(11, "rolling_mean_5d", DoubleType(), required=False),
    NestedField(12, "rolling_std_5d", DoubleType(), required=False),
    NestedField(13, "rolling_mean_20d", DoubleType(), required=False),
    NestedField(14, "rolling_std_20d", DoubleType(), required=False),
    NestedField(15, "day_of_week", LongType(), required=True),
    NestedField(16, "day_of_month", LongType(), required=True),
    NestedField(17, "month", LongType(), required=True),
    NestedField(18, "is_month_end_window", BooleanType(), required=True),
    NestedField(19, "is_quarter_end_window", BooleanType(), required=True),
    NestedField(20, "days_to_april_15", LongType(), required=True),
    NestedField(21, "is_quarterly_estimated_tax_window", BooleanType(), required=True),
    NestedField(22, "is_fiscal_year_end_window", BooleanType(), required=True),
    NestedField(23, "ingested_at_utc", TimestamptzType(), required=True),
)

TABLE_SCHEMAS: dict[str, Schema] = {
    RAW_DEPOSITS_TABLE: RAW_DEPOSITS_SCHEMA,
    RAW_OPERATING_CASH_TABLE: RAW_OPERATING_CASH_SCHEMA,
    SILVER_TAX_CASHFLOW_TABLE: SILVER_TAX_CASHFLOW_SCHEMA,
    GOLD_TAX_FEATURES_TABLE: GOLD_TAX_FEATURES_SCHEMA,
}


def ensure_tables(catalog: Catalog) -> None:
    for namespace in ("raw", "silver", "gold"):
        try:
            catalog.create_namespace(namespace)
        except NamespaceAlreadyExistsError:
            pass

    for table_id, schema in TABLE_SCHEMAS.items():
        try:
            catalog.load_table(table_id)
        except NoSuchTableError:
            catalog.create_table(table_id, schema=schema)


def _to_arrow_for_table(df: pd.DataFrame, table_id: str) -> pa.Table:
    schema = TABLE_SCHEMAS[table_id]
    prepared = df.copy()
    prepared["record_date"] = pd.to_datetime(prepared["record_date"]).dt.date
    prepared["ingested_at_utc"] = datetime.now(timezone.utc)

    arrays: list[pa.Array] = []
    arrow_fields: list[pa.Field] = []
    for field in schema.fields:
        col_name = field.name
        series = (
            prepared[col_name]
            if col_name in prepared.columns
            else pd.Series([None] * len(prepared))
        )
        if isinstance(field.field_type, DateType):
            pa_type = pa.date32()
        elif isinstance(field.field_type, BooleanType):
            pa_type = pa.bool_()
        elif isinstance(field.field_type, DoubleType):
            pa_type = pa.float64()
        elif isinstance(field.field_type, LongType):
            pa_type = pa.int64()
        elif isinstance(field.field_type, TimestamptzType):
            pa_type = pa.timestamp("us", tz="UTC")
        else:
            pa_type = pa.string()

        arrow_fields.append(pa.field(col_name, pa_type, nullable=not field.required))
        values = [None if pd.isna(v) else v for v in series.tolist()]
        if pa.types.is_string(pa_type):
            values = [None if v is None else str(v) for v in values]
        elif pa.types.is_boolean(pa_type):
            values = [None if v is None else bool(v) for v in values]
        arrays.append(pa.array(values, type=pa_type))

    return pa.Table.from_arrays(arrays, schema=pa.schema(arrow_fields))


def _write_local_version_hint(metadata_location: str) -> None:
    """Write metadata/version-hint.text for local SQL catalogs so DuckDB iceberg_scan works."""
    parsed = urlparse(metadata_location)
    if parsed.scheme not in ("", "file"):
        return
    if parsed.scheme == "file":
        raw_path = Path(parsed.path)
        meta_path = raw_path if raw_path.exists() else Path(unquote(parsed.path))
    else:
        meta_path = Path(metadata_location)
    if not meta_path.exists():
        return
    stem = meta_path.name.removesuffix(".metadata.json")
    hint_path = meta_path.parent / "version-hint.text"
    tmp_path = meta_path.parent / f".version-hint-{meta_path.name}.tmp"
    tmp_path.write_text(stem, encoding="utf-8")
    tmp_path.replace(hint_path)


def overwrite_date_window(catalog: Catalog, table_id: str, df: pd.DataFrame) -> int:
    """Idempotently overwrite df's date window and return the new Iceberg snapshot ID."""
    ensure_tables(catalog)
    table = catalog.load_table(table_id)
    arrow_table = _to_arrow_for_table(df, table_id)

    dates = pd.to_datetime(df["record_date"]).dt.date
    min_d = dates.min().isoformat()
    max_d = dates.max().isoformat()

    overwrite_filter = And(
        GreaterThanOrEqual("record_date", min_d),
        LessThanOrEqual("record_date", max_d),
    )
    table.overwrite(arrow_table, overwrite_filter=overwrite_filter)
    snapshot = table.current_snapshot()
    if snapshot is None:
        raise RuntimeError(f"Expected Iceberg snapshot after overwrite on {table_id}")
    _write_local_version_hint(table.metadata_location)
    return int(snapshot.snapshot_id)


def read_table_snapshot_as_pandas(
    catalog: Catalog, table_id: str
) -> tuple[int | None, pd.DataFrame]:
    """Atomically read a table's current Iceberg snapshot and return (snapshot_id, DataFrame)."""
    ensure_tables(catalog)
    table = catalog.load_table(table_id)
    snap = table.current_snapshot()
    if snap is None:
        return None, pd.DataFrame()
    df = table.scan(snapshot_id=snap.snapshot_id).to_arrow().to_pandas()
    return int(snap.snapshot_id), df


def read_table_as_pandas(catalog: Catalog, table_id: str) -> pd.DataFrame:
    _, df = read_table_snapshot_as_pandas(catalog, table_id)
    return df


def get_max_record_date(catalog: Catalog, table_id: str) -> date | None:
    ensure_tables(catalog)
    table = catalog.load_table(table_id)
    if table.current_snapshot() is None:
        return None
    arrow_tbl = table.scan(selected_fields=("record_date",)).to_arrow()
    if arrow_tbl.num_rows == 0:
        return None
    con = duckdb.connect()
    try:
        con.register("arrow_tbl", arrow_tbl)
        res = con.execute("SELECT MAX(record_date) FROM arrow_tbl").fetchone()
        return res[0] if res else None
    finally:
        con.close()


def get_warehouse_summary(catalog: Catalog) -> dict[str, dict[str, Any]]:
    ensure_tables(catalog)
    summary: dict[str, dict[str, Any]] = {}
    con = duckdb.connect()
    try:
        for table_id in TABLE_SCHEMAS:
            table = catalog.load_table(table_id)
            snap = table.current_snapshot()
            if snap is None:
                summary[table_id] = {
                    "snapshot_id": None,
                    "row_count": 0,
                    "min_date": None,
                    "max_date": None,
                }
                continue
            arrow_tbl = table.scan().to_arrow()
            con.register("arrow_tbl", arrow_tbl)
            rows = con.execute(
                "SELECT COUNT(*), MIN(record_date), MAX(record_date) FROM arrow_tbl"
            ).fetchall()
            con.unregister("arrow_tbl")
            row_count, min_d, max_d = rows[0]
            summary[table_id] = {
                "snapshot_id": int(snap.snapshot_id),
                "row_count": int(row_count),
                "min_date": min_d.isoformat() if min_d else None,
                "max_date": max_d.isoformat() if max_d else None,
            }
    finally:
        con.close()
    return summary
