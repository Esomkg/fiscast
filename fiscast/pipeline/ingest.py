from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
from pydantic import BaseModel

from fiscast.config import FiscastSettings
from fiscast.ingestion.treasury_client import TreasuryFiscalClient
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    RAW_DEPOSITS_TABLE,
    RAW_OPERATING_CASH_TABLE,
    SILVER_TAX_CASHFLOW_TABLE,
    get_max_record_date,
    overwrite_date_window,
)
from fiscast.quality.schemas import (
    classify_tax_bucket,
    validate_deposits_withdrawals_raw,
    validate_freshness,
    validate_operating_cash_balance_raw,
    validate_silver_tax_cashflow,
)


class IngestionRunReport(BaseModel):
    mode: str
    start_date: date
    end_date: date
    raw_deposits_rows: int
    raw_operating_cash_rows: int
    silver_tax_cashflow_rows: int
    raw_deposits_snapshot_id: int
    raw_operating_cash_snapshot_id: int
    silver_tax_cashflow_snapshot_id: int
    freshness_business_days_lag: int | None = None


def build_silver_tax_cashflow(deposits_raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw DTS line-item deposits/withdrawals into curated daily tax buckets.

    Excludes Treasury summary/subtotal rows (where transaction_catg is null or starts with
    Total/Sub-Total, or account_type indicates a Total row) to prevent double-counting.
    """
    catg = deposits_raw["transaction_catg"]
    acct = deposits_raw["account_type"]
    is_summary_row = (
        catg.isna()
        | acct.str.contains(r"\b(?:sub-?total|total)\b", case=False, na=False, regex=True)
        | catg.str.contains(r"^\s*(?:sub-?total|total)\b", case=False, na=False, regex=True)
    )
    df = deposits_raw.loc[~is_summary_row].copy()
    df["tax_bucket"] = [
        classify_tax_bucket(cat, ttype)
        for cat, ttype in zip(df["transaction_catg"], df["transaction_type"], strict=True)
    ]
    df["amount_usd_millions"] = df["transaction_today_amt"].fillna(0.0).astype(float)
    df["sign"] = df["transaction_type"].map({"Deposits": 1.0, "Withdrawals": -1.0})
    df["net_cashflow_usd_millions"] = df["amount_usd_millions"] * df["sign"]

    grouped = (
        df.groupby(["record_date", "tax_bucket", "transaction_type"], as_index=False)
        .agg(
            amount_usd_millions=("amount_usd_millions", "sum"),
            net_cashflow_usd_millions=("net_cashflow_usd_millions", "sum"),
            record_fiscal_year=("record_fiscal_year", "first"),
            record_fiscal_quarter=("record_fiscal_quarter", "first"),
        )
        .sort_values(["record_date", "tax_bucket", "transaction_type"])
        .reset_index(drop=True)
    )
    return validate_silver_tax_cashflow(grouped)


def run_ingestion(
    start_date: date | None = None,
    end_date: date | None = None,
    incremental: bool = False,
    check_freshness: bool = False,
    reference_date: date | None = None,
    settings: FiscastSettings | None = None,
    client: TreasuryFiscalClient | None = None,
) -> IngestionRunReport:
    cfg = settings or FiscastSettings()
    catalog = load_iceberg_catalog(cfg)
    today = reference_date or date.today()
    resolved_end = end_date or today

    if incremental:
        max_date = get_max_record_date(catalog, RAW_DEPOSITS_TABLE)
        if max_date is None:
            resolved_start = start_date or (resolved_end - timedelta(days=30))
        else:
            resolved_start = max_date - timedelta(days=cfg.incremental_lookback_days)
        mode = "incremental"
    else:
        if start_date is None:
            raise ValueError("start_date is required when incremental=False")
        resolved_start = start_date
        mode = "backfill"

    if resolved_start > resolved_end:
        raise ValueError(f"start_date ({resolved_start}) must be <= end_date ({resolved_end})")

    owns_client = client is None
    api_client = client or TreasuryFiscalClient(settings=cfg)
    try:
        raw_deposits_df = api_client.fetch_deposits_withdrawals(
            start_date=resolved_start, end_date=resolved_end
        )
        raw_cash_df = api_client.fetch_operating_cash_balance(
            start_date=resolved_start, end_date=resolved_end
        )
    finally:
        if owns_client:
            api_client.close()

    deposits_valid = validate_deposits_withdrawals_raw(raw_deposits_df)
    cash_valid = validate_operating_cash_balance_raw(raw_cash_df)

    freshness_lag: int | None = None
    if check_freshness:
        freshness_lag = validate_freshness(
            deposits_valid,
            max_staleness_business_days=cfg.max_staleness_business_days,
            reference_date=today,
        )

    silver_df = build_silver_tax_cashflow(deposits_valid)

    dep_snap = overwrite_date_window(catalog, RAW_DEPOSITS_TABLE, deposits_valid)
    cash_snap = overwrite_date_window(catalog, RAW_OPERATING_CASH_TABLE, cash_valid)
    silver_snap = overwrite_date_window(catalog, SILVER_TAX_CASHFLOW_TABLE, silver_df)

    return IngestionRunReport(
        mode=mode,
        start_date=resolved_start,
        end_date=resolved_end,
        raw_deposits_rows=len(deposits_valid),
        raw_operating_cash_rows=len(cash_valid),
        silver_tax_cashflow_rows=len(silver_df),
        raw_deposits_snapshot_id=dep_snap,
        raw_operating_cash_snapshot_id=cash_snap,
        silver_tax_cashflow_snapshot_id=silver_snap,
        freshness_business_days_lag=freshness_lag,
    )
