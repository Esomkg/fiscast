from datetime import date
from pathlib import Path

import pandas as pd

from fiscast.config import FiscastSettings
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    RAW_DEPOSITS_TABLE,
    RAW_OPERATING_CASH_TABLE,
    SILVER_TAX_CASHFLOW_TABLE,
    get_warehouse_summary,
)
from fiscast.pipeline.ingest import run_ingestion


class StubTreasuryClient:
    def __init__(self, deposits_df: pd.DataFrame, cash_df: pd.DataFrame) -> None:
        self._deposits_df = deposits_df
        self._cash_df = cash_df
        self.calls: list[tuple[str, date | None, date | None]] = []

    def fetch_deposits_withdrawals(
        self, start_date: date | None = None, end_date: date | None = None
    ) -> pd.DataFrame:
        self.calls.append(("deposits_withdrawals", start_date, end_date))
        df = self._deposits_df.copy()
        if start_date:
            df = df[pd.to_datetime(df["record_date"]).dt.date >= start_date]
        if end_date:
            df = df[pd.to_datetime(df["record_date"]).dt.date <= end_date]
        return df.reset_index(drop=True)

    def fetch_operating_cash_balance(
        self, start_date: date | None = None, end_date: date | None = None
    ) -> pd.DataFrame:
        self.calls.append(("operating_cash_balance", start_date, end_date))
        df = self._cash_df.copy()
        if start_date:
            df = df[pd.to_datetime(df["record_date"]).dt.date >= start_date]
        if end_date:
            df = df[pd.to_datetime(df["record_date"]).dt.date <= end_date]
        return df.reset_index(drop=True)


def _make_stub_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    deposits = pd.DataFrame(
        [
            {
                "record_date": "2026-12-14",
                "account_type": "Treasury General Account (TGA)",
                "transaction_type": "Deposits",
                "transaction_catg": "Withheld Individual Income and Employment Taxes",
                "transaction_catg_desc": None,
                "transaction_today_amt": "10000",
                "transaction_mtd_amt": "100000",
                "transaction_fytd_amt": "500000",
                "src_line_nbr": "1",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
            {
                "record_date": "2026-12-14",
                "account_type": "Treasury General Account (TGA)",
                "transaction_type": "Withdrawals",
                "transaction_catg": "IRS Tax Refunds Individual (EFT)",
                "transaction_catg_desc": None,
                "transaction_today_amt": "350",
                "transaction_mtd_amt": "3000",
                "transaction_fytd_amt": "15000",
                "src_line_nbr": "2",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
            {
                "record_date": "2026-12-14",
                "account_type": "Treasury General Account Total Deposits",
                "transaction_type": "Deposits",
                "transaction_catg": None,
                "transaction_catg_desc": None,
                "transaction_today_amt": "10000",
                "transaction_mtd_amt": "100000",
                "transaction_fytd_amt": "500000",
                "src_line_nbr": "80",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
            {
                "record_date": "2026-12-14",
                "account_type": "Treasury General Account (TGA)",
                "transaction_type": "Deposits",
                "transaction_catg": "Sub-Total Deposits",
                "transaction_catg_desc": None,
                "transaction_today_amt": "10000",
                "transaction_mtd_amt": "100000",
                "transaction_fytd_amt": "500000",
                "src_line_nbr": "79",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
            {
                "record_date": "2026-12-15",
                "account_type": "Treasury General Account (TGA)",
                "transaction_type": "Deposits",
                "transaction_catg": "Corporate Income Taxes",
                "transaction_catg_desc": None,
                "transaction_today_amt": "4200",
                "transaction_mtd_amt": "25000",
                "transaction_fytd_amt": "90000",
                "src_line_nbr": "1",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
        ]
    )
    cash = pd.DataFrame(
        [
            {
                "record_date": "2026-12-14",
                "account_type": "Treasury General Account (TGA) Opening Balance",
                "close_today_bal": None,
                "open_today_bal": "850000",
                "open_month_bal": "900000",
                "open_fiscal_year_bal": "980000",
                "src_line_nbr": "1",
                "record_fiscal_year": "2027",
            },
            {
                "record_date": "2026-12-15",
                "account_type": "Treasury General Account (TGA) Opening Balance",
                "close_today_bal": None,
                "open_today_bal": "847773",
                "open_month_bal": "900000",
                "open_fiscal_year_bal": "980000",
                "src_line_nbr": "1",
                "record_fiscal_year": "2027",
            },
        ]
    )
    return deposits, cash


def test_backfill_idempotent_rerun_and_incremental(tmp_path: Path):
    settings = FiscastSettings(
        warehouse_path=str(tmp_path / "warehouse"),
        incremental_lookback_days=2,
        max_staleness_business_days=5,
    )
    deposits, cash = _make_stub_frames()
    client = StubTreasuryClient(deposits, cash)

    # 1. Initial backfill for 2026-12-14
    r1 = run_ingestion(
        start_date=date(2026, 12, 14),
        end_date=date(2026, 12, 14),
        incremental=False,
        settings=settings,
        client=client,
    )
    assert r1.mode == "backfill"
    assert r1.raw_deposits_rows == 4
    assert r1.silver_tax_cashflow_rows == 2

    # 2. Re-running the exact same backfill window must be idempotent (zero duplicates)
    r2 = run_ingestion(
        start_date=date(2026, 12, 14),
        end_date=date(2026, 12, 14),
        incremental=False,
        settings=settings,
        client=client,
    )
    assert r2.raw_deposits_snapshot_id != r1.raw_deposits_snapshot_id
    catalog = load_iceberg_catalog(settings)
    summary_after_rerun = get_warehouse_summary(catalog)
    assert summary_after_rerun[RAW_DEPOSITS_TABLE]["row_count"] == 4
    assert summary_after_rerun[SILVER_TAX_CASHFLOW_TABLE]["row_count"] == 2

    # 3. Incremental run picks up 2026-12-15 with lookback overlap & freshness check
    r3 = run_ingestion(
        end_date=date(2026, 12, 16),
        incremental=True,
        check_freshness=True,
        reference_date=date(2026, 12, 17),
        settings=settings,
        client=client,
    )
    assert r3.mode == "incremental"
    assert r3.start_date == date(2026, 12, 12)
    assert r3.freshness_business_days_lag == 2

    final_summary = get_warehouse_summary(catalog)
    assert final_summary[RAW_DEPOSITS_TABLE]["row_count"] == 5
    assert final_summary[RAW_DEPOSITS_TABLE]["min_date"] == "2026-12-14"
    assert final_summary[RAW_DEPOSITS_TABLE]["max_date"] == "2026-12-15"
    assert final_summary[RAW_OPERATING_CASH_TABLE]["row_count"] == 2
    assert final_summary[SILVER_TAX_CASHFLOW_TABLE]["row_count"] == 3


def test_file_uri_warehouse_opens_same_catalog(tmp_path: Path):
    wh_dir = (tmp_path / "warehouse").resolve()
    path_settings = FiscastSettings(warehouse_path=str(wh_dir))
    uri_settings = FiscastSettings(warehouse_path=wh_dir.as_uri())
    assert uri_settings.resolved_catalog_uri() == path_settings.resolved_catalog_uri()
    assert uri_settings.resolved_warehouse_uri() == path_settings.resolved_warehouse_uri()


def test_distinct_s3_warehouses_use_isolated_local_catalogs(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s1 = FiscastSettings(warehouse_path="s3://fiscast-dev/warehouse")
    s1_alias = FiscastSettings(warehouse_path="s3a://fiscast-dev/warehouse/")
    s2 = FiscastSettings(warehouse_path="s3://fiscast-prod/warehouse")
    assert s1.resolved_catalog_uri() == s1_alias.resolved_catalog_uri()
    assert s1.resolved_mlflow_tracking_uri() == s1_alias.resolved_mlflow_tracking_uri()
    assert s1.resolved_catalog_uri() != s2.resolved_catalog_uri()
    assert s1.resolved_mlflow_tracking_uri() != s2.resolved_mlflow_tracking_uri()
