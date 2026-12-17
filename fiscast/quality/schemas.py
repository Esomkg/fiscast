from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pandera.pandas as pa


class FreshnessError(ValueError):
    """Raised when the latest Treasury record exceeds the allowed business-day staleness."""


DEPOSITS_WITHDRAWALS_RAW_SCHEMA = pa.DataFrameSchema(
    columns={
        "record_date": pa.Column("datetime64[ns]", nullable=False, coerce=True),
        "account_type": pa.Column(str, nullable=False, coerce=True),
        "transaction_type": pa.Column(
            str,
            checks=pa.Check.isin(["Deposits", "Withdrawals"]),
            nullable=False,
            coerce=True,
        ),
        "transaction_catg": pa.Column(str, nullable=True, coerce=True),
        "transaction_catg_desc": pa.Column(str, nullable=True, coerce=True),
        "transaction_today_amt": pa.Column(float, nullable=True, coerce=True),
        "transaction_mtd_amt": pa.Column(float, nullable=True, coerce=True),
        "transaction_fytd_amt": pa.Column(float, nullable=True, coerce=True),
        "src_line_nbr": pa.Column(int, nullable=False, coerce=True),
        "record_fiscal_year": pa.Column(int, nullable=False, coerce=True),
        "record_fiscal_quarter": pa.Column(
            int, checks=pa.Check.in_range(1, 4), nullable=False, coerce=True
        ),
    },
    strict=False,
    coerce=True,
    checks=[
        pa.Check(lambda df: len(df) > 0, error="deposits_withdrawals dataframe must not be empty"),
    ],
)

OPERATING_CASH_BALANCE_RAW_SCHEMA = pa.DataFrameSchema(
    columns={
        "record_date": pa.Column("datetime64[ns]", nullable=False, coerce=True),
        "account_type": pa.Column(str, nullable=False, coerce=True),
        "close_today_bal": pa.Column(float, nullable=True, coerce=True),
        "open_today_bal": pa.Column(float, nullable=True, coerce=True),
        "open_month_bal": pa.Column(float, nullable=True, coerce=True),
        "open_fiscal_year_bal": pa.Column(float, nullable=True, coerce=True),
        "src_line_nbr": pa.Column(int, nullable=False, coerce=True),
        "record_fiscal_year": pa.Column(int, nullable=False, coerce=True),
    },
    strict=False,
    coerce=True,
    checks=[
        pa.Check(
            lambda df: len(df) > 0,
            error="operating_cash_balance dataframe must not be empty",
        ),
    ],
)

SILVER_TAX_CASHFLOW_SCHEMA = pa.DataFrameSchema(
    columns={
        "record_date": pa.Column("datetime64[ns]", nullable=False, coerce=True),
        "tax_bucket": pa.Column(str, nullable=False, coerce=True),
        "transaction_type": pa.Column(
            str,
            checks=pa.Check.isin(["Deposits", "Withdrawals"]),
            nullable=False,
            coerce=True,
        ),
        "amount_usd_millions": pa.Column(float, nullable=False, coerce=True),
        "net_cashflow_usd_millions": pa.Column(float, nullable=False, coerce=True),
        "record_fiscal_year": pa.Column(int, nullable=False, coerce=True),
        "record_fiscal_quarter": pa.Column(
            int, checks=pa.Check.in_range(1, 4), nullable=False, coerce=True
        ),
    },
    unique=["record_date", "tax_bucket", "transaction_type"],
    strict=False,
    coerce=True,
    checks=[
        pa.Check(lambda df: len(df) > 0, error="silver tax cashflow dataframe must not be empty"),
    ],
)


def _normalize_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def validate_deposits_withdrawals_raw(df: pd.DataFrame) -> pd.DataFrame:
    prepared = _normalize_numeric(
        df,
        [
            "transaction_today_amt",
            "transaction_mtd_amt",
            "transaction_fytd_amt",
            "src_line_nbr",
            "record_fiscal_year",
            "record_fiscal_quarter",
        ],
    )
    if "transaction_catg_desc" not in prepared.columns:
        prepared["transaction_catg_desc"] = None
    validated = DEPOSITS_WITHDRAWALS_RAW_SCHEMA.validate(prepared, lazy=True)
    key_cols = [
        "record_date",
        "account_type",
        "transaction_type",
        "transaction_catg",
        "src_line_nbr",
    ]
    validated = validated.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    return validated


def validate_operating_cash_balance_raw(df: pd.DataFrame) -> pd.DataFrame:
    prepared = _normalize_numeric(
        df,
        [
            "close_today_bal",
            "open_today_bal",
            "open_month_bal",
            "open_fiscal_year_bal",
            "src_line_nbr",
            "record_fiscal_year",
        ],
    )
    validated = OPERATING_CASH_BALANCE_RAW_SCHEMA.validate(prepared, lazy=True)
    key_cols = ["record_date", "account_type", "src_line_nbr"]
    validated = validated.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    return validated


def validate_silver_tax_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    return SILVER_TAX_CASHFLOW_SCHEMA.validate(df, lazy=True)


def validate_freshness(
    df: pd.DataFrame,
    max_staleness_business_days: int = 5,
    reference_date: date | None = None,
) -> int:
    if df.empty or "record_date" not in df.columns:
        raise FreshnessError("Cannot verify freshness on an empty dataframe.")

    latest_ts = pd.to_datetime(df["record_date"]).max()
    latest_date = latest_ts.date()
    ref_date = reference_date or date.today()
    if latest_date >= ref_date:
        return 0

    business_days_lag = int(np.busday_count(latest_date.isoformat(), ref_date.isoformat()))
    if business_days_lag > max_staleness_business_days:
        raise FreshnessError(
            f"Latest Treasury record ({latest_date.isoformat()}) is {business_days_lag} "
            f"business days behind {ref_date.isoformat()} "
            f"(max allowed: {max_staleness_business_days})."
        )
    return business_days_lag


def classify_tax_bucket(transaction_catg: str, transaction_type: str) -> str:
    """Map raw Treasury DTS transaction categories into stable forecasting buckets."""
    cat = (transaction_catg or "").lower()
    if transaction_type == "Deposits":
        if "withheld" in cat or "employment" in cat or "payroll" in cat:
            return "withheld_income_employment_tax"
        if "corporate" in cat and "tax" in cat:
            return "corporate_income_tax"
        if ("individual" in cat or "non withheld" in cat or "non-withheld" in cat) and "tax" in cat:
            return "individual_non_withheld_tax"
        if "customs" in cat or "excise" in cat or "tariff" in cat:
            return "customs_and_excise_tax"
        if "irs" in cat or "tax" in cat:
            return "other_tax_deposits"
        return "non_tax_deposits"

    if "tax refund" in cat and "individual" in cat:
        return "individual_tax_refunds"
    if "tax refund" in cat and ("business" in cat or "corporate" in cat):
        return "business_tax_refunds"
    if "tax refund" in cat or "irs" in cat:
        return "other_tax_refunds"
    return "non_tax_withdrawals"
