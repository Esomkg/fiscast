from datetime import date

import pandas as pd
import pandera.errors as pa_errors
import pytest

from fiscast.quality.schemas import (
    FreshnessError,
    classify_tax_bucket,
    validate_deposits_withdrawals_raw,
    validate_freshness,
)


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_date": "2026-12-15",
                "account_type": "Treasury General Account (TGA)",
                "transaction_type": "Deposits",
                "transaction_catg": "Withheld Individual Income and Employment Taxes",
                "transaction_catg_desc": None,
                "transaction_today_amt": "15200",
                "transaction_mtd_amt": "120000",
                "transaction_fytd_amt": "650000",
                "src_line_nbr": "1",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
            {
                "record_date": "2026-12-15",
                "account_type": "Treasury General Account (TGA)",
                "transaction_type": "Deposits",
                "transaction_catg": "Withheld Individual Income and Employment Taxes",
                "transaction_catg_desc": None,
                "transaction_today_amt": "15200",
                "transaction_mtd_amt": "120000",
                "transaction_fytd_amt": "650000",
                "src_line_nbr": "1",
                "record_fiscal_year": "2027",
                "record_fiscal_quarter": "1",
            },
        ]
    )


def test_validate_deposits_withdrawals_deduplicates_composite_key():
    df = validate_deposits_withdrawals_raw(_sample_raw_df())
    assert len(df) == 1
    assert df.loc[0, "transaction_today_amt"] == 15200.0


def test_validate_deposits_withdrawals_rejects_invalid_transaction_type():
    bad = _sample_raw_df().iloc[[0]].copy()
    bad["transaction_type"] = "Transfers"
    with pytest.raises(pa_errors.SchemaErrors):
        validate_deposits_withdrawals_raw(bad)


def test_freshness_validator_passes_and_fails():
    df = pd.DataFrame({"record_date": ["2026-12-15"]})
    lag = validate_freshness(df, max_staleness_business_days=5, reference_date=date(2026, 12, 17))
    assert lag == 2

    with pytest.raises(FreshnessError):
        validate_freshness(df, max_staleness_business_days=1, reference_date=date(2026, 12, 17))


def test_classify_tax_bucket_maps_major_categories():
    assert (
        classify_tax_bucket("Withheld Individual Income and Employment Taxes", "Deposits")
        == "withheld_income_employment_tax"
    )
    assert classify_tax_bucket("Corporate Income Taxes", "Deposits") == "corporate_income_tax"
    assert (
        classify_tax_bucket("IRS Tax Refunds Individual (EFT)", "Withdrawals")
        == "individual_tax_refunds"
    )
    assert (
        classify_tax_bucket("Dept of Agriculture (USDA) - misc", "Deposits")
        == "non_tax_deposits"
    )
    assert (
        classify_tax_bucket("Individual Income and Employment Taxes, Not Withheld", "Deposits")
        == "individual_non_withheld_tax"
    )
    assert (
        classify_tax_bucket("Non Withheld Individual Income Taxes", "Deposits")
        == "individual_non_withheld_tax"
    )
    assert classify_tax_bucket("Unemployment Insurance", "Deposits") == "non_tax_deposits"
    assert classify_tax_bucket("Dept of Veterans Affairs", "Deposits") == "non_tax_deposits"
    assert (
        classify_tax_bucket("Dept of Veterans Affairs - Benefits", "Withdrawals")
        == "non_tax_withdrawals"
    )
    assert classify_tax_bucket("Cash FTD's Received", "Deposits") == "other_tax_deposits"
