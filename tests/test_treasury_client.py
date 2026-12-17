from datetime import date

import httpx
import pandas as pd
import pytest

from fiscast.config import FiscastSettings
from fiscast.ingestion.treasury_client import TreasuryFiscalClient


def test_fetch_dataset_paginates_and_cleans_null_strings():
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        page = int(request.url.params["page[number]"])
        if page == 1:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "record_date": "2026-12-15",
                            "account_type": "Treasury General Account (TGA)",
                            "transaction_type": "Deposits",
                            "transaction_catg": "Withheld Individual Income and Employment Taxes",
                            "transaction_catg_desc": "null",
                            "transaction_today_amt": "15200",
                            "src_line_nbr": "1",
                            "record_fiscal_year": "2027",
                            "record_fiscal_quarter": "1",
                        }
                    ],
                    "meta": {"total-pages": 2},
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "record_date": "2026-12-15",
                        "account_type": "Treasury General Account (TGA)",
                        "transaction_type": "Withdrawals",
                        "transaction_catg": "IRS Tax Refunds Individual (EFT)",
                        "transaction_catg_desc": "EFT",
                        "transaction_today_amt": "210",
                        "src_line_nbr": "2",
                        "record_fiscal_year": "2027",
                        "record_fiscal_quarter": "1",
                    }
                ],
                "meta": {"total-pages": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(
        base_url="https://api.fiscaldata.treasury.gov/services/api/fiscal_service",
        transport=transport,
    )
    client = TreasuryFiscalClient(settings=FiscastSettings(), http_client=http_client)
    df = client.fetch_deposits_withdrawals(
        start_date=date(2026, 12, 15), end_date=date(2026, 12, 15)
    )

    assert len(requests_seen) == 2
    expected_filter = "record_date:gte:2026-12-15,record_date:lte:2026-12-15"
    assert expected_filter in requests_seen[0].url.params["filter"]
    assert len(df) == 2
    assert pd.isna(df.loc[0, "transaction_catg_desc"])
    assert df.loc[1, "transaction_catg_desc"] == "EFT"


def test_unknown_dataset_raises():
    client = TreasuryFiscalClient(settings=FiscastSettings())
    try:
        with pytest.raises(ValueError, match="Unknown dataset"):
            client.fetch_dataset("does_not_exist")
    finally:
        client.close()
