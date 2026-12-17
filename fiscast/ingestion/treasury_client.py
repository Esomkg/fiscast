from __future__ import annotations

import time
from datetime import date
from typing import Any

import httpx
import pandas as pd

from fiscast.config import FiscastSettings

ENDPOINTS: dict[str, str] = {
    "deposits_withdrawals": "/v1/accounting/dts/deposits_withdrawals_operating_cash",
    "operating_cash_balance": "/v1/accounting/dts/operating_cash_balance",
}


def _clean_nulls(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in records:
        cleaned.append(
            {
                k: (None if isinstance(v, str) and v.strip().lower() == "null" else v)
                for k, v in row.items()
            }
        )
    return cleaned


class TreasuryFiscalClient:
    """Client for the official U.S. Treasury Fiscal Data API."""

    def __init__(
        self,
        settings: FiscastSettings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or FiscastSettings()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.settings.api_base_url,
            timeout=self.settings.api_timeout_seconds,
            headers={"Accept": "application/json", "User-Agent": "fiscast/0.1.0"},
        )

    def __enter__(self) -> TreasuryFiscalClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get_page(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.settings.api_max_retries):
            try:
                response = self._client.get(endpoint, params=params)
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient Treasury API error {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                return response.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt + 1 < self.settings.api_max_retries:
                    time.sleep(0.5 * (2**attempt))
        assert last_exc is not None
        raise last_exc

    def fetch_dataset(
        self,
        dataset: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        if dataset not in ENDPOINTS:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {sorted(ENDPOINTS)}")

        endpoint = ENDPOINTS[dataset]
        filters: list[str] = []
        if start_date is not None:
            filters.append(f"record_date:gte:{start_date.isoformat()}")
        if end_date is not None:
            filters.append(f"record_date:lte:{end_date.isoformat()}")

        page_number = 1
        all_rows: list[dict[str, Any]] = []

        while True:
            params: dict[str, Any] = {
                "page[number]": page_number,
                "page[size]": self.settings.api_page_size,
                "sort": "record_date,src_line_nbr",
            }
            if filters:
                params["filter"] = ",".join(filters)

            payload = self._get_page(endpoint, params)
            rows = payload.get("data", [])
            if rows:
                all_rows.extend(_clean_nulls(rows))

            total_pages = int(payload.get("meta", {}).get("total-pages", 1) or 1)
            if page_number >= total_pages or not rows:
                break
            page_number += 1

        return pd.DataFrame(all_rows)

    def fetch_deposits_withdrawals(
        self, start_date: date | None = None, end_date: date | None = None
    ) -> pd.DataFrame:
        return self.fetch_dataset("deposits_withdrawals", start_date=start_date, end_date=end_date)

    def fetch_operating_cash_balance(
        self, start_date: date | None = None, end_date: date | None = None
    ) -> pd.DataFrame:
        return self.fetch_dataset(
            "operating_cash_balance", start_date=start_date, end_date=end_date
        )
