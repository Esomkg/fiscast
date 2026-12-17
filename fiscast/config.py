from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class FiscastSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FISCAST_", extra="ignore")

    api_base_url: str = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
    api_page_size: int = 1000
    api_timeout_seconds: float = 30.0
    api_max_retries: int = 3

    catalog_type: Literal["sql", "glue"] = "sql"
    catalog_name: str = "fiscast"
    warehouse_path: str = "./data/warehouse"
    catalog_uri: str | None = None

    incremental_lookback_days: int = 3
    max_staleness_business_days: int = 5

    def resolved_warehouse_uri(self) -> str:
        if self.warehouse_path.startswith(("s3://", "s3a://", "file://")):
            return self.warehouse_path
        resolved = Path(self.warehouse_path).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved.as_uri()

    def resolved_catalog_uri(self) -> str:
        if self.catalog_uri:
            return self.catalog_uri
        if self.warehouse_path.startswith("file://"):
            parsed = urlparse(self.warehouse_path)
            resolved = Path(unquote(parsed.path)).expanduser().resolve()
        else:
            resolved = Path(self.warehouse_path).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{resolved / 'catalog.db'}"
