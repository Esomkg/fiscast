import hashlib
import os
import tempfile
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

    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "fiscast-treasury-forecasting"
    mlflow_registered_model_name: str = "fiscast-treasury-forecaster"

    incremental_lookback_days: int = 3
    max_staleness_business_days: int = 5

    serving_variant: str = "stable"
    dynamodb_table_name: str | None = None
    aws_region: str = "us-east-1"
    forecast_cache_ttl_seconds: int = 604800

    def _local_state_dir(self) -> Path:
        if self.warehouse_path.startswith("file://"):
            parsed = urlparse(self.warehouse_path)
            resolved = Path(unquote(parsed.path)).expanduser().resolve()
        elif self.warehouse_path.startswith(("s3://", "s3a://")):
            parsed = urlparse(self.warehouse_path)
            canonical = f"s3://{parsed.netloc.lower()}/{parsed.path.strip('/')}".rstrip("/")
            key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
            base_dir = (
                Path(tempfile.gettempdir()) / "fiscast" / "remote"
                if os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
                else Path("./data/warehouse/remote")
            )
            resolved = (base_dir / key).resolve()
        else:
            resolved = Path(self.warehouse_path).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def resolved_warehouse_uri(self) -> str:
        if self.warehouse_path.startswith(("s3://", "s3a://", "file://")):
            return self.warehouse_path
        resolved = Path(self.warehouse_path).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved.as_uri()

    def resolved_catalog_uri(self) -> str:
        if self.catalog_uri:
            return self.catalog_uri
        return f"sqlite:///{self._local_state_dir() / 'catalog.db'}"

    def resolved_mlflow_tracking_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        return f"sqlite:///{self._local_state_dir() / 'mlflow.db'}"

    def resolved_mlflow_artifact_location(self) -> str:
        artifact_dir = self._local_state_dir() / "mlartifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        return artifact_dir.as_uri()
