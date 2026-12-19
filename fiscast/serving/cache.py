from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from fiscast.config import FiscastSettings
from fiscast.models.reconciliation import HierarchicalForecastBundle


class CachedForecastRecord(BaseModel):
    cache_key: str = "latest"
    generated_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    model_name: str
    model_version: str | None = None
    mlflow_run_id: str | None = None
    gold_snapshot_id: int | None = None
    serving_variant: str = "stable"
    forecast_bundle: HierarchicalForecastBundle


class ForecastCache(Protocol):
    backend_name: str

    def get(self, cache_key: str = "latest") -> CachedForecastRecord | None: ...

    def put(
        self, record: CachedForecastRecord, ttl_seconds: int = 86400
    ) -> CachedForecastRecord: ...


class LocalJsonForecastCache:
    """Zero-cost local filesystem JSON cache for forecasts (used in dev, Docker, and CI)."""

    backend_name = "local_json"

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, cache_key: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in cache_key)
        return self.cache_dir / f"{safe}.json"

    def get(self, cache_key: str = "latest") -> CachedForecastRecord | None:
        path = self._path_for(cache_key)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        expires_at = payload.get("expires_at")
        if expires_at is not None and time.time() > float(expires_at):
            return None
        return CachedForecastRecord.model_validate(payload["record"])

    def put(
        self, record: CachedForecastRecord, ttl_seconds: int = 86400
    ) -> CachedForecastRecord:
        path = self._path_for(record.cache_key)
        envelope = {
            "expires_at": int(time.time()) + ttl_seconds if ttl_seconds > 0 else None,
            "record": record.model_dump(mode="json"),
        }
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        tmp_path.replace(path)
        return record


class DynamoDBForecastCache:
    """AWS DynamoDB On-Demand forecast cache (Always Free tier: 25 GB, 25 RCU/WCU)."""

    backend_name = "dynamodb"

    def __init__(
        self,
        table_name: str,
        region_name: str = "us-east-1",
        client: Any | None = None,
    ) -> None:
        self.table_name = table_name
        self.region_name = region_name
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("dynamodb", region_name=self.region_name)
        return self._client

    def get(self, cache_key: str = "latest") -> CachedForecastRecord | None:
        resp = self._get_client().get_item(
            TableName=self.table_name,
            Key={"cache_key": {"S": cache_key}},
            ConsistentRead=False,
        )
        item = resp.get("Item")
        if not item or "payload_json" not in item:
            return None
        expires_attr = item.get("expires_at", {}).get("N")
        if expires_attr is not None and time.time() > float(expires_attr):
            return None
        return CachedForecastRecord.model_validate_json(item["payload_json"]["S"])

    def put(
        self, record: CachedForecastRecord, ttl_seconds: int = 86400
    ) -> CachedForecastRecord:
        item: dict[str, dict[str, str]] = {
            "cache_key": {"S": record.cache_key},
            "payload_json": {"S": record.model_dump_json()},
            "generated_at_utc": {"S": record.generated_at_utc},
            "model_name": {"S": record.model_name},
        }
        if ttl_seconds > 0:
            item["expires_at"] = {"N": str(int(time.time()) + ttl_seconds)}
        self._get_client().put_item(TableName=self.table_name, Item=item)
        return record


def build_forecast_cache(settings: FiscastSettings) -> ForecastCache:
    """Instantiate DynamoDB cache when configured, otherwise local JSON cache."""
    if settings.dynamodb_table_name:
        return DynamoDBForecastCache(
            table_name=settings.dynamodb_table_name,
            region_name=settings.aws_region,
        )
    cache_dir = settings._local_state_dir() / "forecast_cache"
    return LocalJsonForecastCache(cache_dir=cache_dir)
