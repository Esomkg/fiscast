from __future__ import annotations

import json
import logging
import time
from collections import deque
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from pydantic import BaseModel

from fiscast.config import FiscastSettings
from fiscast.serving.cache import CachedForecastRecord, ForecastCache, build_forecast_cache
from fiscast.serving.simulator import TaxShockRequest, TaxShockResponse, simulate_tax_shock

logger = logging.getLogger("fiscast.serving")


def _configure_tracer() -> trace.Tracer:
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider(resource=Resource.create({"service.name": "fiscast-api"}))
        trace.set_tracer_provider(provider)
    return trace.get_tracer("fiscast.serving")


def _emit_cloudwatch_emf(
    *,
    route: str,
    status_code: int,
    latency_ms: float,
    variant: str,
    cache_status: str | None = None,
) -> None:
    """Emit CloudWatch Embedded Metric Format (EMF) JSON log for $0 Always Free metrics."""
    emf = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": "Fiscast/Serving",
                    "Dimensions": [["Route", "Variant"]],
                    "Metrics": [
                        {"Name": "LatencyMs", "Unit": "Milliseconds"},
                        {"Name": "RequestCount", "Unit": "Count"},
                        {"Name": "ErrorCount", "Unit": "Count"},
                    ],
                }
            ],
        },
        "Route": route,
        "Variant": variant,
        "StatusCode": status_code,
        "CacheStatus": cache_status or "NA",
        "LatencyMs": round(latency_ms, 3),
        "RequestCount": 1,
        "ErrorCount": 1 if status_code >= 500 else 0,
    }
    logger.info(json.dumps(emf))


class _MetricsTracker:
    def __init__(self, window: int = 500) -> None:
        self.total_requests = 0
        self.error_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.latencies_ms: deque[float] = deque(maxlen=window)

    def record(self, latency_ms: float, status_code: int, cache_status: str | None = None) -> None:
        self.total_requests += 1
        if status_code >= 500:
            self.error_requests += 1
        if cache_status == "HIT":
            self.cache_hits += 1
        elif cache_status == "MISS":
            self.cache_misses += 1
        self.latencies_ms.append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        arr = np.asarray(self.latencies_ms, dtype=float)
        p50 = float(np.percentile(arr, 50)) if arr.size else 0.0
        p95 = float(np.percentile(arr, 95)) if arr.size else 0.0
        cache_total = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / cache_total) if cache_total else 0.0
        error_rate = (self.error_requests / self.total_requests) if self.total_requests else 0.0
        return {
            "total_requests": self.total_requests,
            "error_requests": self.error_requests,
            "error_rate": round(error_rate, 6),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(hit_rate, 6),
            "latency_p50_ms": round(p50, 3),
            "latency_p95_ms": round(p95, 3),
        }


class ForecastResponse(BaseModel):
    cache_status: str
    cache_backend: str
    serving_variant: str
    generated_at_utc: str
    model_name: str
    model_version: str | None = None
    mlflow_run_id: str | None = None
    gold_snapshot_id: int | None = None
    horizon: int
    dates: list[str]
    bottom_level: list[dict[str, Any]]
    transaction_totals: list[dict[str, Any]]
    net_cashflow: dict[str, Any]


def create_app(
    settings: FiscastSettings | None = None,
    cache: ForecastCache | None = None,
) -> FastAPI:
    """Create the Fiscast FastAPI serving application with OTel tracing and caching."""
    cfg = settings or FiscastSettings()
    forecast_cache = cache or build_forecast_cache(cfg)
    tracer = _configure_tracer()
    tracker = _MetricsTracker()

    app = FastAPI(
        title="Fiscast Treasury Forecast API",
        version="0.1.0",
        description=(
            "Low-latency P10/P50/P90 U.S. Treasury & tax receipt forecasting and "
            "what-if fiscal shock simulation API ($0/mo serverless stack)."
        ),
    )
    app.state.settings = cfg
    app.state.cache = forecast_cache
    app.state.metrics = tracker

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next: Any) -> Response:
        start = time.perf_counter()
        with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
            span.set_attribute("http.method", request.method)
            span.set_attribute("http.route", request.url.path)
            span.set_attribute("fiscast.variant", cfg.serving_variant)
            response: Response = await call_next(request)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            trace_id = f"{span.get_span_context().trace_id:032x}"
            cache_status = response.headers.get("X-Cache")

            response.headers["X-Trace-Id"] = trace_id
            response.headers["X-Fiscast-Variant"] = cfg.serving_variant
            response.headers["X-Latency-Ms"] = f"{elapsed_ms:.2f}"

            span.set_attribute("http.status_code", response.status_code)
            span.set_attribute("fiscast.latency_ms", round(elapsed_ms, 3))
            if request.url.path not in {"/health", "/ready", "/metrics"}:
                tracker.record(elapsed_ms, response.status_code, cache_status=cache_status)
            _emit_cloudwatch_emf(
                route=request.url.path,
                status_code=response.status_code,
                latency_ms=elapsed_ms,
                variant=cfg.serving_variant,
                cache_status=cache_status,
            )
            return response

    def _load_cached_record() -> CachedForecastRecord:
        with tracer.start_as_current_span("cache.get"):
            cached = forecast_cache.get("latest")
        if cached is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No cached forecast available. Populate the cache out-of-band via "
                    "`fiscast publish-forecast`."
                ),
            )
        return cached

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        html = (
            resources.files("fiscast.serving.ui")
            .joinpath("index.html")
            .read_text(encoding="utf-8")
        )
        return HTMLResponse(content=html)

    @app.get("/api/history")
    def history(
        days: int = Query(30, ge=1, le=180, description="Trailing reporting dates to return."),
    ) -> dict[str, Any]:
        from fiscast.lakehouse.catalog import load_iceberg_catalog
        from fiscast.lakehouse.tables import GOLD_TAX_FEATURES_TABLE

        empty_resp = {
            "status": "no_history",
            "gold_snapshot_id": None,
            "dates": [],
            "net_cashflow": [],
            "transaction_totals": {},
            "series": [],
        }
        try:
            catalog = load_iceberg_catalog(cfg)
            if not catalog.table_exists(GOLD_TAX_FEATURES_TABLE):
                return empty_resp
            table = catalog.load_table(GOLD_TAX_FEATURES_TABLE)
            snap = table.current_snapshot()
            if snap is None:
                return empty_resp
            snapshot_id = snap.snapshot_id
            df = table.scan(snapshot_id=snapshot_id).to_pandas()
        except Exception:
            return empty_resp

        if df.empty:
            return {**empty_resp, "gold_snapshot_id": snapshot_id}

        work = df[["record_date", "tax_bucket", "transaction_type", "amount_usd_millions"]].copy()
        work["date_iso"] = pd.to_datetime(work["record_date"]).dt.date.astype(str)
        unique_dates = sorted(work["date_iso"].unique())[-days:]
        work = work.loc[work["date_iso"].isin(unique_dates)].copy()
        work["amount_usd_millions"] = work["amount_usd_millions"].astype(float)

        # Transaction totals per day
        tx_totals: dict[str, list[dict[str, Any]]] = {}
        daily_by_tx = (
            work.groupby(["transaction_type", "date_iso"], as_index=False)["amount_usd_millions"]
            .sum()
            .sort_values("date_iso")
        )
        dep_map: dict[str, float] = {}
        wdr_map: dict[str, float] = {}
        for tx_type, grp in daily_by_tx.groupby("transaction_type", sort=True):
            pts = [
                {"date": str(row["date_iso"]), "value": round(float(row["amount_usd_millions"]), 4)}
                for _, row in grp.iterrows()
            ]
            tx_totals[str(tx_type)] = pts
            if str(tx_type) == "Deposits":
                dep_map = {p["date"]: p["value"] for p in pts}
            elif str(tx_type) == "Withdrawals":
                wdr_map = {p["date"]: p["value"] for p in pts}

        net_cashflow = [
            {
                "date": d,
                "value": round(dep_map.get(d, 0.0) - wdr_map.get(d, 0.0), 4),
            }
            for d in unique_dates
        ]

        series_list: list[dict[str, Any]] = []
        grouped = (
            work.groupby(["tax_bucket", "transaction_type", "date_iso"], as_index=False)[
                "amount_usd_millions"
            ]
            .sum()
            .sort_values(["tax_bucket", "transaction_type", "date_iso"])
        )
        for (bucket, tx_type), grp in grouped.groupby(
            ["tax_bucket", "transaction_type"], sort=True
        ):
            series_list.append(
                {
                    "tax_bucket": str(bucket),
                    "transaction_type": str(tx_type),
                    "points": [
                        {
                            "date": str(row["date_iso"]),
                            "value": round(float(row["amount_usd_millions"]), 4),
                        }
                        for _, row in grp.iterrows()
                    ],
                }
            )

        return {
            "status": "ok",
            "gold_snapshot_id": snapshot_id,
            "dates": unique_dates,
            "net_cashflow": net_cashflow,
            "transaction_totals": tx_totals,
            "series": series_list,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        cached = forecast_cache.get("latest")
        return {
            "status": "ok",
            "serving_variant": cfg.serving_variant,
            "cache_backend": forecast_cache.backend_name,
            "cache_populated": cached is not None,
            "active_model": cached.model_name if cached else None,
            "gold_snapshot_id": cached.gold_snapshot_id if cached else None,
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        cached = forecast_cache.get("latest")
        if cached is None:
            raise HTTPException(
                status_code=503,
                detail="Forecast cache is empty; populate via `fiscast publish-forecast`.",
            )
        return {
            "status": "ready",
            "serving_variant": cfg.serving_variant,
            "generated_at_utc": cached.generated_at_utc,
            "gold_snapshot_id": cached.gold_snapshot_id,
        }

    @app.get("/forecast", response_model=ForecastResponse)
    def get_forecast(
        response: Response,
        tax_bucket: str | None = Query(None, description="Optional tax_bucket filter."),
        transaction_type: str | None = Query(None, description="Optional Deposits/Withdrawals."),
    ) -> ForecastResponse:
        record = _load_cached_record()
        cache_status = "HIT"
        response.headers["X-Cache"] = cache_status

        bundle = record.forecast_bundle
        bottom = [s.model_dump(mode="json") for s in bundle.bottom_level]
        if tax_bucket:
            bottom = [s for s in bottom if s["name"] == tax_bucket]
        if transaction_type:
            tx_lower = transaction_type.lower()
            bottom = [s for s in bottom if s["transaction_type"].lower() == tx_lower]

        return ForecastResponse(
            cache_status=cache_status,
            cache_backend=forecast_cache.backend_name,
            serving_variant=cfg.serving_variant,
            generated_at_utc=record.generated_at_utc,
            model_name=record.model_name,
            model_version=record.model_version,
            mlflow_run_id=record.mlflow_run_id,
            gold_snapshot_id=record.gold_snapshot_id,
            horizon=bundle.horizon,
            dates=bundle.dates,
            bottom_level=bottom,
            transaction_totals=[s.model_dump(mode="json") for s in bundle.transaction_totals],
            net_cashflow=bundle.net_cashflow.model_dump(mode="json"),
        )

    @app.post("/simulate", response_model=TaxShockResponse)
    def post_simulate(
        payload: TaxShockRequest,
        response: Response,
    ) -> TaxShockResponse:
        record = _load_cached_record()
        response.headers["X-Cache"] = "HIT"
        with tracer.start_as_current_span("simulate.tax_shock"):
            try:
                return simulate_tax_shock(record.forecast_bundle, payload)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/monitoring")
    def monitoring() -> dict[str, Any]:
        from fiscast.monitoring.online_eval import monitoring_report_path

        path = monitoring_report_path(cfg)
        if not path.exists():
            return {"status": "no_monitoring_report"}
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return {
            "serving_variant": cfg.serving_variant,
            "cache_backend": forecast_cache.backend_name,
            **tracker.snapshot(),
        }

    return app


app = create_app()
