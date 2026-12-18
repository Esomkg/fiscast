from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from mangum import Mangum

from fiscast.config import FiscastSettings
from fiscast.models.baselines import QuantileForecast
from fiscast.models.reconciliation import HierarchicalForecastBundle, reconcile_bottom_up
from fiscast.serving.app import create_app
from fiscast.serving.cache import (
    CachedForecastRecord,
    DynamoDBForecastCache,
    LocalJsonForecastCache,
)
from fiscast.serving.simulator import TaxShockRequest, simulate_tax_shock


def _sample_bundle() -> HierarchicalForecastBundle:
    dates = ["2026-05-18", "2026-05-19", "2026-05-20", "2026-05-21", "2026-05-22"]
    leaves = {
        ("withheld_income_employment", "Deposits"): QuantileForecast(
            p10=np.array([10000.0] * 5),
            p50=np.array([12000.0] * 5),
            p90=np.array([14000.0] * 5),
        ),
        ("corporate_income_tax", "Deposits"): QuantileForecast(
            p10=np.array([3000.0] * 5),
            p50=np.array([4000.0] * 5),
            p90=np.array([5000.0] * 5),
        ),
        ("tax_refunds", "Withdrawals"): QuantileForecast(
            p10=np.array([2000.0] * 5),
            p50=np.array([3000.0] * 5),
            p90=np.array([4000.0] * 5),
        ),
    }
    return reconcile_bottom_up(leaves, dates)


def _sample_record(variant: str = "stable") -> CachedForecastRecord:
    return CachedForecastRecord(
        cache_key="latest",
        model_name="champion_challenger_selected",
        model_version="1",
        mlflow_run_id="run-abc123",
        gold_snapshot_id=424242,
        serving_variant=variant,
        forecast_bundle=_sample_bundle(),
    )


def test_tax_shock_simulator_preserves_coherence_and_computes_exact_net_impact():
    bundle = _sample_bundle()
    # Baseline/day: deposits = 16000, withdrawals = 3000 -> net = 13000 * 5 = 65000
    # Shock: corporate -25% (-5000 total), refunds +10% (+1500 withdrawals) -> net impact = -6500
    res = simulate_tax_shock(
        bundle,
        TaxShockRequest(
            scenario_name="corp_cut_refund_surge",
            bucket_shocks_pct={"corporate_income_tax": -0.25, "tax_refunds": 0.10},
        ),
    )
    assert res.baseline_net_p50_total == pytest.approx(65000.0)
    assert res.shocked_net_p50_total == pytest.approx(58500.0)
    assert res.net_impact_usd_millions == pytest.approx(-6500.0)

    # Verify exact hierarchical coherence on shocked bundle
    totals = {s.name: s for s in res.shocked_forecast.transaction_totals}
    dep = np.asarray(totals["total_deposits"].p50)
    wd = np.asarray(totals["total_withdrawals"].p50)
    net = np.asarray(res.shocked_forecast.net_cashflow.p50)
    assert np.allclose(dep - wd, net)
    assert np.all(np.asarray(res.shocked_forecast.net_cashflow.p10) <= net)
    assert np.all(net <= np.asarray(res.shocked_forecast.net_cashflow.p90))


def test_fastapi_serving_endpoints_otel_headers_and_sub_150ms_latency(tmp_path: Path):
    settings = FiscastSettings(
        warehouse_path=str(tmp_path / "srv_wh"),
        serving_variant="canary",
    )
    cache = LocalJsonForecastCache(tmp_path / "srv_wh" / "forecast_cache")
    app = create_app(settings=settings, cache=cache)
    client = TestClient(app)

    # Before cache is populated: /health is ok, /ready and /forecast return 503 (never train online)
    h0 = client.get("/health")
    assert h0.status_code == 200
    assert h0.json()["cache_populated"] is False
    assert client.get("/ready").status_code == 503
    assert client.get("/forecast").status_code == 503

    # Populate cache on a fresh app instance and verify /ready, /forecast, /simulate, /metrics
    cache.put(_sample_record(variant="canary"))
    client = TestClient(create_app(settings=settings, cache=cache))

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["gold_snapshot_id"] == 424242
    assert r_ready.headers["X-Fiscast-Variant"] == "canary"
    assert len(r_ready.headers["X-Trace-Id"]) == 32

    r_fc = client.get("/forecast", params={"tax_bucket": "corporate_income_tax"})
    assert r_fc.status_code == 200
    assert r_fc.headers["X-Cache"] == "HIT"
    body = r_fc.json()
    assert len(body["bottom_level"]) == 1
    assert body["bottom_level"][0]["name"] == "corporate_income_tax"

    r_sim = client.post(
        "/simulate",
        json={
            "scenario_name": "recession_stress",
            "macro_shock_pct": -0.10,
            "bucket_shocks_pct": {"tax_refunds": 0.20},
        },
    )
    assert r_sim.status_code == 200
    assert r_sim.json()["net_impact_usd_millions"] < 0.0

    # Invalid shock outside bounds returns 422
    r_bad = client.post("/simulate", json={"bucket_shocks_pct": {"corporate_income_tax": -0.99}})
    assert r_bad.status_code == 422

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    m = r_metrics.json()
    assert m["cache_hits"] >= 2
    assert m["latency_p95_ms"] < 150.0
    assert m["error_rate"] == 0.0


def test_dynamodb_cache_roundtrip_and_mangum_lambda_invocation(tmp_path: Path):
    class _FakeDynamoClient:
        def __init__(self) -> None:
            self.store: dict[str, dict[str, Any]] = {}

        def put_item(self, TableName: str, Item: dict[str, Any]) -> dict[str, Any]:
            self.store[Item["cache_key"]["S"]] = Item
            return {"ResponseMetadata": {"HTTPStatusCode": 200}}

        def get_item(
            self, TableName: str, Key: dict[str, Any], ConsistentRead: bool = False
        ) -> dict[str, Any]:
            item = self.store.get(Key["cache_key"]["S"])
            return {"Item": item} if item else {}

    fake_ddb = _FakeDynamoClient()
    ddb_cache = DynamoDBForecastCache(table_name="fiscast-dev-forecast-cache", client=fake_ddb)
    ddb_cache.put(_sample_record(variant="lambda"))
    loaded = ddb_cache.get("latest")
    assert loaded is not None
    assert loaded.gold_snapshot_id == 424242

    # Invoke FastAPI via Mangum with an AWS Lambda Function URL HTTP API v2 event
    settings = FiscastSettings(
        warehouse_path=str(tmp_path / "lambda_wh"), serving_variant="lambda"
    )
    lambda_app = create_app(settings=settings, cache=ddb_cache)
    handler = Mangum(lambda_app, lifespan="off")

    event = {
        "version": "2.0",
        "routeKey": "GET /forecast",
        "rawPath": "/forecast",
        "rawQueryString": "",
        "headers": {"host": "lambda.example.com"},
        "requestContext": {
            "http": {
                "method": "GET",
                "path": "/forecast",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "pytest",
            }
        },
        "isBase64Encoded": False,
    }
    resp = handler(event, {})
    assert resp["statusCode"] == 200
    assert resp["headers"]["x-cache"] == "HIT"
    assert resp["headers"]["x-fiscast-variant"] == "lambda"


def test_argo_rollout_and_terraform_manifests_are_well_formed():
    repo_root = Path(__file__).resolve().parents[1]
    rollout_path = repo_root / "infra" / "k8s" / "argo-rollout.yaml"
    docs = list(yaml.safe_load_all(rollout_path.read_text(encoding="utf-8")))
    kinds = [d["kind"] for d in docs if d]
    assert "Rollout" in kinds
    assert "AnalysisTemplate" in kinds
    assert kinds.count("Service") == 2

    rollout = next(d for d in docs if d and d["kind"] == "Rollout")
    steps = rollout["spec"]["strategy"]["canary"]["steps"]
    weights = [s["setWeight"] for s in steps if "setWeight" in s]
    assert weights == [20, 50, 100]

    tf_root = repo_root / "infra" / "terraform"
    assert (tf_root / "main.tf").exists()
    assert (tf_root / "modules" / "budget_guardrail" / "main.tf").exists()
    assert (tf_root / "modules" / "serving_lambda" / "main.tf").exists()
