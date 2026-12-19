from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fiscast.config import FiscastSettings
from fiscast.governance.pipeline import seed_synthetic_benchmark_warehouse
from fiscast.serving.app import create_app


def test_dashboard_root_serves_interactive_html_and_empty_history_gracefully(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "empty_ui_wh"))
    client = TestClient(create_app(settings=settings))

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    assert "Fiscast" in root.text
    assert "fan-chart" in root.text
    assert "/simulate" in root.text
    assert "/api/history" in root.text

    hist = client.get("/api/history?days=15")
    assert hist.status_code == 200
    body = hist.json()
    assert body["status"] == "no_history"
    assert body["dates"] == []
    assert body["net_cashflow"] == []

    # Verify read-only GET /api/history does not create Iceberg tables on an empty warehouse
    from fiscast.lakehouse.catalog import load_iceberg_catalog
    from fiscast.lakehouse.tables import GOLD_TAX_FEATURES_TABLE

    assert not load_iceberg_catalog(settings).table_exists(GOLD_TAX_FEATURES_TABLE)


def test_api_history_returns_reconciled_trailing_actuals_and_runbook_exists(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "seeded_ui_wh"))
    seed_synthetic_benchmark_warehouse(settings)
    client = TestClient(create_app(settings=settings))

    hist = client.get("/api/history?days=10")
    assert hist.status_code == 200
    body = hist.json()
    assert body["status"] == "ok"
    assert len(body["dates"]) == 10
    assert len(body["net_cashflow"]) == 10
    assert "Deposits" in body["transaction_totals"]
    assert len(body["series"]) >= 2

    # Verify exact net cashflow = Deposits - Withdrawals on the latest reporting date
    latest_date = body["dates"][-1]
    dep_map = {p["date"]: p["value"] for p in body["transaction_totals"].get("Deposits", [])}
    wdr_map = {p["date"]: p["value"] for p in body["transaction_totals"].get("Withdrawals", [])}
    net_map = {p["date"]: p["value"] for p in body["net_cashflow"]}
    expected_net = dep_map.get(latest_date, 0.0) - wdr_map.get(latest_date, 0.0)
    assert abs(net_map[latest_date] - expected_net) < 1e-3

    runbook = Path(__file__).resolve().parents[1] / "docs" / "RUNBOOK.md"
    assert runbook.exists()
    text = runbook.read_text(encoding="utf-8")
    assert "terraform apply" in text
    assert "fiscast serve" in text


def test_monitoring_report_persists_to_dynamodb_when_configured(tmp_path: Path):
    from fiscast.monitoring.online_eval import (
        OnlineMonitoringReport,
        RealizedAccuracySummary,
        load_latest_monitoring_report,
        save_monitoring_report,
    )

    store: dict[str, dict] = {}

    class _FakeDDB:
        def put_item(self, *, TableName: str, Item: dict) -> dict:
            store[Item["cache_key"]["S"]] = Item
            return {}

        def get_item(self, *, TableName: str, Key: dict, ConsistentRead: bool = False) -> dict:
            item = store.get(Key["cache_key"]["S"])
            return {"Item": item} if item else {}

    ddb = _FakeDDB()
    writer_cfg = FiscastSettings(
        warehouse_path=str(tmp_path / "writer_wh"),
        dynamodb_table_name="fiscast-test-cache",
    )
    reader_cfg = FiscastSettings(
        warehouse_path=str(tmp_path / "reader_wh"),
        dynamodb_table_name="fiscast-test-cache",
    )
    report = OnlineMonitoringReport(
        gold_snapshot_id=42,
        realized_accuracy=RealizedAccuracySummary(
            status="pending_actuals", matched_observations=0
        ),
        max_psi=0.05,
        retrain_recommended=False,
    )
    save_monitoring_report(report, writer_cfg, dynamodb_client=ddb)
    loaded = load_latest_monitoring_report(reader_cfg, dynamodb_client=ddb)
    assert loaded is not None
    assert loaded["gold_snapshot_id"] == 42
    assert loaded["max_psi"] == 0.05
