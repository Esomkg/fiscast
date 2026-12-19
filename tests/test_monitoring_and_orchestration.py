from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from fiscast.cli import app as cli_app
from fiscast.config import FiscastSettings
from fiscast.governance.pipeline import seed_synthetic_benchmark_warehouse
from fiscast.models.baselines import QuantileForecast
from fiscast.models.reconciliation import reconcile_bottom_up
from fiscast.monitoring.drift import compute_psi, compute_series_drift
from fiscast.monitoring.online_eval import (
    DriftPolicy,
    run_online_monitoring,
    score_realized_forecasts,
)
from fiscast.serving.app import create_app
from fiscast.serving.cache import CachedForecastRecord, build_forecast_cache


def test_compute_psi_detects_stable_vs_shifted_distributions():
    rng = np.random.default_rng(42)
    ref = rng.normal(10000.0, 500.0, size=200)
    same_dist = rng.normal(10000.0, 500.0, size=100)
    shifted = rng.normal(13000.0, 500.0, size=100)

    assert compute_psi(ref, same_dist) < 0.15
    assert compute_psi(ref, shifted) >= 0.25

    # Sparse/zero-inflated reference where median == min must still detect shift to daily positives
    # without misfiring on a small new high at the same nonzero frequency.
    sparse_ref = np.array([0.0] * 30 + [100.0] * 10)
    sparse_stable = np.array([0.0] * 7 + [100.0] * 3)
    sparse_small_high = np.array([0.0] * 7 + [105.0] * 3)
    sparse_shifted = np.array([100.0] * 10)
    assert compute_psi(sparse_ref, sparse_stable) < 0.10
    assert compute_psi(sparse_ref, sparse_small_high) < 0.10
    assert compute_psi(sparse_ref, sparse_shifted) >= 0.25

    # Nearly flat baseline with one slightly higher day must still flag a sharp drop
    flat_ref = np.array([100.0] * 39 + [101.0])
    assert compute_psi(flat_ref, np.array([100.0] * 10)) < 0.10
    assert compute_psi(flat_ref, np.array([10.0] * 10)) >= 0.25


def test_score_realized_forecasts_computes_exact_metrics_and_handles_partial_overlap():
    dates = ["2026-05-18", "2026-05-19", "2026-05-20"]
    leaves = {
        ("corporate_income_tax", "Deposits"): QuantileForecast(
            p10=np.array([90.0, 90.0, 90.0]),
            p50=np.array([100.0, 100.0, 100.0]),
            p90=np.array([110.0, 110.0, 110.0]),
        )
    }
    bundle = reconcile_bottom_up(leaves, dates)

    # Only first 2 of 3 forecasted dates have realized actuals
    actuals = pd.DataFrame(
        {
            "record_date": ["2026-05-18", "2026-05-19"],
            "tax_bucket": ["corporate_income_tax", "corporate_income_tax"],
            "transaction_type": ["Deposits", "Deposits"],
            "amount_usd_millions": [105.0, 95.0],
        }
    )
    summary = score_realized_forecasts(bundle, actuals)
    assert summary.status == "scored"
    assert summary.matched_observations == 2
    assert summary.wape == pytest.approx(10.0 / 200.0)
    assert summary.coverage_80 == pytest.approx(1.0)

    # No date overlap -> pending_actuals
    future_only = actuals.assign(record_date=["2026-05-01", "2026-05-02"])
    pending = score_realized_forecasts(bundle, future_only)
    assert pending.status == "pending_actuals"
    assert pending.matched_observations == 0


def test_compute_series_drift_flags_critical_shift_and_keeps_stable_series_calm():
    dates = pd.bdate_range("2026-01-05", periods=50)
    vals = np.concatenate([np.full(40, 5000.0), np.full(10, 9500.0)])
    vals[:40] += np.linspace(-100.0, 100.0, 40)
    rng = np.random.default_rng(7)
    stable_vals = rng.normal(5000.0, 100.0, size=50)
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "record_date": dates.date,
                    "tax_bucket": "withheld_income_employment",
                    "transaction_type": "Deposits",
                    "amount_usd_millions": vals,
                }
            ),
            pd.DataFrame(
                {
                    "record_date": dates.date,
                    "tax_bucket": "corporate_income_tax",
                    "transaction_type": "Deposits",
                    "amount_usd_millions": stable_vals,
                }
            ),
        ],
        ignore_index=True,
    )
    res = compute_series_drift(df, reference_window=40, current_window=10)
    by_bucket = {r.tax_bucket: r for r in res}
    assert by_bucket["withheld_income_employment"].severity == "critical"
    assert (
        by_bucket["withheld_income_employment"].psi is not None
        and by_bucket["withheld_income_employment"].psi >= 0.25
    )
    assert by_bucket["corporate_income_tax"].severity == "stable"
    assert (
        by_bucket["corporate_income_tax"].psi is not None
        and by_bucket["corporate_income_tax"].psi < 0.10
    )


def test_online_monitoring_auto_retrain_and_fastapi_monitoring_endpoint(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "mon_wh"))
    seed_synthetic_benchmark_warehouse(settings)

    # First run with empty forecast cache -> recommends and triggers auto-retrain
    report_file = tmp_path / "out" / "monitoring.json"
    report = run_online_monitoring(
        policy=DriftPolicy(critical_psi=0.25),
        auto_retrain=True,
        use_ray=False,
        n_folds=2,
        horizon=5,
        report_out=str(report_file),
        settings=settings,
    )
    assert report.realized_accuracy.status == "no_forecast"
    assert report.retrain_recommended is True
    assert report.retrain_triggered is True
    assert report.retrained_mlflow_run_id is not None
    assert report_file.exists()

    # Cache should now be populated by auto-retrain
    cache = build_forecast_cache(settings)
    cached = cache.get("latest")
    assert cached is not None
    assert isinstance(cached, CachedForecastRecord)

    # FastAPI GET /monitoring serves the persisted monitoring report
    client = TestClient(create_app(settings=settings, cache=cache))
    resp = client.get("/monitoring")
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrain_triggered"] is True
    assert body["gold_snapshot_id"] == report.gold_snapshot_id


def test_cli_monitor_and_scheduled_workflow_manifest(tmp_path: Path):
    wh = tmp_path / "cli_mon_wh"
    settings = FiscastSettings(warehouse_path=str(wh))
    seed_synthetic_benchmark_warehouse(settings)

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "monitor",
            "--no-auto-retrain",
            "--warehouse-path",
            str(wh),
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output[res.output.index("{") :])
    assert payload["retrain_recommended"] is True
    assert payload["retrain_triggered"] is False

    repo_root = Path(__file__).resolve().parents[1]
    wf = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "daily-online-loop.yml").read_text(encoding="utf-8")
    )
    assert "schedule" in wf[True] or "schedule" in wf.get("on", {})
    assert (repo_root / "infra" / "terraform" / "modules" / "orchestration" / "main.tf").exists()


def test_lambda_handler_dispatches_step_functions_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fiscast.serving import lambda_handler

    wh = tmp_path / "lambda_sfn_wh"
    settings = FiscastSettings(warehouse_path=str(wh))
    seed_synthetic_benchmark_warehouse(settings)
    monkeypatch.setenv("FISCAST_WAREHOUSE_PATH", str(wh))

    mon_res = lambda_handler.handler({"fiscast_task": "monitor"}, None)
    assert mon_res["retrain_recommended"] is True
    assert mon_res["retrain_triggered"] is False

    pub_res = lambda_handler.handler(
        {"fiscast_task": "retrain_and_publish", "n_folds": 2, "horizon": 5}, None
    )
    assert pub_res["status"] == "published"
    assert pub_res["mlflow_run_id"] is not None

    with pytest.raises(ValueError, match="Unsupported fiscast_task"):
        lambda_handler.handler({"fiscast_task": "unknown_task"}, None)


def test_monitoring_recommends_retrain_when_cached_forecast_horizon_is_exhausted(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "exhausted_wh"))
    seed_synthetic_benchmark_warehouse(settings)
    cache = build_forecast_cache(settings)

    # Seed a cached forecast whose dates have all already realized in the warehouse
    past_bundle = reconcile_bottom_up(
        {
            ("withheld_income_employment", "Deposits"): QuantileForecast(
                p10=np.array([1.0, 1.0]),
                p50=np.array([2.0, 2.0]),
                p90=np.array([3.0, 3.0]),
            )
        },
        forecast_dates=["2026-01-05", "2026-01-06"],
    )
    cache.put(
        CachedForecastRecord(
            cache_key="latest",
            model_name="lightgbm_quantile",
            forecast_bundle=past_bundle,
        ),
        ttl_seconds=604800,
    )

    report = run_online_monitoring(
        policy=DriftPolicy(critical_psi=99.0, max_realized_wape=99.0, min_coverage_80=0.0),
        auto_retrain=False,
        settings=settings,
        cache=cache,
    )
    assert report.retrain_recommended is True
    assert any("exhausted" in reason.lower() for reason in report.retrain_reasons)


