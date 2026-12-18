from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from fiscast.cli import app
from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import ModelBacktestMetrics
from fiscast.governance.gate import PromotionGatePolicy, evaluate_promotion_gate
from fiscast.governance.model_card import render_model_card
from fiscast.governance.pipeline import (
    run_governance_gate,
    seed_synthetic_benchmark_warehouse,
)
from fiscast.models.reconciliation import (
    HierarchicalForecastBundle,
    ReconciledSeriesForecast,
)
from fiscast.training.ray_trainer import TrainingRunReport


def _make_report(
    *,
    lgbm_wape: float = 0.12,
    lgbm_pinball: float = 120.0,
    lgbm_coverage: float = 0.78,
    baseline_wape: float = 0.25,
    baseline_pinball: float = 240.0,
    series_evaluated: int = 3,
    total_predictions: int = 60,
) -> TrainingRunReport:
    return TrainingRunReport(
        mlflow_run_id="run-abc123",
        mlflow_experiment_name="fiscast-test",
        mlflow_tracking_uri="sqlite:///tmp/mlflow.db",
        execution_engine="local",
        gold_snapshot_id=987654321,
        n_folds=4,
        horizon=5,
        min_train_size=20,
        lgbm_metrics=ModelBacktestMetrics(
            model_name="lightgbm_quantile",
            series_evaluated=series_evaluated,
            total_predictions=total_predictions,
            wape=lgbm_wape,
            pinball_p10=lgbm_pinball * 0.8,
            pinball_p50=lgbm_pinball,
            pinball_p90=lgbm_pinball * 1.2,
            mean_pinball_loss=lgbm_pinball,
            coverage_80=lgbm_coverage,
        ),
        baseline_metrics=[
            ModelBacktestMetrics(
                model_name="seasonal_naive",
                series_evaluated=series_evaluated,
                total_predictions=total_predictions,
                wape=baseline_wape,
                pinball_p10=baseline_pinball * 0.8,
                pinball_p50=baseline_pinball,
                pinball_p90=baseline_pinball * 1.2,
                mean_pinball_loss=baseline_pinball,
                coverage_80=0.75,
            )
        ],
        beats_seasonal_naive_wape=lgbm_wape < baseline_wape,
        beats_seasonal_naive_pinball=lgbm_pinball < baseline_pinball,
        reconciled_forecasts=HierarchicalForecastBundle(
            reconciliation_method="bottom_up_additive_p50_rss_intervals",
            horizon=1,
            dates=["2026-12-16"],
            bottom_level=[],
            transaction_totals=[],
            net_cashflow=ReconciledSeriesForecast(
                level="total",
                name="total_treasury_net_cashflow",
                transaction_type="Net",
                dates=["2026-12-16"],
                p10=[80.0],
                p50=[100.0],
                p90=[120.0],
            ),
        ),
    )


def test_promotion_gate_passes_when_candidate_beats_baseline_and_calibrated():
    report = _make_report(lgbm_wape=0.14, lgbm_pinball=110.0, lgbm_coverage=0.79)
    decision = evaluate_promotion_gate(report)
    assert decision.passed is True
    assert decision.failed_checks == []
    assert decision.recommended_alias == "staging"


@pytest.mark.parametrize(
    ("kwargs", "expected_failure"),
    [
        ({"lgbm_wape": 0.30, "baseline_wape": 0.25}, "wape_beats_baseline"),
        ({"lgbm_pinball": 300.0, "baseline_pinball": 240.0}, "pinball_beats_baseline"),
        ({"lgbm_coverage": 0.35}, "calibration_coverage_80"),
        ({"lgbm_coverage": 0.995}, "calibration_coverage_80"),
        ({"lgbm_wape": 0.72, "baseline_wape": 0.80}, "wape_ceiling"),
    ],
)
def test_promotion_gate_fails_on_regression_or_miscalibration(kwargs, expected_failure):
    report = _make_report(**kwargs)
    decision = evaluate_promotion_gate(report)
    assert decision.passed is False
    assert expected_failure in decision.failed_checks
    assert decision.recommended_alias == "rejected"


def test_promotion_gate_blocks_regression_against_existing_champion():
    report = _make_report(lgbm_wape=0.18, lgbm_pinball=150.0, lgbm_coverage=0.78)
    same_ctx = {
        "gold_snapshot_id": report.gold_snapshot_id,
        "n_folds": report.n_folds,
        "horizon": report.horizon,
        "min_train_size": report.min_train_size,
    }
    decision = evaluate_promotion_gate(
        report,
        champion_version="2",
        champion_metrics={"wape": 0.14, "mean_pinball_loss": 130.0},
        champion_context=same_ctx,
    )
    assert decision.passed is False
    assert "wape_no_champion_regression" in decision.failed_checks
    assert "pinball_no_champion_regression" in decision.failed_checks


def test_promotion_gate_skips_champion_comparison_when_snapshot_differs():
    report = _make_report(lgbm_wape=0.18, lgbm_pinball=150.0, lgbm_coverage=0.78)
    stale_ctx = {
        "gold_snapshot_id": 111111111,
        "n_folds": report.n_folds,
        "horizon": report.horizon,
        "min_train_size": report.min_train_size,
    }
    decision = evaluate_promotion_gate(
        report,
        champion_version="2",
        champion_metrics={"wape": 0.14, "mean_pinball_loss": 130.0},
        champion_context=stale_ctx,
    )
    assert decision.passed is True
    check_names = {c.name for c in decision.checks}
    assert "wape_no_champion_regression" not in check_names
    assert "pinball_no_champion_regression" not in check_names


def test_model_card_contains_lineage_metrics_and_audit_table():
    report = _make_report()
    policy = PromotionGatePolicy()
    decision = evaluate_promotion_gate(report, policy=policy)
    card = render_model_card(report, decision, policy)
    assert "PASS -> Promote to Staging" in card
    assert "`run-abc123`" in card
    assert "`987654321`" in card
    assert "`lightgbm_quantile`" in card
    assert "`seasonal_naive`" in card
    assert "`calibration_coverage_80`" in card


def test_governance_gate_end_to_end_promotes_to_staging_and_respects_champion(tmp_path: Path):
    wh = tmp_path / "warehouse"
    card_out = tmp_path / "artifacts" / "model_card.md"
    settings = FiscastSettings(warehouse_path=str(wh))

    result = run_governance_gate(
        n_folds=4,
        horizon=5,
        min_train_size=20,
        use_ray=False,
        model_card_out=card_out,
        synthetic_benchmark=True,
        settings=settings,
    )

    assert result.decision.passed is True
    assert result.registry.promoted is True
    assert result.registry.model_version == "1"
    assert result.registry.assigned_alias == "staging"
    assert card_out.exists()

    card_text = card_out.read_text(encoding="utf-8")
    assert "PASS -> Promote to Staging" in card_text
    assert "`@staging`" in card_text
    assert f"`{result.training_report.gold_snapshot_id}`" in card_text

    client = MlflowClient(tracking_uri=settings.resolved_mlflow_tracking_uri())
    staging_mv = client.get_model_version_by_alias(
        settings.mlflow_registered_model_name, "staging"
    )
    assert str(staging_mv.version) == "1"
    assert staging_mv.run_id == result.training_report.mlflow_run_id

    # Verify the staged model alias is directly loadable via mlflow.pyfunc.load_model
    mlflow.set_tracking_uri(settings.resolved_mlflow_tracking_uri())
    loaded_model = mlflow.pyfunc.load_model(
        f"models:/{settings.mlflow_registered_model_name}@staging"
    )
    preds = loaded_model.predict(pd.DataFrame())
    assert not preds.empty
    assert {"level", "name", "date", "p10", "p50", "p90"}.issubset(preds.columns)
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()

    artifacts = [a.path for a in client.list_artifacts(result.training_report.mlflow_run_id)]
    assert "model_card.md" in artifacts
    assert "promotion_decision.json" in artifacts

    # A repeat gate run when only @staging exists (no @champion alias yet) must succeed.
    repeat = run_governance_gate(
        n_folds=4,
        horizon=5,
        min_train_size=20,
        use_ray=False,
        synthetic_benchmark=False,
        settings=settings,
    )
    assert repeat.decision.passed is True
    assert repeat.registry.promoted is True
    assert repeat.registry.model_version == "2"

    # Promote v2 to @champion, then run a failing gate and confirm @staging is untouched.
    client.set_registered_model_alias(settings.mlflow_registered_model_name, "champion", "2")
    strict_policy = PromotionGatePolicy(max_wape=0.0001)
    blocked = run_governance_gate(
        n_folds=4,
        horizon=5,
        min_train_size=20,
        use_ray=False,
        policy=strict_policy,
        synthetic_benchmark=False,
        settings=settings,
    )
    assert blocked.decision.passed is False
    assert "wape_ceiling" in blocked.decision.failed_checks
    assert blocked.registry.promoted is False
    assert blocked.registry.model_version is None
    assert blocked.decision.champion_version == "2"


def test_cli_evaluate_gate_exit_codes(tmp_path: Path):
    runner = CliRunner()
    wh = tmp_path / "cli_wh"
    card_out = tmp_path / "cli_model_card.md"

    ok = runner.invoke(
        app,
        [
            "evaluate-gate",
            "--synthetic-benchmark",
            "--no-ray",
            "--folds",
            "4",
            "--horizon",
            "5",
            "--warehouse-path",
            str(wh),
            "--model-card-out",
            str(card_out),
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert card_out.exists()

    fail = runner.invoke(
        app,
        [
            "evaluate-gate",
            "--no-ray",
            "--folds",
            "4",
            "--horizon",
            "5",
            "--max-wape",
            "0.0001",
            "--warehouse-path",
            str(wh),
        ],
    )
    assert fail.exit_code == 1


def test_synthetic_benchmark_refuses_non_empty_warehouse(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "populated_wh"))
    seed_synthetic_benchmark_warehouse(settings, n_days=30)
    with pytest.raises(ValueError, match="non-empty warehouse"):
        seed_synthetic_benchmark_warehouse(settings, n_days=30)
