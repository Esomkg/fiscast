from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from fiscast.cli import app
from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import run_rolling_backtest
from fiscast.models.lgbm_quantile import LightGBMQuantileConfig
from fiscast.models.tft_quantile import (
    ENCODER_FEATURE_NAMES,
    TFTQuantileConfig,
    TFTQuantileModel,
)
from fiscast.training.champion_challenger import _compete_series, run_champion_challenger


def _make_calendar_series(n: int = 75, seed: int = 7) -> tuple[np.ndarray, pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-05", periods=n)
    vals = []
    for i, dt in enumerate(dates):
        dow_boost = 1500.0 if dt.dayofweek in (0, 2) else 0.0
        mid_month = 2500.0 if 13 <= dt.day <= 16 else 0.0
        vals.append(max(100.0, 5000.0 + dow_boost + mid_month + 12.0 * i + rng.normal(0, 150)))
    return np.asarray(vals, dtype=float), dates


def test_tft_quantile_ordered_non_negative_and_interpretable_weights():
    y, dates = _make_calendar_series(n=70)
    cfg = TFTQuantileConfig(max_horizon=5, encoder_length=12, hidden_size=16, epochs=15)
    model = TFTQuantileModel(cfg).fit(y, dates=dates)
    fc = model.predict(5)

    assert fc.p10.shape == (5,)
    assert fc.p50.shape == (5,)
    assert fc.p90.shape == (5,)
    assert np.all(fc.p10 >= 0.0)
    assert np.all(fc.p10 <= fc.p50)
    assert np.all(fc.p50 <= fc.p90)

    weights = model.feature_importances()
    assert set(weights.keys()) == set(ENCODER_FEATURE_NAMES)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert all(w >= 0.0 for w in weights.values())

    state_bytes = model.export_state_bytes()
    loaded = torch.load(io.BytesIO(state_bytes), weights_only=False)
    assert loaded["state_dict"] is not None
    assert loaded["eff_horizon"] == 5


def test_tft_quantile_zero_leakage_and_short_series_fallback():
    y, dates = _make_calendar_series(n=60)
    y_perturbed = y.copy()
    y_perturbed[45:] = 999_999.0

    cfg = TFTQuantileConfig(max_horizon=5, encoder_length=10, hidden_size=16, epochs=10)
    fc_a = TFTQuantileModel(cfg).fit(y[:45], dates=dates[:45]).predict(5, future_dates=dates[45:50])
    fc_b = (
        TFTQuantileModel(cfg)
        .fit(y_perturbed[:45], dates=dates[:45])
        .predict(5, future_dates=dates[45:50])
    )
    assert np.allclose(fc_a.p50, fc_b.p50)

    # Short series gracefully falls back to SeasonalNaive without crashing
    short_model = TFTQuantileModel(cfg).fit(y[:8], dates=dates[:8])
    assert short_model.is_fallback is True
    short_fc = short_model.predict(5)
    assert short_fc.p50.shape == (5,)
    assert np.all(short_fc.p10 <= short_fc.p50)


def test_competition_excludes_tft_seasonal_naive_fallback_folds():
    y, dates = _make_calendar_series(n=14, seed=9)
    future_dates = pd.bdate_range(dates[-1] + pd.Timedelta(days=1), periods=5)
    # With n=14, horizon=5, min_train_size=5, a naive split yields 9 train obs (< horizon + 5 = 10)
    # which would trigger TFT's Seasonal Naive fallback; competition must skip it.
    res = _compete_series(
        tax_bucket="excise_taxes",
        transaction_type="Deposits",
        values=y,
        dates_iso=[d.strftime("%Y-%m-%d") for d in dates],
        future_dates_iso=[d.strftime("%Y-%m-%d") for d in future_dates],
        n_folds=2,
        horizon=5,
        min_train_size=5,
        lgbm_config_dict=LightGBMQuantileConfig().__dict__,
        tft_config_dict=TFTQuantileConfig(max_horizon=5, epochs=5).__dict__,
    )
    assert res["evaluated"] is False
    assert res["tft_score"] is None
    assert res["winner"] == "lightgbm_quantile"


def test_champion_challenger_selects_best_model_per_category_and_logs_mlflow(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "cc_wh"))
    report = run_champion_challenger(
        n_folds=3,
        horizon=5,
        min_train_size=20,
        use_ray=False,
        tft_config=TFTQuantileConfig(max_horizon=5, encoder_length=12, hidden_size=16, epochs=15),
        synthetic_benchmark=True,
        settings=settings,
    )

    assert report.execution_engine == "local"
    assert report.gold_snapshot_id is not None
    assert report.lgbm_metrics.series_evaluated == 3
    assert report.tft_metrics.series_evaluated == 3
    assert sum(report.winner_counts.values()) == 3

    # Causal out-of-sample selection uses prior folds only (no hindsight):
    # fold 0 defaults to incumbent LightGBM, so ensemble loss lies within model bounds.
    assert (
        report.selected_ensemble_metrics.total_predictions
        == report.lgbm_metrics.total_predictions
    )
    assert report.selected_ensemble_metrics.mean_pinball_loss <= (
        max(report.lgbm_metrics.mean_pinball_loss, report.tft_metrics.mean_pinball_loss) + 1e-6
    )

    # With n_folds=1 there are no prior folds, so zero-hindsight selection must score incumbent LGBM
    one_fold = run_champion_challenger(
        n_folds=1,
        horizon=5,
        min_train_size=20,
        use_ray=False,
        tft_config=TFTQuantileConfig(max_horizon=5, encoder_length=12, hidden_size=16, epochs=10),
        synthetic_benchmark=False,
        settings=settings,
    )
    assert one_fold.selected_ensemble_metrics.mean_pinball_loss == pytest.approx(
        one_fold.lgbm_metrics.mean_pinball_loss
    )

    # Verify each series winner matches the strictly lower (mean_pinball_loss, wape)
    for sr in report.series_results:
        assert sr.evaluated is True
        assert sr.lightgbm is not None and sr.tft is not None
        expected = (
            "tft_quantile"
            if (sr.tft.mean_pinball_loss, sr.tft.wape)
            < (sr.lightgbm.mean_pinball_loss, sr.lightgbm.wape)
            else "lightgbm_quantile"
        )
        assert sr.winner == expected

    # Verify MLflow artifacts and lineage tags
    client = MlflowClient(tracking_uri=settings.resolved_mlflow_tracking_uri())
    run = client.get_run(report.mlflow_run_id)
    assert run.data.tags["iceberg.gold_snapshot_id"] == str(report.gold_snapshot_id)
    artifacts = {a.path for a in client.list_artifacts(report.mlflow_run_id)}
    assert {
        "champion_challenger_report.json",
        "winner_map.json",
        "tft_feature_importances.json",
        "reconciled_forecasts.json",
        "winner_models",
    }.issubset(artifacts)


def test_rolling_origin_backtest_supports_tft_quantile():
    y, dates = _make_calendar_series(n=45, seed=11)
    gold_df = pd.DataFrame(
        {
            "record_date": dates.date,
            "tax_bucket": "withheld_income_employment",
            "transaction_type": "deposit",
            "amount_usd_millions": y,
        }
    )
    report = run_rolling_backtest(
        gold_df,
        model_names=["tft_quantile"],
        n_folds=2,
        horizon=5,
        min_train_size=20,
    )
    assert len(report.models) == 1
    assert report.models[0].model_name == "tft_quantile"
    assert report.models[0].total_predictions == 10
    assert report.models[0].wape >= 0.0


def test_cli_compete_runs_head_to_head_benchmark(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "compete",
            "--synthetic-benchmark",
            "--no-ray",
            "--folds",
            "2",
            "--horizon",
            "5",
            "--tft-epochs",
            "10",
            "--warehouse-path",
            str(tmp_path / "cli_cc_wh"),
        ],
    )
    assert res.exit_code == 0, res.output
    json_start = res.output.index("{")
    payload = json.loads(res.output[json_start:])
    assert payload["selected_ensemble_metrics"]["model_name"] == "champion_challenger_selected"
    assert len(payload["series_results"]) == 3
