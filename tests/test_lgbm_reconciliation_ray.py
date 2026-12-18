from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import run_rolling_backtest
from fiscast.features.build_features import build_gold_features, run_feature_pipeline
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    GOLD_TAX_FEATURES_TABLE,
    SILVER_TAX_CASHFLOW_TABLE,
    get_warehouse_summary,
    overwrite_date_window,
)
from fiscast.models.baselines import QuantileForecast
from fiscast.models.lgbm_quantile import (
    LightGBMQuantileConfig,
    LightGBMQuantileModel,
    _origin_history_features,
)
from fiscast.models.reconciliation import reconcile_bottom_up
from fiscast.training.ray_trainer import (
    _prepare_series_inputs,
    _redact_uri_credentials,
    run_ray_training,
)


def _make_tax_calendar_silver(n_days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    rows = []
    for dt in dates:
        month_end_boost = 4000.0 if (dt.day >= 27 or dt.day <= 2) else 0.0
        est_tax_boost = 6000.0 if (dt.month in (1, 4, 6, 9) and 12 <= dt.day <= 18) else 0.0
        dow_effect = [800.0, -300.0, 200.0, -200.0, 500.0][dt.dayofweek]

        withheld = max(
            100.0,
            10000.0 + dow_effect + month_end_boost + rng.normal(0.0, 150.0),
        )
        corp = max(
            50.0,
            1500.0 + est_tax_boost + 0.3 * month_end_boost + rng.normal(0.0, 80.0),
        )
        refunds = max(
            50.0,
            1200.0 + (2000.0 if dt.month in (3, 4) else 0.0) + rng.normal(0.0, 60.0),
        )

        fy = dt.year + 1 if dt.month >= 10 else dt.year
        fq = ((dt.month - 10) % 12) // 3 + 1
        for bucket, ttype, amt in [
            ("withheld_income_employment_tax", "Deposits", withheld),
            ("corporate_income_tax", "Deposits", corp),
            ("individual_tax_refunds", "Withdrawals", refunds),
        ]:
            rows.append(
                {
                    "record_date": dt,
                    "tax_bucket": bucket,
                    "transaction_type": ttype,
                    "amount_usd_millions": float(amt),
                    "net_cashflow_usd_millions": float(amt if ttype == "Deposits" else -amt),
                    "record_fiscal_year": fy,
                    "record_fiscal_quarter": fq,
                }
            )
    return pd.DataFrame(rows)


def test_lgbm_quantile_ordered_non_negative_and_exports_models():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-01-05", periods=50)
    y = 500.0 + 100.0 * np.sin(np.arange(50) * 2 * np.pi / 5) + rng.normal(0, 15, size=50)

    model = LightGBMQuantileModel(LightGBMQuantileConfig(max_horizon=5, num_boost_round=25))
    model.fit(y, dates=dates)
    future_dates = pd.bdate_range(dates[-1] + pd.tseries.offsets.BDay(1), periods=5)
    fc = model.predict(horizon=5, future_dates=future_dates)

    assert fc.p10.shape == (5,)
    assert fc.p50.shape == (5,)
    assert fc.p90.shape == (5,)
    assert np.all(fc.p10 >= 0.0)
    assert np.all(fc.p10 <= fc.p50)
    assert np.all(fc.p50 <= fc.p90)

    exported = model.export_model_strings()
    assert set(exported.keys()) == {"q10", "q50", "q90"}
    assert all(len(v) > 0 for v in exported.values())


def test_bottom_up_reconciliation_exact_coherence_and_quantile_order():
    dates = ["2026-12-17", "2026-12-18", "2026-12-21"]
    leaves = {
        ("withheld_income_employment_tax", "Deposits"): QuantileForecast(
            p10=np.array([800.0, 900.0, 1000.0]),
            p50=np.array([1000.0, 1100.0, 1200.0]),
            p90=np.array([1200.0, 1300.0, 1400.0]),
        ),
        ("corporate_income_tax", "Deposits"): QuantileForecast(
            p10=np.array([100.0, 150.0, 200.0]),
            p50=np.array([200.0, 250.0, 300.0]),
            p90=np.array([350.0, 400.0, 450.0]),
        ),
        ("individual_tax_refunds", "Withdrawals"): QuantileForecast(
            p10=np.array([1300.0, 400.0, 500.0]),
            p50=np.array([1500.0, 500.0, 600.0]),
            p90=np.array([1700.0, 650.0, 750.0]),
        ),
    }

    bundle = reconcile_bottom_up(leaves, dates)
    assert bundle.horizon == 3
    assert len(bundle.bottom_level) == 3

    totals = {t.name: t for t in bundle.transaction_totals}
    assert totals["total_deposits"].p50 == pytest.approx([1200.0, 1350.0, 1500.0])
    assert totals["total_withdrawals"].p50 == pytest.approx([1500.0, 500.0, 600.0])
    # Day 0 withdrawals exceed deposits -> net cashflow is negative (-300.0)
    assert bundle.net_cashflow.p50 == pytest.approx([-300.0, 850.0, 900.0])

    for series in [*bundle.bottom_level, *bundle.transaction_totals, bundle.net_cashflow]:
        for lo, mid, hi in zip(series.p10, series.p50, series.p90, strict=True):
            assert lo <= mid <= hi


def test_lgbm_quantile_beats_seasonal_naive_on_calendar_driven_series():
    silver_df = _make_tax_calendar_silver(n_days=90)
    gold_df = build_gold_features(silver_df)

    report = run_rolling_backtest(
        gold_df,
        model_names=["seasonal_naive", "lightgbm_quantile"],
        n_folds=4,
        horizon=5,
        min_train_size=40,
    )
    by_name = {m.model_name: m for m in report.models}
    assert by_name["lightgbm_quantile"].wape < by_name["seasonal_naive"].wape
    assert (
        by_name["lightgbm_quantile"].mean_pinball_loss
        < by_name["seasonal_naive"].mean_pinball_loss
    )


def test_ray_training_logs_mlflow_run_with_iceberg_snapshot_lineage(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "warehouse"))
    catalog = load_iceberg_catalog(settings)
    silver_df = _make_tax_calendar_silver(n_days=60)
    overwrite_date_window(catalog, SILVER_TAX_CASHFLOW_TABLE, silver_df)
    run_feature_pipeline(settings=settings)

    summary = get_warehouse_summary(catalog)
    expected_gold_snap = summary[GOLD_TAX_FEATURES_TABLE]["snapshot_id"]

    report = run_ray_training(
        n_folds=3,
        horizon=5,
        min_train_size=25,
        use_ray=True,
        num_cpus=2,
        model_config=LightGBMQuantileConfig(max_horizon=5, num_boost_round=25),
        settings=settings,
    )

    assert report.execution_engine == "ray"
    assert report.gold_snapshot_id == expected_gold_snap
    assert report.lgbm_metrics.series_evaluated == 3
    assert report.lgbm_metrics.total_predictions == 3 * 3 * 5
    assert len(report.reconciled_forecasts.bottom_level) == 3

    client = MlflowClient(tracking_uri=report.mlflow_tracking_uri)
    run = client.get_run(report.mlflow_run_id)
    assert run.data.tags["execution_engine"] == "ray"
    assert run.data.tags["iceberg.gold_snapshot_id"] == str(expected_gold_snap)
    assert run.data.metrics["wape"] == pytest.approx(report.lgbm_metrics.wape)

    artifacts = {a.path for a in client.list_artifacts(report.mlflow_run_id)}
    assert "training_report.json" in artifacts
    assert "reconciled_forecasts.json" in artifacts
    assert "models" in artifacts


def test_redact_uri_credentials_strips_database_secrets():
    raw = "postgresql://mlflow_user:supersecret@db.internal:5432/mlflow"
    redacted = _redact_uri_credentials(raw)
    assert "mlflow_user" not in redacted
    assert "supersecret" not in redacted
    assert redacted == "postgresql://***@db.internal:5432/mlflow"
    assert _redact_uri_credentials("sqlite:////tmp/mlflow.db") == "sqlite:////tmp/mlflow.db"


def test_prepare_series_inputs_skips_us_federal_holidays():
    df = pd.DataFrame(
        [
            {
                "record_date": pd.Timestamp("2026-12-23"),
                "tax_bucket": "corporate_income_tax",
                "transaction_type": "Deposits",
                "amount_usd_millions": 500.0,
            }
        ]
    )
    _, future_dates = _prepare_series_inputs(df, horizon=5)
    assert "2026-12-25" not in future_dates
    assert future_dates == [
        "2026-12-24",
        "2026-12-28",
        "2026-12-29",
        "2026-12-30",
        "2026-12-31",
    ]


def test_same_dow_lag_matches_actual_weekday_even_across_holidays():
    # Mon Dec 14 .. Fri Dec 18, then Mon Dec 21 .. Thu Dec 24 (Christmas Fri Dec 25 skipped)
    dates_hist = pd.DatetimeIndex(
        [
            "2026-12-14",  # Mon = 100
            "2026-12-15",  # Tue = 200
            "2026-12-16",  # Wed = 300
            "2026-12-17",  # Thu = 400
            "2026-12-18",  # Fri = 500
        ]
    )
    y_hist = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    # Predicting Monday Dec 21 from Friday Dec 18 close (h=1): same_dow_lag must be Monday (100.0)
    feats_mon = _origin_history_features(
        y_hist, dates_hist, pd.Timestamp("2026-12-21"), horizon_step=1
    )
    assert feats_mon[2] == pytest.approx(100.0)

    # Now add a holiday gap (missing Wednesday) and predict next Monday Dec 28
    dates_gap = pd.DatetimeIndex(
        ["2026-12-21", "2026-12-22", "2026-12-24"]  # Mon=111, Tue=222, Thu=444
    )
    y_gap = np.array([111.0, 222.0, 444.0])
    feats_gap_mon = _origin_history_features(
        y_gap, dates_gap, pd.Timestamp("2026-12-28"), horizon_step=1
    )
    assert feats_gap_mon[2] == pytest.approx(111.0)
