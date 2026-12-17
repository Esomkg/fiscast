import numpy as np
import pandas as pd
import pytest

from fiscast.evaluation.backtest import run_rolling_backtest
from fiscast.evaluation.metrics import interval_coverage, mean_pinball_loss, pinball_loss, wape
from fiscast.features.build_features import build_gold_features
from fiscast.models.baselines import EtsQuantileModel, SeasonalNaiveQuantileModel


def test_metrics_exact_values():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    assert wape(y_true, y_pred) == pytest.approx(20.0 / 600.0)
    assert pinball_loss(y_true, y_pred, 0.5) == pytest.approx((5.0 + 5.0 + 0.0) / 3.0)
    cov = interval_coverage(
        y_true, np.array([90.0, 180.0, 310.0]), np.array([120.0, 210.0, 350.0])
    )
    assert cov == pytest.approx(2.0 / 3.0)
    mpl = mean_pinball_loss(y_true, y_true - 10, y_true, y_true + 10)
    assert mpl > 0.0


@pytest.mark.parametrize("model_cls", [SeasonalNaiveQuantileModel, EtsQuantileModel])
def test_baseline_models_produce_ordered_non_negative_quantiles(model_cls):
    rng = np.random.default_rng(42)
    seasonal = np.tile([100.0, 120.0, 150.0, 110.0, 200.0], 8)
    y = seasonal + rng.normal(0, 8.0, size=seasonal.size)

    model = model_cls()
    model.fit(y)
    fc = model.predict(horizon=5)

    assert fc.p10.shape == (5,)
    assert fc.p50.shape == (5,)
    assert fc.p90.shape == (5,)
    assert np.all(fc.p10 >= 0.0)
    assert np.all(fc.p10 <= fc.p50)
    assert np.all(fc.p50 <= fc.p90)


def test_rolling_origin_backtest_runs_both_baselines():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2026-09-01", periods=45)
    rows = []
    for bucket, ttype, base in [
        ("withheld_income_employment_tax", "Deposits", 12000.0),
        ("individual_tax_refunds", "Withdrawals", 600.0),
    ]:
        for i, dt in enumerate(dates):
            seasonal_wave = 0.1 * base * np.sin(2 * np.pi * i / 5)
            val = max(0.0, base + seasonal_wave + rng.normal(0, 0.05 * base))
            rows.append(
                {
                    "record_date": dt,
                    "tax_bucket": bucket,
                    "transaction_type": ttype,
                    "amount_usd_millions": val,
                    "net_cashflow_usd_millions": val if ttype == "Deposits" else -val,
                    "record_fiscal_year": 2027 if dt.month >= 10 else 2026,
                    "record_fiscal_quarter": 1 if dt.month >= 10 else 4,
                }
            )

    gold_df = build_gold_features(pd.DataFrame(rows))
    report = run_rolling_backtest(
        gold_df,
        model_names=["seasonal_naive", "ets"],
        n_folds=4,
        horizon=5,
        min_train_size=15,
    )

    assert len(report.models) == 2
    for m in report.models:
        assert m.series_evaluated == 2
        assert m.total_predictions == 2 * 4 * 5
        assert 0.0 <= m.wape < 1.0
        assert m.mean_pinball_loss >= 0.0
        assert 0.0 <= m.coverage_80 <= 1.0


def test_rolling_backtest_aligns_sparse_series_to_reporting_calendar():
    dates = pd.bdate_range("2026-10-01", periods=30)
    rows = []
    for i, dt in enumerate(dates):
        rows.append(
            {
                "record_date": dt,
                "tax_bucket": "withheld_income_employment_tax",
                "transaction_type": "Deposits",
                "amount_usd_millions": 1000.0 + i,
                "net_cashflow_usd_millions": 1000.0 + i,
                "record_fiscal_year": 2027,
                "record_fiscal_quarter": 1,
            }
        )
        # Sparse series: only reported every 3rd Treasury business day
        if i % 3 == 0:
            rows.append(
                {
                    "record_date": dt,
                    "tax_bucket": "corporate_income_tax",
                    "transaction_type": "Deposits",
                    "amount_usd_millions": 500.0,
                    "net_cashflow_usd_millions": 500.0,
                    "record_fiscal_year": 2027,
                    "record_fiscal_quarter": 1,
                }
            )

    gold_df = build_gold_features(pd.DataFrame(rows))
    report = run_rolling_backtest(
        gold_df,
        model_names=["seasonal_naive"],
        n_folds=2,
        horizon=5,
        min_train_size=15,
    )
    assert report.models[0].series_evaluated == 2
    assert report.models[0].total_predictions == 2 * 2 * 5


def test_rolling_backtest_does_not_fabricate_pre_reporting_zeroes():
    """A tax bucket introduced late in the backfill must not be zero-filled before its start."""
    dates = pd.bdate_range("2023-01-03", periods=40)
    rows = []
    for i, dt in enumerate(dates):
        rows.append(
            {
                "record_date": dt,
                "tax_bucket": "other_federal_cashflow",
                "transaction_type": "Deposits",
                "amount_usd_millions": 5000.0 + i,
                "net_cashflow_usd_millions": 5000.0 + i,
                "record_fiscal_year": 2023,
                "record_fiscal_quarter": 2,
            }
        )
        # Newly reported bucket starting on day 30: only 10 days of real history (< 15 + 5)
        if i >= 30:
            rows.append(
                {
                    "record_date": dt,
                    "tax_bucket": "corporate_income_tax",
                    "transaction_type": "Deposits",
                    "amount_usd_millions": 800.0,
                    "net_cashflow_usd_millions": 800.0,
                    "record_fiscal_year": 2023,
                    "record_fiscal_quarter": 2,
                }
            )

    gold_df = build_gold_features(pd.DataFrame(rows))
    report = run_rolling_backtest(
        gold_df,
        model_names=["seasonal_naive"],
        n_folds=2,
        horizon=5,
        min_train_size=15,
    )
    assert report.models[0].series_evaluated == 1
    assert report.models[0].total_predictions == 1 * 2 * 5
