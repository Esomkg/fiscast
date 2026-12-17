from pathlib import Path

import numpy as np
import pandas as pd

from fiscast.config import FiscastSettings
from fiscast.features.build_features import build_gold_features, run_feature_pipeline
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    GOLD_TAX_FEATURES_TABLE,
    SILVER_TAX_CASHFLOW_TABLE,
    get_warehouse_summary,
    overwrite_date_window,
)


def _make_silver_series(n_days: int = 35, start: str = "2026-03-20") -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=n_days)
    rows = []
    for i, dt in enumerate(dates):
        amt = 1000.0 + 50.0 * (i % 5) + 10.0 * i
        rows.append(
            {
                "record_date": dt,
                "tax_bucket": "withheld_income_employment_tax",
                "transaction_type": "Deposits",
                "amount_usd_millions": amt,
                "net_cashflow_usd_millions": amt,
                "record_fiscal_year": 2026,
                "record_fiscal_quarter": 3 if dt.month >= 4 else 2,
            }
        )
    return pd.DataFrame(rows)


def test_point_in_time_zero_leakage():
    """Mutating target on date T must never change any feature on dates <= T."""
    base_df = _make_silver_series(35)
    features_base = build_gold_features(base_df)

    mutated_df = base_df.copy()
    cutoff_idx = 15
    cutoff_date = mutated_df.loc[cutoff_idx, "record_date"]
    mutated_df.loc[cutoff_idx:, "amount_usd_millions"] *= 1000.0
    mutated_df.loc[cutoff_idx:, "net_cashflow_usd_millions"] *= 1000.0
    features_mutated = build_gold_features(mutated_df)

    feature_cols = [
        "lag_1d",
        "lag_5d",
        "lag_20d",
        "rolling_mean_5d",
        "rolling_std_5d",
        "rolling_mean_20d",
        "rolling_std_20d",
    ]
    before_base = features_base[features_base["record_date"] <= cutoff_date][feature_cols]
    before_mut = features_mutated[features_mutated["record_date"] <= cutoff_date][feature_cols]
    pd.testing.assert_frame_equal(before_base, before_mut, check_exact=False)

    # Sanity check: day T+1 lag_1d DOES reflect the mutation on day T
    next_day = features_mutated[features_mutated["record_date"] > cutoff_date].iloc[0]
    base_next = features_base[features_base["record_date"] > cutoff_date].iloc[0]
    assert not np.isclose(next_day["lag_1d"], base_next["lag_1d"])


def test_tax_calendar_signals():
    df = pd.DataFrame(
        [
            {
                "record_date": pd.Timestamp("2026-04-15"),
                "tax_bucket": "individual_non_withheld_tax",
                "transaction_type": "Deposits",
                "amount_usd_millions": 50000.0,
                "net_cashflow_usd_millions": 50000.0,
                "record_fiscal_year": 2026,
                "record_fiscal_quarter": 3,
            },
            {
                "record_date": pd.Timestamp("2026-09-28"),
                "tax_bucket": "individual_non_withheld_tax",
                "transaction_type": "Deposits",
                "amount_usd_millions": 2000.0,
                "net_cashflow_usd_millions": 2000.0,
                "record_fiscal_year": 2026,
                "record_fiscal_quarter": 4,
            },
        ]
    )
    feats = build_gold_features(df)
    apr15 = feats.iloc[0]
    sep28 = feats.iloc[1]

    assert apr15["days_to_april_15"] == 0
    assert bool(apr15["is_quarterly_estimated_tax_window"]) is True
    assert bool(apr15["is_fiscal_year_end_window"]) is False

    assert bool(sep28["is_fiscal_year_end_window"]) is True
    assert bool(sep28["is_quarter_end_window"]) is True
    assert bool(sep28["is_month_end_window"]) is True


def test_feature_pipeline_writes_iceberg_gold_idempotently(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "warehouse"))
    catalog = load_iceberg_catalog(settings)
    silver_df = _make_silver_series(25)
    overwrite_date_window(catalog, SILVER_TAX_CASHFLOW_TABLE, silver_df)

    r1 = run_feature_pipeline(settings=settings)
    r2 = run_feature_pipeline(settings=settings)

    assert r1.gold_feature_rows == 25
    assert r1.series_count == 1
    assert r2.gold_snapshot_id != r1.gold_snapshot_id
    summary = get_warehouse_summary(catalog)
    assert summary[GOLD_TAX_FEATURES_TABLE]["row_count"] == 25


def test_overwrite_writes_version_hint_for_dbt_iceberg_scan(tmp_path: Path):
    settings = FiscastSettings(warehouse_path=str(tmp_path / "warehouse"))
    catalog = load_iceberg_catalog(settings)
    silver_df = _make_silver_series(10)
    overwrite_date_window(catalog, SILVER_TAX_CASHFLOW_TABLE, silver_df)

    silver_dir = tmp_path / "warehouse" / "silver" / "daily_tax_cashflow"
    hint_path = silver_dir / "metadata" / "version-hint.text"
    assert hint_path.exists()
    tbl = catalog.load_table(SILVER_TAX_CASHFLOW_TABLE)
    expected_stem = Path(tbl.metadata_location.removeprefix("file://")).name.removesuffix(
        ".metadata.json"
    )
    assert hint_path.read_text(encoding="utf-8") == expected_stem
