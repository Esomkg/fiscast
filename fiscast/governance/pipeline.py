from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from pydantic import BaseModel

from fiscast.config import FiscastSettings
from fiscast.features.build_features import run_feature_pipeline
from fiscast.governance.gate import (
    PromotionDecision,
    PromotionGatePolicy,
    evaluate_promotion_gate,
)
from fiscast.governance.model_card import render_model_card
from fiscast.governance.registry import (
    RegistryPromotionResult,
    get_champion_metrics,
    register_and_promote_model,
)
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    SILVER_TAX_CASHFLOW_TABLE,
    ensure_tables,
    overwrite_date_window,
    read_table_as_pandas,
)
from fiscast.training.ray_trainer import TrainingRunReport, run_ray_training

US_TREASURY_BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())


class GovernanceGateReport(BaseModel):
    training_report: TrainingRunReport
    decision: PromotionDecision
    registry: RegistryPromotionResult
    model_card_path: str | None = None


def seed_synthetic_benchmark_warehouse(
    settings: FiscastSettings,
    *,
    n_days: int = 90,
    seed: int = 42,
) -> None:
    """Populate deterministic silver + gold Iceberg tables for offline CI promotion gates."""
    catalog = load_iceberg_catalog(settings)
    ensure_tables(catalog)

    existing_silver = read_table_as_pandas(catalog, SILVER_TAX_CASHFLOW_TABLE)
    if not existing_silver.empty:
        raise ValueError(
            "Refusing to run --synthetic-benchmark on a non-empty warehouse "
            f"({settings.warehouse_path}): {SILVER_TAX_CASHFLOW_TABLE} already contains "
            f"{len(existing_silver)} rows. Pass an empty --warehouse-path to avoid "
            "overwriting or mixing with live Treasury history."
        )

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-05", periods=n_days, freq=US_TREASURY_BDAY)

    series_specs = [
        ("withheld_income_employment", "Deposits", 8500.0, 2600.0, 5200.0),
        ("corporate_income_tax", "Deposits", 1800.0, 600.0, 3200.0),
        ("tax_refunds", "Withdrawals", 2400.0, 800.0, 1800.0),
    ]

    now_utc = datetime.now(timezone.utc)
    rows: list[dict[str, object]] = []
    for bucket, ttype, base, weekday_amp, tax_day_spike in series_specs:
        sign = 1.0 if ttype == "Deposits" else -1.0
        for i, dt in enumerate(dates):
            weekday_effect = weekday_amp * (1.0 if dt.dayofweek in (0, 2) else 0.25)
            mid_month = tax_day_spike if 13 <= dt.day <= 16 else 0.0
            month_end = 0.4 * tax_day_spike if dt.day >= 27 else 0.0
            trend = 10.0 * i
            noise = float(rng.normal(0.0, 0.04 * base))
            raw_amt = base + weekday_effect + mid_month + month_end + trend + noise
            amt = max(100.0, round(raw_amt, 2))
            fy = dt.year + 1 if dt.month >= 10 else dt.year
            fq = ((dt.month - 10) % 12) // 3 + 1
            rows.append(
                {
                    "record_date": dt.date(),
                    "tax_bucket": bucket,
                    "transaction_type": ttype,
                    "amount_usd_millions": amt,
                    "net_cashflow_usd_millions": round(sign * amt, 2),
                    "record_fiscal_year": fy,
                    "record_fiscal_quarter": fq,
                    "ingested_at_utc": now_utc,
                }
            )

    silver_df = pd.DataFrame(rows)
    overwrite_date_window(catalog, SILVER_TAX_CASHFLOW_TABLE, silver_df)
    run_feature_pipeline(settings=settings)


def run_governance_gate(
    *,
    n_folds: int = 4,
    horizon: int = 5,
    min_train_size: int = 20,
    use_ray: bool = False,
    num_cpus: int | None = None,
    policy: PromotionGatePolicy | None = None,
    target_alias: str = "staging",
    champion_alias: str = "champion",
    model_card_out: Path | None = None,
    synthetic_benchmark: bool = False,
    settings: FiscastSettings | None = None,
) -> GovernanceGateReport:
    """Run training, backtest promotion gate, Model Card generation, and MLflow registration."""
    cfg = settings or FiscastSettings()
    pol = policy or PromotionGatePolicy()

    if synthetic_benchmark:
        seed_synthetic_benchmark_warehouse(cfg)

    tracking_uri = cfg.resolved_mlflow_tracking_uri()
    champ_version, champ_metrics, champ_context = get_champion_metrics(
        tracking_uri=tracking_uri,
        registered_model_name=cfg.mlflow_registered_model_name,
        champion_alias=champion_alias,
    )

    training_report = run_ray_training(
        n_folds=n_folds,
        horizon=horizon,
        min_train_size=min_train_size,
        use_ray=use_ray,
        num_cpus=num_cpus,
        settings=cfg,
    )

    decision = evaluate_promotion_gate(
        training_report,
        policy=pol,
        champion_version=champ_version,
        champion_metrics=champ_metrics,
        champion_context=champ_context,
    )

    registry_result = register_and_promote_model(
        training_report,
        decision,
        tracking_uri=tracking_uri,
        registered_model_name=cfg.mlflow_registered_model_name,
        target_alias=target_alias,
    )

    card_md = render_model_card(
        training_report,
        decision,
        pol,
        registry_result=registry_result,
    )
    client = MlflowClient(tracking_uri=tracking_uri)
    client.log_text(training_report.mlflow_run_id, card_md, "model_card.md")

    card_path_str: str | None = None
    if model_card_out is not None:
        resolved_out = model_card_out.expanduser().resolve()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(card_md, encoding="utf-8")
        card_path_str = str(resolved_out)

    return GovernanceGateReport(
        training_report=training_report,
        decision=decision,
        registry=registry_result,
        model_card_path=card_path_str,
    )
