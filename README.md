# Fiscast

**Government Treasury & Tax Receipt Forecasting MLOps Platform ($0/month AWS Stack)**

Fiscast forecasts daily and monthly U.S. federal tax collections, tax refund outflows, and net Treasury operating cash flow with calibrated P10/P50/P90 intervals using live data from the official **U.S. Treasury Fiscal Data API**.

## Architecture ($0/Month Idle Cost)

| Layer | Technology |
| --- | --- |
| **Lakehouse** | S3 + **Apache Iceberg** (PyIceberg + DuckDB) + Pandera data-quality gates |
| **Features** | **dbt** point-in-time SQL transforms + federal tax-calendar signals |
| **Distributed Training** | **Ray** + LightGBM Quantile + PyTorch Temporal Fusion Transformer |
| **Governance & CI** | **MLflow** + GitHub Actions rolling-origin backtest gates (Pinball/CRPS/WAPE/Coverage) |
| **Serving** | FastAPI + Mangum on **AWS Lambda** (Container Image) + DynamoDB cache + CI-tested `kind`/Argo Rollouts |
| **Online Loop** | EventBridge Scheduler + Step Functions daily actuals scoring + CloudWatch EMF + Terraform ($1 Budget alert) |

## Quick Start (M1–M4: Lakehouse, Features, Ray LightGBM & CI Promotion Gate)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Backfill live U.S. Treasury Daily Statements into Apache Iceberg (raw + silver)
fiscast ingest --start-date 2026-10-01 --end-date 2026-12-16

# 2. Run idempotent daily incremental ingestion with freshness check
fiscast ingest --incremental --check-freshness

# 3. Build zero-leakage point-in-time gold features (dbt SQL -> DuckDB -> Iceberg gold)
fiscast build-features

# 4. Run expanding-window rolling-origin backtest (Seasonal Naive, ETS & LightGBM Quantile)
fiscast backtest --model all --folds 4 --horizon 5

# 5. Run Ray-parallelized LightGBM Quantile training + hierarchical reconciliation + MLflow lineage
fiscast train --folds 4 --horizon 5 --use-ray

# 6. Run automated promotion gate, generate Model Card, and promote to MLflow @staging
fiscast evaluate-gate --folds 4 --horizon 5 --model-card-out artifacts/model_card.md

# 7. Run head-to-head LightGBM vs PyTorch TFT champion/challenger selection per tax category
fiscast compete --folds 4 --horizon 5 --tft-epochs 40

# 8. Publish reconciled forecasts to cache and serve the FastAPI Control Plane & Dashboard UI
fiscast publish-forecast --folds 4 --horizon 5
fiscast monitor --no-auto-retrain --report-out artifacts/monitoring_report.json
fiscast serve --port 8000
# Open http://127.0.0.1:8000/ for P10/P50/P90 fan charts, PSI drift health & tax-shock simulator

# 9. Inspect Iceberg snapshots and DuckDB row/date summaries
fiscast status
```

## Operations & Deployment Runbook

See [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for the complete local quickstart, `$0/month` AWS Terraform deployment guide, daily online drift triage thresholds, Argo Rollouts canary verification, and teardown steps.

## Development

```bash
ruff check .
pytest -v
```

## Roadmap

- **M1 (Done):** U.S. Treasury Fiscal Data API ingestor -> Apache Iceberg (`raw` / `silver`) + Pandera schema & freshness checks + DuckDB summary + CI.
- **M2 (Done):** dbt point-in-time feature pipeline (`gold.daily_tax_features`) + zero-leakage tests + Seasonal Naive & ETS probabilistic baselines with rolling-origin backtesting.
- **M3 (Done):** Ray-parallelized LightGBM Quantile + hierarchical bottom-up reconciliation + MLflow tracking with Iceberg snapshot lineage.
- **M4 (Done):** GitHub Actions rolling-origin backtest promotion gate (WAPE, Mean Pinball Loss, 80% calibration coverage) + automated Model Cards + MLflow Registry `@staging` promotion.
- **M5 (Done):** PyTorch Temporal Fusion Transformer (TFT) challenger + Ray-parallelized head-to-head champion/challenger selection per tax category.
- **M6 (Done):** Modular `$0/mo` Terraform AWS stack (S3/Iceberg, DynamoDB cache, Lambda Docker FastAPI `/forecast` & `/simulate` API, `$1` AWS Budgets guardrail) + OpenTelemetry tracing + Argo Rollouts canary manifests.
- **M7 (Done):** Daily online loop: realized actuals-vs-forecast scoring, PSI distribution drift detection, conditional auto-retrain, `/monitoring` API, Step Functions + EventBridge Scheduler Terraform module, and scheduled GitHub Actions workflow.
- **M8 (Done):** Interactive Treasury Forecast & Tax-Shock Dashboard UI served from FastAPI at `/` (`GET /`, `GET /api/history`) with P10/P50/P90 fan charts, realized accuracy & PSI drift health, interactive tax-shock simulator, and `docs/RUNBOOK.md`.
