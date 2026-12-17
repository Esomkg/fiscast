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

## Quick Start (M1: Lakehouse & Ingestion)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Backfill a date window from the live U.S. Treasury Fiscal Data API into Apache Iceberg
fiscast ingest --start-date 2026-12-01 --end-date 2026-12-16

# Run idempotent daily incremental ingestion with freshness check
fiscast ingest --incremental --check-freshness

# Inspect Iceberg snapshots and DuckDB row/date summaries
fiscast status
```

## Development

```bash
ruff check .
pytest -v
```

## Roadmap

- **M1 (Current):** U.S. Treasury Fiscal Data API ingestor -> Apache Iceberg (`raw` / `silver`) + Pandera schema & freshness checks + DuckDB summary + CI.
- **M2:** dbt point-in-time feature pipeline + Seasonal Naive & ETS probabilistic baselines.
- **M3:** Ray-parallelized LightGBM Quantile + hierarchical reconciliation + MLflow lineage.
- **M4:** GitHub Actions rolling-origin backtest promotion gate + automated Model Cards.
- **M5:** PyTorch Temporal Fusion Transformer challenger + champion/challenger selection.
- **M6:** Modular Terraform ($0/mo AWS Lambda + S3/Iceberg + DynamoDB + $1 Budget) + FastAPI API + CI-tested `kind`/Argo Rollouts.
- **M7:** Daily Step Functions online loop (realized error scoring, drift alerts, weekly retraining).
- **M8:** Interactive Treasury forecast & tax-shock dashboard.
