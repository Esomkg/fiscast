# Fiscast

**Government Treasury & Tax Receipt Forecasting MLOps Platform (`$0/month` AWS Stack)**

[![Live Dashboard](https://img.shields.io/badge/Live%20AWS%20Dashboard-eu--north--1-2563eb)](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/)
[![OpenAPI Docs](https://img.shields.io/badge/FastAPI-OpenAPI%20Docs-059669)](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/docs)
[![Cost Profile](https://img.shields.io/badge/AWS%20Idle%20Cost-%240%2Fmonth-10b981)](docs/RUNBOOK.md)

Fiscast forecasts daily U.S. federal tax collections, tax refund outflows, and net Treasury operating cash flow with calibrated **P10 / P50 / P90** intervals using live data from the official **U.S. Treasury Fiscal Data API**.

- **Live Treasury Dashboard:** [Open Dashboard](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/) (P10/P50/P90 fan charts, live PSI drift health, and interactive what-if tax-shock simulator)
- **Live API Endpoints:** [`/forecast`](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/forecast) · [`/api/history`](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/api/history) · [`/monitoring`](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/monitoring) · [`/health`](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/health) · [`/docs`](https://laug57yiaw32ymj46fds4vya3a0vrcan.lambda-url.eu-north-1.on.aws/docs)

---

## System Architecture (`$0/Month` Idle Cost)

```mermaid
flowchart LR
    API["U.S. Treasury Fiscal Data API<br/>(Daily Treasury Statements)"] -->|Pandera Schema &<br/>Freshness Gates| RAW["S3 + Apache Iceberg<br/>raw / silver / gold<br/>(AWS Glue Catalog)"]
    RAW -->|dbt + DuckDB<br/>Zero-Leakage PIT Features| TRAIN["Ray Distributed Training<br/>LightGBM Quantile &<br/>PyTorch TFT Challenger"]
    TRAIN -->|Bottom-Up Reconciliation<br/>P10 / P50 / P90| MLF["MLflow Tracking &<br/>Model Registry (@staging)"]
    MLF -->|GitHub Actions<br/>Rolling-Origin CI Gate| CACHE["DynamoDB Forecast &<br/>Monitoring Cache"]
    RAW -->|Trailing Actuals| SERVE["AWS Lambda (Docker / FastAPI)<br/>Dashboard UI + /forecast + /simulate"]
    CACHE --> SERVE
    SCHED["EventBridge Weekday Schedule<br/>(22:00 UTC) + Step Functions"] -->|Ingest -> Monitor PSI/WAPE<br/>-> Conditional Retrain| SERVE
    SERVE -->|CloudWatch EMF +<br/>OpenTelemetry| MON["CloudWatch Alarms &<br/>$1/mo AWS Budgets Guardrail"]
```

| Layer | Technology |
| --- | --- |
| **Lakehouse** | S3 + **Apache Iceberg** (PyIceberg + DuckDB) + AWS Glue Catalog + Pandera quality gates |
| **Feature Engineering** | **dbt** point-in-time SQL transforms + federal tax-calendar & holiday signals |
| **Distributed Training** | **Ray** + LightGBM Quantile + PyTorch Temporal Fusion Transformer (TFT) + bottom-up reconciliation |
| **Governance & CI** | **MLflow** + GitHub Actions rolling-origin backtest gates (Pinball Loss, WAPE, 80% Coverage) + Model Cards |
| **Serving & UI** | FastAPI + Mangum on **AWS Lambda** (Container Image) + DynamoDB cache + Dashboard UI + CI-validated Argo Rollouts |
| **Online Loop & IaC** | EventBridge Scheduler + Step Functions daily scoring + PSI drift detection + CloudWatch EMF + **Terraform** (`$1` Budget alarm) |

---

## Verified Benchmark Results

### Live U.S. Treasury 12-Fold Rolling-Origin Backtest (`2026-06-01` – `2026-12-15`, 10 Tax Series)

| Model | WAPE (Lower is Better) | Mean Pinball Loss (Lower is Better) | Improvement vs Seasonal Naive |
| --- | ---: | ---: | ---: |
| **LightGBM Quantile (Reconciled)** | **0.4529** | **5,503.79** | **-34.1% WAPE / -35.2% Pinball** |
| Seasonal Naive (Baseline) | 0.6870 | 8,490.55 | — |
| Exponential Smoothing / ETS (Baseline) | 0.7685 | 9,086.78 | +11.9% WAPE |

### Champion / Challenger Controlled Benchmark (CI Promotion Gate, 4-Fold Horizon-5)

| Model | WAPE | Mean Pinball Loss | Notes |
| --- | ---: | ---: | --- |
| **PyTorch TFT (Challenger)** | **0.0470** | **110.17** | Variable Selection Network + quantile loss |
| **LightGBM Quantile (Champion)** | **0.0982** | **210.03** | Promoted to MLflow `@staging` (70.0% 80%-interval coverage) |
| Seasonal Naive (Baseline) | 0.2472 | — | CI promotion gate reference floor |

---

## Quick Start (Local End-to-End)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "torch>=2.3.0" --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 1. Ingest live U.S. Treasury Daily Statements into Apache Iceberg (raw + silver)
fiscast ingest --start-date 2026-09-01

# 2. Build zero-leakage point-in-time gold features (dbt SQL -> DuckDB -> Iceberg gold)
fiscast build-features

# 3. Run expanding-window rolling-origin backtest (Seasonal Naive, ETS & LightGBM Quantile)
fiscast backtest --model all --folds 4 --horizon 5

# 4. Run Ray-parallelized LightGBM Quantile training + hierarchical reconciliation + MLflow lineage
fiscast train --folds 4 --horizon 5 --use-ray

# 5. Run automated promotion gate, generate Model Card, and promote to MLflow @staging
fiscast evaluate-gate --folds 4 --horizon 5 --model-card-out artifacts/model_card.md

# 6. Run head-to-head LightGBM vs PyTorch TFT champion/challenger selection per tax category
fiscast compete --folds 4 --horizon 5 --tft-epochs 40

# 7. Publish reconciled forecasts to cache, run online PSI monitoring, and serve the Dashboard UI
fiscast publish-forecast --folds 4 --horizon 5
fiscast monitor --no-auto-retrain --report-out artifacts/monitoring_report.json
fiscast serve --port 8000
# Open http://127.0.0.1:8000/ for P10/P50/P90 fan charts, PSI drift health & tax-shock simulator
```

---

## Operations & Deployment Runbook

See [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for the complete `$0/month` AWS Terraform deployment guide, daily Step Functions & GitHub Actions drift triage thresholds, Argo Rollouts canary verification, and teardown steps.

## Development

```bash
ruff check .
pytest -v
```

## Completed Milestones (M1–M8)

- **M1:** Live U.S. Treasury Fiscal Data API ingestor -> Apache Iceberg (`raw` / `silver`) + Pandera schema & freshness checks + DuckDB summary + CI.
- **M2:** dbt point-in-time feature pipeline (`gold.daily_tax_features`) + zero-leakage tests + Seasonal Naive & ETS probabilistic baselines with rolling-origin backtesting.
- **M3:** Ray-parallelized LightGBM Quantile + hierarchical bottom-up reconciliation + MLflow tracking with Iceberg snapshot lineage.
- **M4:** GitHub Actions rolling-origin backtest promotion gate (WAPE, Mean Pinball Loss, 80% calibration coverage) + automated Model Cards + MLflow Registry `@staging` promotion.
- **M5:** PyTorch Temporal Fusion Transformer (TFT) challenger + Ray-parallelized head-to-head champion/challenger selection per tax category.
- **M6:** Modular `$0/mo` Terraform AWS stack (S3/Iceberg, Glue, DynamoDB cache, Lambda Docker FastAPI `/forecast` & `/simulate` API, `$1` AWS Budgets guardrail) + OpenTelemetry tracing + Argo Rollouts canary manifests.
- **M7:** Daily online loop: realized actuals-vs-forecast scoring, PSI distribution drift detection, conditional auto-retrain, `/monitoring` API, Step Functions + EventBridge Scheduler Terraform module, and scheduled GitHub Actions workflow.
- **M8:** Interactive Treasury Forecast & Tax-Shock Dashboard UI served from FastAPI at `/` (`GET /`, `GET /api/history`) with P10/P50/P90 fan charts, realized accuracy & PSI drift health, interactive tax-shock simulator, `docs/RUNBOOK.md`, and live AWS deployment.
