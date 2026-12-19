# Fiscast Operations & Deployment Runbook

This runbook covers local operation, `$0/month` AWS serverless deployment, monitoring/drift response, canary rollouts, and incident recovery for **Fiscast**.

---

## 1. Local End-to-End Quickstart (Live U.S. Treasury Data)

```bash
# 1. Install Fiscast
python -m venv .venv && source .venv/bin/activate
pip install "torch>=2.3.0" --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Ingest live U.S. Treasury Daily Statements -> Apache Iceberg (raw + silver)
fiscast ingest --start-date 2026-09-01

# 3. Build point-in-time tax-calendar features -> Iceberg (gold.daily_tax_features)
fiscast build-features

# 4. Run promotion gate & generate Model Card (LightGBM Quantile vs Seasonal Naive)
fiscast evaluate-gate --folds 4 --horizon 5 --model-card-out artifacts/MODEL_CARD.md

# 5. Publish reconciled P10/P50/P90 forecasts to cache & run initial monitoring
fiscast publish-forecast --folds 4 --horizon 5
fiscast monitor --no-auto-retrain --report-out artifacts/monitoring_report.json

# 6. Launch the FastAPI Control Plane + Interactive Treasury Dashboard at http://127.0.0.1:8000/
fiscast serve --host 0.0.0.0 --port 8000
```

---

## 2. `$0/month` Serverless AWS Deployment (Terraform)

All AWS resources use Always Free / Free Tier serverless primitives (`$0` idle cost) protected by a `$1/month` AWS Budgets guardrail:

1. **Bootstrap S3 Iceberg Lakehouse, Glue Catalog, DynamoDB Cache, ECR, and `$1` Budget Guardrail**:
   ```bash
   cd infra/terraform
   terraform init
   terraform apply \
     -var="budget_alert_email=you@example.com" \
     -var="enable_lambda_function=false"
   ```
2. **Build & Push the Lambda Container Image (Amazon Linux 2023 Python 3.12 + `libgomp`)**:
   ```bash
   ECR_URL=$(terraform output -raw ecr_repository_url)
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin "$ECR_URL"
   docker build -f Dockerfile.lambda -t "$ECR_URL:latest" ../..
   docker push "$ECR_URL:latest"
   ```
3. **Enable Lambda Function URL + Step Functions + EventBridge Weekday Scheduler**:
   ```bash
   terraform apply \
     -var="budget_alert_email=you@example.com" \
     -var="enable_lambda_function=true"
   ```
   Open the output `lambda_function_url` in a browser to access the live Treasury Forecast & Tax-Shock Dashboard (`/`), `/forecast`, `/simulate`, `/monitoring`, and `/docs`.

---

## 3. Daily Online Loop & Drift Response

Every weekday at **22:00 UTC** (after the 4:00 PM ET U.S. Treasury Daily Treasury Statement release):
- **AWS path**: EventBridge Scheduler triggers the Step Functions state machine (`IngestAndBuildFeatures -> MonitorAndCheckDrift -> ShouldRetrain? -> RetrainAndPublish`).
- **Free GitHub Actions path**: `.github/workflows/daily-online-loop.yml` runs the same loop using `actions/cache@v4` to persist `forecast_cache` across runs and uploads `monitoring_report.json`.

### Alert Triage Thresholds

| Metric / Alert | Threshold | Automated Action | Operator Follow-Up |
| --- | --- | --- | --- |
| **PSI (`MaxPSI`)** | `>= 0.10` (Warning), `>= 0.25` (Critical) | Critical sets `retrain_recommended=true` & CloudWatch alarm `Fiscast/Monitoring` | Inspect `/monitoring` or Dashboard PSI table; confirm whether shift is a major tax deadline (Apr 15, Sep 15) vs upstream schema change |
| **Realized WAPE** | `> 0.45` | Triggers automatic retrain & cache republish | Run `fiscast compete --folds 4 --horizon 5` to verify if PyTorch TFT beats LightGBM on the affected category |
| **80% Interval Coverage** | Outside `[0.55, 0.95]` | Triggers automatic retrain & cache republish | Verify quantile calibration in `fiscast evaluate-gate` |
| **Forecast Horizon Exhausted** | `max(forecast.dates) <= latest_actual` | Triggers automatic retrain & fresh 5-day forecast publication | Verify `GET /ready` returns `200` and `GET /forecast` serves future dates |
| **HTTP `503` on `/forecast` or `/ready`** | Cache empty or expired | Ready probe fails (prevents bad rollout) | Run `fiscast publish-forecast` or invoke Step Functions `retrain_and_publish` task |

---

## 4. Kubernetes / Argo Rollouts Canary Verification (Local `kind`)

```bash
kubectl apply -f infra/k8s/argo-rollouts/service.yaml
kubectl apply -f infra/k8s/argo-rollouts/analysis-template.yaml
kubectl apply -f infra/k8s/argo-rollouts/rollout.yaml
```
- The `seed-forecast-cache` initContainer guarantees `/ready` passes before traffic shifts.
- Argo Rollouts shifts traffic `20% -> 50% -> 100%`, gating each step on `/metrics` (`error_rate < 0.02`, `latency_p95_ms < 150`).

---

## 5. Teardown (Zero Residual Cost)

```bash
cd infra/terraform
terraform destroy -var="budget_alert_email=you@example.com" -var="enable_lambda_function=true"
```
