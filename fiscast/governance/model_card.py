from __future__ import annotations

from datetime import datetime, timezone

from fiscast.governance.gate import PromotionDecision, PromotionGatePolicy
from fiscast.governance.registry import RegistryPromotionResult
from fiscast.training.ray_trainer import TrainingRunReport


def render_model_card(
    report: TrainingRunReport,
    decision: PromotionDecision,
    policy: PromotionGatePolicy,
    registry_result: RegistryPromotionResult | None = None,
    *,
    generated_at: datetime | None = None,
) -> str:
    """Render an auditable Markdown Model Card from training, gate, and registry outputs."""
    ts = (generated_at or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S UTC")
    verdict = "PASS -> Promote to Staging" if decision.passed else "FAIL -> Blocked from Promotion"

    registry_line = "Not registered"
    if registry_result is not None:
        if registry_result.promoted and registry_result.model_version is not None:
            registry_line = (
                f"`{registry_result.registered_model_name}` "
                f"v{registry_result.model_version} (`@{registry_result.assigned_alias}`)"
            )
        else:
            registry_line = f"`{registry_result.registered_model_name}` (not promoted)"

    all_models = [report.lgbm_metrics, *report.baseline_metrics]
    metric_rows = "\n".join(
        f"| `{m.model_name}` | {m.series_evaluated} | {m.total_predictions} | "
        f"{m.wape:.4f} | {m.pinball_p10:.2f} | {m.pinball_p50:.2f} | "
        f"{m.pinball_p90:.2f} | {m.mean_pinball_loss:.2f} | {m.coverage_80:.2%} |"
        for m in all_models
    )

    check_rows = "\n".join(
        f"| `{c.name}` | {'PASS' if c.passed else 'FAIL'} | "
        f"`{c.observed:.4f}` | `{c.threshold}` | {c.detail} |"
        for c in decision.checks
    )

    lines = [
        "# Fiscast Model Card — Treasury & Tax Receipt Forecaster",
        "",
        f"**Generated:** {ts}",
        f"**Promotion Gate Verdict:** **{verdict}**",
        "",
        "## 1. Model Identity & Lineage",
        "",
        (
            f"- **Candidate Model:** `{decision.candidate_model_name}` "
            "(direct multi-step P10/P50/P90 quantiles)"
        ),
        f"- **MLflow Run ID:** `{report.mlflow_run_id}`",
        f"- **MLflow Experiment:** `{report.mlflow_experiment_name}`",
        f"- **Model Registry:** {registry_line}",
        f"- **Apache Iceberg Gold Snapshot ID:** `{report.gold_snapshot_id}`",
        f"- **Execution Engine:** `{report.execution_engine}`",
        f"- **Hierarchical Reconciliation:** `{report.reconciled_forecasts.reconciliation_method}`",
        (
            f"- **Backtest Setup:** {report.n_folds} expanding-window folds, "
            f"horizon={report.horizon} business days, min_train_size={report.min_train_size}"
        ),
    ]
    if decision.champion_metrics:
        champ_wape = decision.champion_metrics.get("wape")
        champ_pinball = decision.champion_metrics.get("mean_pinball_loss")
        lines.append(
            f"- **Compared Against Champion:** v{decision.champion_version} "
            f"(WAPE={champ_wape}, Mean Pinball Loss={champ_pinball})"
        )

    lines.extend(
        [
            "",
            "## 2. Intended Use & Scope",
            "",
            (
                "- **Primary Use:** Probabilistic daily forecasting (P10/P50/P90) of U.S. "
                "federal Treasury tax deposits, refund/benefit withdrawals, and net Treasury "
                "General Account (TGA) cashflow across tax categories."
            ),
            (
                "- **Data Source:** U.S. Treasury Fiscal Data API (Daily Treasury Statements) "
                "stored in Apache Iceberg `raw` -> `silver` -> point-in-time `gold` tables."
            ),
            (
                "- **Out-of-Scope Uses:** Not calibrated for sudden unannounced legislative "
                "tax-rate changes, debt-ceiling extraordinary measures, or emergency fiscal "
                "stimulus shocks without scenario overrides."
            ),
            "",
            "## 3. Rolling-Origin Backtest Comparison",
            "",
            (
                "| Model | Series | Predictions | WAPE | Pinball P10 | Pinball P50 | "
                "Pinball P90 | Mean Pinball (CRPS proxy) | 80% Coverage |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            metric_rows,
            "",
            "## 4. Promotion Gate Audit",
            "",
            "| Check | Status | Observed | Threshold | Detail |",
            "| --- | --- | ---: | --- | --- |",
            check_rows,
            "",
            "## 5. Governance Policy & Known Limitations",
            "",
            (
                f"- **Active Policy:** `max_wape={policy.max_wape}`, "
                f"`coverage_80 in [{policy.min_coverage_80}, {policy.max_coverage_80}]`, "
                f"`wape_vs_baseline<={policy.max_wape_vs_baseline_ratio}`, "
                f"`pinball_vs_baseline<={policy.max_pinball_vs_baseline_ratio}`."
            ),
            (
                "- **Calendar Assumptions:** Forecast dates use `USFederalHolidayCalendar` "
                "business days; ad-hoc Treasury reporting closures are not modeled."
            ),
            (
                "- **Calibration Note:** Finite-sample tree quantile intervals can under-cover "
                "extreme single-day filing spikes (e.g., April 15 individual tax day or "
                "quarterly corporate installments) and should be monitored via realized "
                "daily coverage in M7."
            ),
            "",
        ]
    )
    return "\n".join(lines)
