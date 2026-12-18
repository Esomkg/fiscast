from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from fiscast.training.ray_trainer import TrainingRunReport


class PromotionGatePolicy(BaseModel):
    """Thresholds enforced by the CI & governance promotion gate."""

    max_wape: float = Field(default=0.65, gt=0.0)
    max_wape_vs_baseline_ratio: float = Field(default=1.0, gt=0.0)
    max_pinball_vs_baseline_ratio: float = Field(default=1.0, gt=0.0)
    min_coverage_80: float = Field(default=0.55, ge=0.0, le=1.0)
    max_coverage_80: float = Field(default=0.98, ge=0.0, le=1.0)
    min_series_evaluated: int = Field(default=1, ge=1)
    min_total_predictions: int = Field(default=10, ge=1)
    max_wape_regression_vs_champion: float = Field(default=0.0, ge=0.0)
    max_pinball_regression_vs_champion: float = Field(default=0.0, ge=0.0)


class GateCheckResult(BaseModel):
    name: str
    passed: bool
    observed: float
    threshold: str
    detail: str


class PromotionDecision(BaseModel):
    passed: bool
    candidate_model_name: str
    mlflow_run_id: str
    gold_snapshot_id: int | None
    checks: list[GateCheckResult]
    failed_checks: list[str]
    recommended_alias: Literal["staging", "rejected"]
    champion_version: str | None = None
    champion_metrics: dict[str, float] | None = None


def evaluate_promotion_gate(
    report: TrainingRunReport,
    *,
    policy: PromotionGatePolicy | None = None,
    champion_version: str | None = None,
    champion_metrics: dict[str, float] | None = None,
    champion_context: dict[str, int | None] | None = None,
) -> PromotionDecision:
    """Evaluate a candidate training report against accuracy, calibration, and champion gates."""
    pol = policy or PromotionGatePolicy()
    if pol.min_coverage_80 > pol.max_coverage_80:
        raise ValueError(
            f"min_coverage_80 ({pol.min_coverage_80}) cannot exceed "
            f"max_coverage_80 ({pol.max_coverage_80})"
        )

    cand = report.lgbm_metrics
    baseline = next(
        (m for m in report.baseline_metrics if m.model_name == "seasonal_naive"),
        None,
    )
    if baseline is None:
        raise ValueError("TrainingRunReport must include seasonal_naive baseline metrics.")

    checks: list[GateCheckResult] = []

    sample_ok = (
        cand.series_evaluated >= pol.min_series_evaluated
        and cand.total_predictions >= pol.min_total_predictions
    )
    checks.append(
        GateCheckResult(
            name="min_sample_size",
            passed=sample_ok,
            observed=float(cand.total_predictions),
            threshold=(
                f"series>={pol.min_series_evaluated}, predictions>={pol.min_total_predictions}"
            ),
            detail=(
                f"Evaluated {cand.series_evaluated} series with "
                f"{cand.total_predictions} total predictions."
            ),
        )
    )

    checks.append(
        GateCheckResult(
            name="wape_ceiling",
            passed=cand.wape <= pol.max_wape,
            observed=cand.wape,
            threshold=f"<= {pol.max_wape:.4f}",
            detail=f"Candidate WAPE {cand.wape:.4f} vs ceiling {pol.max_wape:.4f}.",
        )
    )

    wape_baseline_limit = baseline.wape * pol.max_wape_vs_baseline_ratio
    checks.append(
        GateCheckResult(
            name="wape_beats_baseline",
            passed=cand.wape <= wape_baseline_limit,
            observed=cand.wape,
            threshold=f"<= {wape_baseline_limit:.4f}",
            detail=(
                f"Candidate WAPE {cand.wape:.4f} vs Seasonal Naive "
                f"{baseline.wape:.4f} (ratio limit {pol.max_wape_vs_baseline_ratio:.2f})."
            ),
        )
    )

    pinball_baseline_limit = baseline.mean_pinball_loss * pol.max_pinball_vs_baseline_ratio
    checks.append(
        GateCheckResult(
            name="pinball_beats_baseline",
            passed=cand.mean_pinball_loss <= pinball_baseline_limit,
            observed=cand.mean_pinball_loss,
            threshold=f"<= {pinball_baseline_limit:.4f}",
            detail=(
                f"Candidate Mean Pinball Loss {cand.mean_pinball_loss:.4f} vs Seasonal Naive "
                f"{baseline.mean_pinball_loss:.4f} "
                f"(ratio limit {pol.max_pinball_vs_baseline_ratio:.2f})."
            ),
        )
    )

    cov_ok = pol.min_coverage_80 <= cand.coverage_80 <= pol.max_coverage_80
    checks.append(
        GateCheckResult(
            name="calibration_coverage_80",
            passed=cov_ok,
            observed=cand.coverage_80,
            threshold=f"[{pol.min_coverage_80:.2f}, {pol.max_coverage_80:.2f}]",
            detail=(
                f"Candidate 80% interval coverage {cand.coverage_80:.4f} vs "
                f"allowed band [{pol.min_coverage_80:.2f}, {pol.max_coverage_80:.2f}]."
            ),
        )
    )

    candidate_context: dict[str, int | None] = {
        "gold_snapshot_id": report.gold_snapshot_id,
        "n_folds": report.n_folds,
        "horizon": report.horizon,
        "min_train_size": report.min_train_size,
    }
    comparable_champion = champion_metrics is not None and (
        champion_context is None or champion_context == candidate_context
    )

    if comparable_champion and champion_metrics is not None:
        if "wape" in champion_metrics:
            champ_wape = float(champion_metrics["wape"])
            wape_limit = champ_wape * (1.0 + pol.max_wape_regression_vs_champion)
            checks.append(
                GateCheckResult(
                    name="wape_no_champion_regression",
                    passed=cand.wape <= wape_limit,
                    observed=cand.wape,
                    threshold=f"<= {wape_limit:.4f}",
                    detail=(
                        f"Candidate WAPE {cand.wape:.4f} vs champion v{champion_version} "
                        f"WAPE {champ_wape:.4f} "
                        f"(max regression {pol.max_wape_regression_vs_champion:.1%})."
                    ),
                )
            )
        if "mean_pinball_loss" in champion_metrics:
            champ_pinball = float(champion_metrics["mean_pinball_loss"])
            pinball_limit = champ_pinball * (1.0 + pol.max_pinball_regression_vs_champion)
            checks.append(
                GateCheckResult(
                    name="pinball_no_champion_regression",
                    passed=cand.mean_pinball_loss <= pinball_limit,
                    observed=cand.mean_pinball_loss,
                    threshold=f"<= {pinball_limit:.4f}",
                    detail=(
                        f"Candidate Mean Pinball Loss {cand.mean_pinball_loss:.4f} vs "
                        f"champion v{champion_version} {champ_pinball:.4f} "
                        f"(max regression {pol.max_pinball_regression_vs_champion:.1%})."
                    ),
                )
            )

    failed = [c.name for c in checks if not c.passed]
    passed = len(failed) == 0
    return PromotionDecision(
        passed=passed,
        candidate_model_name=cand.model_name,
        mlflow_run_id=report.mlflow_run_id,
        gold_snapshot_id=report.gold_snapshot_id,
        checks=checks,
        failed_checks=failed,
        recommended_alias="staging" if passed else "rejected",
        champion_version=champion_version,
        champion_metrics=champion_metrics,
    )
