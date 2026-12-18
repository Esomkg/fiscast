from __future__ import annotations

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from fiscast.governance.gate import PromotionDecision
from fiscast.training.ray_trainer import TrainingRunReport


class RegistryPromotionResult(BaseModel):
    registered_model_name: str
    model_version: str | None = None
    assigned_alias: str | None = None
    previous_champion_version: str | None = None
    promoted: bool


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value == "None":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def get_champion_metrics(
    tracking_uri: str,
    registered_model_name: str,
    champion_alias: str = "champion",
) -> tuple[str | None, dict[str, float] | None, dict[str, int | None] | None]:
    """Return (version, metrics, backtest_context) for the current champion alias."""
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        rm = client.get_registered_model(registered_model_name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None, None, None
        raise

    aliases = rm.aliases or {}
    if champion_alias not in aliases:
        return None, None, None

    mv = client.get_model_version_by_alias(registered_model_name, champion_alias)
    if not mv.run_id:
        return str(mv.version), None, None

    run = client.get_run(mv.run_id)
    metrics: dict[str, float] = {}
    for key in ("wape", "mean_pinball_loss", "coverage_80"):
        if key in run.data.metrics:
            metrics[key] = float(run.data.metrics[key])

    context: dict[str, int | None] = {
        "gold_snapshot_id": _parse_optional_int(run.data.tags.get("iceberg.gold_snapshot_id")),
        "n_folds": _parse_optional_int(run.data.params.get("n_folds")),
        "horizon": _parse_optional_int(run.data.params.get("horizon")),
        "min_train_size": _parse_optional_int(run.data.params.get("min_train_size")),
    }
    return str(mv.version), (metrics or None), context


def register_and_promote_model(
    report: TrainingRunReport,
    decision: PromotionDecision,
    *,
    tracking_uri: str,
    registered_model_name: str,
    target_alias: str = "staging",
    model_card_markdown: str | None = None,
) -> RegistryPromotionResult:
    """Record governance artifacts in MLflow and promote passing candidates to target_alias."""
    client = MlflowClient(tracking_uri=tracking_uri)
    run_id = report.mlflow_run_id

    client.set_tag(run_id, "governance.gate_passed", str(decision.passed).lower())
    client.set_tag(run_id, "governance.recommended_alias", decision.recommended_alias)
    client.log_dict(run_id, decision.model_dump(mode="json"), "promotion_decision.json")

    if not decision.passed:
        if model_card_markdown is not None:
            client.log_text(run_id, model_card_markdown, "model_card.md")
        return RegistryPromotionResult(
            registered_model_name=registered_model_name,
            model_version=None,
            assigned_alias=None,
            previous_champion_version=decision.champion_version,
            promoted=False,
        )

    try:
        client.get_registered_model(registered_model_name)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            client.create_registered_model(
                name=registered_model_name,
                description=(
                    "Fiscast probabilistic U.S. Treasury & tax receipt forecaster "
                    "(P10/P50/P90 quantile models with bottom-up reconciliation)."
                ),
            )
        else:
            raise

    model_source = report.mlflow_model_uri or f"runs:/{run_id}/forecaster"
    mv = client.create_model_version(
        name=registered_model_name,
        source=model_source,
        run_id=run_id,
        tags={
            "gold_snapshot_id": str(report.gold_snapshot_id),
            "wape": f"{report.lgbm_metrics.wape:.6f}",
            "mean_pinball_loss": f"{report.lgbm_metrics.mean_pinball_loss:.6f}",
            "coverage_80": f"{report.lgbm_metrics.coverage_80:.6f}",
            "gate_status": "passed",
        },
    )
    version_str = str(mv.version)
    client.set_registered_model_alias(registered_model_name, target_alias, version_str)

    if model_card_markdown is not None:
        client.log_text(run_id, model_card_markdown, "model_card.md")

    return RegistryPromotionResult(
        registered_model_name=registered_model_name,
        model_version=version_str,
        assigned_alias=target_alias,
        previous_champion_version=decision.champion_version,
        promoted=True,
    )
