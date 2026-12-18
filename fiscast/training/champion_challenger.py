from __future__ import annotations

import logging
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import mlflow
import numpy as np
import pandas as pd
import ray
from pydantic import BaseModel, Field

from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import ModelBacktestMetrics
from fiscast.evaluation.metrics import interval_coverage, mean_pinball_loss, pinball_loss, wape
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import GOLD_TAX_FEATURES_TABLE, read_table_snapshot_as_pandas
from fiscast.models.baselines import QuantileForecast
from fiscast.models.lgbm_quantile import LightGBMQuantileConfig, LightGBMQuantileModel
from fiscast.models.reconciliation import HierarchicalForecastBundle, reconcile_bottom_up
from fiscast.models.tft_quantile import TFTQuantileConfig, TFTQuantileModel
from fiscast.training.ray_trainer import (
    _ensure_mlflow_experiment,
    _prepare_series_inputs,
    _redact_uri_credentials,
)

CompetitorName = Literal["lightgbm_quantile", "tft_quantile"]


class SeriesModelScore(BaseModel):
    wape: float
    mean_pinball_loss: float
    coverage_80: float
    total_predictions: int


class SeriesCompetitionResult(BaseModel):
    tax_bucket: str
    transaction_type: str
    evaluated: bool
    winner: CompetitorName
    lightgbm: SeriesModelScore | None = None
    tft: SeriesModelScore | None = None
    tft_top_features: dict[str, float] = Field(default_factory=dict)


class ChampionChallengerReport(BaseModel):
    mlflow_run_id: str
    mlflow_experiment_name: str
    mlflow_tracking_uri: str
    execution_engine: str
    gold_snapshot_id: int | None
    n_folds: int
    horizon: int
    min_train_size: int
    lgbm_metrics: ModelBacktestMetrics
    tft_metrics: ModelBacktestMetrics
    selected_ensemble_metrics: ModelBacktestMetrics
    winner_counts: dict[str, int]
    series_results: list[SeriesCompetitionResult]
    reconciled_forecasts: HierarchicalForecastBundle


def _score_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_p10: np.ndarray,
    y_p50: np.ndarray,
    y_p90: np.ndarray,
    series_evaluated: int,
) -> ModelBacktestMetrics:
    return ModelBacktestMetrics(
        model_name=model_name,
        series_evaluated=series_evaluated,
        total_predictions=int(y_true.size),
        wape=round(wape(y_true, y_p50), 6),
        pinball_p10=round(pinball_loss(y_true, y_p10, 0.1), 6),
        pinball_p50=round(pinball_loss(y_true, y_p50, 0.5), 6),
        pinball_p90=round(pinball_loss(y_true, y_p90, 0.9), 6),
        mean_pinball_loss=round(mean_pinball_loss(y_true, y_p10, y_p50, y_p90), 6),
        coverage_80=round(interval_coverage(y_true, y_p10, y_p90), 6),
    )


def _compete_series(
    tax_bucket: str,
    transaction_type: str,
    values: np.ndarray,
    dates_iso: list[str],
    future_dates_iso: list[str],
    n_folds: int,
    horizon: int,
    min_train_size: int,
    lgbm_config_dict: dict[str, Any],
    tft_config_dict: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate LightGBM Quantile vs PyTorch TFT on the same CV folds for a single series."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates_iso))
    future_dates = pd.DatetimeIndex(pd.to_datetime(future_dates_iso))
    lgbm_cfg = LightGBMQuantileConfig(**lgbm_config_dict)
    tft_cfg = TFTQuantileConfig(**tft_config_dict)

    n_obs = values.size
    # Never score folds where TFT would fall back to Seasonal Naive (< max_horizon + 5 obs).
    effective_min_train = max(min_train_size, max(horizon, tft_cfg.max_horizon) + 5)
    max_folds = (n_obs - effective_min_train) // horizon

    y_true_parts: list[np.ndarray] = []
    lgbm_p10_parts: list[np.ndarray] = []
    lgbm_p50_parts: list[np.ndarray] = []
    lgbm_p90_parts: list[np.ndarray] = []
    tft_p10_parts: list[np.ndarray] = []
    tft_p50_parts: list[np.ndarray] = []
    tft_p90_parts: list[np.ndarray] = []
    sel_p10_parts: list[np.ndarray] = []
    sel_p50_parts: list[np.ndarray] = []
    sel_p90_parts: list[np.ndarray] = []

    if max_folds > 0:
        folds = min(n_folds, max_folds)
        for fold_idx in range(folds):
            test_end = n_obs - (folds - 1 - fold_idx) * horizon
            test_start = test_end - horizon
            train_dates = dates[:test_start]
            test_dates = dates[test_start:test_end]
            if train_dates[-1] >= test_dates[0]:
                raise RuntimeError("Temporal leakage detected in champion/challenger CV")

            # Choose the model for this unseen fold using ONLY strictly prior folds
            # (defaults to incumbent champion lightgbm_quantile on fold 0).
            if not y_true_parts:
                fold_choice: CompetitorName = "lightgbm_quantile"
            else:
                prior_y = np.concatenate(y_true_parts)
                prior_lgbm_pinball = round(
                    mean_pinball_loss(
                        prior_y,
                        np.concatenate(lgbm_p10_parts),
                        np.concatenate(lgbm_p50_parts),
                        np.concatenate(lgbm_p90_parts),
                    ),
                    6,
                )
                prior_lgbm_wape = round(wape(prior_y, np.concatenate(lgbm_p50_parts)), 6)
                prior_tft_pinball = round(
                    mean_pinball_loss(
                        prior_y,
                        np.concatenate(tft_p10_parts),
                        np.concatenate(tft_p50_parts),
                        np.concatenate(tft_p90_parts),
                    ),
                    6,
                )
                prior_tft_wape = round(wape(prior_y, np.concatenate(tft_p50_parts)), 6)
                fold_choice = (
                    "tft_quantile"
                    if (prior_tft_pinball, prior_tft_wape) < (prior_lgbm_pinball, prior_lgbm_wape)
                    else "lightgbm_quantile"
                )

            tft_m = TFTQuantileModel(tft_cfg).fit(values[:test_start], dates=train_dates)
            if tft_m.is_fallback:
                continue
            tft_fc = tft_m.predict(horizon, future_dates=test_dates)

            lgbm_m = LightGBMQuantileModel(lgbm_cfg).fit(values[:test_start], dates=train_dates)
            lgbm_fc = lgbm_m.predict(horizon, future_dates=test_dates)

            y_true_parts.append(values[test_start:test_end])
            lgbm_p10_parts.append(lgbm_fc.p10)
            lgbm_p50_parts.append(lgbm_fc.p50)
            lgbm_p90_parts.append(lgbm_fc.p90)
            tft_p10_parts.append(tft_fc.p10)
            tft_p50_parts.append(tft_fc.p50)
            tft_p90_parts.append(tft_fc.p90)

            chosen_fc = tft_fc if fold_choice == "tft_quantile" else lgbm_fc
            sel_p10_parts.append(chosen_fc.p10)
            sel_p50_parts.append(chosen_fc.p50)
            sel_p90_parts.append(chosen_fc.p90)

    evaluated = bool(y_true_parts)
    winner: CompetitorName = "lightgbm_quantile"
    lgbm_score: dict[str, Any] | None = None
    tft_score: dict[str, Any] | None = None

    if evaluated:
        y_t = np.concatenate(y_true_parts)
        lp10, lp50, lp90 = (
            np.concatenate(lgbm_p10_parts),
            np.concatenate(lgbm_p50_parts),
            np.concatenate(lgbm_p90_parts),
        )
        tp10, tp50, tp90 = (
            np.concatenate(tft_p10_parts),
            np.concatenate(tft_p50_parts),
            np.concatenate(tft_p90_parts),
        )
        sp10, sp50, sp90 = (
            np.concatenate(sel_p10_parts),
            np.concatenate(sel_p50_parts),
            np.concatenate(sel_p90_parts),
        )

        lgbm_pinball = round(mean_pinball_loss(y_t, lp10, lp50, lp90), 6)
        lgbm_wape = round(wape(y_t, lp50), 6)
        lgbm_cov = round(interval_coverage(y_t, lp10, lp90), 6)

        tft_pinball = round(mean_pinball_loss(y_t, tp10, tp50, tp90), 6)
        tft_wape = round(wape(y_t, tp50), 6)
        tft_cov = round(interval_coverage(y_t, tp10, tp90), 6)

        lgbm_score = {
            "wape": lgbm_wape,
            "mean_pinball_loss": lgbm_pinball,
            "coverage_80": lgbm_cov,
            "total_predictions": int(y_t.size),
        }
        tft_score = {
            "wape": tft_wape,
            "mean_pinball_loss": tft_pinball,
            "coverage_80": tft_cov,
            "total_predictions": int(y_t.size),
        }
        if (tft_pinball, tft_wape) < (lgbm_pinball, lgbm_wape):
            winner = "tft_quantile"
        else:
            winner = "lightgbm_quantile"
    else:
        y_t = np.array([], dtype=float)
        lp10 = lp50 = lp90 = np.array([], dtype=float)
        tp10 = tp50 = tp90 = np.array([], dtype=float)
        sp10 = sp50 = sp90 = np.array([], dtype=float)

    # Fit full-history models to generate reconciled future forecasts and artifacts
    full_lgbm = LightGBMQuantileModel(lgbm_cfg).fit(values, dates=dates)
    full_tft = TFTQuantileModel(tft_cfg).fit(values, dates=dates)
    if full_tft.is_fallback:
        winner = "lightgbm_quantile"

    if winner == "tft_quantile":
        future_fc = full_tft.predict(horizon, future_dates=future_dates)
        winner_artifact_kind = "pt"
        winner_artifact_payload: bytes | dict[str, str] = full_tft.export_state_bytes()
    else:
        future_fc = full_lgbm.predict(horizon, future_dates=future_dates)
        winner_artifact_kind = "lgbm_txt"
        winner_artifact_payload = full_lgbm.export_model_strings()

    return {
        "tax_bucket": tax_bucket,
        "transaction_type": transaction_type,
        "evaluated": evaluated,
        "winner": winner,
        "lgbm_score": lgbm_score,
        "tft_score": tft_score,
        "y_true": y_t,
        "lgbm_p10": lp10,
        "lgbm_p50": lp50,
        "lgbm_p90": lp90,
        "tft_p10": tp10,
        "tft_p50": tp50,
        "tft_p90": tp90,
        "selected_p10": sp10,
        "selected_p50": sp50,
        "selected_p90": sp90,
        "future_p10": future_fc.p10,
        "future_p50": future_fc.p50,
        "future_p90": future_fc.p90,
        "tft_importances": full_tft.feature_importances(),
        "winner_artifact_kind": winner_artifact_kind,
        "winner_artifact_payload": winner_artifact_payload,
    }


@ray.remote
def _compete_series_remote(
    tax_bucket: str,
    transaction_type: str,
    values: np.ndarray,
    dates_iso: list[str],
    future_dates_iso: list[str],
    n_folds: int,
    horizon: int,
    min_train_size: int,
    lgbm_config_dict: dict[str, Any],
    tft_config_dict: dict[str, Any],
) -> dict[str, Any]:
    return _compete_series(
        tax_bucket=tax_bucket,
        transaction_type=transaction_type,
        values=values,
        dates_iso=dates_iso,
        future_dates_iso=future_dates_iso,
        n_folds=n_folds,
        horizon=horizon,
        min_train_size=min_train_size,
        lgbm_config_dict=lgbm_config_dict,
        tft_config_dict=tft_config_dict,
    )


def run_champion_challenger(
    *,
    n_folds: int = 4,
    horizon: int = 5,
    min_train_size: int = 20,
    use_ray: bool = False,
    num_cpus: int | None = None,
    lgbm_config: LightGBMQuantileConfig | None = None,
    tft_config: TFTQuantileConfig | None = None,
    synthetic_benchmark: bool = False,
    settings: FiscastSettings | None = None,
) -> ChampionChallengerReport:
    """Run head-to-head LightGBM vs PyTorch TFT competition and select winner per tax category."""
    if n_folds <= 0 or horizon <= 0 or min_train_size <= 0:
        raise ValueError("n_folds, horizon, and min_train_size must be positive")

    cfg = settings or FiscastSettings()
    if synthetic_benchmark:
        from fiscast.governance.pipeline import seed_synthetic_benchmark_warehouse

        seed_synthetic_benchmark_warehouse(cfg)

    catalog = load_iceberg_catalog(cfg)
    gold_snapshot_id, gold_df = read_table_snapshot_as_pandas(catalog, GOLD_TAX_FEATURES_TABLE)
    if gold_df.empty:
        raise ValueError(
            "gold.daily_tax_features is empty. Run `fiscast ingest` and `fiscast build-features`."
        )

    payloads, future_dates_iso = _prepare_series_inputs(gold_df, horizon=horizon)
    l_cfg = lgbm_config or LightGBMQuantileConfig(max_horizon=horizon)
    t_cfg = tft_config or TFTQuantileConfig(max_horizon=horizon)
    lgbm_dict = asdict(l_cfg)
    tft_dict = asdict(t_cfg)

    if use_ray:
        started_ray = False
        if not ray.is_initialized():
            init_kwargs: dict[str, Any] = {
                "ignore_reinit_error": True,
                "include_dashboard": False,
                "logging_level": logging.ERROR,
            }
            if num_cpus is not None:
                init_kwargs["num_cpus"] = num_cpus
            ray.init(**init_kwargs)
            started_ray = True
        try:
            futures = [
                _compete_series_remote.remote(
                    tax_bucket=bucket,
                    transaction_type=ttype,
                    values=values,
                    dates_iso=dates_iso,
                    future_dates_iso=future_dates_iso,
                    n_folds=n_folds,
                    horizon=horizon,
                    min_train_size=min_train_size,
                    lgbm_config_dict=lgbm_dict,
                    tft_config_dict=tft_dict,
                )
                for bucket, ttype, values, dates_iso in payloads
            ]
            outputs: list[dict[str, Any]] = ray.get(futures)
        finally:
            if started_ray:
                ray.shutdown()
        execution_engine = "ray"
    else:
        outputs = [
            _compete_series(
                tax_bucket=bucket,
                transaction_type=ttype,
                values=values,
                dates_iso=dates_iso,
                future_dates_iso=future_dates_iso,
                n_folds=n_folds,
                horizon=horizon,
                min_train_size=min_train_size,
                lgbm_config_dict=lgbm_dict,
                tft_config_dict=tft_dict,
            )
            for bucket, ttype, values, dates_iso in payloads
        ]
        execution_engine = "local"

    evaluated_outputs = [o for o in outputs if o["evaluated"]]
    if not evaluated_outputs:
        raise ValueError(
            f"No series had enough history (need >= {min_train_size + horizon} observations)."
        )

    series_evaluated = len(evaluated_outputs)
    y_true = np.concatenate([o["y_true"] for o in evaluated_outputs])

    lgbm_metrics = _score_predictions(
        "lightgbm_quantile",
        y_true,
        np.concatenate([o["lgbm_p10"] for o in evaluated_outputs]),
        np.concatenate([o["lgbm_p50"] for o in evaluated_outputs]),
        np.concatenate([o["lgbm_p90"] for o in evaluated_outputs]),
        series_evaluated=series_evaluated,
    )
    tft_metrics = _score_predictions(
        "tft_quantile",
        y_true,
        np.concatenate([o["tft_p10"] for o in evaluated_outputs]),
        np.concatenate([o["tft_p50"] for o in evaluated_outputs]),
        np.concatenate([o["tft_p90"] for o in evaluated_outputs]),
        series_evaluated=series_evaluated,
    )

    sel_p10 = np.concatenate([o["selected_p10"] for o in evaluated_outputs])
    sel_p50 = np.concatenate([o["selected_p50"] for o in evaluated_outputs])
    sel_p90 = np.concatenate([o["selected_p90"] for o in evaluated_outputs])
    selected_metrics = _score_predictions(
        "champion_challenger_selected",
        y_true,
        sel_p10,
        sel_p50,
        sel_p90,
        series_evaluated=series_evaluated,
    )

    winner_counts = {
        "lightgbm_quantile": sum(
            1 for o in evaluated_outputs if o["winner"] == "lightgbm_quantile"
        ),
        "tft_quantile": sum(1 for o in evaluated_outputs if o["winner"] == "tft_quantile"),
    }

    series_results = [
        SeriesCompetitionResult(
            tax_bucket=o["tax_bucket"],
            transaction_type=o["transaction_type"],
            evaluated=o["evaluated"],
            winner=o["winner"],
            lightgbm=SeriesModelScore(**o["lgbm_score"]) if o["lgbm_score"] else None,
            tft=SeriesModelScore(**o["tft_score"]) if o["tft_score"] else None,
            tft_top_features=o["tft_importances"],
        )
        for o in outputs
    ]

    leaf_forecasts = {
        (o["tax_bucket"], o["transaction_type"]): QuantileForecast(
            p10=o["future_p10"],
            p50=o["future_p50"],
            p90=o["future_p90"],
        )
        for o in outputs
    }
    reconciled = reconcile_bottom_up(leaf_forecasts, future_dates_iso)

    winner_map = {
        f"{o['tax_bucket']}__{o['transaction_type']}": o["winner"] for o in outputs
    }
    tft_importances_map = {
        f"{o['tax_bucket']}__{o['transaction_type']}": o["tft_importances"] for o in outputs
    }

    tracking_uri = cfg.resolved_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = _ensure_mlflow_experiment(cfg, tracking_uri)

    with mlflow.start_run(
        experiment_id=experiment_id, run_name="champion-challenger-lgbm-vs-tft"
    ) as run:
        mlflow.set_tags(
            {
                "execution_engine": execution_engine,
                "competition_type": "champion_challenger_per_category",
                "iceberg.gold_table": GOLD_TAX_FEATURES_TABLE,
                "iceberg.gold_snapshot_id": str(gold_snapshot_id),
                "iceberg.warehouse_uri": cfg.resolved_warehouse_uri(),
                "reconciliation_method": reconciled.reconciliation_method,
            }
        )
        mlflow.log_params(
            {
                "n_folds": n_folds,
                "horizon": horizon,
                "min_train_size": min_train_size,
                "tft_epochs": t_cfg.epochs,
                "tft_hidden_size": t_cfg.hidden_size,
                "tft_encoder_length": t_cfg.encoder_length,
            }
        )
        mlflow.log_metrics(
            {
                "lgbm_wape": lgbm_metrics.wape,
                "lgbm_mean_pinball_loss": lgbm_metrics.mean_pinball_loss,
                "lgbm_coverage_80": lgbm_metrics.coverage_80,
                "tft_wape": tft_metrics.wape,
                "tft_mean_pinball_loss": tft_metrics.mean_pinball_loss,
                "tft_coverage_80": tft_metrics.coverage_80,
                "selected_wape": selected_metrics.wape,
                "selected_mean_pinball_loss": selected_metrics.mean_pinball_loss,
                "selected_coverage_80": selected_metrics.coverage_80,
                "lgbm_wins": float(winner_counts["lightgbm_quantile"]),
                "tft_wins": float(winner_counts["tft_quantile"]),
            }
        )

        report = ChampionChallengerReport(
            mlflow_run_id=run.info.run_id,
            mlflow_experiment_name=cfg.mlflow_experiment_name,
            mlflow_tracking_uri=_redact_uri_credentials(tracking_uri),
            execution_engine=execution_engine,
            gold_snapshot_id=gold_snapshot_id,
            n_folds=n_folds,
            horizon=horizon,
            min_train_size=min_train_size,
            lgbm_metrics=lgbm_metrics,
            tft_metrics=tft_metrics,
            selected_ensemble_metrics=selected_metrics,
            winner_counts=winner_counts,
            series_results=series_results,
            reconciled_forecasts=reconciled,
        )

        mlflow.log_dict(report.model_dump(mode="json"), "champion_challenger_report.json")
        mlflow.log_dict(winner_map, "winner_map.json")
        mlflow.log_dict(tft_importances_map, "tft_feature_importances.json")
        mlflow.log_dict(reconciled.model_dump(mode="json"), "reconciled_forecasts.json")

        with tempfile.TemporaryDirectory() as tmp_dir:
            models_dir = Path(tmp_dir) / "winner_models"
            models_dir.mkdir(parents=True, exist_ok=True)
            for o in outputs:
                prefix = f"{o['tax_bucket']}__{o['transaction_type']}"
                if o["winner_artifact_kind"] == "pt":
                    (models_dir / f"{prefix}__tft.pt").write_bytes(o["winner_artifact_payload"])
                else:
                    for q_label, model_str in o["winner_artifact_payload"].items():
                        (models_dir / f"{prefix}__lgbm_{q_label}.txt").write_text(
                            model_str, encoding="utf-8"
                        )
            if any(models_dir.iterdir()):
                mlflow.log_artifacts(str(models_dir), artifact_path="winner_models")

    return report
