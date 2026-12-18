from __future__ import annotations

import inspect
import json
import logging
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import lightgbm as lgb
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import ray
from mlflow.tracking import MlflowClient
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from pydantic import BaseModel

from fiscast.config import FiscastSettings
from fiscast.evaluation.backtest import ModelBacktestMetrics, run_rolling_backtest
from fiscast.evaluation.metrics import interval_coverage, mean_pinball_loss, pinball_loss, wape
from fiscast.lakehouse.catalog import load_iceberg_catalog
from fiscast.lakehouse.tables import (
    GOLD_TAX_FEATURES_TABLE,
    read_table_snapshot_as_pandas,
)
from fiscast.models.baselines import QuantileForecast
from fiscast.models.lgbm_quantile import LightGBMQuantileConfig, LightGBMQuantileModel
from fiscast.models.reconciliation import HierarchicalForecastBundle, reconcile_bottom_up


def _redact_uri_credentials(uri: str) -> str:
    """Strip username/password from credential-bearing tracking URIs before persisting artifacts."""
    parsed = urlparse(uri)
    if parsed.username is None and parsed.password is None:
        return uri
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"***@{host}" if parsed.port is None else f"***@{host}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=netloc))


class FiscastQuantilePyFuncModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc wrapper packaging LightGBM quantile boosters and reconciled forecasts."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        boosters_dir = Path(context.artifacts["boosters_dir"])
        self.boosters: dict[str, lgb.Booster] = {
            p.stem: lgb.Booster(model_file=str(p)) for p in sorted(boosters_dir.glob("*.txt"))
        }
        reconciled_path = Path(context.artifacts["reconciled_forecasts"])
        self.reconciled_bundle: dict[str, Any] = json.loads(
            reconciled_path.read_text(encoding="utf-8")
        )

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        series_list = [
            *self.reconciled_bundle.get("bottom_level", []),
            *self.reconciled_bundle.get("transaction_totals", []),
        ]
        net = self.reconciled_bundle.get("net_cashflow")
        if net is not None:
            series_list.append(net)

        rows: list[dict[str, Any]] = []
        for s in series_list:
            for dt, p10, p50, p90 in zip(s["dates"], s["p10"], s["p50"], s["p90"], strict=True):
                rows.append(
                    {
                        "level": s["level"],
                        "name": s["name"],
                        "transaction_type": s["transaction_type"],
                        "date": dt,
                        "p10": float(p10),
                        "p50": float(p50),
                        "p90": float(p90),
                    }
                )
        df = pd.DataFrame(rows)
        if not df.empty and isinstance(model_input, pd.DataFrame) and not model_input.empty:
            if "name" in model_input.columns:
                df = df[df["name"].isin(set(model_input["name"].astype(str)))].reset_index(
                    drop=True
                )
        return df


class TrainingRunReport(BaseModel):
    mlflow_run_id: str
    mlflow_experiment_name: str
    mlflow_tracking_uri: str
    mlflow_model_uri: str | None = None
    execution_engine: str
    gold_snapshot_id: int | None
    n_folds: int
    horizon: int
    min_train_size: int
    lgbm_metrics: ModelBacktestMetrics
    baseline_metrics: list[ModelBacktestMetrics]
    beats_seasonal_naive_wape: bool
    beats_seasonal_naive_pinball: bool
    reconciled_forecasts: HierarchicalForecastBundle


def _train_and_backtest_series(
    tax_bucket: str,
    transaction_type: str,
    values: np.ndarray,
    dates_iso: list[str],
    future_dates_iso: list[str],
    n_folds: int,
    horizon: int,
    min_train_size: int,
    config_dict: dict[str, Any],
) -> dict[str, Any]:
    """Run rolling-origin backtest + full-history fit for a single Treasury cashflow series."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates_iso))
    future_dates = pd.DatetimeIndex(pd.to_datetime(future_dates_iso))
    cfg = LightGBMQuantileConfig(**config_dict)
    n_obs = values.size

    y_true_parts: list[np.ndarray] = []
    p10_parts: list[np.ndarray] = []
    p50_parts: list[np.ndarray] = []
    p90_parts: list[np.ndarray] = []

    max_folds = (n_obs - min_train_size) // horizon
    evaluated = False
    if max_folds > 0:
        evaluated = True
        folds_for_series = min(n_folds, max_folds)
        for fold_idx in range(folds_for_series):
            test_end = n_obs - (folds_for_series - 1 - fold_idx) * horizon
            test_start = test_end - horizon
            train_dates = dates[:test_start]
            test_dates = dates[test_start:test_end]
            if train_dates[-1] >= test_dates[0]:
                raise RuntimeError("Temporal leakage detected: train_dates overlap test_dates")

            fold_model = LightGBMQuantileModel(cfg).fit(values[:test_start], dates=train_dates)
            fc = fold_model.predict(horizon, future_dates=test_dates)
            y_true_parts.append(values[test_start:test_end])
            p10_parts.append(fc.p10)
            p50_parts.append(fc.p50)
            p90_parts.append(fc.p90)

    final_model = LightGBMQuantileModel(cfg).fit(values, dates=dates)
    future_fc = final_model.predict(horizon, future_dates=future_dates)

    return {
        "tax_bucket": tax_bucket,
        "transaction_type": transaction_type,
        "evaluated": evaluated,
        "y_true": np.concatenate(y_true_parts) if y_true_parts else np.array([], dtype=float),
        "p10": np.concatenate(p10_parts) if p10_parts else np.array([], dtype=float),
        "p50": np.concatenate(p50_parts) if p50_parts else np.array([], dtype=float),
        "p90": np.concatenate(p90_parts) if p90_parts else np.array([], dtype=float),
        "future_p10": future_fc.p10,
        "future_p50": future_fc.p50,
        "future_p90": future_fc.p90,
        "model_strings": final_model.export_model_strings(),
    }


@ray.remote
def _train_and_backtest_series_remote(
    tax_bucket: str,
    transaction_type: str,
    values: np.ndarray,
    dates_iso: list[str],
    future_dates_iso: list[str],
    n_folds: int,
    horizon: int,
    min_train_size: int,
    config_dict: dict[str, Any],
) -> dict[str, Any]:
    return _train_and_backtest_series(
        tax_bucket=tax_bucket,
        transaction_type=transaction_type,
        values=values,
        dates_iso=dates_iso,
        future_dates_iso=future_dates_iso,
        n_folds=n_folds,
        horizon=horizon,
        min_train_size=min_train_size,
        config_dict=config_dict,
    )


US_TREASURY_BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())


def _prepare_series_inputs(
    gold_df: pd.DataFrame,
    horizon: int,
) -> tuple[list[tuple[str, str, np.ndarray, list[str]]], list[str]]:
    df = gold_df.copy()
    df["record_date"] = pd.to_datetime(df["record_date"])
    df = df.sort_values(["tax_bucket", "transaction_type", "record_date"])
    all_reporting_dates = pd.DatetimeIndex(sorted(df["record_date"].unique()))

    future_dates = pd.date_range(
        all_reporting_dates[-1] + US_TREASURY_BDAY,
        periods=horizon,
        freq=US_TREASURY_BDAY,
    )
    future_dates_iso = [dt.strftime("%Y-%m-%d") for dt in future_dates]

    payloads: list[tuple[str, str, np.ndarray, list[str]]] = []
    for (tax_bucket, transaction_type), group in df.groupby(
        ["tax_bucket", "transaction_type"], sort=True
    ):
        first_date = group["record_date"].min()
        last_date = group["record_date"].max()
        series_dates = all_reporting_dates[
            (all_reporting_dates >= first_date) & (all_reporting_dates <= last_date)
        ]
        aligned = group.set_index("record_date")["amount_usd_millions"].reindex(
            series_dates, fill_value=0.0
        )
        payloads.append(
            (
                str(tax_bucket),
                str(transaction_type),
                aligned.to_numpy(dtype=float),
                [dt.strftime("%Y-%m-%d") for dt in aligned.index],
            )
        )
    return payloads, future_dates_iso


def _ensure_mlflow_experiment(cfg: FiscastSettings, tracking_uri: str) -> str:
    client = MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(cfg.mlflow_experiment_name)
    if existing is not None:
        return existing.experiment_id
    artifact_loc = (
        cfg.resolved_mlflow_artifact_location() if cfg.mlflow_tracking_uri is None else None
    )
    return client.create_experiment(
        name=cfg.mlflow_experiment_name,
        artifact_location=artifact_loc,
    )


def run_ray_training(
    n_folds: int = 4,
    horizon: int = 5,
    min_train_size: int = 15,
    use_ray: bool = True,
    num_cpus: int | None = None,
    model_config: LightGBMQuantileConfig | None = None,
    settings: FiscastSettings | None = None,
    gold_df_override: pd.DataFrame | None = None,
) -> TrainingRunReport:
    """Train & backtest LightGBM Quantile models in parallel via Ray and log lineage to MLflow."""
    if n_folds <= 0 or horizon <= 0 or min_train_size <= 0:
        raise ValueError("n_folds, horizon, and min_train_size must be positive")

    cfg = settings or FiscastSettings()
    gold_snapshot_id: int | None = None

    if gold_df_override is not None:
        gold_df = gold_df_override.copy()
    else:
        catalog = load_iceberg_catalog(cfg)
        gold_snapshot_id, gold_df = read_table_snapshot_as_pandas(
            catalog, GOLD_TAX_FEATURES_TABLE
        )

    if gold_df.empty:
        raise ValueError("gold.daily_tax_features is empty. Run `fiscast build-features` first.")

    lgbm_cfg = model_config or LightGBMQuantileConfig(max_horizon=horizon)
    if lgbm_cfg.max_horizon < horizon:
        lgbm_cfg = LightGBMQuantileConfig(**{**asdict(lgbm_cfg), "max_horizon": horizon})
    config_dict = asdict(lgbm_cfg)

    payloads, future_dates_iso = _prepare_series_inputs(gold_df, horizon=horizon)

    started_ray = False
    if use_ray:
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
                _train_and_backtest_series_remote.remote(
                    tax_bucket=bucket,
                    transaction_type=ttype,
                    values=values,
                    dates_iso=dates_iso,
                    future_dates_iso=future_dates_iso,
                    n_folds=n_folds,
                    horizon=horizon,
                    min_train_size=min_train_size,
                    config_dict=config_dict,
                )
                for bucket, ttype, values, dates_iso in payloads
            ]
            series_outputs: list[dict[str, Any]] = ray.get(futures)
        finally:
            if started_ray:
                ray.shutdown()
        execution_engine = "ray"
    else:
        series_outputs = [
            _train_and_backtest_series(
                tax_bucket=bucket,
                transaction_type=ttype,
                values=values,
                dates_iso=dates_iso,
                future_dates_iso=future_dates_iso,
                n_folds=n_folds,
                horizon=horizon,
                min_train_size=min_train_size,
                config_dict=config_dict,
            )
            for bucket, ttype, values, dates_iso in payloads
        ]
        execution_engine = "local"

    all_true = [out["y_true"] for out in series_outputs if out["evaluated"]]
    if not all_true:
        raise ValueError(
            f"No series had enough history (need >= {min_train_size + horizon} observations)."
        )

    y_true = np.concatenate(all_true)
    y_p10 = np.concatenate([out["p10"] for out in series_outputs if out["evaluated"]])
    y_p50 = np.concatenate([out["p50"] for out in series_outputs if out["evaluated"]])
    y_p90 = np.concatenate([out["p90"] for out in series_outputs if out["evaluated"]])
    series_evaluated = sum(1 for out in series_outputs if out["evaluated"])

    lgbm_metrics = ModelBacktestMetrics(
        model_name="lightgbm_quantile",
        series_evaluated=series_evaluated,
        total_predictions=int(y_true.size),
        wape=round(wape(y_true, y_p50), 6),
        pinball_p10=round(pinball_loss(y_true, y_p10, 0.1), 6),
        pinball_p50=round(pinball_loss(y_true, y_p50, 0.5), 6),
        pinball_p90=round(pinball_loss(y_true, y_p90, 0.9), 6),
        mean_pinball_loss=round(mean_pinball_loss(y_true, y_p10, y_p50, y_p90), 6),
        coverage_80=round(interval_coverage(y_true, y_p10, y_p90), 6),
    )

    baseline_report = run_rolling_backtest(
        gold_df,
        model_names=["seasonal_naive", "ets"],
        n_folds=n_folds,
        horizon=horizon,
        min_train_size=min_train_size,
    )
    seasonal_naive_metrics = next(
        m for m in baseline_report.models if m.model_name == "seasonal_naive"
    )
    beats_wape = lgbm_metrics.wape < seasonal_naive_metrics.wape
    beats_pinball = lgbm_metrics.mean_pinball_loss < seasonal_naive_metrics.mean_pinball_loss

    leaf_forecasts = {
        (out["tax_bucket"], out["transaction_type"]): QuantileForecast(
            p10=out["future_p10"],
            p50=out["future_p50"],
            p90=out["future_p90"],
        )
        for out in series_outputs
    }
    reconciled = reconcile_bottom_up(leaf_forecasts, future_dates_iso)

    tracking_uri = cfg.resolved_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = _ensure_mlflow_experiment(cfg, tracking_uri)

    with mlflow.start_run(experiment_id=experiment_id, run_name="lightgbm-quantile-ray") as run:
        mlflow.set_tags(
            {
                "execution_engine": execution_engine,
                "iceberg.gold_table": GOLD_TAX_FEATURES_TABLE,
                "iceberg.gold_snapshot_id": str(gold_snapshot_id),
                "iceberg.warehouse_uri": cfg.resolved_warehouse_uri(),
                "reconciliation_method": reconciled.reconciliation_method,
            }
        )
        mlflow.log_params(
            {
                "model_name": "lightgbm_quantile",
                "n_folds": n_folds,
                "horizon": horizon,
                "min_train_size": min_train_size,
                **config_dict,
            }
        )
        mlflow.log_metrics(
            {
                "wape": lgbm_metrics.wape,
                "pinball_p10": lgbm_metrics.pinball_p10,
                "pinball_p50": lgbm_metrics.pinball_p50,
                "pinball_p90": lgbm_metrics.pinball_p90,
                "mean_pinball_loss": lgbm_metrics.mean_pinball_loss,
                "coverage_80": lgbm_metrics.coverage_80,
                "series_evaluated": float(lgbm_metrics.series_evaluated),
                "total_predictions": float(lgbm_metrics.total_predictions),
                "baseline_seasonal_naive_wape": seasonal_naive_metrics.wape,
                "baseline_seasonal_naive_mean_pinball_loss": (
                    seasonal_naive_metrics.mean_pinball_loss
                ),
                "wape_vs_seasonal_naive_delta": round(
                    lgbm_metrics.wape - seasonal_naive_metrics.wape, 6
                ),
                "pinball_vs_seasonal_naive_delta": round(
                    lgbm_metrics.mean_pinball_loss - seasonal_naive_metrics.mean_pinball_loss, 6
                ),
            }
        )

        mlflow_model_uri: str | None = None
        with tempfile.TemporaryDirectory() as tmp_dir:
            models_dir = Path(tmp_dir) / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            for out in series_outputs:
                for q_label, model_str in out["model_strings"].items():
                    fname = f"{out['tax_bucket']}__{out['transaction_type']}_{q_label}.txt"
                    (models_dir / fname).write_text(model_str, encoding="utf-8")
            if any(models_dir.iterdir()):
                mlflow.log_artifacts(str(models_dir), artifact_path="models")

            reconciled_path = Path(tmp_dir) / "reconciled_forecasts.json"
            reconciled_path.write_text(
                json.dumps(reconciled.model_dump(mode="json"), indent=2), encoding="utf-8"
            )
            log_model_params = inspect.signature(mlflow.pyfunc.log_model).parameters
            location_kwarg = (
                {"name": "forecaster"}
                if "name" in log_model_params
                else {"artifact_path": "forecaster"}
            )
            model_info = mlflow.pyfunc.log_model(
                python_model=FiscastQuantilePyFuncModel(),
                artifacts={
                    "boosters_dir": str(models_dir),
                    "reconciled_forecasts": str(reconciled_path),
                },
                **location_kwarg,
            )
            mlflow_model_uri = model_info.model_uri

        report = TrainingRunReport(
            mlflow_run_id=run.info.run_id,
            mlflow_experiment_name=cfg.mlflow_experiment_name,
            mlflow_tracking_uri=_redact_uri_credentials(tracking_uri),
            mlflow_model_uri=mlflow_model_uri,
            execution_engine=execution_engine,
            gold_snapshot_id=gold_snapshot_id,
            n_folds=n_folds,
            horizon=horizon,
            min_train_size=min_train_size,
            lgbm_metrics=lgbm_metrics,
            baseline_metrics=baseline_report.models,
            beats_seasonal_naive_wape=beats_wape,
            beats_seasonal_naive_pinball=beats_pinball,
            reconciled_forecasts=reconciled,
        )

        mlflow.log_dict(report.model_dump(mode="json"), "training_report.json")
        mlflow.log_dict(reconciled.model_dump(mode="json"), "reconciled_forecasts.json")

    return report
