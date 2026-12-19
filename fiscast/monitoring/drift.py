from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

DriftSeverity = Literal["stable", "warning", "critical", "insufficient_data"]


class SeriesDriftResult(BaseModel):
    tax_bucket: str
    transaction_type: str
    reference_count: int
    current_count: int
    psi: float | None
    reference_mean: float | None
    current_mean: float | None
    mean_shift_pct: float | None
    severity: DriftSeverity


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    smoothing: float = 1.5,
) -> float:
    """Compute Population Stability Index (PSI) with adaptive binning and Laplace smoothing."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size < 2 or cur.size < 1:
        return 0.0

    uniq_ref = np.unique(ref)
    if uniq_ref.size < 2:
        # Constant reference distribution: check if current diverged from that constant.
        return 0.0 if np.allclose(cur, ref[0]) else 1.0

    # Require >=5 expected samples per bin to avoid empty-bin blowup on small windows.
    effective_bins = max(2, min(n_bins, max(2, cur.size // 5), max(2, ref.size // 5)))
    quantiles = np.linspace(0.0, 1.0, effective_bins + 1)
    inner = np.unique(np.quantile(ref, quantiles[1:-1]))
    # Exclude boundary ties so np.histogram never collapses a non-constant reference into 1 bin.
    interior = inner[(inner > uniq_ref[0]) & (inner < uniq_ref[-1])]
    if interior.size == 0:
        margin = max(3.0 * float(np.std(ref)), 0.1 * abs(float(np.median(ref))), 1e-6)
        mid = (
            0.5 * (uniq_ref[0] + uniq_ref[1])
            if np.all(inner <= uniq_ref[0])
            else 0.5 * (uniq_ref[-2] + uniq_ref[-1])
        )
        # Use 3-sigma tail bins so small new highs don't misfire while major shifts still trigger.
        edges = np.array([-np.inf, uniq_ref[0] - margin, mid, uniq_ref[-1] + margin, np.inf])
    else:
        edges = np.concatenate(([-np.inf], interior, [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    active = (ref_counts > 0) | (cur_counts > 0)
    ref_counts = ref_counts[active]
    cur_counts = cur_counts[active]

    alpha = max(float(smoothing), 1e-6)
    ref_pct = (ref_counts.astype(float) + alpha) / (ref.size + alpha * ref_counts.size)
    cur_pct = (cur_counts.astype(float) + alpha) / (cur.size + alpha * cur_counts.size)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, round(psi, 6))


def _classify_psi(psi: float, warning_threshold: float, critical_threshold: float) -> DriftSeverity:
    if psi >= critical_threshold:
        return "critical"
    if psi >= warning_threshold:
        return "warning"
    return "stable"


def compute_series_drift(
    gold_df: pd.DataFrame,
    *,
    reference_window: int = 40,
    current_window: int = 10,
    warning_psi: float = 0.10,
    critical_psi: float = 0.25,
) -> list[SeriesDriftResult]:
    """Compare recent observations against the trailing reference window per tax category."""
    if gold_df.empty:
        return []

    df = gold_df.copy()
    df["record_date"] = pd.to_datetime(df["record_date"])
    df = df.sort_values(["tax_bucket", "transaction_type", "record_date"])

    results: list[SeriesDriftResult] = []
    for (bucket, tx_type), grp in df.groupby(["tax_bucket", "transaction_type"], sort=True):
        vals = grp["amount_usd_millions"].astype(float).to_numpy()
        if vals.size < current_window + 5:
            results.append(
                SeriesDriftResult(
                    tax_bucket=str(bucket),
                    transaction_type=str(tx_type),
                    reference_count=max(0, vals.size - current_window),
                    current_count=min(vals.size, current_window),
                    psi=None,
                    reference_mean=None,
                    current_mean=None,
                    mean_shift_pct=None,
                    severity="insufficient_data",
                )
            )
            continue

        cur = vals[-current_window:]
        ref_start = max(0, vals.size - current_window - reference_window)
        ref = vals[ref_start : vals.size - current_window]

        psi_val = compute_psi(ref, cur)
        ref_mean = float(np.mean(ref))
        cur_mean = float(np.mean(cur))
        shift_pct = (
            round((cur_mean - ref_mean) / abs(ref_mean), 6) if abs(ref_mean) > 1e-6 else 0.0
        )

        results.append(
            SeriesDriftResult(
                tax_bucket=str(bucket),
                transaction_type=str(tx_type),
                reference_count=int(ref.size),
                current_count=int(cur.size),
                psi=psi_val,
                reference_mean=round(ref_mean, 4),
                current_mean=round(cur_mean, 4),
                mean_shift_pct=shift_pct,
                severity=_classify_psi(psi_val, warning_psi, critical_psi),
            )
        )

    return results
