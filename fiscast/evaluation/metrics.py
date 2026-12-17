from __future__ import annotations

import numpy as np


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute mean pinball (quantile) loss for a single quantile q in (0, 1)."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape")
    diff = yt - yp
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def mean_pinball_loss(
    y_true: np.ndarray,
    y_p10: np.ndarray,
    y_p50: np.ndarray,
    y_p90: np.ndarray,
) -> float:
    """Average pinball loss across P10, P50, and P90 (discrete CRPS proxy)."""
    return float(
        np.mean(
            [
                pinball_loss(y_true, y_p10, 0.1),
                pinball_loss(y_true, y_p50, 0.5),
                pinball_loss(y_true, y_p90, 0.9),
            ]
        )
    )


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape")
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return 0.0 if float(np.sum(np.abs(yp))) == 0.0 else float("inf")
    return float(np.sum(np.abs(yt - yp)) / denom)


def interval_coverage(y_true: np.ndarray, y_low: np.ndarray, y_high: np.ndarray) -> float:
    """Fraction of actuals falling inside [y_low, y_high] (nominal 0.80 for P10–P90)."""
    yt = np.asarray(y_true, dtype=float)
    yl = np.asarray(y_low, dtype=float)
    yh = np.asarray(y_high, dtype=float)
    if yt.size == 0 or yt.shape != yl.shape or yt.shape != yh.shape:
        raise ValueError("y_true, y_low, and y_high must be non-empty arrays of identical shape")
    return float(np.mean((yt >= yl) & (yt <= yh)))
