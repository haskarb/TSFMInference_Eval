"""Vectorized forecast accuracy metrics (MASE, sMAPE).

These support the optional accuracy sanity check that confirms an inference
setup is faithful before the efficiency comparison is trusted. Definitions
follow the M4 competition conventions.
"""

from __future__ import annotations

import numpy as np


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the symmetric mean absolute percentage error (as a percentage).

    Args:
        y_true: Ground-truth values of shape ``(..., horizon)``.
        y_pred: Forecast values broadcastable to ``y_true``.

    Returns:
        sMAPE across all elements, in percent (0-200).

    Raises:
        ValueError: If shapes are incompatible or inputs are empty.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.size == 0:
        raise ValueError("y_true must be non-empty.")
    if truth.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {truth.shape} vs {pred.shape}.")

    denom = np.abs(truth) + np.abs(pred)
    # Where both are zero the error is zero; compute only where denom > 0 to
    # avoid a 0/0 division warning.
    ratio = np.zeros_like(denom)
    np.divide(np.abs(pred - truth), denom, out=ratio, where=denom != 0)
    return float(200.0 * ratio.mean())


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 1,
) -> float:
    """Compute the mean absolute scaled error.

    The forecast error is scaled by the in-sample mean absolute error of a naive
    seasonal forecast, making the metric scale-independent and comparable across
    series.

    Args:
        y_true: Ground-truth values of shape ``(horizon,)``.
        y_pred: Forecast values of shape ``(horizon,)``.
        y_train: In-sample history of shape ``(train_length,)`` used to compute
            the naive-forecast scale.
        seasonality: Seasonal period of the naive forecast (1 = naive).

    Returns:
        The MASE value.

    Raises:
        ValueError: If shapes are incompatible or the scale is undefined.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    train = np.asarray(y_train, dtype=np.float64)
    if truth.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {truth.shape} vs {pred.shape}.")
    if train.shape[0] <= seasonality:
        raise ValueError(
            f"y_train length ({train.shape[0]}) must exceed seasonality "
            f"({seasonality})."
        )

    naive_errors = np.abs(train[seasonality:] - train[:-seasonality])
    scale = float(naive_errors.mean())
    if scale == 0:
        raise ValueError("Naive-forecast scale is zero; MASE is undefined.")

    return float(np.abs(pred - truth).mean() / scale)
