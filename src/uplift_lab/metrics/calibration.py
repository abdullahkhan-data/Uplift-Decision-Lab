"""Calibration of predicted uplift against observed uplift, by score bin."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from uplift_lab._types import ArrayLike
from uplift_lab._validation import as_float_vector, check_consistent_length, check_uplift_inputs


@dataclass(frozen=True)
class CalibrationBin:
    """Predicted versus observed uplift in one score bin (bin 1 = highest scores)."""

    bin: int
    n: int
    n_treated: int
    n_control: int
    mean_predicted: float
    observed_uplift: float
    std_error: float
    lower: float
    upper: float

    def to_dict(self) -> dict[str, float | int]:
        """JSON-friendly representation."""
        return asdict(self)


def calibration_by_bin(
    y: ArrayLike,
    treatment: ArrayLike,
    predicted: ArrayLike,
    *,
    n_bins: int = 10,
    z: float = 1.959964,
) -> list[CalibrationBin]:
    """Group customers into equal-size bins by predicted uplift and compare.

    Observed uplift in a bin is the difference in mean outcome between treated and
    control customers in it, with a Welch standard error
    ``sqrt(s_t^2 / n_t + s_c^2 / n_c)``. In a randomised test this is an unbiased
    estimate of the bin's average effect, so a well-calibrated model has bins close to
    the diagonal ``observed = predicted``.
    """
    y_arr, t_arr = check_uplift_inputs(y, treatment)
    p_arr = as_float_vector(predicted, name="predicted")
    check_consistent_length(y_arr, t_arr, p_arr)
    if t_arr.max() > 1:
        raise ValueError("treatment must be binary for calibration")
    if not 1 <= n_bins <= len(y_arr):
        raise ValueError("n_bins must be between 1 and the number of samples")
    order = np.argsort(-p_arr, kind="stable")
    out: list[CalibrationBin] = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        yt = y_arr[idx][t_arr[idx] == 1]
        yc = y_arr[idx][t_arr[idx] == 0]
        if len(yt) == 0 or len(yc) == 0:
            observed, se = float("nan"), float("nan")
        else:
            observed = float(yt.mean() - yc.mean())
            var_t = float(yt.var(ddof=1)) if len(yt) > 1 else 0.0
            var_c = float(yc.var(ddof=1)) if len(yc) > 1 else 0.0
            se = float(np.sqrt(var_t / len(yt) + var_c / len(yc)))
        out.append(
            CalibrationBin(
                bin=i,
                n=len(idx),
                n_treated=len(yt),
                n_control=len(yc),
                mean_predicted=float(p_arr[idx].mean()),
                observed_uplift=observed,
                std_error=se,
                lower=observed - z * se,
                upper=observed + z * se,
            )
        )
    return out


def calibration_slope(bins: list[CalibrationBin]) -> float:
    """Inverse-variance weighted slope of observed on predicted uplift across bins.

    ``1`` means predicted differences between bins are realised one-for-one; values
    below ``1`` mean the model over-spreads its predictions.
    """
    pred = np.array([b.mean_predicted for b in bins])
    obs = np.array([b.observed_uplift for b in bins])
    se = np.array([b.std_error for b in bins])
    ok = np.isfinite(obs) & np.isfinite(se) & (se > 0)
    if ok.sum() < 2 or np.ptp(pred[ok]) == 0:
        return float("nan")
    w = 1.0 / se[ok] ** 2
    xm = np.average(pred[ok], weights=w)
    ym = np.average(obs[ok], weights=w)
    return float(np.sum(w * (pred[ok] - xm) * (obs[ok] - ym)) / np.sum(w * (pred[ok] - xm) ** 2))
