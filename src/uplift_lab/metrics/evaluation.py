"""One-call evaluation of a multi-treatment uplift model on held-out data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from uplift_lab._types import ArrayLike, FloatArray, IntArray
from uplift_lab._validation import as_float_matrix, check_consistent_length, check_uplift_inputs
from uplift_lab.metrics.bootstrap import Estimate, bootstrap_many
from uplift_lab.metrics.calibration import CalibrationBin, calibration_by_bin, calibration_slope
from uplift_lab.metrics.curves import (
    auuc,
    perfect_qini_curve,
    qini_auc,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
    uplift_curve,
)

CURVE_GRID = np.linspace(0.0, 1.0, 101)


@dataclass(frozen=True)
class ArmEvaluation:
    """Held-out evaluation of one treatment versus control."""

    arm: int
    arm_name: str
    n_treated: int
    n_control: int
    ate: Estimate
    qini_coefficient: Estimate
    auuc: Estimate
    qini_auc: Estimate
    uplift_at_k: Estimate
    k: float
    calibration: list[CalibrationBin]
    calibration_slope: float
    curves: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return {
            "arm": self.arm,
            "arm_name": self.arm_name,
            "n_treated": self.n_treated,
            "n_control": self.n_control,
            "ate": self.ate.to_dict(),
            "qini_coefficient": self.qini_coefficient.to_dict(),
            "auuc": self.auuc.to_dict(),
            "qini_auc": self.qini_auc.to_dict(),
            "uplift_at_k": self.uplift_at_k.to_dict(),
            "k": self.k,
            "calibration": [b.to_dict() for b in self.calibration],
            "calibration_slope": self.calibration_slope,
            "curves": self.curves,
        }


def evaluate_arm(
    y: FloatArray,
    w: IntArray,
    score: FloatArray,
    *,
    arm: int = 1,
    arm_name: str = "treatment",
    k: float = 0.3,
    n_bins: int = 10,
    n_boot: int = 200,
    seed: int | None = 0,
) -> ArmEvaluation:
    """Evaluate the ranking ``score`` for a single binary treatment ``w``."""

    def stats(idx: IntArray) -> dict[str, float]:
        yy, ww, ss = y[idx], w[idx], score[idx]
        try:
            at_k = uplift_at_k(yy, ww, ss, k)
        except ValueError:
            at_k = float("nan")
        return {
            "ate": float(yy[ww == 1].mean() - yy[ww == 0].mean()),
            "qini_coefficient": qini_coefficient(yy, ww, ss),
            "auuc": auuc(yy, ww, ss),
            "qini_auc": qini_auc(yy, ww, ss),
            "uplift_at_k": at_k,
        }

    est = bootstrap_many(stats, w, n_boot=n_boot, seed=seed)
    bins = calibration_by_bin(y, w, score, n_bins=n_bins)
    q = qini_curve(y, w, score)
    u = uplift_curve(y, w, score)
    perfect = perfect_qini_curve(y, w)
    n = len(y)
    curves = {
        "fraction": [round(float(x), 4) for x in CURVE_GRID],
        "qini": [float(v) / n for v in q.interpolate(CURVE_GRID)],
        "uplift": [float(v) / n for v in u.interpolate(CURVE_GRID)],
        "qini_perfect": [float(v) / n for v in perfect.interpolate(CURVE_GRID)],
    }
    return ArmEvaluation(
        arm=arm,
        arm_name=arm_name,
        n_treated=int((w == 1).sum()),
        n_control=int((w == 0).sum()),
        ate=est["ate"],
        qini_coefficient=est["qini_coefficient"],
        auuc=est["auuc"],
        qini_auc=est["qini_auc"],
        uplift_at_k=est["uplift_at_k"],
        k=k,
        calibration=bins,
        calibration_slope=calibration_slope(bins),
        curves=curves,
    )


def evaluate_uplift(
    y: ArrayLike,
    treatment: ArrayLike,
    predictions: ArrayLike,
    *,
    arm_names: tuple[str, ...] | None = None,
    k: float = 0.3,
    n_bins: int = 10,
    n_boot: int = 200,
    seed: int | None = 0,
) -> list[ArmEvaluation]:
    """Evaluate ``(n, K)`` uplift predictions arm by arm on held-out data.

    For each treatment ``k`` the data are restricted to arms ``{0, k}`` and the
    model's column ``k - 1`` is used as the ranking score.
    """
    y_arr, t_arr = check_uplift_inputs(y, treatment)
    pred = as_float_matrix(predictions, name="predictions")
    check_consistent_length(y_arr, t_arr, pred)
    n_treatments = pred.shape[1]
    names = arm_names or tuple(["control"] + [f"treatment_{j}" for j in range(1, n_treatments + 1)])
    out = []
    for arm in range(1, n_treatments + 1):
        pair = (t_arr == 0) | (t_arr == arm)
        out.append(
            evaluate_arm(
                y_arr[pair],
                (t_arr[pair] == arm).astype(np.int64),
                pred[pair, arm - 1],
                arm=arm,
                arm_name=names[arm],
                k=k,
                n_bins=n_bins,
                n_boot=n_boot,
                seed=None if seed is None else seed + arm,
            )
        )
    return out
