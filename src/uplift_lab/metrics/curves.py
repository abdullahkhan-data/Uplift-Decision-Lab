"""Uplift and Qini curves, AUUC, the Qini coefficient and uplift@k.

All functions here evaluate *one* treatment against control: ``treatment`` must be
binary (``1`` treated, ``0`` control). For a multi-treatment experiment, restrict
the data to arms ``{0, k}`` first (see :func:`uplift_lab.metrics.evaluate_uplift`).

Notation for the customers ranked by descending score, cut at the top ``n``:
``n_t``/``n_c`` treated and control counts, ``R_t``/``R_c`` summed outcomes.

* Uplift curve: ``U(n) = (R_t / n_t - R_c / n_c) * n`` - the incremental outcome
  if the top ``n`` customers were treated (Rzepakowski & Jaroszewicz, 2012).
* Qini curve: ``Q(n) = R_t - R_c * n_t / n_c`` (Radcliffe, 2007).

Customers with tied scores cannot be separated by the model, so curves are only
evaluated at the end of each tie group. Areas are computed with the x-axis scaled to
the fraction targeted, ``[0, 1]``, and the y-axis divided by the population size, so
they are in outcome units per customer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from uplift_lab._types import ArrayLike, FloatArray, IntArray
from uplift_lab._validation import as_float_vector, check_consistent_length, check_uplift_inputs


@dataclass(frozen=True)
class Curve:
    """A gain curve evaluated at tie-group boundaries.

    Attributes:
        n_targeted: Number of customers targeted at each point, starting at 0.
        value: Curve value (total incremental outcome) at each point, starting at 0.
    """

    n_targeted: IntArray
    value: FloatArray

    @property
    def n_total(self) -> int:
        """Population size."""
        return int(self.n_targeted[-1])

    @property
    def fraction(self) -> FloatArray:
        """Fraction of the population targeted at each point."""
        return np.asarray(self.n_targeted / max(self.n_total, 1), dtype=np.float64)

    def area(self) -> float:
        """Area under the curve, x in ``[0, 1]``, y per customer."""
        return trapezoid(self.value / max(self.n_total, 1), self.fraction)

    def random_area(self) -> float:
        """Area under the straight line from the origin to the curve's end point."""
        return float(self.value[-1]) / max(self.n_total, 1) / 2.0

    def area_above_random(self) -> float:
        """Area between the curve and the random-targeting diagonal."""
        return self.area() - self.random_area()

    def interpolate(self, fractions: ArrayLike) -> FloatArray:
        """Linearly interpolate the curve at the given fractions of the population."""
        return np.asarray(
            np.interp(np.asarray(fractions, dtype=np.float64), self.fraction, self.value),
            dtype=np.float64,
        )


def trapezoid(y: FloatArray, x: FloatArray) -> float:
    """Trapezoidal rule (kept local for NumPy 1.x/2.x portability)."""
    if len(x) < 2:
        return 0.0
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def _binary_inputs(
    y: ArrayLike, treatment: ArrayLike, score: ArrayLike
) -> tuple[FloatArray, IntArray, FloatArray]:
    y_arr, t_arr = check_uplift_inputs(y, treatment)
    s_arr = as_float_vector(score, name="score")
    check_consistent_length(y_arr, t_arr, s_arr)
    if t_arr.max() > 1:
        raise ValueError("treatment must be binary (0 = control, 1 = treated) for curves")
    if not np.any(t_arr == 1):
        raise ValueError("treatment must contain treated samples (label 1)")
    return y_arr, t_arr, s_arr


def _cumulative(
    y: FloatArray, t: IntArray, score: FloatArray
) -> tuple[IntArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    order = np.argsort(-score, kind="stable")
    y_s, t_s, s_s = y[order], t[order].astype(np.float64), score[order]
    ends = np.r_[np.flatnonzero(np.diff(s_s) != 0), len(s_s) - 1]
    n = (ends + 1).astype(np.int64)
    n_t = np.cumsum(t_s)[ends]
    n_c = np.cumsum(1.0 - t_s)[ends]
    r_t = np.cumsum(y_s * t_s)[ends]
    r_c = np.cumsum(y_s * (1.0 - t_s))[ends]
    return n, n_t, n_c, r_t, r_c


def _safe_div(a: FloatArray, b: FloatArray) -> FloatArray:
    out = np.zeros_like(a, dtype=np.float64)
    np.divide(a, b, out=out, where=b != 0)
    return out


def uplift_curve(y: ArrayLike, treatment: ArrayLike, score: ArrayLike) -> Curve:
    """Uplift (cumulative incremental gain) curve."""
    y_arr, t_arr, s_arr = _binary_inputs(y, treatment, score)
    n, n_t, n_c, r_t, r_c = _cumulative(y_arr, t_arr, s_arr)
    value = (_safe_div(r_t, n_t) - _safe_div(r_c, n_c)) * n
    return Curve(np.r_[0, n].astype(np.int64), np.r_[0.0, value])


def qini_curve(y: ArrayLike, treatment: ArrayLike, score: ArrayLike) -> Curve:
    """Qini curve (Radcliffe, 2007)."""
    y_arr, t_arr, s_arr = _binary_inputs(y, treatment, score)
    n, n_t, n_c, r_t, r_c = _cumulative(y_arr, t_arr, s_arr)
    value = r_t - r_c * _safe_div(n_t, n_c)
    return Curve(np.r_[0, n].astype(np.int64), np.r_[0.0, value])


def _oracle_score(y: FloatArray, t: IntArray) -> FloatArray:
    # Ex-post best ranking: treated high outcomes first, control high outcomes last.
    return np.asarray(y * t - y * (1 - t), dtype=np.float64)


def perfect_uplift_curve(y: ArrayLike, treatment: ArrayLike) -> Curve:
    """Uplift curve of the ex-post oracle ranking (the normalising upper reference)."""
    y_arr, t_arr = check_uplift_inputs(y, treatment)
    return uplift_curve(y_arr, t_arr, _oracle_score(y_arr, t_arr))


def perfect_qini_curve(y: ArrayLike, treatment: ArrayLike) -> Curve:
    """Qini curve of the ex-post oracle ranking."""
    y_arr, t_arr = check_uplift_inputs(y, treatment)
    return qini_curve(y_arr, t_arr, _oracle_score(y_arr, t_arr))


def qini_auc(y: ArrayLike, treatment: ArrayLike, score: ArrayLike) -> float:
    """Area between the Qini curve and the random diagonal, per customer."""
    return qini_curve(y, treatment, score).area_above_random()


def _normalised(model: Curve, perfect: Curve) -> float:
    denom = perfect.area_above_random()
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return 0.0
    return model.area_above_random() / denom


def qini_coefficient(y: ArrayLike, treatment: ArrayLike, score: ArrayLike) -> float:
    """Qini coefficient: Qini area above random, divided by the oracle's.

    ``1`` matches the ex-post oracle ranking, ``0`` is random targeting and negative
    values are worse than random.
    """
    return _normalised(qini_curve(y, treatment, score), perfect_qini_curve(y, treatment))


def auuc(y: ArrayLike, treatment: ArrayLike, score: ArrayLike) -> float:
    """Normalised area under the uplift curve (AUUC), on the same scale as the Qini coefficient."""
    return _normalised(uplift_curve(y, treatment, score), perfect_uplift_curve(y, treatment))


def top_k_size(n: int, k: float) -> int:
    """Number of customers in the top fraction ``k``: ``ceil(k * n)``, at least 1."""
    if not 0.0 < k <= 1.0:
        raise ValueError(f"k must be in (0, 1], got {k}")
    return max(1, math.ceil(k * n - 1e-9))


def uplift_at_k(y: ArrayLike, treatment: ArrayLike, score: ArrayLike, k: float = 0.3) -> float:
    """Observed uplift (treated mean minus control mean) among the top ``k`` by score.

    The top group is the first ``ceil(k * n)`` customers of the whole population in
    descending score order (stable for ties).

    Raises:
        ValueError: if the top group has no treated or no control customers.
    """
    y_arr, t_arr, s_arr = _binary_inputs(y, treatment, score)
    top = np.argsort(-s_arr, kind="stable")[: top_k_size(len(y_arr), k)]
    y_top, t_top = y_arr[top], t_arr[top]
    if not np.any(t_top == 1) or not np.any(t_top == 0):
        raise ValueError("top-k group must contain both treated and control customers")
    return float(y_top[t_top == 1].mean() - y_top[t_top == 0].mean())
