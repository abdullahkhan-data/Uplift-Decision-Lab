"""Input validation helpers shared by estimators, metrics and the decision layer.

Treatment encoding convention used throughout the package:

* ``0`` is the control arm.
* ``1..K`` are the active treatments.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from uplift_lab._types import ArrayLike, FloatArray, IntArray


def as_float_matrix(X: ArrayLike, *, name: str = "X") -> FloatArray:
    """Return ``X`` as a 2-D float64 array, rejecting NaN and infinities."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one row")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def as_float_vector(y: ArrayLike, *, name: str = "y") -> FloatArray:
    """Return ``y`` as a finite 1-D float64 array."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def as_treatment_vector(treatment: ArrayLike, *, name: str = "treatment") -> IntArray:
    """Return ``treatment`` as a 1-D int64 array of non-negative arm indices."""
    raw = np.asarray(treatment)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {raw.shape}")
    if raw.dtype == np.bool_:
        return raw.astype(np.int64)
    if not np.issubdtype(raw.dtype, np.number):
        raise TypeError(f"{name} must be numeric (0 = control, 1..K = treatments)")
    as_int = raw.astype(np.int64)
    if not np.array_equal(as_int, raw):
        raise ValueError(f"{name} must contain integer arm indices")
    if as_int.size and as_int.min() < 0:
        raise ValueError(f"{name} must be non-negative (0 = control)")
    return as_int


def check_consistent_length(*arrays: Any) -> int:
    """Raise if the arrays do not share the same first dimension; return it."""
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"inconsistent numbers of samples: {sorted(lengths)}")
    return lengths.pop()


def check_uplift_inputs(
    y: ArrayLike, treatment: ArrayLike, *, require_control: bool = True
) -> tuple[FloatArray, IntArray]:
    """Validate an outcome vector and a treatment vector together."""
    y_arr = as_float_vector(y)
    t_arr = as_treatment_vector(treatment)
    check_consistent_length(y_arr, t_arr)
    if require_control and not np.any(t_arr == 0):
        raise ValueError("treatment must contain control samples (label 0)")
    return y_arr, t_arr


def check_fraction(value: float, *, name: str, inclusive_low: bool = False) -> float:
    """Validate a number in (0, 1] (or [0, 1] when ``inclusive_low``)."""
    ok = (0.0 <= value <= 1.0) if inclusive_low else (0.0 < value <= 1.0)
    if not ok:
        bounds = "[0, 1]" if inclusive_low else "(0, 1]"
        raise ValueError(f"{name} must be in {bounds}, got {value}")
    return float(value)


def check_random_state(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Turn ``seed`` into a :class:`numpy.random.Generator`."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)
