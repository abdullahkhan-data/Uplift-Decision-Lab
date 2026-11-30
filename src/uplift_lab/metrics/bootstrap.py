"""Stratified bootstrap confidence intervals for any uplift metric."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm

from uplift_lab._types import ArrayLike, IntArray
from uplift_lab._validation import as_treatment_vector, check_random_state


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a two-sided confidence interval."""

    estimate: float
    lower: float
    upper: float
    level: float = 0.95
    method: str = "percentile-bootstrap"

    def to_dict(self) -> dict[str, float | str]:
        """JSON-friendly representation."""
        return asdict(self)

    def contains(self, value: float) -> bool:
        """Whether ``value`` lies inside the interval."""
        return self.lower <= value <= self.upper


def stratified_indices(strata: IntArray, rng: np.random.Generator) -> IntArray:
    """One bootstrap resample, drawing with replacement *within* each stratum.

    Keeping each arm's size fixed mirrors the design of a randomised test and avoids
    resamples with an empty arm.
    """
    parts = []
    for value in np.unique(strata):
        members = np.flatnonzero(strata == value)
        parts.append(rng.choice(members, size=len(members), replace=True))
    return np.concatenate(parts).astype(np.int64)


def bootstrap(
    statistic: Callable[[IntArray], float],
    strata: ArrayLike,
    *,
    n_boot: int = 200,
    level: float = 0.95,
    seed: int | np.random.Generator | None = 0,
) -> Estimate:
    """Percentile bootstrap interval for ``statistic(index)``.

    Args:
        statistic: Function of an index array into the data, returning a float. It is
            called once on ``arange(n)`` for the point estimate.
        strata: Stratum per sample (usually the treatment arm).
        n_boot: Number of resamples.
        level: Confidence level.
        seed: Random seed or generator.
    """
    result = bootstrap_many(
        lambda idx: {"value": statistic(idx)}, strata, n_boot=n_boot, level=level, seed=seed
    )
    return result["value"]


def bootstrap_many(
    statistics: Callable[[IntArray], Mapping[str, float]],
    strata: ArrayLike,
    *,
    n_boot: int = 200,
    level: float = 0.95,
    seed: int | np.random.Generator | None = 0,
) -> dict[str, Estimate]:
    """Like :func:`bootstrap` for several statistics computed on the same resamples."""
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    groups = as_treatment_vector(strata, name="strata")
    rng = check_random_state(seed)
    point = dict(statistics(np.arange(len(groups), dtype=np.int64)))
    draws = {key: np.empty(n_boot) for key in point}
    for b in range(n_boot):
        values = statistics(stratified_indices(groups, rng))
        for key in point:
            draws[key][b] = values[key]
    tail = (1.0 - level) / 2.0
    out: dict[str, Estimate] = {}
    for key, estimate in point.items():
        finite = draws[key][np.isfinite(draws[key])]
        if finite.size < 2:
            raise ValueError(f"bootstrap statistic {key!r} was not finite in enough resamples")
        lower, upper = np.quantile(finite, [tail, 1.0 - tail])
        out[key] = Estimate(float(estimate), float(lower), float(upper), level)
    return out


def normal_interval(estimate: float, se: float, level: float = 0.95) -> Estimate:
    """Wald interval ``estimate +/- z * se``."""
    z = float(norm.ppf(0.5 + level / 2.0))
    return Estimate(estimate, estimate - z * se, estimate + z * se, level, "normal")
