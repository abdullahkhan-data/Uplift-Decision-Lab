"""Design of the follow-up experiment: power, sample size and holdout sizing.

All formulas use the two-sided normal approximation (no continuity correction).
For two proportions with allocation ratio ``r = n_t / n_c``:

    n_c = [z_a sqrt(pbar qbar (1 + 1/r)) + z_b sqrt(p_c q_c + p_t q_t / r)]^2 / delta^2

with ``pbar = (p_c + r p_t) / (1 + r)`` (Fleiss, Levin & Paik, 2003). For a
difference in means with common standard deviation ``sigma``:

    n_c = (z_a + z_b)^2 sigma^2 (1 + 1/r) / delta^2.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from scipy.stats import norm


def _z(alpha: float, power: float) -> tuple[float, float]:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not 0.0 < power < 1.0:
        raise ValueError("power must be in (0, 1)")
    return float(norm.ppf(1.0 - alpha / 2.0)), float(norm.ppf(power))


@dataclass(frozen=True)
class SampleSize:
    """Required sample sizes per group."""

    n_treatment: int
    n_control: int

    @property
    def total(self) -> int:
        """Total sample size."""
        return self.n_treatment + self.n_control

    def to_dict(self) -> dict[str, int]:
        """JSON-friendly representation."""
        return {**asdict(self), "total": self.total}


def sample_size_proportions(
    p_control: float,
    p_treatment: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> SampleSize:
    """Sample size to detect ``p_treatment`` vs ``p_control`` (two-sided test)."""
    for p in (p_control, p_treatment):
        if not 0.0 < p < 1.0:
            raise ValueError("proportions must be in (0, 1)")
    if p_control == p_treatment:
        raise ValueError("the two proportions must differ")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    z_a, z_b = _z(alpha, power)
    pbar = (p_control + ratio * p_treatment) / (1.0 + ratio)
    num = z_a * math.sqrt(pbar * (1 - pbar) * (1 + 1 / ratio)) + z_b * math.sqrt(
        p_control * (1 - p_control) + p_treatment * (1 - p_treatment) / ratio
    )
    n_c = math.ceil(num**2 / (p_treatment - p_control) ** 2)
    return SampleSize(n_treatment=math.ceil(ratio * n_c), n_control=n_c)


def sample_size_means(
    delta: float, sd: float, *, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0
) -> SampleSize:
    """Sample size to detect a difference in means ``delta`` with standard deviation ``sd``."""
    if delta == 0 or sd <= 0 or ratio <= 0:
        raise ValueError("delta must be non-zero and sd, ratio positive")
    z_a, z_b = _z(alpha, power)
    n_c = math.ceil((z_a + z_b) ** 2 * sd**2 * (1 + 1 / ratio) / delta**2)
    return SampleSize(n_treatment=math.ceil(ratio * n_c), n_control=n_c)


def power_means(
    delta: float, sd: float, n_treatment: int, n_control: int, *, alpha: float = 0.05
) -> float:
    """Power of a two-sided z-test for a difference in means."""
    if sd <= 0 or n_treatment < 1 or n_control < 1:
        raise ValueError("sd and group sizes must be positive")
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    se = sd * math.sqrt(1 / n_treatment + 1 / n_control)
    shift = abs(delta) / se
    return float(norm.cdf(shift - z_a) + norm.cdf(-shift - z_a))


def minimum_detectable_effect(
    sd: float, n_treatment: int, n_control: int, *, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest difference in means detectable with the given power."""
    if sd <= 0 or n_treatment < 1 or n_control < 1:
        raise ValueError("sd and group sizes must be positive")
    z_a, z_b = _z(alpha, power)
    return (z_a + z_b) * sd * math.sqrt(1 / n_treatment + 1 / n_control)


@dataclass(frozen=True)
class HoldoutDesign:
    """Measurement plan for a targeted roll-out with a holdout."""

    n_targeted: int
    holdout_fraction: float
    n_treated: int
    n_holdout: int
    minimum_detectable_effect: float
    expected_effect: float
    power_at_expected_effect: float

    def to_dict(self) -> dict[str, float | int]:
        """JSON-friendly representation."""
        return asdict(self)


def design_holdout(
    n_targeted: int,
    expected_effect: float,
    sd: float,
    *,
    holdout_fraction: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    min_fraction: float = 0.05,
    max_fraction: float = 0.5,
) -> HoldoutDesign:
    """Size the holdout for measuring a targeted campaign's per-customer effect.

    If ``holdout_fraction`` is ``None`` the smallest fraction (in steps of 0.5
    percentage points, from ``min_fraction`` up to ``max_fraction``) that reaches
    ``power`` at ``expected_effect`` is chosen; if none does, ``max_fraction`` is
    used. The floor keeps a meaningful control group for ongoing measurement even
    when the expected effect is large.
    """
    if n_targeted < 4:
        raise ValueError("n_targeted must be at least 4")
    if holdout_fraction is None:
        chosen = max_fraction
        for step in range(max(1, round(min_fraction * 200)), int(max_fraction * 200) + 1):
            h = step / 200
            n_h = max(1, round(n_targeted * h))
            if power_means(expected_effect, sd, n_targeted - n_h, n_h, alpha=alpha) >= power:
                chosen = h
                break
        holdout_fraction = chosen
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in (0, 1)")
    n_hold = max(1, round(n_targeted * holdout_fraction))
    n_treat = n_targeted - n_hold
    return HoldoutDesign(
        n_targeted=n_targeted,
        holdout_fraction=holdout_fraction,
        n_treated=n_treat,
        n_holdout=n_hold,
        minimum_detectable_effect=minimum_detectable_effect(
            sd, n_treat, n_hold, alpha=alpha, power=power
        ),
        expected_effect=expected_effect,
        power_at_expected_effect=power_means(expected_effect, sd, n_treat, n_hold, alpha=alpha),
    )
