"""Off-policy value estimation for any targeting policy (IPW and doubly robust).

A *policy* assigns each customer an arm: ``pi(x) in {0, ..., K}`` (``0`` means "do
not contact"). Its value is the expected outcome per customer if the policy were
rolled out, ``V(pi) = E[Y(pi(X))]``. With logged experimental data we estimate it as

* IPW: ``mean( 1[T = pi(X)] * Y / e_pi(X) )`` (Horvitz-Thompson);
* DR: ``mean( Gamma[i, pi(x_i)] )`` with AIPW scores ``Gamma`` from cross-fitted
  outcome models (Dudík et al., 2011; Athey & Wager, 2021).

Both are unbiased when the propensities are known (as in an RCT); DR has lower
variance. Standard errors come from the per-customer score variance, and the
*gain* of one policy over another uses paired score differences so the shared noise
cancels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from uplift_lab._types import ArrayLike, FloatArray, IntArray
from uplift_lab._validation import as_treatment_vector, check_consistent_length, check_uplift_inputs
from uplift_lab.metrics.bootstrap import Estimate, normal_interval
from uplift_lab.models.nuisance import aipw_scores

PolicyMethod = Literal["ipw", "dr"]


@dataclass(frozen=True)
class PolicyScores:
    """Per-customer value scores of a policy (their mean is the policy value)."""

    scores: FloatArray
    method: PolicyMethod

    def value(self, level: float = 0.95) -> Estimate:
        """Policy value with a normal-approximation interval."""
        n = len(self.scores)
        se = float(self.scores.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        return normal_interval(float(self.scores.mean()), se, level)


def policy_scores(
    y: ArrayLike,
    treatment: ArrayLike,
    policy: ArrayLike,
    propensity: ArrayLike,
    *,
    mu: ArrayLike | None = None,
    method: PolicyMethod = "dr",
) -> PolicyScores:
    """Per-customer scores whose mean estimates the value of ``policy``.

    Args:
        y: Observed outcomes.
        treatment: Logged arm per customer.
        policy: Arm the evaluated policy assigns to each customer.
        propensity: Logging probabilities ``P(T = a | x)``, shape ``(n, K + 1)``.
        mu: Out-of-fold outcome predictions per arm, shape ``(n, K + 1)``; required
            for ``method="dr"``.
        method: ``"ipw"`` or ``"dr"``.
    """
    y_arr, t_arr = check_uplift_inputs(y, treatment, require_control=False)
    pi = as_treatment_vector(policy, name="policy")
    e = np.asarray(propensity, dtype=np.float64)
    check_consistent_length(y_arr, t_arr, pi, e)
    if e.ndim != 2 or pi.max() >= e.shape[1] or t_arr.max() >= e.shape[1]:
        raise ValueError("propensity must have one column per arm, covering policy and logs")
    if np.any(e <= 0):
        raise ValueError("propensities must be strictly positive (overlap)")
    rows = np.arange(len(y_arr))
    if method == "ipw":
        scores = (t_arr == pi) * y_arr / e[rows, pi]
    elif method == "dr":
        if mu is None:
            raise ValueError("the DR estimator needs outcome predictions `mu`")
        mu_arr = np.asarray(mu, dtype=np.float64)
        if mu_arr.shape != e.shape:
            raise ValueError("mu must have the same shape as propensity")
        scores = aipw_scores(y_arr, t_arr, mu_arr, e)[rows, pi]
    else:
        raise ValueError(f"unknown method {method!r}")
    return PolicyScores(np.asarray(scores, dtype=np.float64), method)


def policy_value(
    y: ArrayLike,
    treatment: ArrayLike,
    policy: ArrayLike,
    propensity: ArrayLike,
    *,
    mu: ArrayLike | None = None,
    method: PolicyMethod = "dr",
    level: float = 0.95,
) -> Estimate:
    """Estimated value per customer of ``policy`` with a confidence interval."""
    return policy_scores(y, treatment, policy, propensity, mu=mu, method=method).value(level)


def policy_gain(
    y: ArrayLike,
    treatment: ArrayLike,
    policy: ArrayLike,
    baseline: ArrayLike,
    propensity: ArrayLike,
    *,
    mu: ArrayLike | None = None,
    method: PolicyMethod = "dr",
    level: float = 0.95,
) -> Estimate:
    """Value of ``policy`` minus value of ``baseline`` per customer, from paired scores.

    With ``baseline`` all zeros this is the incremental outcome per customer that the
    policy generates over contacting no one.
    """
    a = policy_scores(y, treatment, policy, propensity, mu=mu, method=method)
    b = policy_scores(y, treatment, baseline, propensity, mu=mu, method=method)
    return PolicyScores(a.scores - b.scores, method).value(level)


def constant_policy(n: int, arm: int) -> IntArray:
    """A policy that assigns ``arm`` to everyone."""
    return np.full(n, arm, dtype=np.int64)
