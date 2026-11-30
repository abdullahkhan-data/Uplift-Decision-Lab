"""Synthetic uplift data with known ground-truth treatment effects.

Synthetic data is the only way to check that an estimator *recovers the true uplift*:
real experiments reveal one potential outcome per customer, so individual effects are
never observed. Every dataset from :func:`make_synthetic` carries the exact conditional
means ``E[Y | X, T=k]`` and effects ``tau_k(X)`` it was drawn from.

The effect surfaces are deliberately heterogeneous and include a "sleeping dog"
region where a treatment hurts, so that targeting matters.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import expit

from uplift_lab._types import FloatArray
from uplift_lab._validation import check_random_state
from uplift_lab.data.dataset import UpliftDataset

OutcomeKind = Literal["continuous", "binary", "revenue"]
AssignmentKind = Literal["rct", "confounded"]

N_FEATURES = 8
_MAX_TREATMENTS = 3


def _effect_signals(X: FloatArray, n_treatments: int) -> FloatArray:
    """Heterogeneous effect shapes on an index scale, shape ``(n, K)``."""
    x0, x1, x2, x3, x6 = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 6]
    shapes = [
        # Treatment 1: strong where x2 > 0, slightly harmful when x3 is very negative.
        1.0 * (x2 > 0) + 0.5 * x3,
        # Treatment 2: works for the binary segment x6 == 1, hurts otherwise when x0 > 1.
        0.8 * x6 - 0.6 * (x0 > 1.0) + 0.3 * x1,
        # Treatment 3: small, smooth effect.
        0.4 * np.tanh(x1 + x2),
    ]
    return np.column_stack(shapes[:n_treatments]).astype(np.float64)


def _assignment_probabilities(
    X: FloatArray, n_treatments: int, assignment: AssignmentKind, strength: float
) -> FloatArray:
    n = X.shape[0]
    if assignment == "rct":
        return np.full((n, n_treatments + 1), 1.0 / (n_treatments + 1))
    # Confounded: customers with high x0 (who also have a higher baseline) are more
    # likely to be treated, as when a marketer targets "best customers" by hand.
    logits = np.zeros((n, n_treatments + 1))
    for k in range(1, n_treatments + 1):
        logits[:, k] = strength * X[:, 0] + 0.25 * k * X[:, 1]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    # Keep overlap: no arm probability below 5 %.
    probs = np.clip(probs, 0.05, None)
    return np.asarray(probs / probs.sum(axis=1, keepdims=True), dtype=np.float64)


def make_synthetic(
    n_samples: int = 10_000,
    *,
    n_treatments: int = 2,
    outcome: OutcomeKind = "revenue",
    assignment: AssignmentKind = "rct",
    confounding_strength: float = 1.0,
    noise: float = 1.0,
    seed: int | None = 0,
) -> UpliftDataset:
    """Draw a synthetic marketing experiment with known effects.

    Args:
        n_samples: Number of customers.
        n_treatments: Number of active treatments ``K`` (1 to 3).
        outcome: ``"continuous"`` (Gaussian ``y``), ``"binary"`` (conversion ``y``) or
            ``"revenue"`` (``conversion`` and zero-inflated ``spend``, like Hillstrom).
        assignment: ``"rct"`` for uniform random assignment, ``"confounded"`` for
            assignment that depends on the features (observational data).
        confounding_strength: Slope of the assignment logit in ``x0``.
        noise: Standard deviation of the Gaussian noise (continuous outcome).
        seed: Random seed.

    Returns:
        A dataset whose ``true_effects[name]`` has shape ``(n, K)`` and
        ``true_mean_outcomes[name]`` has shape ``(n, K + 1)`` for every outcome.
    """
    if not 1 <= n_treatments <= _MAX_TREATMENTS:
        raise ValueError(f"n_treatments must be between 1 and {_MAX_TREATMENTS}")
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10")
    rng = check_random_state(seed)
    X = rng.normal(size=(n_samples, N_FEATURES))
    X[:, 6] = (rng.random(n_samples) < 0.5).astype(float)
    X[:, 7] = rng.random(n_samples)

    probs = _assignment_probabilities(X, n_treatments, assignment, confounding_strength)
    cumulative = probs.cumsum(axis=1)
    u = rng.random(n_samples)[:, None]
    treatment = np.minimum((u > cumulative).sum(axis=1), n_treatments).astype(np.int64)

    signals = _effect_signals(X, n_treatments)
    arms = np.arange(n_samples)
    outcomes: dict[str, FloatArray] = {}
    true_effects: dict[str, FloatArray] = {}
    true_means: dict[str, FloatArray] = {}

    if outcome == "continuous":
        mu0 = 1.0 + X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.5 * X[:, 4]
        mu = np.column_stack([mu0] + [mu0 + signals[:, k] for k in range(n_treatments)])
        y = mu[arms, treatment] + noise * rng.normal(size=n_samples)
        outcomes["y"] = y
        true_means["y"] = mu
        true_effects["y"] = mu[:, 1:] - mu[:, [0]]
    elif outcome in ("binary", "revenue"):
        base_logit = -1.6 + 0.6 * X[:, 0] + 0.3 * X[:, 4]
        p = np.column_stack(
            [expit(base_logit)]
            + [expit(base_logit + 0.9 * signals[:, k]) for k in range(n_treatments)]
        )
        converted = (rng.random(n_samples) < p[arms, treatment]).astype(np.float64)
        if outcome == "binary":
            outcomes["y"] = converted
            true_means["y"] = p
            true_effects["y"] = p[:, 1:] - p[:, [0]]
        else:
            basket = np.exp(4.0 + 0.3 * X[:, 5])  # expected order value given conversion
            sigma = 0.5
            draw = rng.lognormal(mean=-0.5 * sigma**2, sigma=sigma, size=n_samples)
            spend = converted * basket * draw
            outcomes["conversion"] = converted
            outcomes["spend"] = spend
            true_means["conversion"] = p
            true_means["spend"] = p * basket[:, None]
            true_effects["conversion"] = p[:, 1:] - p[:, [0]]
            true_effects["spend"] = true_means["spend"][:, 1:] - true_means["spend"][:, [0]]
    else:
        raise ValueError(f"unknown outcome kind {outcome!r}")

    names = ("control", *(f"treatment_{k}" for k in range(1, n_treatments + 1)))
    features = pd.DataFrame(X, columns=[f"x{j}" for j in range(N_FEATURES)])
    segments = pd.DataFrame({"group": np.where(X[:, 6] > 0.5, "A", "B")})
    return UpliftDataset(
        X=features,
        treatment=treatment,
        outcomes=outcomes,
        treatment_names=names,
        segments=segments,
        true_effects=true_effects,
        true_mean_outcomes=true_means,
        propensity=probs,
        name=f"synthetic-{outcome}-{assignment}",
        source="uplift_lab.data.make_synthetic (synthetic data with known effects)",
    )
