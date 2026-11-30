"""Propensity models, cross-fitting and doubly robust (AIPW) scores.

Cross-fitting ("honest" nuisance estimation): the data are split into ``n_folds``
folds; nuisance models are fitted on all-but-one fold and used to predict on the
held-out fold. Every sample's nuisance prediction therefore comes from models that
never saw it, which removes the own-observation overfitting bias from downstream
pseudo-outcomes (Chernozhukov et al., 2018; Kennedy, 2023).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold

from uplift_lab._types import FloatArray, IntArray
from uplift_lab.models.base_models import ModelSpec, fit_model, make_base_model, predict_mean

type PropensitySpec = Literal["empirical"] | ModelSpec


class EmpiricalPropensity:
    """Arm shares from the training data; the right choice for a randomised test."""

    def __init__(self, n_arms: int) -> None:
        self.n_arms = n_arms
        self.shares_: FloatArray = np.full(n_arms, 1.0 / n_arms)

    def fit(self, X: FloatArray, treatment: IntArray) -> EmpiricalPropensity:  # noqa: ARG002
        """Store the share of each arm."""
        counts = np.bincount(treatment, minlength=self.n_arms).astype(np.float64)
        self.shares_ = counts / counts.sum()
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """Return the arm shares for every row of ``X``."""
        return np.tile(self.shares_, (X.shape[0], 1))


class ModelPropensity:
    """A multinomial classifier of the arm given features (observational data)."""

    def __init__(self, n_arms: int, spec: ModelSpec, random_state: int | None = None) -> None:
        self.n_arms = n_arms
        self.spec = spec
        self.random_state = random_state
        self.model_: BaseEstimator | None = None

    def fit(self, X: FloatArray, treatment: IntArray) -> ModelPropensity:
        """Fit the classifier."""
        model = make_base_model(self.spec, task="classification", random_state=self.random_state)
        self.model_ = fit_model(model, X, treatment)
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """Return arm probabilities, shape ``(n, n_arms)`` aligned to arm index."""
        if self.model_ is None:
            raise RuntimeError("propensity model is not fitted")
        raw = np.asarray(self.model_.predict_proba(X), dtype=np.float64)
        classes = np.asarray(self.model_.classes_).astype(np.int64)
        out = np.zeros((X.shape[0], self.n_arms))
        out[:, classes] = raw
        return out


Propensity = EmpiricalPropensity | ModelPropensity


def make_propensity(
    spec: PropensitySpec, n_arms: int, random_state: int | None = None
) -> Propensity:
    """Build an unfitted propensity estimator."""
    if isinstance(spec, str) and spec == "empirical":
        return EmpiricalPropensity(n_arms)
    return ModelPropensity(n_arms, spec, random_state)


def clip_propensity(e: FloatArray, clip: float) -> FloatArray:
    """Clip probabilities into ``[clip, 1 - clip]`` and renormalise rows."""
    if not 0.0 <= clip < 0.5:
        raise ValueError("propensity clip must be in [0, 0.5)")
    clipped = np.clip(e, clip, 1.0 - clip)
    return np.asarray(clipped / clipped.sum(axis=1, keepdims=True), dtype=np.float64)


def make_folds(
    treatment: IntArray, n_folds: int, random_state: int | None
) -> list[tuple[IntArray, IntArray]]:
    """Return ``(train_idx, test_idx)`` pairs stratified by treatment arm."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    dummy = np.zeros(len(treatment))
    return [
        (np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64))
        for tr, te in splitter.split(dummy, treatment)
    ]


@dataclass(frozen=True)
class Nuisances:
    """Out-of-fold nuisance predictions.

    Attributes:
        mu: ``E[Y | X, T=a]`` for every arm ``a``, shape ``(n, K + 1)``.
        propensity: ``P(T=a | X)`` for every arm, shape ``(n, K + 1)``, clipped.
    """

    mu: FloatArray
    propensity: FloatArray


def crossfit_nuisances(
    X: FloatArray,
    y: FloatArray,
    treatment: IntArray,
    *,
    n_arms: int,
    outcome_model: ModelSpec = "hgb",
    propensity: PropensitySpec = "empirical",
    propensity_clip: float = 0.01,
    known_propensity: FloatArray | None = None,
    n_folds: int = 5,
    random_state: int | None = None,
) -> Nuisances:
    """Cross-fit per-arm outcome models and the propensity model.

    Args:
        known_propensity: If the assignment probabilities are known by design (an RCT),
            pass them here and no propensity model is fitted.
    """
    n = X.shape[0]
    mu = np.zeros((n, n_arms))
    e = np.zeros((n, n_arms))
    for train, test in make_folds(treatment, n_folds, random_state):
        X_tr, y_tr, t_tr = X[train], y[train], treatment[train]
        for arm in range(n_arms):
            members = t_tr == arm
            if not np.any(members):
                raise ValueError(f"arm {arm} has no samples in a training fold")
            model = make_base_model(outcome_model, random_state=random_state)
            mu[test, arm] = predict_mean(fit_model(model, X_tr[members], y_tr[members]), X[test])
        if known_propensity is None:
            prop = make_propensity(propensity, n_arms, random_state).fit(X_tr, t_tr)
            e[test] = prop.predict_proba(X[test])
    if known_propensity is not None:
        e = np.asarray(known_propensity, dtype=np.float64)
    return Nuisances(mu=mu, propensity=clip_propensity(e, propensity_clip))


def aipw_scores(
    y: FloatArray, treatment: IntArray, mu: FloatArray, propensity: FloatArray
) -> FloatArray:
    """Augmented inverse-propensity-weighted scores, one column per arm.

    ``Gamma[i, a] = mu_a(x_i) + 1[t_i = a] * (y_i - mu_a(x_i)) / e_a(x_i)``.

    ``E[Gamma[:, a] | X] = E[Y(a) | X]`` if either the outcome model or the
    propensity model is correct, so averages of these scores give doubly robust
    estimates of arm means, treatment effects and policy values.
    """
    n, n_arms = mu.shape
    if propensity.shape != (n, n_arms):
        raise ValueError("mu and propensity must have the same shape")
    indicator = treatment[:, None] == np.arange(n_arms)[None, :]
    residual = y[:, None] - mu
    return np.asarray(mu + indicator * residual / propensity, dtype=np.float64)


def describe_spec(spec: Any) -> str:
    """Readable name of a model spec for reports."""
    return spec if isinstance(spec, str) else type(spec).__name__
