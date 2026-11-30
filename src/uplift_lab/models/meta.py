"""Meta-learners for conditional average treatment effects (CATE), multi-treatment.

All learners share one protocol (:class:`UpliftModel`):

* ``fit(X, y, treatment, *, propensity=None)`` with ``treatment`` in ``{0, ..., K}``
  and ``0`` the control arm;
* ``predict(X)`` returning an ``(n, K)`` array whose column ``k - 1`` is the estimated
  effect of treatment ``k`` versus control, ``tau_k(x) = E[Y(k) - Y(0) | X = x]``.

They subclass :class:`sklearn.base.BaseEstimator`, so ``clone``, ``get_params`` and
``set_params`` work, and every base model can be any scikit-learn compatible estimator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from uplift_lab._types import ArrayLike, FloatArray, IntArray
from uplift_lab._validation import as_float_matrix, check_consistent_length, check_uplift_inputs
from uplift_lab.models.base_models import ModelSpec, fit_model, make_base_model, predict_mean
from uplift_lab.models.nuisance import (
    Propensity,
    PropensitySpec,
    aipw_scores,
    clip_propensity,
    crossfit_nuisances,
    make_propensity,
)


@runtime_checkable
class UpliftModel(Protocol):
    """Structural protocol satisfied by every learner in this package."""

    def fit(
        self, X: ArrayLike, y: ArrayLike, treatment: ArrayLike, *, propensity: Any = None
    ) -> Any:
        """Fit the model."""
        ...

    def predict(self, X: ArrayLike) -> FloatArray:
        """Return estimated effects, shape ``(n, K)``."""
        ...


class BaseUpliftLearner(BaseEstimator, ABC):  # type: ignore[misc]
    """Shared validation and bookkeeping for the meta-learners."""

    #: Human-readable estimator name used in reports.
    display_name: str = "base"

    n_treatments_: int
    n_features_in_: int

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        treatment: ArrayLike,
        *,
        propensity: ArrayLike | None = None,
    ) -> Self:
        """Fit the learner.

        Args:
            X: Features, shape ``(n, p)``.
            y: Outcome (binary or continuous), shape ``(n,)``.
            treatment: Arm index per sample: ``0`` control, ``1..K`` treatments. Every
                arm from ``0`` to ``K`` must be present.
            propensity: Known assignment probabilities, shape ``(n, K + 1)`` (for
                example ``1/3`` everywhere in a three-arm RCT). Learners that need
                propensities estimate them when this is ``None``.
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X_arr = as_float_matrix(X)
        y_arr, t_arr = check_uplift_inputs(y, treatment)
        check_consistent_length(X_arr, y_arr)
        arms = np.unique(t_arr)
        n_treatments = int(arms.max())
        if n_treatments < 1 or not np.array_equal(arms, np.arange(n_treatments + 1)):
            raise ValueError(
                f"treatment must contain every arm 0..K with K >= 1, got arms {arms.tolist()}"
            )
        e_known: FloatArray | None = None
        if propensity is not None:
            e_known = np.asarray(propensity, dtype=np.float64)
            if e_known.shape != (X_arr.shape[0], n_treatments + 1):
                raise ValueError(
                    f"propensity must have shape (n, K + 1) = "
                    f"{(X_arr.shape[0], n_treatments + 1)}, got {e_known.shape}"
                )
        self.n_treatments_ = n_treatments
        self.n_features_in_ = X_arr.shape[1]
        self._fit(X_arr, y_arr, t_arr, e_known)
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Return estimated effects ``tau_k(x)``, shape ``(n, K)``."""
        if not hasattr(self, "n_treatments_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit() first")
        X_arr = as_float_matrix(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, but the model was fitted with "
                f"{self.n_features_in_}"
            )
        return self._predict(X_arr)

    @abstractmethod
    def _fit(
        self, X: FloatArray, y: FloatArray, t: IntArray, e_known: FloatArray | None
    ) -> None: ...

    @abstractmethod
    def _predict(self, X: FloatArray) -> FloatArray: ...

    # Helpers -----------------------------------------------------------------
    def _new(self, spec: ModelSpec) -> Any:
        seed = getattr(self, "random_state", None)
        return make_base_model(spec, random_state=seed)

    def _effect_spec(self) -> ModelSpec:
        spec: ModelSpec | None = getattr(self, "effect_model", None)
        base: ModelSpec = getattr(self, "base_model", "hgb")
        return base if spec is None else spec


class SLearner(BaseUpliftLearner):
    """Single model with the treatment as a feature: ``tau_k(x) = mu(x, k) - mu(x, 0)``.

    Simple and data-efficient, but regularisation can shrink effects towards zero
    when the treatment indicator carries little of the outcome variance.
    """

    display_name = "S-learner"

    def __init__(self, base_model: ModelSpec = "hgb", random_state: int | None = None) -> None:
        self.base_model = base_model
        self.random_state = random_state

    def _design(self, X: FloatArray, arm: int | IntArray) -> FloatArray:
        onehot = np.zeros((X.shape[0], self.n_treatments_))
        arms = np.broadcast_to(np.asarray(arm, dtype=np.int64), (X.shape[0],))
        rows = np.flatnonzero(arms > 0)
        onehot[rows, arms[rows] - 1] = 1.0
        return np.hstack([X, onehot])

    def _fit(self, X: FloatArray, y: FloatArray, t: IntArray, e_known: FloatArray | None) -> None:
        self.model_ = fit_model(self._new(self.base_model), self._design(X, t), y)

    def _predict(self, X: FloatArray) -> FloatArray:
        mu0 = predict_mean(self.model_, self._design(X, 0))
        cols = [
            predict_mean(self.model_, self._design(X, k)) - mu0
            for k in range(1, self.n_treatments_ + 1)
        ]
        return np.column_stack(cols)


class TLearner(BaseUpliftLearner):
    """One outcome model per arm: ``tau_k(x) = mu_k(x) - mu_0(x)``."""

    display_name = "T-learner"

    def __init__(self, base_model: ModelSpec = "hgb", random_state: int | None = None) -> None:
        self.base_model = base_model
        self.random_state = random_state

    def _fit(self, X: FloatArray, y: FloatArray, t: IntArray, e_known: FloatArray | None) -> None:
        self.models_ = [
            fit_model(self._new(self.base_model), X[t == arm], y[t == arm])
            for arm in range(self.n_treatments_ + 1)
        ]

    def _predict(self, X: FloatArray) -> FloatArray:
        mu = [predict_mean(m, X) for m in self.models_]
        return np.column_stack([mu[k] - mu[0] for k in range(1, self.n_treatments_ + 1)])


class XLearner(BaseUpliftLearner):
    """X-learner (Künzel et al., 2019), applied pairwise for each treatment vs control.

    1. Fit outcome models ``mu_0`` (control) and ``mu_k`` (arm ``k``).
    2. Impute individual effects: ``D = y - mu_0(x)`` for arm-``k`` samples and
       ``D = mu_k(x) - y`` for control samples. Each imputation uses a model that was
       not fitted on that sample, so no extra cross-fitting is needed.
    3. Regress ``D`` on ``x`` separately in each group, giving ``tau_1`` and ``tau_0``.
    4. Combine ``tau_k(x) = g(x) tau_0(x) + (1 - g(x)) tau_1(x)`` with
       ``g(x) = P(T = k | x, T in {0, k})``.
    """

    display_name = "X-learner"

    def __init__(
        self,
        base_model: ModelSpec = "hgb",
        effect_model: ModelSpec | None = None,
        propensity_model: PropensitySpec = "empirical",
        propensity_clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self.base_model = base_model
        self.effect_model = effect_model
        self.propensity_model = propensity_model
        self.propensity_clip = propensity_clip
        self.random_state = random_state

    def _fit(self, X: FloatArray, y: FloatArray, t: IntArray, e_known: FloatArray | None) -> None:
        n_arms = self.n_treatments_ + 1
        self.propensity_: Propensity = make_propensity(
            self.propensity_model, n_arms, self.random_state
        ).fit(X, t)
        if e_known is not None:
            # Known design probabilities: use their average as the (constant) weight.
            self.known_shares_: FloatArray | None = e_known.mean(axis=0)
        else:
            self.known_shares_ = None
        ctrl = t == 0
        mu0 = fit_model(self._new(self.base_model), X[ctrl], y[ctrl])
        self.stages_: list[tuple[Any, Any]] = []
        for k in range(1, n_arms):
            arm = t == k
            mu_k = fit_model(self._new(self.base_model), X[arm], y[arm])
            d_treated = y[arm] - predict_mean(mu0, X[arm])
            d_control = predict_mean(mu_k, X[ctrl]) - y[ctrl]
            tau1 = fit_model(self._new(self._effect_spec()), X[arm], d_treated)
            tau0 = fit_model(self._new(self._effect_spec()), X[ctrl], d_control)
            self.stages_.append((tau0, tau1))

    def _pair_weight(self, X: FloatArray, k: int) -> FloatArray:
        if self.known_shares_ is not None:
            e = np.tile(self.known_shares_, (X.shape[0], 1))
        else:
            e = self.propensity_.predict_proba(X)
        e = clip_propensity(e, self.propensity_clip)
        return np.asarray(e[:, k] / (e[:, k] + e[:, 0]), dtype=np.float64)

    def _predict(self, X: FloatArray) -> FloatArray:
        cols = []
        for k, (tau0, tau1) in enumerate(self.stages_, start=1):
            g = self._pair_weight(X, k)
            cols.append(g * predict_mean(tau0, X) + (1.0 - g) * predict_mean(tau1, X))
        return np.column_stack(cols)


class TransformedOutcomeLearner(BaseUpliftLearner):
    """Transformed-outcome / class-transformation learner (Athey & Imbens, 2015).

    For each treatment ``k`` on the samples in arms ``{0, k}``, with
    ``W = 1[T = k]`` and ``e = P(W = 1 | x)``, the transformed outcome
    ``Y* = Y (W - e) / (e (1 - e))`` satisfies ``E[Y* | x] = tau_k(x)``; a single
    regression of ``Y*`` on ``x`` estimates the effect. For a binary outcome and
    ``e = 1/2`` this is equivalent to the class-transformation approach of
    Jaskowski & Jaroszewicz (2012). Unbiased but high-variance.
    """

    display_name = "Transformed outcome"

    def __init__(
        self,
        base_model: ModelSpec = "hgb",
        propensity_model: PropensitySpec = "empirical",
        propensity_clip: float = 0.01,
        n_folds: int = 5,
        random_state: int | None = None,
    ) -> None:
        self.base_model = base_model
        self.propensity_model = propensity_model
        self.propensity_clip = propensity_clip
        self.n_folds = n_folds
        self.random_state = random_state

    def _fit(self, X: FloatArray, y: FloatArray, t: IntArray, e_known: FloatArray | None) -> None:
        n_arms = self.n_treatments_ + 1
        if e_known is None:
            # Cross-fitted propensities; the outcome models are not used here.
            e_all = crossfit_nuisances(
                X,
                y,
                t,
                n_arms=n_arms,
                outcome_model="linear",
                propensity=self.propensity_model,
                propensity_clip=self.propensity_clip,
                n_folds=self.n_folds,
                random_state=self.random_state,
            ).propensity
        else:
            e_all = clip_propensity(e_known, self.propensity_clip)
        self.models_ = []
        for k in range(1, n_arms):
            pair = (t == 0) | (t == k)
            w = (t[pair] == k).astype(np.float64)
            e = e_all[pair, k] / (e_all[pair, k] + e_all[pair, 0])
            y_star = y[pair] * (w - e) / (e * (1.0 - e))
            self.models_.append(fit_model(self._new(self.base_model), X[pair], y_star))

    def _predict(self, X: FloatArray) -> FloatArray:
        return np.column_stack([predict_mean(m, X) for m in self.models_])


class DRLearner(BaseUpliftLearner):
    """Doubly robust learner (Kennedy, 2023) with cross-fitted nuisances.

    Pseudo-outcome for treatment ``k``::

        phi_k = mu_k(x) - mu_0(x)
                + 1[T = k] (y - mu_k(x)) / e_k(x)
                - 1[T = 0] (y - mu_0(x)) / e_0(x)

    where ``mu`` and ``e`` are out-of-fold predictions. ``phi_k`` is regressed on
    ``x``. Consistent if either the outcome or the propensity model is correct, and
    its error depends only on the product of the two nuisance errors.
    """

    display_name = "DR-learner"

    def __init__(
        self,
        base_model: ModelSpec = "hgb",
        effect_model: ModelSpec | None = None,
        propensity_model: PropensitySpec = "empirical",
        propensity_clip: float = 0.01,
        n_folds: int = 5,
        random_state: int | None = None,
    ) -> None:
        self.base_model = base_model
        self.effect_model = effect_model
        self.propensity_model = propensity_model
        self.propensity_clip = propensity_clip
        self.n_folds = n_folds
        self.random_state = random_state

    def _fit(self, X: FloatArray, y: FloatArray, t: IntArray, e_known: FloatArray | None) -> None:
        nuis = crossfit_nuisances(
            X,
            y,
            t,
            n_arms=self.n_treatments_ + 1,
            outcome_model=self.base_model,
            propensity=self.propensity_model,
            propensity_clip=self.propensity_clip,
            known_propensity=e_known,
            n_folds=self.n_folds,
            random_state=self.random_state,
        )
        gamma = aipw_scores(y, t, nuis.mu, nuis.propensity)
        self.models_ = []
        for k in range(1, self.n_treatments_ + 1):
            phi = gamma[:, k] - gamma[:, 0]
            self.models_.append(fit_model(self._new(self._effect_spec()), X, phi))

    def _predict(self, X: FloatArray) -> FloatArray:
        return np.column_stack([predict_mean(m, X) for m in self.models_])


ESTIMATORS: dict[str, type[BaseUpliftLearner]] = {
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "transformed_outcome": TransformedOutcomeLearner,
    "dr_learner": DRLearner,
}


def make_estimator(name: str, **params: Any) -> BaseUpliftLearner:
    """Instantiate a learner by registry name (``"t_learner"``, ``"dr_learner"``, ...)."""
    try:
        cls = ESTIMATORS[name]
    except KeyError as exc:
        raise ValueError(f"unknown estimator {name!r}; choose one of {sorted(ESTIMATORS)}") from exc
    return cls(**params)
