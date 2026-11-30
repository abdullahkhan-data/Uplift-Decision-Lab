"""Factory for the base (nuisance and effect) models used by the meta-learners.

Meta-learners accept either a short string name or any scikit-learn compatible
estimator instance. Instances are always cloned, never fitted in place.

========== ============================================= ==============================
Name       Regressor                                     Classifier (propensity)
========== ============================================= ==============================
``hgb``    ``HistGradientBoostingRegressor`` (default)   ``HistGradientBoostingClassifier``
``rf``     ``RandomForestRegressor``                     ``RandomForestClassifier``
``linear`` ``Ridge``                                     ``LogisticRegression``
``lightgbm`` ``LGBMRegressor`` (``[lightgbm]`` extra)    ``LGBMClassifier``
``xgboost``  ``XGBRegressor`` (``[xgboost]`` extra)      ``XGBClassifier``
========== ============================================= ==============================
"""

from __future__ import annotations

import importlib
from typing import Any, Literal, cast

import numpy as np
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from uplift_lab._types import FloatArray, IntArray

Task = Literal["regression", "classification"]
type ModelSpec = str | BaseEstimator

BASE_MODEL_NAMES = ("hgb", "rf", "linear", "lightgbm", "xgboost")


def _optional(module: str, cls: str, extra: str) -> Any:
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"base model {extra!r} needs the optional dependency; "
            f"install with `pip install uplift-decision-lab[{extra}]`"
        ) from exc
    return getattr(mod, cls)


def make_base_model(
    spec: ModelSpec, *, task: Task = "regression", random_state: int | None = None
) -> BaseEstimator:
    """Build an unfitted base model from a name or clone an estimator instance."""
    if not isinstance(spec, str):
        return cast(BaseEstimator, clone(spec))
    name = spec.lower()
    reg = task == "regression"
    if name == "hgb":
        params: dict[str, Any] = {
            "max_iter": 150,
            "learning_rate": 0.05,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 50,
            "random_state": random_state,
        }
        return (
            HistGradientBoostingRegressor(**params)
            if reg
            else HistGradientBoostingClassifier(**params)
        )
    if name == "rf":
        rf_params: dict[str, Any] = {
            "n_estimators": 200,
            "min_samples_leaf": 50,
            "max_features": 0.5,
            "n_jobs": -1,
            "random_state": random_state,
        }
        return RandomForestRegressor(**rf_params) if reg else RandomForestClassifier(**rf_params)
    if name == "linear":
        if reg:
            return cast(BaseEstimator, make_pipeline(StandardScaler(), Ridge(alpha=1.0)))
        return cast(
            BaseEstimator, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        )
    if name == "lightgbm":
        cls = _optional("lightgbm", "LGBMRegressor" if reg else "LGBMClassifier", "lightgbm")
        return cast(
            BaseEstimator,
            cls(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=50,
                random_state=random_state,
                verbose=-1,
            ),
        )
    if name == "xgboost":
        cls = _optional("xgboost", "XGBRegressor" if reg else "XGBClassifier", "xgboost")
        return cast(
            BaseEstimator,
            cls(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=20,
                random_state=random_state,
                verbosity=0,
            ),
        )
    raise ValueError(f"unknown base model {spec!r}; choose one of {BASE_MODEL_NAMES}")


def predict_mean(model: BaseEstimator, X: FloatArray) -> FloatArray:
    """Predict ``E[Y | X]``: class-1 probability for classifiers, ``predict`` otherwise."""
    if is_classifier(model):
        proba = np.asarray(model.predict_proba(X), dtype=np.float64)
        return np.asarray(proba[:, -1], dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64).ravel()


def fit_model(model: BaseEstimator, X: FloatArray, y: FloatArray | IntArray) -> BaseEstimator:
    """Fit ``model`` and return it (typed wrapper around the untyped sklearn API)."""
    model.fit(X, y)
    return model
