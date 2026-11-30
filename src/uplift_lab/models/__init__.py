"""Uplift (CATE) estimators behind one scikit-learn compatible protocol."""

from uplift_lab.models.base_models import BASE_MODEL_NAMES, make_base_model
from uplift_lab.models.meta import (
    ESTIMATORS,
    BaseUpliftLearner,
    DRLearner,
    SLearner,
    TLearner,
    TransformedOutcomeLearner,
    UpliftModel,
    XLearner,
    make_estimator,
)
from uplift_lab.models.nuisance import (
    EmpiricalPropensity,
    ModelPropensity,
    Nuisances,
    aipw_scores,
    crossfit_nuisances,
    make_folds,
)

__all__ = [
    "BASE_MODEL_NAMES",
    "ESTIMATORS",
    "BaseUpliftLearner",
    "DRLearner",
    "EmpiricalPropensity",
    "ModelPropensity",
    "Nuisances",
    "SLearner",
    "TLearner",
    "TransformedOutcomeLearner",
    "UpliftModel",
    "XLearner",
    "aipw_scores",
    "crossfit_nuisances",
    "make_base_model",
    "make_estimator",
    "make_folds",
]
