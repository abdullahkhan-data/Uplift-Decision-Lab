"""Evaluation: uplift/Qini curves, AUUC, Qini coefficient, uplift@k, calibration, policy value."""

from uplift_lab.metrics.bootstrap import Estimate, bootstrap, bootstrap_many, normal_interval
from uplift_lab.metrics.calibration import CalibrationBin, calibration_by_bin, calibration_slope
from uplift_lab.metrics.curves import (
    Curve,
    auuc,
    perfect_qini_curve,
    perfect_uplift_curve,
    qini_auc,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
    uplift_curve,
)
from uplift_lab.metrics.evaluation import ArmEvaluation, evaluate_arm, evaluate_uplift
from uplift_lab.metrics.policy import (
    PolicyScores,
    constant_policy,
    policy_gain,
    policy_scores,
    policy_value,
)

__all__ = [
    "ArmEvaluation",
    "CalibrationBin",
    "Curve",
    "Estimate",
    "PolicyScores",
    "auuc",
    "bootstrap",
    "bootstrap_many",
    "calibration_by_bin",
    "calibration_slope",
    "constant_policy",
    "evaluate_arm",
    "evaluate_uplift",
    "normal_interval",
    "perfect_qini_curve",
    "perfect_uplift_curve",
    "policy_gain",
    "policy_scores",
    "policy_value",
    "qini_auc",
    "qini_coefficient",
    "qini_curve",
    "uplift_at_k",
    "uplift_curve",
]
