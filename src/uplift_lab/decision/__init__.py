"""Decision layer: who to target, with which treatment, and what it is worth."""

from uplift_lab.decision.economics import (
    CampaignOutcome,
    TreatmentEconomics,
    costs_of,
    net_values,
    scale_economics,
    simulate_campaign,
)
from uplift_lab.decision.experiment import (
    HoldoutDesign,
    SampleSize,
    design_holdout,
    minimum_detectable_effect,
    power_means,
    sample_size_means,
    sample_size_proportions,
)
from uplift_lab.decision.guardrails import (
    ExclusionReport,
    ExclusionRule,
    FairnessReport,
    HoldoutPlan,
    apply_exclusions,
    fairness_report,
    reserve_holdout,
)
from uplift_lab.decision.optimizer import Allocation, next_best_action, optimize_allocation
from uplift_lab.decision.sensitivity import (
    SensitivityRow,
    budget_frontier,
    sensitivity_grid,
    tornado,
)

__all__ = [
    "Allocation",
    "CampaignOutcome",
    "ExclusionReport",
    "ExclusionRule",
    "FairnessReport",
    "HoldoutDesign",
    "HoldoutPlan",
    "SampleSize",
    "SensitivityRow",
    "TreatmentEconomics",
    "apply_exclusions",
    "budget_frontier",
    "costs_of",
    "design_holdout",
    "fairness_report",
    "minimum_detectable_effect",
    "net_values",
    "next_best_action",
    "optimize_allocation",
    "power_means",
    "reserve_holdout",
    "sample_size_means",
    "sample_size_proportions",
    "scale_economics",
    "sensitivity_grid",
    "simulate_campaign",
    "tornado",
]
