"""Campaign economics: per-treatment costs and values, profit/ROI simulation, sensitivity.

Units. Each treatment ``k`` has a ``cost_per_contact`` (money) and a
``value_per_unit`` that converts one unit of the modelled outcome into money:

* outcome = revenue (spend): ``value_per_unit`` is the gross margin rate (e.g. 0.35);
* outcome = conversion (0/1): ``value_per_unit`` is the profit per conversion.

The expected net value of giving treatment ``k`` to customer ``i`` is then
``v[i, k] = value_per_unit[k] * tau[i, k] - cost_per_contact[k]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from uplift_lab._types import ArrayLike, BoolArray, FloatArray, IntArray
from uplift_lab._validation import as_float_matrix, as_treatment_vector


@dataclass(frozen=True)
class TreatmentEconomics:
    """Cost and value assumptions for one treatment."""

    name: str
    cost_per_contact: float
    value_per_unit: float = 1.0

    def __post_init__(self) -> None:
        if self.cost_per_contact < 0:
            raise ValueError("cost_per_contact must be non-negative")
        if self.value_per_unit < 0:
            raise ValueError("value_per_unit must be non-negative")


def costs_of(economics: Sequence[TreatmentEconomics]) -> FloatArray:
    """Vector of per-contact costs, one per treatment."""
    return np.array([e.cost_per_contact for e in economics], dtype=np.float64)


def net_values(uplift: ArrayLike, economics: Sequence[TreatmentEconomics]) -> FloatArray:
    """Expected net value matrix ``v[i, k]``, shape ``(n, K)``."""
    tau = as_float_matrix(uplift, name="uplift")
    if tau.shape[1] != len(economics):
        raise ValueError(
            f"uplift has {tau.shape[1]} treatment columns but {len(economics)} economics entries"
        )
    value = np.array([e.value_per_unit for e in economics], dtype=np.float64)
    return np.asarray(tau * value[None, :] - costs_of(economics)[None, :], dtype=np.float64)


@dataclass(frozen=True)
class CampaignOutcome:
    """Expected results of an assignment under the model's uplift predictions."""

    n_targeted: int
    n_by_arm: dict[str, int]
    total_cost: float
    incremental_outcome: float
    incremental_value: float
    profit: float
    roi: float

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly representation."""
        return asdict(self)


def simulate_campaign(
    uplift: ArrayLike,
    assignment: ArrayLike,
    economics: Sequence[TreatmentEconomics],
    *,
    mask: BoolArray | None = None,
) -> CampaignOutcome:
    """Expected cost, incremental outcome, profit and ROI of ``assignment``.

    Args:
        uplift: Predicted effects ``(n, K)`` used as the expected incremental outcome.
        assignment: Arm per customer, ``0`` = not contacted.
        economics: One entry per treatment.
        mask: Optional subset of customers to include (e.g. excluding a holdout).

    ROI is ``profit / total_cost`` (``nan`` when nothing is spent).
    """
    tau = as_float_matrix(uplift, name="uplift")
    arm = as_treatment_vector(assignment, name="assignment")
    if len(arm) != tau.shape[0]:
        raise ValueError("assignment and uplift must have the same number of rows")
    if arm.max(initial=0) > tau.shape[1] or tau.shape[1] != len(economics):
        raise ValueError("assignment, uplift and economics disagree on the number of treatments")
    if mask is not None:
        arm = np.where(mask, arm, 0)
    rows = np.flatnonzero(arm > 0)
    k = arm[rows] - 1
    gain = tau[rows, k]
    value = np.array([e.value_per_unit for e in economics])[k] * gain
    cost = costs_of(economics)[k]
    total_cost = float(cost.sum())
    profit = float(value.sum() - total_cost)
    counts = np.bincount(k, minlength=len(economics))
    return CampaignOutcome(
        n_targeted=len(rows),
        n_by_arm={e.name: int(c) for e, c in zip(economics, counts, strict=True)},
        total_cost=total_cost,
        incremental_outcome=float(gain.sum()),
        incremental_value=float(value.sum()),
        profit=profit,
        roi=profit / total_cost if total_cost > 0 else float("nan"),
    )


def scale_economics(
    economics: Sequence[TreatmentEconomics], *, cost: float = 1.0, value: float = 1.0
) -> list[TreatmentEconomics]:
    """Return economics with every cost and value multiplied by the given factors."""
    return [
        TreatmentEconomics(e.name, e.cost_per_contact * cost, e.value_per_unit * value)
        for e in economics
    ]


def assignment_counts(assignment: IntArray, n_treatments: int) -> list[int]:
    """Number of customers per arm ``0..K``."""
    return [int(c) for c in np.bincount(assignment, minlength=n_treatments + 1)]
