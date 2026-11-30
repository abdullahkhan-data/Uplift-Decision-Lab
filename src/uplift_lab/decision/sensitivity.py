"""ROI/profit sensitivity: budget frontier, cost x margin grid and tornado analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from uplift_lab._types import ArrayLike, BoolArray
from uplift_lab._validation import as_float_matrix
from uplift_lab.decision.economics import (
    TreatmentEconomics,
    costs_of,
    net_values,
    scale_economics,
    simulate_campaign,
)
from uplift_lab.decision.optimizer import Allocation, Method, optimize_allocation


@dataclass(frozen=True)
class SensitivityRow:
    """Plan and expected results under one set of assumptions."""

    label: str
    budget: float | None
    cost_multiplier: float
    value_multiplier: float
    uplift_multiplier: float
    n_targeted: int
    total_cost: float
    incremental_value: float
    profit: float
    roi: float

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly representation."""
        return asdict(self)


def plan(
    uplift: ArrayLike,
    economics: Sequence[TreatmentEconomics],
    *,
    budget: float | None = None,
    capacity: int | None = None,
    eligible: BoolArray | None = None,
    method: Method = "greedy",
) -> Allocation:
    """Optimise the assignment for the given economics."""
    return optimize_allocation(
        net_values(uplift, economics),
        costs_of(economics),
        budget=budget,
        capacity=capacity,
        eligible=eligible,
        method=method,
    )


def _row(
    label: str,
    uplift: np.ndarray,
    alloc: Allocation,
    economics: Sequence[TreatmentEconomics],
    budget: float | None,
    cost_m: float,
    value_m: float,
    uplift_m: float,
) -> SensitivityRow:
    out = simulate_campaign(uplift * uplift_m, alloc.assignment, economics)
    return SensitivityRow(
        label=label,
        budget=budget,
        cost_multiplier=cost_m,
        value_multiplier=value_m,
        uplift_multiplier=uplift_m,
        n_targeted=out.n_targeted,
        total_cost=out.total_cost,
        incremental_value=out.incremental_value,
        profit=out.profit,
        roi=out.roi,
    )


def budget_frontier(
    uplift: ArrayLike,
    economics: Sequence[TreatmentEconomics],
    budgets: Sequence[float],
    *,
    eligible: BoolArray | None = None,
) -> list[SensitivityRow]:
    """Expected profit and ROI of the optimal plan at each budget."""
    tau = as_float_matrix(uplift, name="uplift")
    rows = []
    for b in budgets:
        alloc = plan(tau, economics, budget=b, eligible=eligible)
        rows.append(_row(f"budget={b:g}", tau, alloc, economics, b, 1.0, 1.0, 1.0))
    return rows


def sensitivity_grid(
    uplift: ArrayLike,
    economics: Sequence[TreatmentEconomics],
    *,
    budget: float | None,
    cost_multipliers: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    value_multipliers: Sequence[float] = (0.75, 1.0, 1.25),
    eligible: BoolArray | None = None,
) -> list[SensitivityRow]:
    """Re-optimise under every combination of cost and value (margin) multipliers.

    Answers "what would we do, and what would it earn, if contact cost or margin
    were different?".
    """
    tau = as_float_matrix(uplift, name="uplift")
    rows = []
    for cm in cost_multipliers:
        for vm in value_multipliers:
            econ = scale_economics(economics, cost=cm, value=vm)
            alloc = plan(tau, econ, budget=budget, eligible=eligible)
            rows.append(_row(f"cost x{cm:g}, value x{vm:g}", tau, alloc, econ, budget, cm, vm, 1.0))
    return rows


def tornado(
    uplift: ArrayLike,
    economics: Sequence[TreatmentEconomics],
    *,
    budget: float | None,
    swing: float = 0.2,
    eligible: BoolArray | None = None,
) -> dict[str, tuple[SensitivityRow, SensitivityRow]]:
    """Profit of the *baseline plan* when one assumption is off by ``+/- swing``.

    The plan is held fixed (it has already been executed) and only the realised
    economics change. ``uplift`` swings model the risk that effects were over- or
    under-estimated.
    """
    if not 0.0 < swing < 1.0:
        raise ValueError("swing must be in (0, 1)")
    tau = as_float_matrix(uplift, name="uplift")
    alloc = plan(tau, economics, budget=budget, eligible=eligible)
    lo, hi = 1.0 - swing, 1.0 + swing
    out: dict[str, tuple[SensitivityRow, SensitivityRow]] = {}
    for name, (c_lo, v_lo, u_lo), (c_hi, v_hi, u_hi) in (
        ("cost_per_contact", (lo, 1.0, 1.0), (hi, 1.0, 1.0)),
        ("value_per_unit", (1.0, lo, 1.0), (1.0, hi, 1.0)),
        ("uplift", (1.0, 1.0, lo), (1.0, 1.0, hi)),
    ):
        low = _row(
            f"{name} -{swing:.0%}",
            tau,
            alloc,
            scale_economics(economics, cost=c_lo, value=v_lo),
            budget,
            c_lo,
            v_lo,
            u_lo,
        )
        high = _row(
            f"{name} +{swing:.0%}",
            tau,
            alloc,
            scale_economics(economics, cost=c_hi, value=v_hi),
            budget,
            c_hi,
            v_hi,
            u_hi,
        )
        out[name] = (low, high)
    return out
