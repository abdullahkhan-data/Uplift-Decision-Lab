"""Guardrails around a targeting decision.

* Exclusion rules - business rules that remove customers before optimisation
  (do-not-contact lists, recent complaints, very new customers, ...).
* Holdout retention - keep a random share of the would-be-targeted customers
  uncontacted so the campaign's incremental effect can still be measured after
  roll-out.
* Fairness check - compare targeting rates across a sensitive or protected grouping
  (for example region) and flag ratios below the four-fifths rule of thumb.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from uplift_lab._types import ArrayLike, BoolArray, IntArray
from uplift_lab._validation import as_treatment_vector, check_fraction, check_random_state

Op = Literal["==", "!=", "<", "<=", ">", ">=", "in", "not in"]

_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@dataclass(frozen=True)
class ExclusionRule:
    """Exclude customers where ``frame[column] <op> value`` holds."""

    name: str
    column: str
    op: Op
    value: Any

    def mask(self, frame: pd.DataFrame) -> BoolArray:
        """Boolean mask of customers this rule *excludes*."""
        if self.column not in frame.columns:
            raise KeyError(f"exclusion rule {self.name!r}: unknown column {self.column!r}")
        col = frame[self.column]
        if self.op == "in":
            hit = col.isin(list(self.value))
        elif self.op == "not in":
            hit = ~col.isin(list(self.value))
        elif self.op in _OPS:
            hit = _OPS[self.op](col, self.value)
        else:
            raise ValueError(f"unsupported operator {self.op!r}")
        return np.asarray(hit, dtype=bool)


@dataclass(frozen=True)
class ExclusionReport:
    """Eligibility after applying all rules, with per-rule counts."""

    eligible: BoolArray
    excluded_by_rule: dict[str, int]

    @property
    def n_excluded(self) -> int:
        """Customers excluded by at least one rule."""
        return int((~self.eligible).sum())


def apply_exclusions(frame: pd.DataFrame, rules: Sequence[ExclusionRule]) -> ExclusionReport:
    """Evaluate every rule on ``frame`` and combine them (a customer hit by any is excluded)."""
    eligible = np.ones(len(frame), dtype=bool)
    counts: dict[str, int] = {}
    for rule in rules:
        hit = rule.mask(frame)
        counts[rule.name] = int(hit.sum())
        eligible &= ~hit
    return ExclusionReport(eligible, counts)


@dataclass(frozen=True)
class HoldoutPlan:
    """Assignment after reserving a measurement holdout.

    Attributes:
        assignment: Arm to execute per customer (holdout customers get ``0``).
        holdout: Customers selected for treatment but deliberately held back.
        intended: Arm each holdout customer *would* have received.
    """

    assignment: IntArray
    holdout: BoolArray
    intended: IntArray

    def n_holdout_by_arm(self, n_treatments: int) -> list[int]:
        """Holdout size per treatment ``1..K``."""
        counts = np.bincount(self.intended[self.holdout], minlength=n_treatments + 1)
        return [int(c) for c in counts[1:]]


def reserve_holdout(
    assignment: ArrayLike, fraction: float, *, seed: int | np.random.Generator | None = 0
) -> HoldoutPlan:
    """Randomly hold back ``fraction`` of the targeted customers of each treatment.

    The holdout is drawn separately within each treatment so every arm keeps a
    proportional control group. Comparing the targeted-and-contacted group with the
    targeted-but-held-out group gives an unbiased estimate of the campaign's effect
    on the people it actually targets.
    """
    arm = as_treatment_vector(assignment, name="assignment")
    check_fraction(fraction, name="holdout fraction", inclusive_low=True)
    rng = check_random_state(seed)
    holdout = np.zeros(len(arm), dtype=bool)
    for k in np.unique(arm[arm > 0]):
        members = np.flatnonzero(arm == k)
        n_hold = round(len(members) * fraction)
        if n_hold:
            holdout[rng.choice(members, size=n_hold, replace=False)] = True
    executed = np.where(holdout, 0, arm).astype(np.int64)
    return HoldoutPlan(executed, holdout, arm.copy())


@dataclass(frozen=True)
class FairnessReport:
    """Targeting rate per group and the min/max rate ratio."""

    attribute: str
    rates: dict[str, float]
    sizes: dict[str, int]
    ratio: float
    threshold: float

    @property
    def passed(self) -> bool:
        """Whether the lowest group's rate is at least ``threshold`` x the highest."""
        return bool(np.isnan(self.ratio) or self.ratio >= self.threshold)

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly representation."""
        return {
            "attribute": self.attribute,
            "rates": self.rates,
            "sizes": self.sizes,
            "ratio": self.ratio,
            "threshold": self.threshold,
            "passed": self.passed,
        }


def fairness_report(
    assignment: ArrayLike,
    groups: ArrayLike,
    *,
    attribute: str = "group",
    threshold: float = 0.8,
    min_group_size: int = 1,
) -> FairnessReport:
    """Compare targeting rates across ``groups`` (the four-fifths rule of thumb).

    Groups smaller than ``min_group_size`` are reported but excluded from the ratio.
    This is a screening check, not a legal determination.
    """
    arm = as_treatment_vector(assignment, name="assignment")
    g = np.asarray(groups).astype(str)
    if len(g) != len(arm):
        raise ValueError("groups and assignment must have the same length")
    rates: dict[str, float] = {}
    sizes: dict[str, int] = {}
    for value in sorted(set(g.tolist())):
        members = g == value
        sizes[value] = int(members.sum())
        rates[value] = float((arm[members] > 0).mean())
    eligible = [rates[v] for v in rates if sizes[v] >= min_group_size]
    if len(eligible) < 2 or max(eligible) == 0:
        ratio = float("nan")
    else:
        ratio = min(eligible) / max(eligible)
    return FairnessReport(attribute, rates, sizes, ratio, threshold)
