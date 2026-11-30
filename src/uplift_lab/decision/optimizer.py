"""Budget- and capacity-constrained targeting across one or more treatments.

Problem (a multiple-choice knapsack). Given net values ``v[i, k]`` and per-contact
costs ``c[k]``, choose ``x[i, k] in {0, 1}`` to

    maximise   sum_ik v[i, k] x[i, k]
    subject to sum_k x[i, k] <= 1                  (one action per customer)
               sum_ik c[k] x[i, k] <= budget       (optional)
               sum_ik x[i, k] <= capacity          (optional, total contacts)
               sum_i x[i, k] <= arm_capacity[k]    (optional, per treatment)

Solvers:

* ``greedy`` - O(n K log(n K)). Without a budget it is exact (each customer's best
  positive action, then the top ``capacity`` customers). With a budget it is the
  classic LP-greedy for the multiple-choice knapsack (Sinha & Zoltners, 1979): build
  each customer's upper convex hull of (cost, value) options, sort the hull
  increments by value per unit cost and take them while they fit. The LP relaxation
  optimum is reported as an upper bound, so the optimality gap is always known.
* ``exact`` - mixed-integer programme solved with HiGHS via ``scipy.optimize.milp``.
  Intended for small and medium problems and for verifying the greedy solver.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack

from uplift_lab._types import ArrayLike, BoolArray, FloatArray, IntArray
from uplift_lab._validation import as_float_matrix, as_float_vector

Method = Literal["greedy", "exact", "auto"]
EXACT_AUTO_LIMIT = 20_000  # decision variables


@dataclass(frozen=True)
class Allocation:
    """Result of the targeting optimiser.

    Attributes:
        assignment: Arm per customer; ``0`` means "do not contact".
        objective: Total expected net value of the assignment.
        total_cost: Total contact cost.
        method: Solver used.
        upper_bound: Proven upper bound on the optimum (LP relaxation), if available.
    """

    assignment: IntArray
    objective: float
    total_cost: float
    method: str
    upper_bound: float | None = None
    constraints: dict[str, float | None] = field(default_factory=dict)

    @property
    def n_targeted(self) -> int:
        """Number of customers contacted."""
        return int((self.assignment > 0).sum())

    @property
    def optimality_gap(self) -> float | None:
        """Relative gap to the upper bound (``0`` = proven optimal)."""
        if self.upper_bound is None:
            return None
        if self.upper_bound <= 0:
            return 0.0
        return max(0.0, (self.upper_bound - self.objective) / self.upper_bound)

    def counts(self, n_treatments: int) -> list[int]:
        """Customers per arm ``0..K``."""
        return [int(c) for c in np.bincount(self.assignment, minlength=n_treatments + 1)]


def _prepare(
    values: ArrayLike,
    costs: ArrayLike,
    eligible: BoolArray | None,
    budget: float | None,
    capacity: int | None,
    arm_capacity: Sequence[int | None] | None,
) -> tuple[FloatArray, FloatArray]:
    v = as_float_matrix(values, name="values").copy()
    c = as_float_vector(costs, name="costs")
    if c.shape != (v.shape[1],):
        raise ValueError("costs must have one entry per treatment column of values")
    if np.any(c < 0):
        raise ValueError("costs must be non-negative")
    if budget is not None and budget < 0:
        raise ValueError("budget must be non-negative")
    if capacity is not None and capacity < 0:
        raise ValueError("capacity must be non-negative")
    if arm_capacity is not None and len(arm_capacity) != v.shape[1]:
        raise ValueError("arm_capacity must have one entry per treatment")
    if eligible is not None:
        if eligible.shape != (v.shape[0],):
            raise ValueError("eligible must have one entry per customer")
        v[~eligible] = -np.inf
    return v, c


def _finish(
    assignment: IntArray,
    v: FloatArray,
    c: FloatArray,
    method: str,
    upper_bound: float | None,
    constraints: dict[str, float | None],
) -> Allocation:
    rows = np.flatnonzero(assignment > 0)
    k = assignment[rows] - 1
    return Allocation(
        assignment=assignment,
        objective=float(v[rows, k].sum()),
        total_cost=float(c[k].sum()),
        method=method,
        upper_bound=upper_bound,
        constraints=constraints,
    )


def _hull_increments(
    v: FloatArray, c: FloatArray
) -> tuple[IntArray, IntArray, IntArray, FloatArray, FloatArray]:
    """Upper-convex-hull increments of every customer's (cost, value) options.

    Returns arrays (customer, from_arm, to_arm, delta_cost, delta_value).
    """
    cust: list[int] = []
    src: list[int] = []
    dst: list[int] = []
    d_cost: list[float] = []
    d_val: list[float] = []
    order = np.argsort(c, kind="stable")
    for i in np.flatnonzero((v > 0).any(axis=1)):
        # Positive options sorted by cost; keep only strictly value-improving ones.
        hull: list[tuple[float, float, int]] = [(0.0, 0.0, 0)]
        for k in order:
            val = float(v[i, k])
            if val <= hull[-1][1]:
                continue
            point = (float(c[k]), val, int(k) + 1)
            if point[0] == hull[-1][0] and len(hull) > 1:
                hull.pop()  # same cost, higher value (the "no action" origin is kept)
            # Pop points that fall on or under the segment to the new point.
            while len(hull) >= 2:
                (c1, v1, _), (c2, v2, _) = hull[-2], hull[-1]
                if (v2 - v1) * (point[0] - c1) <= (point[1] - v1) * (c2 - c1):
                    hull.pop()
                else:
                    break
            hull.append(point)
        for (c1, v1, a1), (c2, v2, a2) in itertools.pairwise(hull):
            cust.append(int(i))
            src.append(a1)
            dst.append(a2)
            d_cost.append(c2 - c1)
            d_val.append(v2 - v1)
    return (
        np.asarray(cust, dtype=np.int64),
        np.asarray(src, dtype=np.int64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(d_cost, dtype=np.float64),
        np.asarray(d_val, dtype=np.float64),
    )


def _arm_caps(arm_capacity: Sequence[int | None] | None, n_k: int) -> list[float]:
    return [np.inf if a is None else float(a) for a in (arm_capacity or [None] * n_k)]


def _unlimited(arm_capacity: Sequence[int | None] | None) -> bool:
    return arm_capacity is None or all(a is None for a in arm_capacity)


def _greedy_capacity(
    v: FloatArray, capacity: int | None, arm_capacity: Sequence[int | None] | None
) -> tuple[IntArray, float | None]:
    """No budget: rank customers by their best positive action (exact without arm caps)."""
    n, n_k = v.shape
    assignment = np.zeros(n, dtype=np.int64)
    arm_cap = _arm_caps(arm_capacity, n_k)
    arm_count = np.zeros(n_k + 1)
    cap = np.inf if capacity is None else float(capacity)
    best = v.argmax(axis=1)
    best_val = v[np.arange(n), best]
    taken = 0
    for i in np.argsort(-best_val, kind="stable"):
        if best_val[i] <= 0 or taken >= cap:
            break
        # Best arm with spare capacity (always the overall best when arms are uncapped).
        options = [
            j + 1
            for j in np.argsort(-v[i], kind="stable")
            if v[i, j] > 0 and arm_count[j + 1] + 1 <= arm_cap[j]
        ]
        if not options:
            continue
        assignment[i] = options[0]
        arm_count[options[0]] += 1
        taken += 1
    bound = float(np.sort(np.clip(best_val, 0, None))[::-1][: int(min(cap, n))].sum())
    return assignment, bound if _unlimited(arm_capacity) else None


def _greedy_budget(
    v: FloatArray,
    c: FloatArray,
    budget: float,
    capacity: int | None,
    arm_capacity: Sequence[int | None] | None,
) -> tuple[IntArray, float | None]:
    """LP-greedy over convex-hull increments, ordered by value per unit cost."""
    n, n_k = v.shape
    assignment = np.zeros(n, dtype=np.int64)
    arm_cap = _arm_caps(arm_capacity, n_k)
    arm_count = np.zeros(n_k + 1)
    cap = np.inf if capacity is None else float(capacity)
    cust, src, dst, d_cost, d_val = _hull_increments(v, c)
    safe_cost = np.where(d_cost > 0, d_cost, 1.0)
    eff = np.where(d_cost > 0, d_val / safe_cost, np.inf)
    # Highest value per unit cost first; ties prefer the larger increment.
    order = np.lexsort((src, cust, -d_val, -eff))
    spent = 0.0
    taken = 0
    for j in order:
        i, a, b = int(cust[j]), int(src[j]), int(dst[j])
        fits = (
            assignment[i] == a  # earlier increments of this customer were taken
            and spent + d_cost[j] <= budget + 1e-9
            and (a != 0 or taken + 1 <= cap)
            and arm_count[b] + 1 <= arm_cap[b - 1]
        )
        if not fits:
            continue
        assignment[i] = b
        spent += float(d_cost[j])
        arm_count[b] += 1
        arm_count[a] -= 1
        taken += a == 0

    if capacity is not None or not _unlimited(arm_capacity):
        return assignment, None
    # LP relaxation optimum: take increments in efficiency order, the last one fractionally.
    cum_cost = np.cumsum(d_cost[order])
    full = cum_cost <= budget + 1e-9
    bound = float(d_val[order][full].sum())
    if not full.all():
        j = int(np.argmin(full))
        prev = float(cum_cost[j - 1]) if j > 0 else 0.0
        bound += float(d_val[order][j]) * (budget - prev) / float(d_cost[order][j])
    return assignment, bound


def _exact(
    v: FloatArray,
    c: FloatArray,
    budget: float | None,
    capacity: int | None,
    arm_capacity: Sequence[int | None] | None,
) -> IntArray:
    n = v.shape[0]
    rows, cols = np.nonzero(v > 0)  # only beneficial options can be optimal
    assignment = np.zeros(n, dtype=np.int64)
    m = len(rows)
    if m == 0:
        return assignment
    var = np.arange(m)
    blocks = [coo_matrix((np.ones(m), (rows, var)), shape=(n, m))]
    upper = [np.ones(n)]
    if budget is not None:
        blocks.append(coo_matrix(c[cols].reshape(1, -1)))
        upper.append(np.array([budget]))
    if capacity is not None:
        blocks.append(coo_matrix(np.ones((1, m))))
        upper.append(np.array([float(capacity)]))
    if arm_capacity is not None:
        for k, cap_k in enumerate(arm_capacity):
            if cap_k is not None:
                blocks.append(coo_matrix((cols == k).astype(float).reshape(1, -1)))
                upper.append(np.array([float(cap_k)]))
    A = csr_matrix(vstack(blocks))
    ub = np.concatenate(upper)
    res = milp(
        c=-v[rows, cols],
        constraints=LinearConstraint(A, -np.inf, ub),
        integrality=np.ones(m),
        bounds=Bounds(0, 1),
        options={"mip_rel_gap": 1e-9},
    )
    if res.x is None:  # pragma: no cover - the zero solution is always feasible
        raise RuntimeError(f"MILP solver failed: {res.message}")
    chosen = res.x > 0.5
    assignment[rows[chosen]] = cols[chosen] + 1
    return assignment


def optimize_allocation(
    values: ArrayLike,
    costs: ArrayLike,
    *,
    budget: float | None = None,
    capacity: int | None = None,
    arm_capacity: Sequence[int | None] | None = None,
    eligible: BoolArray | None = None,
    method: Method = "auto",
) -> Allocation:
    """Choose who gets which treatment to maximise expected net value.

    Args:
        values: Net value ``v[i, k]`` of treatment ``k`` for customer ``i``, shape
            ``(n, K)``. Only positive values are ever selected.
        costs: Per-contact cost of each treatment, shape ``(K,)``.
        budget: Maximum total cost.
        capacity: Maximum number of customers contacted.
        arm_capacity: Maximum contacts per treatment (``None`` entries are unlimited).
        eligible: Customers that may be contacted (exclusion rules applied upstream).
        method: ``"greedy"``, ``"exact"`` or ``"auto"`` (exact when the problem has at
            most 20,000 candidate variables, greedy otherwise).
    """
    v, c = _prepare(values, costs, eligible, budget, capacity, arm_capacity)
    constraints: dict[str, float | None] = {
        "budget": budget,
        "capacity": None if capacity is None else float(capacity),
    }
    if method == "auto":
        method = "exact" if int((v > 0).sum()) <= EXACT_AUTO_LIMIT else "greedy"
    if method == "greedy":
        if budget is None:
            assignment, bound = _greedy_capacity(v, capacity, arm_capacity)
        else:
            assignment, bound = _greedy_budget(v, c, budget, capacity, arm_capacity)
        return _finish(assignment, v, c, "greedy", bound, constraints)
    if method == "exact":
        assignment = _exact(v, c, budget, capacity, arm_capacity)
        alloc = _finish(assignment, v, c, "exact", None, constraints)
        return Allocation(
            alloc.assignment,
            alloc.objective,
            alloc.total_cost,
            "exact",
            alloc.objective,
            constraints,
        )
    raise ValueError(f"unknown method {method!r}")


def next_best_action(values: ArrayLike) -> IntArray:
    """Unconstrained next-best-action: each customer's highest positive-value treatment."""
    v = as_float_matrix(values, name="values")
    best = v.argmax(axis=1)
    return np.where(v[np.arange(v.shape[0]), best] > 0, best + 1, 0).astype(np.int64)
