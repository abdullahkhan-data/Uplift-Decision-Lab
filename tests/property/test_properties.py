"""Property-based tests (Hypothesis) for metric invariants and optimiser guarantees."""

from __future__ import annotations

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from uplift_lab.decision import optimize_allocation, reserve_holdout
from uplift_lab.metrics import qini_coefficient, qini_curve, uplift_at_k, uplift_curve

# ------------------------------------------------------------------ strategies


@st.composite
def binary_experiments(draw: st.DrawFn, max_n: int = 60) -> tuple[np.ndarray, ...]:
    n = draw(st.integers(4, max_n))
    y = draw(arrays(np.float64, n, elements=st.sampled_from([0.0, 1.0])))
    w = draw(arrays(np.int64, n, elements=st.integers(0, 1)))
    assume(0 < w.sum() < n)
    score = draw(arrays(np.float64, n, elements=st.integers(-500, 500).map(lambda x: x / 100)))
    return y, w, score


@st.composite
def value_matrices(draw: st.DrawFn, max_n: int = 8, max_k: int = 3) -> np.ndarray:
    n = draw(st.integers(1, max_n))
    k = draw(st.integers(1, max_k))
    return draw(
        arrays(
            np.float64,
            (n, k),
            elements=st.floats(-5, 10, allow_nan=False).map(lambda x: round(x, 2)),
        )
    )


costs_for = st.floats(0.0, 5.0).map(lambda x: round(x, 2))


# ------------------------------------------------------------------ metrics


@given(binary_experiments())
def test_qini_curve_is_bounded_by_treated_count(data: tuple[np.ndarray, ...]) -> None:
    y, w, s = data
    curve = qini_curve(y, w, s)
    order = np.argsort(-s, kind="stable")
    n_t = np.r_[0, np.cumsum(w[order])][curve.n_targeted]
    assert np.all(np.abs(curve.value) <= n_t + 1e-9)
    assert curve.value[0] == 0.0
    assert curve.n_targeted[-1] == len(y)


@given(binary_experiments())
def test_uplift_curve_end_is_total_difference_in_means(data: tuple[np.ndarray, ...]) -> None:
    y, w, s = data
    end = uplift_curve(y, w, s).value[-1]
    expected = (y[w == 1].mean() - y[w == 0].mean()) * len(y)
    assert np.isclose(end, expected)


@given(binary_experiments())
def test_qini_coefficient_is_rank_based(data: tuple[np.ndarray, ...]) -> None:
    y, w, s = data
    assert np.isclose(qini_coefficient(y, w, s), qini_coefficient(y, w, 3 * s + 7))
    assert np.isclose(qini_coefficient(y, w, s), qini_coefficient(y, w, np.exp(s / 5)))


@given(binary_experiments())
def test_qini_coefficient_ignores_row_order(data: tuple[np.ndarray, ...]) -> None:
    y, w, s = data
    perm = np.random.default_rng(len(y)).permutation(len(y))
    s_unique = s + np.arange(len(s)) * 1e-6  # break ties so row order cannot matter
    assert np.isclose(
        qini_coefficient(y, w, s_unique), qini_coefficient(y[perm], w[perm], s_unique[perm])
    )


@given(binary_experiments())
def test_oracle_ranking_is_never_beaten_on_qini_area(data: tuple[np.ndarray, ...]) -> None:
    y, w, s = data
    oracle = y * w - y * (1 - w)
    model = qini_curve(y, w, s).area_above_random()
    best = qini_curve(y, w, oracle).area_above_random()
    assert model <= best + 1e-9


@given(binary_experiments(), st.floats(0.05, 1.0))
def test_uplift_at_k_is_bounded_for_binary_outcomes(data: tuple[np.ndarray, ...], k: float) -> None:
    y, w, s = data
    try:
        value = uplift_at_k(y, w, s, k)
    except ValueError:
        return
    assert -1.0 <= value <= 1.0


# ------------------------------------------------------------------ optimiser


@given(value_matrices(), st.lists(costs_for, min_size=3, max_size=3), st.floats(0, 20))
def test_greedy_never_exceeds_budget_and_is_bounded_by_exact(
    v: np.ndarray, costs: list[float], budget: float
) -> None:
    c = np.array(costs[: v.shape[1]])
    greedy = optimize_allocation(v, c, budget=budget, method="greedy")
    exact = optimize_allocation(v, c, budget=budget, method="exact")
    for alloc in (greedy, exact):
        assert alloc.total_cost <= budget + 1e-6
        assert alloc.assignment.min() >= 0 and alloc.assignment.max() <= v.shape[1]
        rows = np.flatnonzero(alloc.assignment > 0)
        assert np.all(v[rows, alloc.assignment[rows] - 1] > 0)  # only beneficial actions
    assert greedy.objective <= exact.objective + 1e-6
    assert greedy.upper_bound is not None
    assert exact.objective <= greedy.upper_bound + 1e-6
    # LP-greedy guarantee: within one (largest) item of the LP bound.
    assert greedy.objective >= greedy.upper_bound - max(float(v.max()), 0.0) - 1e-6


@given(value_matrices(), st.integers(0, 8), st.lists(costs_for, min_size=3, max_size=3))
def test_capacity_only_greedy_is_exact(v: np.ndarray, cap: int, costs: list[float]) -> None:
    c = np.array(costs[: v.shape[1]])
    greedy = optimize_allocation(v, c, capacity=cap, method="greedy")
    exact = optimize_allocation(v, c, capacity=cap, method="exact")
    assert greedy.n_targeted <= cap
    assert np.isclose(greedy.objective, exact.objective, atol=1e-6)


@given(
    arrays(np.float64, st.integers(1, 30), elements=st.floats(-3, 10, allow_nan=False)),
    st.floats(0.1, 3.0),
    st.floats(0, 40),
)
def test_single_treatment_uniform_cost_greedy_equals_exact(
    v: np.ndarray, cost: float, budget: float
) -> None:
    values = v.reshape(-1, 1)
    greedy = optimize_allocation(values, np.array([cost]), budget=budget, method="greedy")
    exact = optimize_allocation(values, np.array([cost]), budget=budget, method="exact")
    assert np.isclose(greedy.objective, exact.objective, atol=1e-6)


@given(
    value_matrices(),
    st.lists(costs_for, min_size=3, max_size=3),
    st.floats(0, 15),
    st.floats(0, 15),
)
def test_exact_value_is_monotone_in_budget(
    v: np.ndarray, costs: list[float], b1: float, b2: float
) -> None:
    c = np.array(costs[: v.shape[1]])
    lo, hi = sorted((b1, b2))
    small = optimize_allocation(v, c, budget=lo, method="exact")
    large = optimize_allocation(v, c, budget=hi, method="exact")
    assert small.objective <= large.objective + 1e-6


@given(
    value_matrices(),
    st.lists(costs_for, min_size=3, max_size=3),
    st.integers(0, 8),
    st.floats(0, 20),
)
def test_budget_and_capacity_together_are_respected(
    v: np.ndarray, costs: list[float], cap: int, budget: float
) -> None:
    c = np.array(costs[: v.shape[1]])
    for method in ("greedy", "exact"):
        alloc = optimize_allocation(v, c, budget=budget, capacity=cap, method=method)
        assert alloc.total_cost <= budget + 1e-6
        assert alloc.n_targeted <= cap


# ------------------------------------------------------------------ guardrails


@given(arrays(np.int64, st.integers(1, 200), elements=st.integers(0, 3)), st.floats(0, 1))
def test_holdout_fraction_is_respected_per_arm(assignment: np.ndarray, fraction: float) -> None:
    plan = reserve_holdout(assignment, fraction, seed=0)
    for arm in range(1, 4):
        n_arm = int((assignment == arm).sum())
        assert int((plan.intended[plan.holdout] == arm).sum()) == round(n_arm * fraction)
    assert np.all(plan.assignment <= assignment)
