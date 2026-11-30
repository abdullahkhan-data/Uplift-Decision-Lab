from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from uplift_lab.decision import (
    ExclusionRule,
    TreatmentEconomics,
    apply_exclusions,
    budget_frontier,
    costs_of,
    design_holdout,
    fairness_report,
    minimum_detectable_effect,
    net_values,
    next_best_action,
    optimize_allocation,
    power_means,
    reserve_holdout,
    sample_size_means,
    sample_size_proportions,
    sensitivity_grid,
    simulate_campaign,
    tornado,
)

ECON = [TreatmentEconomics("A", 1.0, 0.5), TreatmentEconomics("B", 2.0, 0.5)]
UPLIFT = np.array([[10.0, 0.0], [5.0, 20.0], [1.0, 1.0]])


def brute_force(
    values: np.ndarray, costs: np.ndarray, budget: float | None, capacity: int | None
) -> float:
    """Enumerate every assignment (tiny problems only)."""
    n, k = values.shape
    best = 0.0
    for combo in itertools.product(range(k + 1), repeat=n):
        arm = np.array(combo)
        rows = np.flatnonzero(arm > 0)
        cost = costs[arm[rows] - 1].sum()
        if budget is not None and cost > budget + 1e-9:
            continue
        if capacity is not None and len(rows) > capacity:
            continue
        best = max(best, float(values[rows, arm[rows] - 1].sum()))
    return best


class TestEconomics:
    def test_net_values_hand_computed(self) -> None:
        v = net_values(UPLIFT, ECON)
        assert v.tolist() == [[4.0, -2.0], [1.5, 8.0], [-0.5, -1.5]]
        assert costs_of(ECON).tolist() == [1.0, 2.0]
        with pytest.raises(ValueError, match="economics entries"):
            net_values(UPLIFT, ECON[:1])

    def test_simulate_campaign_hand_computed(self) -> None:
        out = simulate_campaign(UPLIFT, np.array([1, 2, 0]), ECON)
        assert out.n_targeted == 2
        assert out.n_by_arm == {"A": 1, "B": 1}
        assert out.incremental_outcome == pytest.approx(30.0)
        assert out.incremental_value == pytest.approx(15.0)
        assert out.total_cost == pytest.approx(3.0)
        assert out.profit == pytest.approx(12.0)
        assert out.roi == pytest.approx(4.0)
        masked = simulate_campaign(UPLIFT, np.array([1, 2, 0]), ECON, mask=np.array([1, 0, 1]) > 0)
        assert masked.n_targeted == 1
        empty = simulate_campaign(UPLIFT, np.zeros(3, dtype=int), ECON)
        assert np.isnan(empty.roi)
        assert empty.to_dict()["n_targeted"] == 0

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="cost_per_contact"):
            TreatmentEconomics("x", -1.0)
        with pytest.raises(ValueError, match="value_per_unit"):
            TreatmentEconomics("x", 1.0, -0.1)
        with pytest.raises(ValueError, match="same number of rows"):
            simulate_campaign(UPLIFT, np.array([1, 0]), ECON)
        with pytest.raises(ValueError, match="disagree"):
            simulate_campaign(UPLIFT, np.array([3, 0, 0]), ECON)


class TestOptimizer:
    def test_unconstrained_is_next_best_action(self) -> None:
        v = net_values(UPLIFT, ECON)
        alloc = optimize_allocation(v, costs_of(ECON), method="greedy")
        assert alloc.assignment.tolist() == [1, 2, 0]
        assert next_best_action(v).tolist() == [1, 2, 0]
        assert alloc.objective == pytest.approx(12.0)
        assert alloc.optimality_gap == pytest.approx(0.0)

    def test_budget_hand_case(self) -> None:
        # Budget 2: either B for customer 1 (value 8) or A for both 0 and 1 (4 + 1.5).
        v = net_values(UPLIFT, ECON)
        for method in ("greedy", "exact"):
            alloc = optimize_allocation(v, costs_of(ECON), budget=2.0, method=method)
            assert alloc.objective == pytest.approx(8.0)
            assert alloc.total_cost <= 2.0

    def test_greedy_can_be_suboptimal_but_bound_holds(self) -> None:
        # Classic knapsack trap: one efficient small item blocks a large valuable one.
        v = np.array([[2.0], [9.0]])
        c = np.array([1.0])
        # Equal costs: greedy is exact. Make costs differ via two arms.
        v2 = np.array([[2.0, -1.0], [-1.0, 9.0]])
        c2 = np.array([1.0, 10.0])
        greedy = optimize_allocation(v2, c2, budget=10.0, method="greedy")
        exact = optimize_allocation(v2, c2, budget=10.0, method="exact")
        assert exact.objective == pytest.approx(9.0)
        assert greedy.objective == pytest.approx(2.0)
        assert greedy.upper_bound is not None
        assert exact.objective <= greedy.upper_bound + 1e-9
        assert greedy.optimality_gap is not None and greedy.optimality_gap > 0
        assert optimize_allocation(v, c, budget=1.0).objective == pytest.approx(9.0)

    def test_capacity_and_arm_capacity(self) -> None:
        v = np.array([[5.0, 6.0], [4.0, 7.0], [3.0, 1.0]])
        c = np.array([1.0, 1.0])
        alloc = optimize_allocation(v, c, capacity=2, method="greedy")
        assert alloc.assignment.tolist() == [0, 2, 0] or alloc.objective == pytest.approx(13.0)
        assert alloc.objective == pytest.approx(13.0)
        exact = optimize_allocation(v, c, capacity=2, arm_capacity=[None, 1], method="exact")
        greedy = optimize_allocation(v, c, capacity=2, arm_capacity=[None, 1], method="greedy")
        assert exact.objective == pytest.approx(5.0 + 7.0)
        assert (greedy.assignment == 2).sum() <= 1
        assert greedy.objective <= exact.objective + 1e-9
        assert greedy.upper_bound is None
        both = optimize_allocation(v, c, budget=2.0, capacity=1, arm_capacity=[1, 1])
        assert both.n_targeted <= 1

    def test_eligibility_and_zero_cost_options(self) -> None:
        v = np.array([[5.0, 1.0], [4.0, 2.0]])
        c = np.array([0.0, 1.0])
        alloc = optimize_allocation(
            v, c, budget=0.0, eligible=np.array([True, False]), method="greedy"
        )
        assert alloc.assignment.tolist() == [1, 0]
        assert alloc.total_cost == 0.0

    def test_all_negative_values_target_no_one(self) -> None:
        v = -np.ones((5, 2))
        for method in ("greedy", "exact"):
            alloc = optimize_allocation(v, np.ones(2), budget=10, method=method)
            assert alloc.n_targeted == 0
            assert alloc.counts(2) == [5, 0, 0]

    def test_auto_switches_to_greedy_for_large_problems(self) -> None:
        rng = np.random.default_rng(0)
        small = optimize_allocation(rng.normal(size=(50, 2)), np.ones(2), budget=10)
        assert small.method == "exact"
        large = optimize_allocation(rng.normal(size=(30000, 2)) + 1, np.ones(2), budget=100)
        assert large.method == "greedy"
        assert large.total_cost <= 100

    def test_validation(self) -> None:
        v = np.ones((2, 2))
        with pytest.raises(ValueError, match="one entry per treatment"):
            optimize_allocation(v, np.ones(3))
        with pytest.raises(ValueError, match="non-negative"):
            optimize_allocation(v, -np.ones(2))
        with pytest.raises(ValueError, match="budget"):
            optimize_allocation(v, np.ones(2), budget=-1)
        with pytest.raises(ValueError, match="capacity"):
            optimize_allocation(v, np.ones(2), capacity=-1)
        with pytest.raises(ValueError, match="arm_capacity"):
            optimize_allocation(v, np.ones(2), arm_capacity=[1])
        with pytest.raises(ValueError, match="eligible"):
            optimize_allocation(v, np.ones(2), eligible=np.ones(3, dtype=bool))
        with pytest.raises(ValueError, match="unknown method"):
            optimize_allocation(v, np.ones(2), method="annealing")  # type: ignore[arg-type]

    def test_exact_matches_brute_force(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(15):
            v = rng.normal(1, 2, size=(5, 2))
            c = rng.uniform(0.5, 3, size=2)
            budget = float(rng.uniform(1, 8))
            exact = optimize_allocation(v, c, budget=budget, capacity=3, method="exact")
            assert exact.objective == pytest.approx(brute_force(v, c, budget, 3))


class TestGuardrails:
    frame = pd.DataFrame({"recency": [1, 5, 12, 3], "channel": ["Web", "Phone", "Web", "Multi"]})

    def test_exclusions(self) -> None:
        rules = [
            ExclusionRule("lapsed", "recency", ">=", 12),
            ExclusionRule("phone-only", "channel", "in", ["Phone"]),
        ]
        report = apply_exclusions(self.frame, rules)
        assert report.eligible.tolist() == [True, False, False, True]
        assert report.excluded_by_rule == {"lapsed": 1, "phone-only": 1}
        assert report.n_excluded == 2
        keep_web = apply_exclusions(
            self.frame, [ExclusionRule("web", "channel", "not in", ["Web"])]
        )
        assert keep_web.eligible.tolist() == [True, False, True, False]
        for op in ("==", "!=", "<", "<=", ">"):
            ExclusionRule("r", "recency", op, 3).mask(self.frame)

    def test_exclusion_errors(self) -> None:
        with pytest.raises(KeyError, match="unknown column"):
            ExclusionRule("r", "age", ">", 1).mask(self.frame)
        with pytest.raises(ValueError, match="unsupported operator"):
            ExclusionRule("r", "recency", "~", 1).mask(self.frame)  # type: ignore[arg-type]

    def test_holdout_is_proportional_per_arm(self) -> None:
        assignment = np.array([1] * 100 + [2] * 50 + [0] * 30)
        plan = reserve_holdout(assignment, 0.1, seed=0)
        assert plan.holdout.sum() == 15
        assert plan.n_holdout_by_arm(2) == [10, 5]
        assert np.all(plan.assignment[plan.holdout] == 0)
        assert np.all(plan.intended[plan.holdout] > 0)
        assert np.array_equal(plan.assignment[~plan.holdout], assignment[~plan.holdout])
        assert reserve_holdout(assignment, 0.0).holdout.sum() == 0
        with pytest.raises(ValueError, match="holdout fraction"):
            reserve_holdout(assignment, 1.5)

    def test_fairness_report(self) -> None:
        assignment = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        groups = np.array(["N", "N", "N", "N", "S", "S", "S", "S"])
        rep = fairness_report(assignment, groups, attribute="region")
        assert rep.rates == {"N": 0.5, "S": 0.25}
        assert rep.ratio == pytest.approx(0.5)
        assert not rep.passed
        assert rep.to_dict()["passed"] is False
        small = fairness_report(assignment, groups, min_group_size=5)
        assert np.isnan(small.ratio) and small.passed
        with pytest.raises(ValueError, match="same length"):
            fairness_report(assignment, groups[:3])


class TestExperimentDesign:
    def test_two_proportions_matches_reference(self) -> None:
        # R: power.prop.test(p1 = .10, p2 = .12, power = .8) -> n = 3840.6 per group.
        ss = sample_size_proportions(0.10, 0.12)
        assert ss.n_control == 3841 and ss.n_treatment == 3841
        assert ss.total == 7682
        assert ss.to_dict()["total"] == 7682
        unequal = sample_size_proportions(0.10, 0.12, ratio=3.0)
        assert unequal.n_treatment == pytest.approx(3 * unequal.n_control, abs=3)
        assert unequal.n_control < 3841

    def test_means_matches_closed_form(self) -> None:
        # 2 * (1.95996 + 0.84162)^2 / 0.5^2 = 62.79 -> 63 per group.
        ss = sample_size_means(0.5, 1.0)
        assert ss.n_control == 63
        assert power_means(0.5, 1.0, 63, 63) == pytest.approx(0.8, abs=0.01)
        mde = minimum_detectable_effect(1.0, 63, 63)
        assert mde == pytest.approx(0.5, abs=0.005)

    def test_holdout_design(self) -> None:
        design = design_holdout(20000, expected_effect=0.5, sd=10.0)
        assert design.power_at_expected_effect >= 0.8
        assert 0 < design.holdout_fraction <= 0.5
        assert design.n_treated + design.n_holdout == 20000
        # One step smaller would be under-powered.
        smaller = design_holdout(20000, 0.5, 10.0, holdout_fraction=design.holdout_fraction - 0.005)
        assert smaller.power_at_expected_effect < 0.8
        capped = design_holdout(100, expected_effect=0.01, sd=10.0)
        assert capped.holdout_fraction == 0.5
        assert design.to_dict()["n_targeted"] == 20000

    @pytest.mark.parametrize(
        "call",
        [
            lambda: sample_size_proportions(0.1, 0.1),
            lambda: sample_size_proportions(0, 0.1),
            lambda: sample_size_proportions(0.1, 0.2, ratio=0),
            lambda: sample_size_proportions(0.1, 0.2, alpha=2),
            lambda: sample_size_proportions(0.1, 0.2, power=1),
            lambda: sample_size_means(0, 1),
            lambda: power_means(1, 0, 1, 1),
            lambda: minimum_detectable_effect(1, 0, 1),
            lambda: design_holdout(2, 1, 1),
            lambda: design_holdout(100, 1, 1, holdout_fraction=1.0),
        ],
    )
    def test_validation(self, call: object) -> None:
        with pytest.raises(ValueError):  # noqa: PT011
            call()  # type: ignore[operator]


class TestSensitivity:
    rng = np.random.default_rng(0)
    tau = np.column_stack([rng.normal(5, 5, 400), rng.normal(8, 6, 400)])

    def test_frontier_profit_equals_plan_objective_and_respects_budget(self) -> None:
        rows = budget_frontier(self.tau, ECON, [0, 50, 100, 1000])
        assert rows[0].n_targeted == 0
        for row in rows:
            assert row.budget is not None and row.total_cost <= row.budget + 1e-9
            assert row.profit == pytest.approx(row.incremental_value - row.total_cost)
        assert [r.profit for r in rows] == sorted(r.profit for r in rows)

    def test_grid_responds_to_costs(self) -> None:
        rows = sensitivity_grid(
            self.tau, ECON, budget=None, cost_multipliers=(1.0, 4.0), value_multipliers=(1.0,)
        )
        cheap, expensive = rows
        assert expensive.n_targeted < cheap.n_targeted
        assert expensive.profit < cheap.profit
        assert cheap.to_dict()["label"] == "cost x1, value x1"

    def test_tornado_holds_plan_fixed(self) -> None:
        bars = tornado(self.tau, ECON, budget=200.0)
        assert set(bars) == {"cost_per_contact", "value_per_unit", "uplift"}
        low_cost, high_cost = bars["cost_per_contact"]
        assert low_cost.n_targeted == high_cost.n_targeted
        assert low_cost.profit > high_cost.profit
        low_u, high_u = bars["uplift"]
        assert high_u.profit - low_u.profit == pytest.approx(0.4 * high_u.incremental_value / 1.2)
        with pytest.raises(ValueError, match="swing"):
            tornado(self.tau, ECON, budget=1.0, swing=1.5)
