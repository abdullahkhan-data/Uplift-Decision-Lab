"""Metrics checked against small hand-computed cases and the synthetic ground truth."""

from __future__ import annotations

import numpy as np
import pytest

from uplift_lab.data import UpliftDataset, make_synthetic
from uplift_lab.metrics import (
    Estimate,
    auuc,
    bootstrap,
    calibration_by_bin,
    calibration_slope,
    constant_policy,
    evaluate_uplift,
    perfect_qini_curve,
    policy_gain,
    policy_scores,
    policy_value,
    qini_auc,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
    uplift_curve,
)
from uplift_lab.metrics.curves import top_k_size, trapezoid

# A six-customer example worked out by hand in the comments below.
Y = np.array([1, 0, 1, 0, 1, 0], dtype=float)
W = np.array([1, 1, 0, 0, 1, 0])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


class TestCurvesHandComputed:
    def test_qini_curve_values(self) -> None:
        # n=1: Rt=1, nc=0 -> 1 | n=2: 1 | n=3: 1 - 1*2/1 = -1 | n=4: 1 - 1*2/2 = 0
        # n=5: 2 - 1*3/2 = 0.5 | n=6: 2 - 1*3/3 = 1
        curve = qini_curve(Y, W, S)
        assert curve.n_targeted.tolist() == [0, 1, 2, 3, 4, 5, 6]
        assert curve.value.tolist() == pytest.approx([0, 1, 1, -1, 0, 0.5, 1])

    def test_uplift_curve_values(self) -> None:
        # U(n) = (Rt/nt - Rc/nc) * n
        curve = uplift_curve(Y, W, S)
        expected = [0, 1, 1, (0.5 - 1) * 3, 0, (2 / 3 - 1 / 2) * 5, (2 / 3 - 1 / 3) * 6]
        assert curve.value.tolist() == pytest.approx(expected)

    def test_qini_areas_and_coefficient(self) -> None:
        # Model area: (1/36) * sum of trapezoid heights = 2/36; random area = 1/12 = 3/36.
        assert qini_auc(Y, W, S) == pytest.approx(2 / 36 - 3 / 36)
        # Oracle ranking scores (1, 0, -1, 0, 1, 0): ties {0,4}, {1,3,5}, {2}
        perfect = perfect_qini_curve(Y, W)
        assert perfect.n_targeted.tolist() == [0, 2, 5, 6]
        assert perfect.value.tolist() == pytest.approx([0, 2, 2, 1])
        assert perfect.area_above_random() == pytest.approx(6.5 / 36)
        assert qini_coefficient(Y, W, S) == pytest.approx(-1 / 6.5)

    def test_oracle_scores_reach_coefficient_one(self) -> None:
        oracle = Y * W - Y * (1 - W)
        assert qini_coefficient(Y, W, oracle) == pytest.approx(1.0)
        assert auuc(Y, W, oracle) == pytest.approx(1.0)

    def test_ties_are_evaluated_at_group_ends_only(self) -> None:
        tied = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        curve = qini_curve(Y, W, tied)
        assert curve.n_targeted.tolist() == [0, 3, 6]
        # Top-3 group: Rt=1 (nt=2), Rc=1 (nc=1) -> 1 - 2 = -1.
        assert curve.value.tolist() == pytest.approx([0, -1, 1])
        # A constant score is random targeting: zero area above the diagonal.
        flat = qini_curve(Y, W, np.zeros(6))
        assert flat.area_above_random() == pytest.approx(0.0)
        assert qini_coefficient(Y, W, np.zeros(6)) == pytest.approx(0.0)

    def test_order_invariance_of_input_rows(self) -> None:
        perm = np.array([3, 0, 5, 1, 4, 2])
        assert qini_coefficient(Y[perm], W[perm], S[perm]) == pytest.approx(
            qini_coefficient(Y, W, S)
        )

    def test_uplift_at_k(self) -> None:
        # Top 3 (k=0.5): y=(1,0,1), w=(1,1,0): treated mean 0.5, control mean 1.
        assert uplift_at_k(Y, W, S, k=0.5) == pytest.approx(-0.5)
        assert uplift_at_k(Y, W, S, k=1.0) == pytest.approx(2 / 3 - 1 / 3)
        with pytest.raises(ValueError, match="both treated and control"):
            uplift_at_k(Y, W, S, k=0.2)
        assert top_k_size(10, 0.3) == 3
        assert top_k_size(10, 0.01) == 1
        with pytest.raises(ValueError, match="k must be"):
            top_k_size(10, 0.0)

    def test_curve_helpers(self) -> None:
        curve = qini_curve(Y, W, S)
        assert curve.n_total == 6
        assert curve.interpolate([0.0, 1.0]).tolist() == pytest.approx([0.0, 1.0])
        assert trapezoid(np.array([1.0]), np.array([0.0])) == 0.0

    def test_input_validation(self) -> None:
        with pytest.raises(ValueError, match="binary"):
            qini_curve(Y, W * 2, S)
        with pytest.raises(ValueError, match="treated"):
            qini_curve(Y, np.zeros(6, dtype=int), S)
        with pytest.raises(ValueError, match="inconsistent"):
            qini_curve(Y, W, S[:3])

    def test_zero_effect_everywhere_gives_zero_normaliser(self) -> None:
        y = np.zeros(4)
        w = np.array([1, 0, 1, 0])
        assert qini_coefficient(y, w, np.arange(4.0)) == 0.0


class TestCurvesGroundTruth:
    def test_true_cate_beats_random_and_noise(self, revenue_data: UpliftDataset) -> None:
        ds = revenue_data
        pair = ds.treatment <= 1
        y, w = ds.outcome("spend")[pair], ds.treatment[pair]
        assert ds.true_effects is not None
        tau = ds.true_effects["spend"][pair, 0]
        noise = np.random.default_rng(0).normal(size=pair.sum())
        good = qini_coefficient(y, w, tau)
        assert good > 0.05
        assert good > qini_coefficient(y, w, noise) + 0.05
        assert auuc(y, w, tau) > auuc(y, w, -tau)

    def test_uplift_curve_end_equals_total_ate_estimate(self) -> None:
        ds = make_synthetic(4000, n_treatments=1, outcome="continuous", seed=3)
        y, w = ds.outcome("y"), ds.treatment
        curve = uplift_curve(y, w, np.zeros(len(y)))
        ate = y[w == 1].mean() - y[w == 0].mean()
        assert curve.value[-1] == pytest.approx(ate * len(y))


class TestBootstrap:
    def test_interval_contains_estimate_and_is_reproducible(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=500)
        strata = np.zeros(500, dtype=int)
        a = bootstrap(lambda i: float(x[i].mean()), strata, n_boot=300, seed=1)
        b = bootstrap(lambda i: float(x[i].mean()), strata, n_boot=300, seed=1)
        assert a == b
        assert a.lower < a.estimate < a.upper
        # Bootstrap SE of a mean is about sd / sqrt(n).
        assert (a.upper - a.lower) / 3.92 == pytest.approx(1 / np.sqrt(500), rel=0.2)
        assert a.contains(a.estimate)
        assert a.to_dict()["method"] == "percentile-bootstrap"

    def test_stratification_keeps_arm_sizes(self) -> None:
        strata = np.array([0] * 10 + [1] * 5)
        sizes: list[int] = []

        def stat(idx: np.ndarray) -> float:
            sizes.append(int((strata[idx] == 1).sum()))
            return 0.0

        with pytest.raises(ValueError, match="not finite"):
            bootstrap(lambda i: float("nan"), strata, n_boot=5)
        bootstrap(stat, strata, n_boot=20)
        assert set(sizes) == {5}

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="n_boot"):
            bootstrap(lambda i: 0.0, np.zeros(3, dtype=int), n_boot=1)
        with pytest.raises(ValueError, match="level"):
            bootstrap(lambda i: 0.0, np.zeros(3, dtype=int), level=1.5)


class TestCalibration:
    def test_hand_computed_two_bins(self) -> None:
        y = np.array([3.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        w = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        pred = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
        bins = calibration_by_bin(y, w, pred, n_bins=2)
        top, bottom = bins
        assert (top.n, top.n_treated, top.n_control) == (4, 2, 2)
        assert top.mean_predicted == pytest.approx(6.5)
        assert top.observed_uplift == pytest.approx(2.5 - 0.5)
        # Welch SE: var_t = 0.5, var_c = 0.5 -> sqrt(0.5/2 + 0.5/2)
        assert top.std_error == pytest.approx(np.sqrt(0.5))
        assert bottom.observed_uplift == pytest.approx(0.5 - 0.5)
        assert top.lower < top.observed_uplift < top.upper
        assert set(top.to_dict()) >= {"bin", "observed_uplift"}

    def test_empty_arm_in_bin_gives_nan(self) -> None:
        bins = calibration_by_bin(
            np.ones(4), np.array([1, 1, 0, 0]), np.array([4.0, 3, 2, 1]), n_bins=2
        )
        assert np.isnan(bins[0].observed_uplift)
        assert np.isnan(calibration_slope(bins))

    def test_slope_near_one_for_true_effects(self) -> None:
        ds = make_synthetic(20000, n_treatments=1, outcome="continuous", seed=8)
        assert ds.true_effects is not None
        bins = calibration_by_bin(ds.outcome("y"), ds.treatment, ds.true_effects["y"][:, 0])
        assert calibration_slope(bins) == pytest.approx(1.0, abs=0.2)
        assert calibration_slope(bins[:1]) != calibration_slope(bins[:1])  # nan

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="n_bins"):
            calibration_by_bin(Y, W, S, n_bins=0)
        with pytest.raises(ValueError, match="binary"):
            calibration_by_bin(Y, W * 2, S)


class TestPolicyValue:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    t = np.array([0, 1, 0, 1])
    e = np.full((4, 2), 0.5)
    pi = np.array([1, 1, 0, 0])

    def test_ipw_hand_computed(self) -> None:
        # Matches at rows 1 (2 / 0.5 = 4) and 2 (3 / 0.5 = 6): mean = 10 / 4.
        est = policy_value(self.y, self.t, self.pi, self.e, method="ipw")
        assert est.estimate == pytest.approx(2.5)
        assert est.lower < 2.5 < est.upper

    def test_dr_hand_computed(self) -> None:
        mu = np.ones((4, 2))
        # Gamma at the policy arm: 1, 1 + 2*1, 1 + 2*2, 1 -> mean 10 / 4.
        scores = policy_scores(self.y, self.t, self.pi, self.e, mu=mu, method="dr")
        assert scores.scores.tolist() == pytest.approx([1.0, 3.0, 5.0, 1.0])

    def test_gain_uses_paired_scores(self) -> None:
        gain = policy_gain(self.y, self.t, self.pi, constant_policy(4, 0), self.e, method="ipw")
        # Baseline IPW scores: (2, 0, 6, 0) -> policy minus baseline = (-2, 4, 0, 0).
        assert gain.estimate == pytest.approx(0.5)

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="needs outcome"):
            policy_value(self.y, self.t, self.pi, self.e, method="dr")
        with pytest.raises(ValueError, match="same shape"):
            policy_value(self.y, self.t, self.pi, self.e, mu=np.ones((4, 3)))
        with pytest.raises(ValueError, match="strictly positive"):
            policy_value(self.y, self.t, self.pi, np.zeros((4, 2)), method="ipw")
        with pytest.raises(ValueError, match="one column per arm"):
            policy_value(self.y, self.t, self.pi + 1, self.e, method="ipw")
        with pytest.raises(ValueError, match="unknown method"):
            policy_value(self.y, self.t, self.pi, self.e, method="magic")  # type: ignore[arg-type]

    def test_matches_ground_truth_policy_value(self) -> None:
        ds = make_synthetic(30000, outcome="revenue", seed=21)
        assert ds.true_mean_outcomes is not None and ds.propensity is not None
        mu_true = ds.true_mean_outcomes["spend"]
        rows = np.arange(ds.n_samples)
        # Oracle NBA policy: best arm by true mean.
        pi = mu_true.argmax(axis=1)
        truth = mu_true[rows, pi].mean()
        y, t = ds.outcome("spend"), ds.treatment
        ipw = policy_value(y, t, pi, ds.propensity, method="ipw")
        dr = policy_value(y, t, pi, ds.propensity, mu=mu_true, method="dr")
        assert ipw.contains(truth)
        assert dr.contains(truth)
        assert dr.upper - dr.lower < ipw.upper - ipw.lower  # DR is more efficient

    def test_ipw_interval_coverage_by_simulation(self) -> None:
        """95% intervals should cover the true value in roughly 95% of experiments."""
        rng = np.random.default_rng(5)
        n, reps, covered = 1500, 300, 0
        for _ in range(reps):
            x = rng.normal(size=n)
            t = rng.integers(0, 2, size=n)
            mu = np.column_stack([1 + x, 1.5 + x - x * (x > 0)])
            y = mu[np.arange(n), t] + rng.normal(size=n)
            pi = (x < 0).astype(int)
            truth = mu[np.arange(n), pi].mean()
            covered += policy_value(y, t, pi, np.full((n, 2), 0.5), method="ipw").contains(truth)
        assert 0.91 <= covered / reps <= 0.985


class TestEvaluateUplift:
    def test_multi_arm_report(self, revenue_data: UpliftDataset) -> None:
        ds = revenue_data
        assert ds.true_effects is not None
        report = evaluate_uplift(
            ds.outcome("spend"),
            ds.treatment,
            ds.true_effects["spend"],
            arm_names=ds.treatment_names,
            n_boot=30,
            seed=0,
        )
        assert [r.arm for r in report] == [1, 2]
        assert report[0].arm_name == "treatment_1"
        for r in report:
            assert isinstance(r.qini_coefficient, Estimate)
            assert r.qini_coefficient.lower <= r.qini_coefficient.estimate
            assert r.qini_coefficient.estimate > 0
            assert len(r.calibration) == 10
            assert len(r.curves["qini"]) == 101
            d = r.to_dict()
            assert d["arm_name"] == r.arm_name
            assert d["ate"]["estimate"] == pytest.approx(r.ate.estimate)
        # Ground-truth ATE of arm 1 lies inside its bootstrap interval.
        true_ate = ds.true_effects["spend"][:, 0].mean()
        assert report[0].ate.contains(true_ate)

    def test_default_arm_names(self) -> None:
        ds = make_synthetic(600, n_treatments=1, outcome="continuous", seed=2)
        assert ds.true_effects is not None
        report = evaluate_uplift(ds.outcome("y"), ds.treatment, ds.true_effects["y"], n_boot=5)
        assert report[0].arm_name == "treatment_1"
