from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from uplift_lab.data import UpliftDataset, make_synthetic
from uplift_lab.models import (
    ESTIMATORS,
    DRLearner,
    EmpiricalPropensity,
    ModelPropensity,
    SLearner,
    TLearner,
    TransformedOutcomeLearner,
    UpliftModel,
    XLearner,
    aipw_scores,
    crossfit_nuisances,
    make_base_model,
    make_estimator,
    make_folds,
)
from uplift_lab.models.nuisance import clip_propensity, describe_spec

FAST: dict[str, Any] = {"base_model": "linear"}


def _linear_data(n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = 1 + x0 + t1 * (2 + x1) + t2 * (-1) + noise: effects are exactly linear."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = rng.integers(0, 3, size=n)
    y = 1 + X[:, 0] + (t == 1) * (2 + X[:, 1]) - (t == 2) * 1.0 + 0.1 * rng.normal(size=n)
    return X, y, t


class TestProtocolAndValidation:
    @pytest.mark.parametrize("name", sorted(ESTIMATORS))
    def test_every_estimator_satisfies_protocol_and_clones(self, name: str) -> None:
        est = make_estimator(name, **FAST)
        assert isinstance(est, UpliftModel)
        cloned = clone(est)
        assert cloned.get_params() == est.get_params()
        X, y, t = _linear_data(600)
        pred = est.fit(X, y, t).predict(X)
        assert pred.shape == (600, 2)
        assert np.all(np.isfinite(pred))

    def test_unknown_estimator(self) -> None:
        with pytest.raises(ValueError, match="unknown estimator"):
            make_estimator("causal_forest")

    def test_predict_before_fit_and_wrong_width(self) -> None:
        with pytest.raises(RuntimeError, match="not fitted"):
            TLearner().predict(np.zeros((2, 3)))
        X, y, t = _linear_data(300)
        model = TLearner(**FAST).fit(X, y, t)
        with pytest.raises(ValueError, match="features"):
            model.predict(np.zeros((2, 5)))

    def test_rejects_missing_arm_and_bad_inputs(self) -> None:
        X, y, t = _linear_data(300)
        with pytest.raises(ValueError, match="every arm"):
            TLearner(**FAST).fit(X, y, np.where(t == 1, 2, t))
        with pytest.raises(ValueError, match="control"):
            TLearner(**FAST).fit(X, y, np.maximum(t, 1))
        with pytest.raises(ValueError, match="NaN"):
            TLearner(**FAST).fit(np.full_like(X, np.nan), y, t)
        with pytest.raises(ValueError, match="inconsistent"):
            TLearner(**FAST).fit(X[:10], y, t)
        with pytest.raises(ValueError, match="propensity must have shape"):
            DRLearner(**FAST).fit(X, y, t, propensity=np.ones((300, 2)))
        with pytest.raises(TypeError, match="numeric"):
            TLearner(**FAST).fit(X, y, np.array(["a"] * 300))
        with pytest.raises(ValueError, match="integer"):
            TLearner(**FAST).fit(X, y, t + 0.5)

    def test_dataframe_feature_names_are_recorded(self, continuous_data: UpliftDataset) -> None:
        model = SLearner(**FAST).fit(
            continuous_data.X, continuous_data.outcome("y"), continuous_data.treatment
        )
        assert list(model.feature_names_in_) == continuous_data.feature_names

    def test_boolean_treatment_single_arm(self) -> None:
        X, y, t = _linear_data(500)
        keep = t < 2
        pred = TLearner(**FAST).fit(X[keep], y[keep], t[keep] == 1).predict(X[:5])
        assert pred.shape == (5, 1)


class TestExactRecoveryOnLinearEffects:
    """With linear base models and linear effects every learner should be near-exact."""

    @pytest.mark.parametrize("name", ["s_learner", "t_learner", "x_learner", "dr_learner"])
    def test_recovers_linear_cate(self, name: str) -> None:
        X, y, t = _linear_data(4000, seed=1)
        base = LinearRegression()
        params: dict[str, object] = {"base_model": base}
        model = make_estimator(name, **params).fit(X, y, t)
        X_new = np.random.default_rng(2).normal(size=(500, 3))
        pred = model.predict(X_new)
        truth1 = 2 + X_new[:, 1]
        if name == "s_learner":
            # A linear S-learner has no treatment interactions: it recovers the ATE only.
            assert pred[:, 0].mean() == pytest.approx(2.0, abs=0.1)
            assert pred[:, 1].mean() == pytest.approx(-1.0, abs=0.1)
        else:
            assert np.abs(pred[:, 0] - truth1).max() < 0.1
            assert np.abs(pred[:, 1] + 1.0).max() < 0.1

    def test_transformed_outcome_is_unbiased_on_average(self) -> None:
        X, y, t = _linear_data(20000, seed=3)
        model = TransformedOutcomeLearner(base_model=LinearRegression()).fit(X, y, t)
        pred = model.predict(X)
        assert pred[:, 0].mean() == pytest.approx(2.0, abs=0.15)
        assert pred[:, 1].mean() == pytest.approx(-1.0, abs=0.15)

    def test_known_propensity_matches_empirical_in_rct(self) -> None:
        X, y, t = _linear_data(3000, seed=4)
        e = np.full((3000, 3), 1 / 3)
        a = DRLearner(base_model=LinearRegression(), random_state=0).fit(X, y, t, propensity=e)
        b = DRLearner(base_model=LinearRegression(), random_state=0).fit(X, y, t)
        assert np.allclose(a.predict(X), b.predict(X), atol=0.05)
        x_known = XLearner(base_model=LinearRegression()).fit(X, y, t, propensity=e)
        assert x_known.known_shares_ is not None
        to_known = TransformedOutcomeLearner(base_model=LinearRegression()).fit(
            X, y, t, propensity=e
        )
        assert to_known.predict(X).shape == (3000, 2)


class TestBaseModels:
    @pytest.mark.parametrize("name", ["hgb", "rf", "linear", "lightgbm", "xgboost"])
    @pytest.mark.parametrize("task", ["regression", "classification"])
    def test_factory_builds_each_model(self, name: str, task: str) -> None:
        if name in ("lightgbm", "xgboost"):
            pytest.importorskip(name)
        model = make_base_model(name, task=task, random_state=0)  # type: ignore[arg-type]
        assert hasattr(model, "fit")

    def test_factory_clones_instances_and_rejects_unknown(self) -> None:
        inst = LinearRegression()
        assert make_base_model(inst) is not inst
        with pytest.raises(ValueError, match="unknown base model"):
            make_base_model("svm")

    def test_classifier_base_model_uses_probabilities(self) -> None:
        ds = make_synthetic(3000, outcome="binary", seed=5)
        model = TLearner(base_model=LogisticRegression()).fit(ds.X, ds.outcome("y"), ds.treatment)
        pred = model.predict(ds.X)
        assert np.all(np.abs(pred) <= 1.0)

    @pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
    def test_gradient_boosting_extras_work_end_to_end(self, name: str) -> None:
        pytest.importorskip(name)
        X, y, t = _linear_data(1500)
        pred = TLearner(base_model=name, random_state=0).fit(X, y, t).predict(X)
        assert np.corrcoef(pred[:, 0], 2 + X[:, 1])[0, 1] > 0.8


class TestNuisance:
    def test_folds_partition_and_stratify(self) -> None:
        t = np.repeat([0, 1, 2], 100)
        folds = make_folds(t, 5, random_state=0)
        test_all = np.sort(np.concatenate([te for _, te in folds]))
        assert np.array_equal(test_all, np.arange(300))
        for tr, te in folds:
            assert set(tr).isdisjoint(te)
            assert np.bincount(t[te]).tolist() == [20, 20, 20]
        with pytest.raises(ValueError, match="n_folds"):
            make_folds(t, 1, 0)

    def test_empirical_and_model_propensity(self) -> None:
        X = np.zeros((4, 1))
        t = np.array([0, 0, 0, 1])
        emp = EmpiricalPropensity(2).fit(X, t)
        assert emp.predict_proba(X)[0].tolist() == [0.75, 0.25]
        ds = make_synthetic(4000, assignment="confounded", seed=0)
        prop = ModelPropensity(3, LogisticRegression(max_iter=500)).fit(
            ds.X.to_numpy(), ds.treatment
        )
        e = prop.predict_proba(ds.X.to_numpy())
        assert e.shape == (4000, 3)
        assert np.allclose(e.sum(axis=1), 1.0)
        assert ds.propensity is not None
        assert np.corrcoef(e[:, 0], ds.propensity[:, 0])[0, 1] > 0.9
        with pytest.raises(RuntimeError, match="not fitted"):
            ModelPropensity(2, "linear").predict_proba(X)

    def test_clip_propensity(self) -> None:
        e = np.array([[0.0, 1.0], [0.5, 0.5]])
        clipped = clip_propensity(e, 0.05)
        assert clipped.min() >= 0.05 - 1e-12
        assert np.allclose(clipped.sum(axis=1), 1.0)
        with pytest.raises(ValueError, match="clip"):
            clip_propensity(e, 0.6)

    def test_aipw_scores_hand_computed(self) -> None:
        y = np.array([1.0, 2.0])
        t = np.array([0, 1])
        mu = np.array([[0.5, 1.0], [1.0, 1.5]])
        e = np.full((2, 2), 0.5)
        gamma = aipw_scores(y, t, mu, e)
        # Row 0 (control): arm 0 corrected by (1 - 0.5) / 0.5 = 1; arm 1 untouched.
        assert gamma.tolist() == [[1.5, 1.0], [1.0, 2.5]]
        with pytest.raises(ValueError, match="same shape"):
            aipw_scores(y, t, mu, np.ones((2, 3)))

    def test_crossfit_predictions_are_out_of_fold(self) -> None:
        """A 1-nearest-neighbour outcome model would be perfect in-sample, not out-of-fold."""
        from sklearn.neighbors import KNeighborsRegressor

        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 2))
        t = rng.integers(0, 2, size=400)
        y = rng.normal(size=400)  # pure noise
        nuis = crossfit_nuisances(
            X, y, t, n_arms=2, outcome_model=KNeighborsRegressor(1), n_folds=4, random_state=0
        )
        own = nuis.mu[np.arange(400), t]
        assert not np.allclose(own, y)
        assert np.corrcoef(own, y)[0, 1] < 0.3
        assert nuis.propensity.shape == (400, 2)

    @pytest.mark.filterwarnings("ignore:The least populated class")
    def test_crossfit_errors_when_arm_missing_from_fold(self) -> None:
        X = np.zeros((10, 1))
        t = np.array([0] * 9 + [1])
        with pytest.raises(ValueError, match="no samples"):
            crossfit_nuisances(X, np.zeros(10), t, n_arms=3, n_folds=2, random_state=0)

    def test_describe_spec(self) -> None:
        assert describe_spec("hgb") == "hgb"
        assert describe_spec(HistGradientBoostingClassifier()) == "HistGradientBoostingClassifier"


class TestGroundTruthRecovery:
    """Integration-style checks against the synthetic ground truth."""

    @pytest.mark.parametrize(
        ("cls", "min_corr"),
        [
            (SLearner, 0.8),
            (TLearner, 0.65),
            (XLearner, 0.75),
            (DRLearner, 0.7),
            (TransformedOutcomeLearner, 0.3),
        ],
    )
    def test_correlation_with_true_cate(
        self, continuous_data: UpliftDataset, cls: type, min_corr: float
    ) -> None:
        train, test = continuous_data.train_test_split(0.5, seed=0)
        model = cls(random_state=0).fit(train.X, train.outcome("y"), train.treatment)
        pred = model.predict(test.X)
        assert test.true_effects is not None
        truth = test.true_effects["y"]
        for k in range(2):
            assert np.corrcoef(pred[:, k], truth[:, k])[0, 1] > min_corr
            assert pred[:, k].mean() == pytest.approx(truth[:, k].mean(), abs=0.15)

    def test_dr_learner_corrects_confounding(self) -> None:
        ds = make_synthetic(
            8000, outcome="continuous", assignment="confounded", confounding_strength=1.5, seed=7
        )
        assert ds.true_effects is not None
        true_ate = ds.true_effects["y"].mean(axis=0)
        naive = np.array(
            [
                ds.outcome("y")[ds.treatment == k].mean()
                - ds.outcome("y")[ds.treatment == 0].mean()
                for k in (1, 2)
            ]
        )
        dr = DRLearner(propensity_model="linear", random_state=0).fit(
            ds.X, ds.outcome("y"), ds.treatment
        )
        dr_ate = dr.predict(ds.X).mean(axis=0)
        assert np.all(np.abs(naive - true_ate) > 0.4)  # the naive contrast is badly biased
        assert np.all(np.abs(dr_ate - true_ate) < 0.15)
