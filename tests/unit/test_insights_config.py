from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from uplift_lab.config import ExperimentConfig, load_config
from uplift_lab.insights import Condition, describe_condition, uplift_segments
from uplift_lab.tracking import (
    JsonlTracker,
    NullTracker,
    flatten,
    git_revision,
    make_tracker,
    package_versions,
    run_metadata,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _segment_data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Uplift of +2 for members (binary) with recency <= 3, -1 otherwise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "member": rng.integers(0, 2, n).astype(float),
            "recency": rng.integers(1, 13, n).astype(float),
        }
    )
    tau = np.where((X["member"] == 1) & (X["recency"] <= 3), 2.0, -1.0)
    w = rng.integers(0, 2, n)
    y = 5 + w * tau + rng.normal(size=n)
    return X, tau, y, w


class TestSegments:
    def test_recovers_planted_segments_with_business_phrasing(self) -> None:
        X_tr, tau_tr, _, _ = _segment_data(4000, 0)
        X_ev, _, y_ev, w_ev = _segment_data(4000, 1)
        segs = uplift_segments(
            X_tr,
            tau_tr,
            X_ev,
            y_ev,
            w_ev,
            max_depth=2,
            min_segment_size=200,
            feature_labels={"member": "loyalty member", "recency": "months since purchase"},
        )
        top = segs[0]
        assert top.label == "Persuadables"
        assert top.rule == "loyalty member and months since purchase at most 3.5"
        assert top.observed_uplift == pytest.approx(2.0, abs=0.25)
        assert top.lower < 2.0 < top.upper
        assert segs[-1].label == "Sleeping dogs"
        assert "not loyalty member" in {s.rule.split(" and ")[0] for s in segs}
        assert sum(s.n_eval for s in segs) == 4000
        assert sum(s.share for s in segs) == pytest.approx(1.0)
        d = top.to_dict()
        assert isinstance(d["conditions"], list)

    def test_min_segment_size_is_respected(self) -> None:
        X, tau, y, w = _segment_data(2000, 2)
        segs = uplift_segments(X, tau, X, y, w, min_segment_size=600)
        assert all(s.n_train >= 600 for s in segs)

    def test_describe_condition(self) -> None:
        assert describe_condition(Condition("h", 100.0, 300.0), "spend", False) == (
            "spend between 100 and 300"
        )
        assert describe_condition(Condition("h", 12.25, None), "spend", False) == (
            "spend above 12.2"
        )
        assert describe_condition(Condition("h", None, 2.0), "spend", False) == "spend at most 2"
        assert describe_condition(Condition("m", None, 0.5), "member", True) == "not member"

    def test_validation_and_degenerate_leaves(self) -> None:
        X, tau, y, w = _segment_data(400, 3)
        with pytest.raises(ValueError, match="inconsistent"):
            uplift_segments(X, tau[:10], X, y, w)
        with pytest.raises(ValueError, match="binary"):
            uplift_segments(X, tau, X, y, w * 2, min_segment_size=50)
        with pytest.raises(ValueError, match="min_segment_size"):
            uplift_segments(X, tau, X, y, w, min_segment_size=300)
        with pytest.raises(ValueError, match="same columns"):
            uplift_segments(X, tau, X[["recency", "member"]], y, w, min_segment_size=50)
        # Evaluation data with only treated customers: intervals are undefined.
        segs = uplift_segments(X, tau, X, y, np.ones(400, dtype=int), min_segment_size=50)
        assert all(s.label == "Uncertain" for s in segs)


class TestConfig:
    @pytest.mark.parametrize("name", ["hillstrom.yaml", "synthetic.yaml"])
    def test_shipped_configs_are_valid(self, name: str) -> None:
        cfg = load_config(CONFIGS / name)
        assert cfg.estimators
        assert len(cfg.config_hash()) == 12

    def _base(self) -> dict[str, Any]:
        return {
            "name": "t",
            "estimators": [{"name": "t_learner"}],
            "decision": {"economics": {"treatment_1": {"cost_per_contact": 1.0}}},
        }

    def test_rejects_bad_configs(self, tmp_path: Path) -> None:
        good = self._base()
        ExperimentConfig.model_validate(good)
        cases: list[tuple[dict[str, Any], str]] = [
            ({"estimators": [{"name": "forest"}]}, "unknown estimator"),
            ({"estimators": [{"name": "t_learner", "base_model": "svm"}]}, "unknown base model"),
            ({"estimators": []}, "at least one"),
            ({"estimators": [{"name": "t_learner"}, {"name": "t_learner"}]}, "unique"),
            ({"primary_estimator": "x_learner"}, "primary_estimator"),
            ({"unexpected": 1}, "Extra inputs"),
        ]
        for patch, match in cases:
            with pytest.raises(ValidationError, match=match):
                ExperimentConfig.model_validate({**good, **patch})
        bad = tmp_path / "bad.yaml"
        bad.write_text("- a list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            load_config(bad)


class TestTracking:
    def test_metadata(self) -> None:
        meta = run_metadata(1, "abc")
        assert meta["seed"] == 1
        assert meta["run_id"].endswith("-abc")
        assert "numpy" in package_versions()
        assert set(git_revision()) == {"sha", "dirty"}

    def test_git_revision_outside_repo(self, tmp_path: Path) -> None:
        assert git_revision(tmp_path)["sha"] == "unknown"

    def test_git_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("uplift_lab.tracking.shutil.which", lambda _: None)
        assert git_revision()["sha"] == "unknown"

    def test_jsonl_tracker(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        tracker = make_tracker("jsonl", str(path), experiment="e", run_id="r")
        assert isinstance(tracker, JsonlTracker)
        tracker.log_params({"a": 1})
        tracker.log_metrics({"m": 0.5})
        tracker.log_artifact(tmp_path)
        tracker.close()
        lines = path.read_text(encoding="utf-8").splitlines()
        assert [line.split('"event": "')[1].split('"')[0] for line in lines] == [
            "params",
            "metrics",
            "artifact",
            "end",
        ]

    def test_null_tracker_and_errors(self) -> None:
        tracker = make_tracker("none", None, experiment="e", run_id="r")
        assert isinstance(tracker, NullTracker)
        tracker.log_params({})
        tracker.log_metrics({})
        tracker.log_artifact(Path())
        tracker.close()
        with pytest.raises(ValueError, match="unknown tracking backend"):
            make_tracker("wandb", None, experiment="e", run_id="r")

    def test_flatten(self) -> None:
        assert flatten("", {"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}
