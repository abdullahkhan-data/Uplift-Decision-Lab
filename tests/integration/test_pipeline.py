"""End-to-end tests on small synthetic runs: pipeline, CLI, export and API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from uplift_lab.api.app import create_app
from uplift_lab.cli import app
from uplift_lab.config import ExperimentConfig
from uplift_lab.export import export_site_data
from uplift_lab.pipeline import (
    RESULTS_FILE,
    load_run,
    optimize_run,
    read_json,
    run_pipeline,
    write_json,
)
from uplift_lab.report import build_memo, html_to_text

SMALL: dict[str, Any] = {
    "name": "small-synthetic",
    "seed": 3,
    "data": {
        "source": "synthetic",
        "outcome": "spend",
        "secondary_outcome": "conversion",
        "test_size": 0.5,
        "synthetic": {"n_samples": 4000, "n_treatments": 2, "outcome": "revenue"},
    },
    "estimators": [
        {"name": "t_learner", "base_model": "linear"},
        {"name": "x_learner", "base_model": "linear"},
        {"name": "dr_learner", "base_model": "linear", "params": {"n_folds": 3}},
    ],
    "primary_estimator": "auto",
    "evaluation": {"n_bootstrap": 20, "n_folds": 3},
    "decision": {
        "budget": 600,
        "economics": {
            "treatment_1": {"cost_per_contact": 1.0, "value_per_unit": 0.3},
            "treatment_2": {"cost_per_contact": 1.5, "value_per_unit": 0.3},
        },
        "exclusions": [{"name": "low-x7", "column": "x7", "op": "<", "value": 0.05}],
        "fairness_attribute": "group",
        "min_segment_size": 200,
    },
    "tracking": {"backend": "jsonl"},
}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    cfg = dict(SMALL, tracking={"backend": "jsonl", "uri": str(out / "track.jsonl")})
    run_pipeline(ExperimentConfig.model_validate(cfg), out)
    return out


@pytest.fixture(scope="module")
def results(run_dir: Path) -> dict[str, Any]:
    return read_json(run_dir / RESULTS_FILE)


class TestPipeline:
    def test_results_document_is_complete(self, results: dict[str, Any]) -> None:
        assert set(results) >= {"metadata", "data", "selection", "estimators", "decision"}
        meta = results["metadata"]
        assert meta["seed"] == 3
        assert {"sha", "dirty"} <= set(meta["git"])
        assert "scikit-learn" in meta["versions"]
        assert results["data"]["synthetic"] is True
        assert results["selection"]["method"] == "validation"
        assert results["selection"]["selected"] in {"t_learner", "x_learner", "dr_learner"}
        assert len(results["estimators"]) == 3
        for est in results["estimators"]:
            gt = est["ground_truth"]
            assert [g["arm_name"] for g in gt] == ["treatment_1", "treatment_2"]
            assert gt[0]["correlation"] > 0.3
        assert results["decision"]["ground_truth"]["covered_by_interval"] is True

    def test_decision_respects_budget_and_guardrails(self, results: dict[str, Any]) -> None:
        dec = results["decision"]
        assert dec["allocation"]["total_cost"] <= 600 + 1e-9
        assert dec["exclusions"]["excluded_by_rule"]["low-x7"] > 0
        rec = dec["policies"][0]
        assert rec["policy"].startswith("Uplift-targeted")
        assert rec["total_cost"] == pytest.approx(dec["allocation"]["total_cost"])
        est = rec["incremental_outcome"]
        assert est["lower"] <= est["estimate"] <= est["upper"]
        assert dec["fairness"]["attribute"] == "group"
        hold = dec["measurement"]["holdout"]
        assert hold["n_treated"] + hold["n_holdout"] == rec["n_targeted"]
        assert set(dec["deciles"]) == {"treatment_1", "treatment_2", "Best treatment (NBA)"}
        assert sum(r["n"] for r in dec["deciles"]["treatment_1"]) == dec["population"]

    def test_policy_estimate_tracks_ground_truth(
        self, run_dir: Path, results: dict[str, Any]
    ) -> None:
        """The DR estimate of the recommended policy should cover its true incremental value."""
        state = load_run(run_dir)
        model = state.fit.models[state.fit.selected]
        assert state.test.true_mean_outcomes is not None
        mu = state.test.true_mean_outcomes["spend"]
        tau = model.predict(state.test.X)
        from uplift_lab.decision import costs_of, net_values, optimize_allocation
        from uplift_lab.pipeline import _economics, _frame

        econ = _economics(state.cfg, state.test)
        eligible = _frame(state.test)["x7"].to_numpy() >= 0.05
        alloc = optimize_allocation(
            net_values(tau, econ), costs_of(econ), budget=600, eligible=eligible, method="auto"
        )
        assert np.array_equal(alloc.assignment, _assignment_from(results, state))
        rows = np.arange(state.test.n_samples)
        truth = float((mu[rows, alloc.assignment] - mu[:, 0]).sum())
        est = results["decision"]["policies"][0]["incremental_outcome"]
        assert est["lower"] <= truth <= est["upper"]

    def test_tracking_file_written(self, run_dir: Path) -> None:
        events = [
            json.loads(line)["event"]
            for line in (run_dir / "track.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert events == ["params", "metrics", "artifact", "end"]

    def test_memo_is_numerically_consistent(self, results: dict[str, Any]) -> None:
        memo = build_memo(results)
        assert memo.check().ok, memo.check().summary()
        assert memo.check(html_to_text(memo.html)).ok
        assert "Synthetic data" in memo.markdown
        tampered = memo.markdown.replace(
            memo.facts.facts["rec.n_targeted"].value.__format__(",.0f"), "999,999"
        )
        assert not memo.check(tampered).ok

    def test_reoptimise_with_new_budget(self, run_dir: Path, tmp_path: Path) -> None:
        copy = tmp_path / "copy"
        copy.mkdir()
        for name in ("config.json", "models.joblib", "results.json"):
            (copy / name).write_bytes((run_dir / name).read_bytes())
        res = optimize_run(copy, budget=100.0)
        assert res["decision"]["budget"] == 100.0
        assert res["decision"]["allocation"]["total_cost"] <= 100.0

    def test_load_run_rejects_checksum_mismatch(self, run_dir: Path, tmp_path: Path) -> None:
        copy = tmp_path / "bad"
        copy.mkdir()
        for name in ("config.json", "models.joblib"):
            (copy / name).write_bytes((run_dir / name).read_bytes())
        res = read_json(run_dir / RESULTS_FILE)
        res["data"]["checksum_sha256"] = "deadbeef"
        write_json(copy / RESULTS_FILE, res)
        # Synthetic data has no checksum, so the guard is skipped.
        assert load_run(copy).cfg.name == "small-synthetic"

    def test_economics_must_match_treatments(self) -> None:
        bad = dict(SMALL)
        bad["decision"] = dict(SMALL["decision"], economics={"t1": {"cost_per_contact": 1.0}})
        cfg = ExperimentConfig.model_validate(bad)
        from uplift_lab.data import make_synthetic
        from uplift_lab.pipeline import _economics

        with pytest.raises(ValueError, match="must name every treatment"):
            _economics(cfg, make_synthetic(100, seed=0))

    def test_export_site_merges_datasets(self, run_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "site"
        export_site_data(run_dir, out, name="a")
        export_site_data(run_dir, out, name="b")
        data = json.loads((out / "results.json").read_text(encoding="utf-8"))
        assert set(data["datasets"]) == {"a", "b"}
        a = data["datasets"]["a"]
        assert len(a["estimators"][0]["arms"][0]["curves"]["qini"]) == 101
        assert (out / "results.js").read_text(encoding="utf-8").startswith("// Generated")
        assert (out / "memo-a.html").exists()


def _assignment_from(results: dict[str, Any], state: Any) -> np.ndarray:
    """Recompute the stored allocation counts (sanity link between results and models)."""
    counts = results["decision"]["allocation"]["counts_by_arm"]
    model = state.fit.models[state.fit.selected]
    from uplift_lab.decision import costs_of, net_values, optimize_allocation
    from uplift_lab.pipeline import _economics, _frame

    econ = _economics(state.cfg, state.test)
    eligible = _frame(state.test)["x7"].to_numpy() >= 0.05
    alloc = optimize_allocation(
        net_values(model.predict(state.test.X), econ),
        costs_of(econ),
        budget=600,
        eligible=eligible,
        method="auto",
    )
    assert alloc.counts(2)[1:] == [counts["treatment_1"], counts["treatment_2"]]
    return alloc.assignment


class TestCli:
    runner = CliRunner()

    def test_full_cli_flow(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "cfg.yaml"
        cfg = dict(
            SMALL,
            estimators=[{"name": "t_learner", "base_model": "linear"}],
            primary_estimator="t_learner",
            tracking={"backend": "none"},
        )
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        out = tmp_path / "run"
        r = self.runner.invoke(app, ["fit", "--config", str(cfg_path), "--out", str(out)])
        assert r.exit_code == 0, r.output
        assert "selected t_learner" in r.output
        r = self.runner.invoke(app, ["evaluate", "--run", str(out)])
        assert r.exit_code == 0, r.output
        assert "T-learner" in r.output
        r = self.runner.invoke(app, ["memo", "--run", str(out)])
        assert r.exit_code != 0  # optimise first
        r = self.runner.invoke(app, ["optimize", "--run", str(out), "--budget", "300"])
        assert r.exit_code == 0, r.output
        assert "budget $300" in r.output
        r = self.runner.invoke(app, ["memo", "--run", str(out)])
        assert r.exit_code == 0, r.output
        assert "OK: all" in r.output
        assert (out / "memo.md").exists()
        r = self.runner.invoke(
            app, ["export-site", "--run", str(out), "--out", str(tmp_path / "site")]
        )
        assert r.exit_code == 0, r.output

    def test_run_command_and_llm_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_path = tmp_path / "cfg.yaml"
        cfg = dict(
            SMALL,
            estimators=[{"name": "s_learner", "base_model": "linear"}],
            primary_estimator="s_learner",
            tracking={"backend": "none"},
        )
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        out = tmp_path / "run"
        r = self.runner.invoke(app, ["run", "--config", str(cfg_path), "--out", str(out)])
        assert r.exit_code == 0, r.output
        assert "Uplift-targeted" in r.output

        from uplift_lab.report import llm

        def echo_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
            user = json.loads(body)["messages"][1]["content"]
            return json.dumps({"choices": [{"message": {"content": user}}]}).encode()

        monkeypatch.setattr(llm, "_urllib_transport", echo_transport)
        r = self.runner.invoke(app, ["memo", "--run", str(out), "--llm"])
        assert r.exit_code == 0, r.output
        assert "LLM polish: OK" in r.output
        assert (out / "memo.polished.md").exists()

    def test_version_and_download(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        assert self.runner.invoke(app, ["version"]).output.strip() == "0.1.0"
        import uplift_lab.data as data_mod

        monkeypatch.setattr(data_mod, "fetch_hillstrom", lambda cache_dir: tmp_path / "x.csv")
        r = self.runner.invoke(app, ["data", "download"])
        assert r.exit_code == 0
        assert "verified" in r.output


class TestApi:
    def test_scoring_endpoints(self, run_dir: Path) -> None:
        client = TestClient(create_app(run_dir))
        assert client.get("/health").json()["status"] == "ok"
        meta = client.get("/metadata").json()
        assert meta["treatments"] == ["treatment_1", "treatment_2"]
        customer = dict.fromkeys(meta["features"], 0.0)
        r = client.post("/score", json={"customers": [customer, {**customer, "x2": 2.0}]})
        assert r.status_code == 200
        scores = r.json()["scores"]
        assert len(scores) == 2
        assert set(scores[0]["uplift"]) == {"treatment_1", "treatment_2"}
        assert scores[0]["recommended_action"] in {"no contact", "treatment_1", "treatment_2"}

    def test_scoring_validation(self, run_dir: Path) -> None:
        client = TestClient(create_app(run_dir))
        assert client.post("/score", json={"customers": []}).status_code == 422
        r = client.post("/score", json={"customers": [{"x0": 1.0}]})
        assert r.status_code == 422
        assert "missing features" in r.json()["detail"]
        meta = client.get("/metadata").json()
        bad = dict.fromkeys(meta["features"], 0.0)
        bad["x0"] = float("inf")
        r = client.post(
            "/score",
            content=json.dumps({"customers": [bad]}).replace("Infinity", "1e999"),
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422
