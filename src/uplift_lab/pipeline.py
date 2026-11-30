"""End-to-end pipeline: fit -> evaluate -> decide, producing one results document.

Data flow (all evaluation is on data the models never saw):

1. Split the experiment into *train* and *test* (stratified by arm).
2. If ``primary_estimator: auto``, split *train* again into fit/validation parts,
   fit every estimator on the fit part and pick the best mean Qini coefficient on
   the validation part. Then refit every estimator on the full training set.
3. Evaluate each estimator on *test* (curves, Qini, AUUC, uplift@k, calibration,
   bootstrap intervals).
4. Decide on *test* as the campaign population: optimise the targeting under the
   budget and guardrails, then estimate what the chosen policy - and the obvious
   alternatives - would earn using doubly robust scores with cross-fitted
   nuisances, so revenue and profit come with confidence intervals.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from uplift_lab._types import BoolArray, FloatArray, IntArray
from uplift_lab.config import ExperimentConfig
from uplift_lab.data import UpliftDataset, load_hillstrom, make_synthetic
from uplift_lab.decision import (
    ExclusionRule,
    TreatmentEconomics,
    apply_exclusions,
    budget_frontier,
    costs_of,
    design_holdout,
    fairness_report,
    net_values,
    next_best_action,
    optimize_allocation,
    reserve_holdout,
    sample_size_means,
    sample_size_proportions,
    sensitivity_grid,
    tornado,
)
from uplift_lab.insights import uplift_segments
from uplift_lab.metrics import evaluate_uplift, qini_coefficient
from uplift_lab.metrics.bootstrap import normal_interval
from uplift_lab.models import BaseUpliftLearner, aipw_scores, crossfit_nuisances, make_estimator
from uplift_lab.tracking import flatten, make_tracker, run_metadata

MODELS_FILE = "models.joblib"
RESULTS_FILE = "results.json"
CONFIG_FILE = "config.json"


# ----------------------------------------------------------------------------- data


def load_dataset(cfg: ExperimentConfig) -> UpliftDataset:
    """Load the configured dataset."""
    if cfg.data.source == "hillstrom":
        cache = Path(cfg.data.cache_dir) if cfg.data.cache_dir else None
        return load_hillstrom(cache)
    s = cfg.data.synthetic
    return make_synthetic(
        s.n_samples,
        n_treatments=s.n_treatments,
        outcome=s.outcome,
        assignment=s.assignment,
        seed=cfg.seed,
    )


def split_dataset(cfg: ExperimentConfig, ds: UpliftDataset) -> tuple[UpliftDataset, UpliftDataset]:
    """Deterministic train/test split."""
    return ds.train_test_split(cfg.data.test_size, seed=cfg.seed)


def _economics(cfg: ExperimentConfig, ds: UpliftDataset) -> list[TreatmentEconomics]:
    arms = ds.treatment_names[1:]
    missing = set(arms) - set(cfg.decision.economics)
    extra = set(cfg.decision.economics) - set(arms)
    if missing or extra:
        raise ValueError(
            f"decision.economics must name every treatment exactly; "
            f"missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    return [
        TreatmentEconomics(
            a, cfg.decision.economics[a].cost_per_contact, cfg.decision.economics[a].value_per_unit
        )
        for a in arms
    ]


def _frame(ds: UpliftDataset) -> pd.DataFrame:
    """Features plus raw segment attributes (for exclusion and fairness rules)."""
    extra = ds.segments.drop(columns=[c for c in ds.segments.columns if c in ds.X.columns])
    return pd.concat([ds.X.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)


# ----------------------------------------------------------------------------- fit


@dataclass
class FitResult:
    """Fitted estimators and the selection record."""

    models: dict[str, BaseUpliftLearner]
    selected: str
    selection: dict[str, Any]
    fit_seconds: dict[str, float]


def _build(cfg: ExperimentConfig, name: str) -> BaseUpliftLearner:
    spec = next(e for e in cfg.estimators if e.name == name)
    params: dict[str, Any] = {"base_model": spec.base_model, "random_state": cfg.seed}
    params.update(spec.params)
    return make_estimator(name, **params)


def _fit_one(model: BaseUpliftLearner, ds: UpliftDataset, outcome: str) -> BaseUpliftLearner:
    return model.fit(ds.X, ds.outcome(outcome), ds.treatment, propensity=ds.propensity)


def _mean_qini(model: BaseUpliftLearner, ds: UpliftDataset, outcome: str) -> float:
    pred = model.predict(ds.X)
    y, t = ds.outcome(outcome), ds.treatment
    scores = []
    for k in range(1, ds.n_treatments + 1):
        pair = (t == 0) | (t == k)
        scores.append(qini_coefficient(y[pair], (t[pair] == k).astype(np.int64), pred[pair, k - 1]))
    return float(np.mean(scores))


def fit_stage(cfg: ExperimentConfig, train: UpliftDataset) -> FitResult:
    """Select (optionally) and fit every configured estimator on ``train``."""
    outcome = cfg.data.outcome
    names = [e.name for e in cfg.estimators]
    selection: dict[str, Any] = {"method": "fixed", "validation_qini": {}}
    selected = cfg.primary_estimator
    if selected == "auto":
        fit_part, val_part = train.train_test_split(cfg.data.validation_size, seed=cfg.seed + 1)
        scores = {
            n: _mean_qini(_fit_one(_build(cfg, n), fit_part, outcome), val_part, outcome)
            for n in names
        }
        selected = max(scores, key=lambda n: scores[n])
        selection = {
            "method": "validation",
            "validation_qini": scores,
            "n_fit": fit_part.n_samples,
            "n_validation": val_part.n_samples,
        }
    models: dict[str, BaseUpliftLearner] = {}
    seconds: dict[str, float] = {}
    for n in names:
        start = time.perf_counter()
        models[n] = _fit_one(_build(cfg, n), train, outcome)
        seconds[n] = round(time.perf_counter() - start, 2)
    return FitResult(models, selected, selection, seconds)


# ----------------------------------------------------------------------------- evaluate


def evaluate_stage(
    cfg: ExperimentConfig, test: UpliftDataset, fit: FitResult
) -> list[dict[str, Any]]:
    """Held-out evaluation of every estimator."""
    out = []
    truth = (test.true_effects or {}).get(cfg.data.outcome)
    for name, model in fit.models.items():
        pred = model.predict(test.X)
        arms = evaluate_uplift(
            test.outcome(cfg.data.outcome),
            test.treatment,
            pred,
            arm_names=test.treatment_names,
            k=cfg.evaluation.k,
            n_bins=cfg.evaluation.n_bins,
            n_boot=cfg.evaluation.n_bootstrap,
            seed=cfg.seed,
        )
        out.append(
            {
                "name": name,
                "display_name": model.display_name,
                "base_model": next(e.base_model for e in cfg.estimators if e.name == name),
                "fit_seconds": fit.fit_seconds.get(name),
                "arms": [a.to_dict() for a in arms],
                "mean_qini_coefficient": float(
                    np.mean([a.qini_coefficient.estimate for a in arms])
                ),
                "ground_truth": None if truth is None else _truth_metrics(pred, truth, test),
            }
        )
    return out


def _truth_metrics(
    pred: FloatArray, truth: FloatArray, test: UpliftDataset
) -> list[dict[str, Any]]:
    """Recovery of the known effects (synthetic data only): correlation, RMSE, ATE error."""
    return [
        {
            "arm_name": test.treatment_names[k + 1],
            "correlation": float(np.corrcoef(pred[:, k], truth[:, k])[0, 1]),
            "rmse": float(np.sqrt(np.mean((pred[:, k] - truth[:, k]) ** 2))),
            "true_ate": float(truth[:, k].mean()),
            "predicted_ate": float(pred[:, k].mean()),
        }
        for k in range(truth.shape[1])
    ]


# ----------------------------------------------------------------------------- decide


def _total(scores: FloatArray) -> dict[str, float | str]:
    """Population total of per-customer scores with a normal 95% interval."""
    n = len(scores)
    se = float(scores.std(ddof=1) / np.sqrt(n))
    return normal_interval(float(scores.mean()) * n, se * n).to_dict()


def _policy_scores(
    policy: IntArray, gamma: FloatArray, econ: list[TreatmentEconomics]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per-customer incremental outcome, contact cost and incremental profit of ``policy``."""
    rows = np.arange(len(policy))
    gain = gamma[rows, policy] - gamma[:, 0]
    value = np.r_[0.0, [e.value_per_unit for e in econ]][policy]
    cost = np.r_[0.0, costs_of(econ)][policy]
    return gain, cost, value * gain - cost


def _policy_row(
    label: str,
    policy: IntArray,
    gamma: FloatArray,
    gamma2: FloatArray | None,
    econ: list[TreatmentEconomics],
    budget: float | None,
) -> dict[str, Any]:
    """Value one policy with paired doubly robust scores (totals over the population)."""
    gain, cost, profit = _policy_scores(policy, gamma, econ)
    total_cost = float(cost.sum())
    profit_total = _total(profit)
    row: dict[str, Any] = {
        "policy": label,
        "n_targeted": int((policy > 0).sum()),
        "counts_by_arm": {e.name: int((policy == k).sum()) for k, e in enumerate(econ, start=1)},
        "total_cost": total_cost,
        "within_budget": budget is None or total_cost <= budget + 1e-9,
        "incremental_outcome": _total(gain),
        "incremental_profit": profit_total,
        "roi": float(profit_total["estimate"]) / total_cost if total_cost > 0 else None,
    }
    if gamma2 is not None:
        rows = np.arange(len(policy))
        row["incremental_secondary"] = _total(gamma2[rows, policy] - gamma2[:, 0])
    return row


def _paired_difference(
    a: IntArray, b: IntArray, gamma: FloatArray, econ: list[TreatmentEconomics]
) -> dict[str, Any]:
    """Policy ``a`` minus policy ``b``, from paired per-customer scores."""
    gain_a, _, profit_a = _policy_scores(a, gamma, econ)
    gain_b, _, profit_b = _policy_scores(b, gamma, econ)
    return {
        "incremental_outcome": _total(gain_a - gain_b),
        "incremental_profit": _total(profit_a - profit_b),
    }


def _policy_truth(
    test: UpliftDataset, outcome: str, policies: list[dict[str, Any]], assignment: IntArray
) -> dict[str, Any] | None:
    """True incremental outcome of the recommended policy (synthetic data only)."""
    if test.true_mean_outcomes is None or outcome not in test.true_mean_outcomes:
        return None
    mu = test.true_mean_outcomes[outcome]
    true_total = float((mu[np.arange(len(assignment)), assignment] - mu[:, 0]).sum())
    est = policies[0]["incremental_outcome"]
    return {
        "recommended_true_incremental_outcome": true_total,
        "recommended_estimate": est["estimate"],
        "covered_by_interval": bool(est["lower"] <= true_total <= est["upper"]),
    }


def _deciles(
    score: FloatArray, gain: FloatArray, gain2: FloatArray | None, n_bins: int = 10
) -> list[dict[str, Any]]:
    """Held-out (doubly robust) uplift per decile of predicted uplift."""
    order = np.argsort(-score, kind="stable")
    out = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        g = gain[idx]
        row: dict[str, Any] = {
            "decile": i,
            "n": len(idx),
            "predicted_uplift": float(score[idx].mean()),
            "observed_uplift": float(g.mean()),
            "observed_se": float(g.std(ddof=1) / np.sqrt(len(idx))) if len(idx) > 1 else None,
        }
        if gain2 is not None:
            row["observed_secondary"] = float(gain2[idx].mean())
        out.append(row)
    return out


def _dr_scores(cfg: ExperimentConfig, test: UpliftDataset, outcome: str) -> FloatArray:
    """AIPW scores on the held-out population with cross-fitted outcome models."""
    nuis = crossfit_nuisances(
        test.X.to_numpy(dtype=float),
        test.outcome(outcome),
        test.treatment,
        n_arms=test.n_treatments + 1,
        known_propensity=test.propensity,
        n_folds=cfg.evaluation.n_folds,
        random_state=cfg.seed,
    )
    return aipw_scores(test.outcome(outcome), test.treatment, nuis.mu, nuis.propensity)


def _random_policy(counts: list[int], eligible: BoolArray, seed: int) -> IntArray:
    """Random targeting with the same number of contacts per arm (a fair baseline)."""
    policy = np.zeros(len(eligible), dtype=np.int64)
    pool = np.random.default_rng(seed).permutation(np.flatnonzero(eligible))
    start = 0
    for k, count in enumerate(counts[1:], start=1):
        policy[pool[start : start + count]] = k
        start += count
    return policy


def _measurement_plan(
    cfg: ExperimentConfig,
    test: UpliftDataset,
    assignment: IntArray,
    rec: dict[str, Any],
    econ: list[TreatmentEconomics],
) -> dict[str, Any]:
    """Holdout sizing for the roll-out and sample sizes for a fresh pilot."""
    dc = cfg.decision
    targeted = assignment > 0
    n_targeted = int(targeted.sum())
    if n_targeted < 4:
        return {}
    per_customer = float(rec["incremental_outcome"]["estimate"]) / n_targeted
    sd = float(test.outcome(cfg.data.outcome)[targeted].std(ddof=1))
    design = design_holdout(
        n_targeted,
        per_customer,
        sd,
        holdout_fraction=dc.holdout_fraction,
        alpha=dc.alpha,
        power=dc.power,
        max_fraction=dc.max_holdout_fraction,
    )
    plan = reserve_holdout(assignment, design.holdout_fraction, seed=cfg.seed)
    by_arm = plan.n_holdout_by_arm(test.n_treatments)
    out: dict[str, Any] = {
        "holdout": {
            **design.to_dict(),
            "n_holdout_by_arm": {e.name: n for e, n in zip(econ, by_arm, strict=True)},
            "outcome_sd": sd,
            "alpha": dc.alpha,
            "power_target": dc.power,
        }
    }
    if per_customer > 0:
        out["pilot_means"] = {
            "expected_effect": per_customer,
            "sd": sd,
            **sample_size_means(per_customer, sd, alpha=dc.alpha, power=dc.power).to_dict(),
        }
    secondary = cfg.data.secondary_outcome
    if "incremental_secondary" in rec and secondary is not None:
        ctrl = targeted & (test.treatment == 0)
        p_c = float(test.outcome(secondary)[ctrl].mean()) if ctrl.any() else float("nan")
        lift = float(rec["incremental_secondary"]["estimate"]) / n_targeted
        p_t = p_c + lift
        if 0 < p_c < 1 and 0 < p_t < 1 and lift > 0:
            out["pilot_proportions"] = {
                "p_control": p_c,
                "p_treatment": p_t,
                **sample_size_proportions(p_c, p_t, alpha=dc.alpha, power=dc.power).to_dict(),
            }
    return out


def _sensitivity(
    tau: FloatArray,
    econ: list[TreatmentEconomics],
    budget: float | None,
    reference_cost: float,
    eligible: BoolArray,
) -> dict[str, Any]:
    reference = budget if budget is not None else reference_cost
    budgets = [round(reference * m, 2) for m in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)]
    frontier = budget_frontier(tau, econ, budgets, eligible=eligible)
    grid = sensitivity_grid(tau, econ, budget=budget, eligible=eligible)
    bars = tornado(tau, econ, budget=budget, eligible=eligible)
    return {
        "frontier": [r.to_dict() for r in frontier],
        "grid": [r.to_dict() for r in grid],
        "tornado": {k: [lo.to_dict(), hi.to_dict()] for k, (lo, hi) in bars.items()},
    }


def _segments(
    cfg: ExperimentConfig,
    train: UpliftDataset,
    test: UpliftDataset,
    model: BaseUpliftLearner,
    econ: list[TreatmentEconomics],
) -> dict[str, Any]:
    """Uplift segments per treatment: tree on train predictions, measured on test."""
    tau_train = model.predict(train.X)
    out: dict[str, Any] = {}
    for k, e in enumerate(econ, start=1):
        pair = (test.treatment == 0) | (test.treatment == k)
        segs = uplift_segments(
            train.X,
            tau_train[:, k - 1],
            test.X[pair].reset_index(drop=True),
            test.outcome(cfg.data.outcome)[pair],
            (test.treatment[pair] == k).astype(np.int64),
            max_depth=cfg.decision.segment_depth,
            min_segment_size=cfg.decision.min_segment_size,
            feature_labels=cfg.feature_labels,
            random_state=cfg.seed,
        )
        out[e.name] = [s.to_dict() for s in segs]
    return out


def _decile_tables(
    tau: FloatArray,
    gamma: FloatArray,
    gamma2: FloatArray | None,
    econ: list[TreatmentEconomics],
) -> dict[str, Any]:
    gain = gamma[:, 1:] - gamma[:, [0]]
    gain2 = None if gamma2 is None else gamma2[:, 1:] - gamma2[:, [0]]
    out: dict[str, Any] = {}
    for k, e in enumerate(econ):
        out[e.name] = _deciles(tau[:, k], gain[:, k], None if gain2 is None else gain2[:, k])
    rows = np.arange(len(tau))
    best = tau.argmax(axis=1)
    out["Best treatment (NBA)"] = _deciles(
        tau[rows, best], gain[rows, best], None if gain2 is None else gain2[rows, best]
    )
    return out


def decision_stage(
    cfg: ExperimentConfig,
    train: UpliftDataset,
    test: UpliftDataset,
    model: BaseUpliftLearner,
    *,
    budget: float | None = None,
    capacity: int | None = None,
) -> dict[str, Any]:
    """Optimise, apply guardrails and value the targeting policy on ``test``."""
    dc = cfg.decision
    budget = dc.budget if budget is None else budget
    capacity = dc.capacity if capacity is None else capacity
    econ = _economics(cfg, test)
    n_k = test.n_treatments
    tau = model.predict(test.X)
    values = net_values(tau, econ)

    frame = _frame(test)
    rules = [ExclusionRule(r.name, r.column, r.op, r.value) for r in dc.exclusions]
    exclusions = apply_exclusions(frame, rules)
    eligible: BoolArray = exclusions.eligible
    alloc = optimize_allocation(
        values,
        costs_of(econ),
        budget=budget,
        capacity=capacity,
        eligible=eligible,
        method=dc.method,
    )

    gamma = _dr_scores(cfg, test, cfg.data.outcome)
    secondary = cfg.data.secondary_outcome
    gamma2 = _dr_scores(cfg, test, secondary) if secondary in test.outcomes else None
    random_policy = _random_policy(alloc.counts(n_k), eligible, cfg.seed)
    nba = next_best_action(np.where(eligible[:, None], values, 0.0))  # 0 is never chosen
    everyone = [np.full(test.n_samples, k, dtype=np.int64) for k in range(1, n_k + 1)]
    policies = [
        _policy_row("Uplift-targeted (recommended)", alloc.assignment, gamma, gamma2, econ, budget),
        _policy_row("Random targeting, same budget", random_policy, gamma, gamma2, econ, budget),
        *(
            _policy_row(f"Contact everyone: {e.name}", p, gamma, gamma2, econ, budget)
            for e, p in zip(econ, everyone, strict=True)
        ),
        _policy_row("Uplift NBA, no budget limit", nba, gamma, gamma2, econ, budget),
    ]

    fairness = None
    if dc.fairness_attribute:
        fairness = fairness_report(
            alloc.assignment,
            frame[dc.fairness_attribute].to_numpy(),
            attribute=dc.fairness_attribute,
            threshold=dc.fairness_threshold,
            min_group_size=dc.min_segment_size,
        ).to_dict()

    return {
        "population": test.n_samples,
        "budget": budget,
        "capacity": capacity,
        "economics": [
            {
                "name": e.name,
                "cost_per_contact": e.cost_per_contact,
                "value_per_unit": e.value_per_unit,
            }
            for e in econ
        ],
        "exclusions": {
            "rules": [r.model_dump(mode="json") for r in dc.exclusions],
            "excluded_by_rule": exclusions.excluded_by_rule,
            "n_eligible": int(eligible.sum()),
        },
        "allocation": {
            "method": alloc.method,
            "n_targeted": alloc.n_targeted,
            "counts_by_arm": dict(zip([e.name for e in econ], alloc.counts(n_k)[1:], strict=True)),
            "total_cost": alloc.total_cost,
            "expected_profit_model": alloc.objective,
            "upper_bound": alloc.upper_bound,
            "optimality_gap": alloc.optimality_gap,
        },
        "policies": policies,
        "vs_random": _paired_difference(alloc.assignment, random_policy, gamma, econ),
        "ground_truth": _policy_truth(test, cfg.data.outcome, policies, alloc.assignment),
        "measurement": _measurement_plan(cfg, test, alloc.assignment, policies[0], econ),
        "fairness": fairness,
        "sensitivity": _sensitivity(tau, econ, budget, alloc.total_cost, eligible),
        "segments": _segments(cfg, train, test, model, econ),
        "deciles": _decile_tables(tau, gamma, gamma2, econ),
    }


# ----------------------------------------------------------------------------- orchestration


def _dataset_info(
    cfg: ExperimentConfig, ds: UpliftDataset, train: UpliftDataset, test: UpliftDataset
) -> dict[str, Any]:
    return {
        "name": ds.name,
        "source": ds.source,
        "checksum_sha256": ds.checksum,
        "synthetic": cfg.data.source == "synthetic",
        "n_samples": ds.n_samples,
        "n_train": train.n_samples,
        "n_test": test.n_samples,
        "outcome": cfg.data.outcome,
        "outcome_unit": cfg.data.outcome_unit,
        "secondary_outcome": cfg.data.secondary_outcome,
        "treatment_names": list(ds.treatment_names),
        "features": ds.feature_names,
        "summary": ds.summary(),
    }


def write_json(path: Path, payload: Any) -> None:
    """Write JSON with a stable layout (NaN is written as null)."""

    def clean(x: Any) -> Any:
        if isinstance(x, float):
            return x if np.isfinite(x) else None
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, list | tuple):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


@dataclass
class RunState:
    """Everything needed by later stages, reconstructed from a run directory."""

    cfg: ExperimentConfig
    dataset: UpliftDataset
    train: UpliftDataset
    test: UpliftDataset
    fit: FitResult


def save_fit(out_dir: Path, cfg: ExperimentConfig, state: RunState) -> dict[str, Any]:
    """Persist the fitted models, the config and the initial results document."""
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": state.fit.models,
            "selected": state.fit.selected,
            "selection": state.fit.selection,
            "fit_seconds": state.fit.fit_seconds,
        },
        out_dir / MODELS_FILE,
    )
    write_json(out_dir / CONFIG_FILE, cfg.model_dump(mode="json"))
    results = {
        "metadata": run_metadata(cfg.seed, cfg.config_hash()),
        "experiment": {"name": cfg.name, "description": cfg.description},
        "data": _dataset_info(cfg, state.dataset, state.train, state.test),
        "selection": {
            "selected": state.fit.selected,
            "display_name": state.fit.models[state.fit.selected].display_name,
            **state.fit.selection,
        },
    }
    write_json(out_dir / RESULTS_FILE, results)
    return results


def fit_run(cfg: ExperimentConfig, out_dir: Path) -> RunState:
    """Load data, fit estimators and save them to ``out_dir``."""
    ds = load_dataset(cfg)
    train, test = split_dataset(cfg, ds)
    fit = fit_stage(cfg, train)
    state = RunState(cfg, ds, train, test, fit)
    save_fit(out_dir, cfg, state)
    return state


def load_run(out_dir: Path) -> RunState:
    """Rebuild the run state from ``out_dir`` (data is reloaded and re-split deterministically).

    Model files are pickles: only load run directories you created yourself.
    """
    cfg = ExperimentConfig.model_validate(read_json(out_dir / CONFIG_FILE))
    stored = joblib.load(out_dir / MODELS_FILE)
    ds = load_dataset(cfg)
    train, test = split_dataset(cfg, ds)
    results = read_json(out_dir / RESULTS_FILE)
    if ds.checksum and results["data"].get("checksum_sha256") not in (None, ds.checksum):
        raise ValueError("dataset checksum differs from the one the models were fitted on")
    fit = FitResult(
        stored["models"], stored["selected"], stored["selection"], stored["fit_seconds"]
    )
    return RunState(cfg, ds, train, test, fit)


def evaluate_run(out_dir: Path, state: RunState | None = None) -> dict[str, Any]:
    """Evaluate the fitted estimators and update ``results.json``."""
    state = state or load_run(out_dir)
    results = read_json(out_dir / RESULTS_FILE)
    results["estimators"] = evaluate_stage(state.cfg, state.test, state.fit)
    write_json(out_dir / RESULTS_FILE, results)
    return results


def optimize_run(
    out_dir: Path,
    state: RunState | None = None,
    *,
    budget: float | None = None,
    capacity: int | None = None,
) -> dict[str, Any]:
    """Run the decision stage with the selected estimator and update ``results.json``."""
    state = state or load_run(out_dir)
    results = read_json(out_dir / RESULTS_FILE)
    model = state.fit.models[state.fit.selected]
    results["decision"] = decision_stage(
        state.cfg, state.train, state.test, model, budget=budget, capacity=capacity
    )
    write_json(out_dir / RESULTS_FILE, results)
    return results


def run_pipeline(cfg: ExperimentConfig, out_dir: Path) -> dict[str, Any]:
    """Fit, evaluate and decide in one call; returns the results document."""
    meta = run_metadata(cfg.seed, cfg.config_hash())
    tracker = make_tracker(
        cfg.tracking.backend, cfg.tracking.uri, experiment=cfg.name, run_id=meta["run_id"]
    )
    tracker.log_params(flatten("", cfg.model_dump(mode="json")))
    state = fit_run(cfg, out_dir)
    evaluate_run(out_dir, state)
    results = optimize_run(out_dir, state)
    metrics = {
        f"qini.{e['name']}": float(e["mean_qini_coefficient"]) for e in results["estimators"]
    }
    rec = results["decision"]["policies"][0]
    metrics["recommended.incremental_profit"] = float(rec["incremental_profit"]["estimate"])
    tracker.log_metrics(metrics)
    tracker.log_artifact(out_dir / RESULTS_FILE)
    tracker.close()
    return results
