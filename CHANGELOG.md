# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-30

First public release.

### Added

- Estimators behind one scikit-learn compatible protocol, all multi-treatment:
  S-, T- and X-learners, transformed-outcome learner and a cross-fitted DR-learner.
  Base models: any scikit-learn estimator or the `hgb`, `rf`, `linear`, `lightgbm` and
  `xgboost` presets. Empirical, known or model-based propensities with clipping.
- Evaluation: uplift and Qini curves (tie-aware), normalised Qini coefficient and AUUC,
  uplift@k, stratified bootstrap intervals, calibration by decile, and IPW/DR
  policy-value estimation for any targeting policy.
- Decision layer: budget- and capacity-constrained multi-treatment targeting (LP-greedy
  with a reported upper bound, and an exact HiGHS MILP), next-best-action with
  per-treatment cost and value, campaign simulator with budget frontier, cost x margin
  grid and tornado analysis.
- Guardrails: exclusion rules, per-arm measurement holdouts, a targeting-rate fairness
  screen and minimum segment sizes; power, sample-size and holdout sizing helpers.
- Interpretable uplift segments (distilled shallow tree, re-measured on held-out data).
- Executive memo (Markdown and HTML) with a numeric-consistency checker, and optional
  LLM polishing through any OpenAI-compatible endpoint, accepted only if every number
  still checks out.
- CLI (`uplift fit | evaluate | optimize | memo | run | export-site | serve`), YAML
  configs, results JSON with run metadata, optional JSONL/MLflow tracking, optional
  FastAPI scoring service and a non-root Dockerfile.
- Hillstrom loader with SHA-256 verification (data is never redistributed) and a
  synthetic generator with known effects.
- Static product site with interactive Qini/uplift curves and an ROI simulator.
- Documentation: methodology, architecture, consulting playbook, model card and ADRs.

[Unreleased]: https://github.com/abdullahkhan-data/uplift-decision-lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/abdullahkhan-data/uplift-decision-lab/releases/tag/v0.1.0
