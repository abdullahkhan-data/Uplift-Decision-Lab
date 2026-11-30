# Architecture

Uplift Decision Lab is a Python package with a thin CLI and API on top, a results
document as the single source of truth, and a static site that only reads exported JSON.

## Components and data flow

```mermaid
flowchart LR
    subgraph Data
        H[Hillstrom loader<br/>download + SHA-256 + cache]
        S[Synthetic generator<br/>known effects]
    end
    CFG[YAML config<br/>pydantic-validated] --> P
    H --> P
    S --> P
    subgraph P[pipeline.py]
        SPLIT[Stratified train / test split] --> SEL[Validation split:<br/>select estimator]
        SEL --> FIT[Fit all estimators<br/>on train]
        FIT --> EVAL[Evaluate on test:<br/>Qini, AUUC, uplift@k,<br/>calibration, bootstrap CIs]
        FIT --> DEC[Decide on test:<br/>optimise, guardrails,<br/>DR policy value]
    end
    subgraph Core[library modules]
        M[models/<br/>S, T, X, TO, DR learners]
        MET[metrics/<br/>curves, bootstrap,<br/>calibration, policy value]
        D[decision/<br/>optimiser, economics,<br/>sensitivity, guardrails,<br/>experiment design]
        I[insights/<br/>uplift segments]
    end
    FIT -.uses.-> M
    EVAL -.uses.-> MET
    DEC -.uses.-> D
    DEC -.uses.-> I
    DEC -.uses.-> MET
    P --> R[(results.json<br/>+ run metadata)]
    P --> MOD[(models.joblib<br/>git-ignored)]
    R --> MEMO[report/<br/>memo + consistency check]
    MEMO -.optional.-> LLM[OpenAI-compatible LLM<br/>default: local Ollama]
    LLM -.must pass checker.-> MEMO
    R --> EXP[export.py] --> SITE[site/data/*.json<br/>static site]
    MOD --> API[FastAPI /score]
    P -.optional.-> TR[Tracker:<br/>none / JSONL / MLflow]
```

## Module boundaries

| Module | Responsibility | Depends on |
|---|---|---|
| `data` | Loading, checksum verification, synthetic ground truth, `UpliftDataset` | numpy, pandas |
| `models` | Meta-learners, base-model factory, propensities, cross-fitting, AIPW scores | scikit-learn |
| `metrics` | Curves and areas, bootstrap, calibration, IPW/DR policy value, evaluation report | `models` (AIPW scores) |
| `decision` | Economics, optimiser, sensitivity, guardrails, power and sample size | scipy |
| `insights` | Interpretable uplift segments | scikit-learn |
| `report` | Document model, fact sheet, memo, numeric-consistency checker, LLM client | standard library only |
| `pipeline` | Orchestration, persistence, results document | all of the above |
| `cli`, `api`, `export`, `tracking` | Interfaces | `pipeline` |

The library modules never import `pipeline`, `cli` or `api`, so they can be used on their
own in a notebook. The report module has no numerical dependencies: it only reads the
results dictionary.

## Key interfaces

```python
class UpliftModel(Protocol):          # every estimator
    def fit(self, X, y, treatment, *, propensity=None) -> Self: ...
    def predict(self, X) -> FloatArray: ...   # shape (n, K)

optimize_allocation(values, costs, *, budget, capacity, arm_capacity, eligible, method) -> Allocation
policy_value(y, treatment, policy, propensity, *, mu=None, method="dr") -> Estimate
build_memo(results) -> Memo        # Memo.check(text) -> ConsistencyReport
```

## Run directory

```
runs/<name>/
  config.json      validated config (the exact inputs)
  models.joblib    fitted estimators (pickle: load only your own runs)
  results.json     metadata, data summary, selection, evaluation, decision
  memo.md / .html  executive memo (numbers verified)
```

Each CLI stage reads and updates the same directory: `fit` writes models and the initial
results; `evaluate` and `optimize` reload the data (re-split deterministically from the
seed, with a checksum guard) and add their sections; `memo` only reads `results.json`.

## Deployment

- **Batch (primary).** `uplift run` in a scheduled job, results to storage, memo to the
  business owner. Budgets are applied in batch because the optimiser needs the whole
  population.
- **Online scoring.** `uplift serve` (FastAPI, `[api]` extra) returns per-customer uplift,
  net value and the unconstrained next-best action. The Dockerfile builds a non-root image
  and expects the run directory mounted read-only.
- **Tracking.** `tracking.backend: jsonl | mlflow` logs parameters, headline metrics and
  the results file without coupling modelling code to a tracking server.

## Performance notes

On a laptop-class CPU the full Hillstrom run (64,000 customers, five estimators, 200
bootstrap resamples per metric) takes a few minutes. Scikit-learn's histogram gradient
boosting uses OpenMP; on a machine that is already busy, set `OMP_NUM_THREADS=1` to avoid
thread oversubscription, which can slow fits by orders of magnitude.
