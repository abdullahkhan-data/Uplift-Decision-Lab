# Uplift Decision Lab

**Who to target, with which offer, and what it is worth.** Uplift modelling with the
decision layer that marketing and customer-value teams actually need: budget-constrained,
multi-treatment targeting, policy value measured on held-out customers with confidence
intervals, guardrails, test design, and a one-page memo in which every number is verified
against the run.

[![CI](https://github.com/abdullahkhan-data/uplift-decision-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullahkhan-data/uplift-decision-lab/actions/workflows/ci.yml)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](pyproject.toml)
[![Coverage gate 90%](https://img.shields.io/badge/coverage%20gate-90%25-brightgreen)](pyproject.toml)
[![mypy strict](https://img.shields.io/badge/mypy-strict-informational)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**Live demo:** <https://abdullahkhan-data.github.io/uplift-decision-lab/> - interactive
Qini curves, an ROI simulator and the generated memo, from the committed results.

![Uplift Decision Lab site: headline results, Qini curve and ROI simulator](docs/assets/site.png)

## Why

Libraries such as causalml, EconML and scikit-uplift *estimate* uplift. A team running a
campaign still has to answer: given this budget, which customers get which offer, what
will it earn, how sure are we, what could go wrong, and how will we measure it? This
project answers those questions end to end:

| Question | What the project does |
|---|---|
| Who responds *because of* the offer? | S, T, X, transformed-outcome and DR meta-learners, multi-treatment, one scikit-learn compatible protocol |
| Does the model rank people well? | Qini and uplift curves, Qini coefficient, AUUC, uplift@k, calibration by decile, bootstrap intervals, all on held-out data |
| Who gets which offer under the budget? | Multiple-choice knapsack optimiser (greedy with a proven LP bound, exact MILP to verify), next-best-action with per-offer cost and value |
| What is it worth? | Doubly robust policy value with 95% intervals, compared with random targeting and "contact everyone" |
| What could go wrong? | Sensitivity analysis, exclusion rules, fairness screen, minimum segment sizes |
| How do we measure it? | Holdout sizing and pilot sample sizes (power analysis) |
| How do we tell leadership? | A one-page memo; a checker rejects any number that does not match the run, including after optional LLM polishing |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone https://github.com/abdullahkhan-data/uplift-decision-lab.git
cd uplift-decision-lab
uv sync --all-extras

# Synthetic data with known effects (no download), then the real Hillstrom experiment
uv run uplift run --config configs/synthetic.yaml --out runs/synthetic
uv run uplift run --config configs/hillstrom.yaml --out runs/hillstrom
```

The Hillstrom file is downloaded from minethatdata.com on first use, checked against a
pinned SHA-256 and cached in `~/.cache/uplift-lab` (override with `UPLIFT_LAB_CACHE`).
On a machine that is already busy, set `OMP_NUM_THREADS=1` to avoid OpenMP
oversubscription in scikit-learn's gradient boosting.

### Library use

```python
from uplift_lab.data import make_synthetic
from uplift_lab.models import DRLearner
from uplift_lab.decision import TreatmentEconomics, net_values, costs_of, optimize_allocation

ds = make_synthetic(10_000, n_treatments=2, outcome="revenue", seed=0)
train, test = ds.train_test_split(0.5, seed=0)
model = DRLearner(random_state=0).fit(train.X, train.outcome("spend"), train.treatment)
tau = model.predict(test.X)                      # (n, K) uplift per treatment

econ = [TreatmentEconomics("A", cost_per_contact=1.0, value_per_unit=0.3),
        TreatmentEconomics("B", cost_per_contact=1.5, value_per_unit=0.3)]
plan = optimize_allocation(net_values(tau, econ), costs_of(econ), budget=2_000)
print(plan.n_targeted, plan.total_cost, plan.optimality_gap)
```

## CLI

```text
uplift fit        --config CONFIG --out RUN     fit and select estimators
uplift evaluate   --run RUN                     held-out curves, metrics, intervals
uplift optimize   --run RUN [--budget B]        targeting plan, policy values, guardrails
uplift memo       --run RUN [--llm]             memo.md / memo.html, numbers verified
uplift run        --config CONFIG --out RUN     all of the above
uplift export-site --run RUN --out site/data    data for the static site
uplift serve      --run RUN                     FastAPI scoring service ([api] extra)
```

Real output of `uplift run --config configs/hillstrom.yaml --out runs/hillstrom`
(abridged; `*` marks the estimator selected on the validation split):

```text
estimator             arm                 qini              95% CI    auuc  uplift@k
 S-learner            Mens E-Mail       -0.074     [-0.172, 0.042]  -0.118     0.463
 T-learner            Womens E-Mail      0.073     [-0.034, 0.187]   0.110     0.870
*Transformed outcome  Mens E-Mail       -0.033     [-0.151, 0.101]  -0.050     0.956
*Transformed outcome  Womens E-Mail      0.156      [0.038, 0.272]   0.241     1.033
 DR-learner           Mens E-Mail       -0.137    [-0.245, -0.020]  -0.214     0.338

budget $1,500: targeting 15,000 of 32,001 customers (greedy solver) -> Mens E-Mail: 13,446, Womens E-Mail: 1,554
policy                             contacted      cost            incr. outcome (95% CI)     profit
Uplift-targeted (recommended)         15,000    $1,500          $9,384 [$1,056, $17,713]     $1,785
Random targeting, same budget         15,000    $1,500          $8,914 [$1,146, $16,682]     $1,620
Contact everyone: Mens E-Mail         32,001    $3,200        $28,400 [$15,067, $41,733]     $6,740
Contact everyone: Womens E-Mail       32,001    $3,200         $16,398 [$4,290, $28,505]     $2,539
Uplift NBA, no budget limit           20,974    $2,097         $17,119 [$6,841, $27,397]     $3,894
numeric consistency (markdown): OK: all 95 numbers match the run results
```

## Results

All figures are on the held-out half of each experiment, with 95% intervals. Policy values
are doubly robust estimates; "vs random" is the paired profit difference between the uplift
plan and random selection of the same number of customers. Costs and margins are
illustrative assumptions stated in each config. Full outputs: [`results/`](results).

| Run | Data | Selected estimator | Qini coefficient (per treatment) | Uplift plan: incremental outcome | Uplift plan: profit | Profit vs random, same budget |
|---|---|---|---|---|---|---|
| `hillstrom` | Hillstrom, spend, 32,001 held-out customers, $1,500 budget | Transformed outcome | Mens -0.033 [-0.151, 0.101]; Womens 0.156 [0.038, 0.272] | $9,384 [$1,056, $17,713] | $1,785 [-$1,130, $4,699] | $165 [-$3,203, $3,532] |
| `hillstrom-conversion` | Hillstrom, purchases, same customers and budget | DR-learner | Mens -0.033 [-0.117, 0.042]; Womens 0.038 [-0.044, 0.125] | 72.4 purchases [20.7, 124.1] | $1,394 [-$673, $3,462] | -$602 [-$2,792, $1,588] |
| `synthetic` | Synthetic, known effects, 19,999 held-out customers, $4,000 budget | X-learner | T1 0.140 [0.116, 0.163]; T2 0.059 [0.031, 0.087] | $52,214 [$40,579, $63,849] | $11,664 [$8,186, $15,143] | $11,464 [$7,646, $15,283] |

**What the real data says.** In the Hillstrom experiment the e-mails clearly work - sending
the men's e-mail to everyone adds an estimated $28,400 of spend on 32,001 customers - but
the effect varies little in ways the available features can detect. No estimator ranks
customers reliably better than random for the men's e-mail, and the budget-constrained
uplift plan is not distinguishable from random selection of the same size. The tool says
so in the memo instead of over-claiming, and points to the decision that does matter: the
budget is binding, and e-mailing everyone with the men's offer would earn more (an
estimated $6,740 profit, 95% CI $2,073 to $11,406) for $3,200.

**What the synthetic run shows.** With heterogeneous effects that are known, the same
pipeline recovers them (correlation with the true effect of treatment 1: S 0.83, X 0.81,
DR 0.78, transformed outcome 0.76, T 0.72) and the targeted plan earns $11,464 more profit
than random targeting at the same budget. Its doubly robust interval covers the true
incremental spend of the plan ($55,042). So the weak Hillstrom ranking is a property of the
data, not of the method.

Reproduce every committed number (results, site data and memos):

```bash
make reproduce     # or the three `uplift run` commands plus scripts/publish_run.py
```

Sample memo from the real run: [`results/hillstrom/memo.md`](results/hillstrom/memo.md).

## Architecture

```mermaid
flowchart LR
    CFG[YAML config] --> PIPE
    DATA[Hillstrom loader<br/>SHA-256 verified<br/>or synthetic generator] --> PIPE
    subgraph PIPE[pipeline]
        SPLIT[train / test split] --> FIT[select + fit<br/>meta-learners]
        FIT --> EVAL[held-out evaluation<br/>curves, Qini, CIs]
        FIT --> DEC[decision layer<br/>optimiser, guardrails,<br/>DR policy value]
    end
    PIPE --> RES[(results.json<br/>+ run metadata)]
    RES --> MEMO[memo + numeric<br/>consistency check]
    MEMO -. optional .-> LLM[OpenAI-compatible LLM<br/>default local Ollama]
    RES --> SITE[static site]
    PIPE --> API[FastAPI scoring]
```

Details, module boundaries and deployment: [docs/architecture.md](docs/architecture.md).
Design decisions: [docs/adr/](docs/adr).

## Methodology in brief

- **Estimators.** S-, T- and X-learners (Künzel et al., 2019), transformed outcome (Athey &
  Imbens, 2015) and DR-learner (Kennedy, 2023) with cross-fitted nuisances; empirical,
  known or model-based propensities.
- **Evaluation.** Qini curve (Radcliffe, 2007) and uplift curve, normalised against the
  ex-post oracle ranking; tie-aware; stratified bootstrap intervals; calibration by decile.
- **Policy value.** AIPW scores with cross-fitted outcome models value any targeting
  policy; paired differences compare policies.
- **Decision.** Multiple-choice knapsack (Sinha & Zoltners, 1979) with an LP bound and an
  exact MILP check; sensitivity grid and tornado; power and sample size (Fleiss et al.).
- **Validation.** Hand-computed test cases for every metric, Hypothesis property tests
  (Qini bounds, budget feasibility, greedy <= exact <= LP bound, monotonicity), recovery of
  synthetic ground truth and a Monte Carlo check of interval coverage.

Formulas and references: [docs/methodology.md](docs/methodology.md). How a consulting team
uses this from data audit to scale-up: [docs/playbook.md](docs/playbook.md). Model card:
[docs/model_card.md](docs/model_card.md).

## Engineering

- `src/` layout, Python 3.12, `uv` lockfile; `ruff` lint (including flake8-bandit rules)
  and format; `mypy --strict`; `pytest` with a 90% coverage gate (currently about 97%);
  pre-commit hooks.
- GitHub Actions: lint, types, tests on Python 3.12 and 3.13, `pip-audit` on locked
  dependencies; GitHub Pages deployment of `site/`.
- Optional extras: `[lightgbm]`, `[xgboost]`, `[api]` (FastAPI), `[mlflow]` (tracking).
- Non-root Dockerfile for the scoring API; run directories are mounted read-only.

```bash
make check         # ruff, format check, mypy --strict, pytest + coverage
```

## Limitations

- Built for **randomised** experiments. Observational data is supported through
  model-based propensities and the DR-learner, but results then rest on unconfoundedness
  and overlap, which the tool cannot verify.
- A single 50/50 split keeps evaluation honest but halves training data; full-sample
  cross-fitting is on the roadmap.
- The browser ROI simulator works on deciles of held-out results; the Python optimiser is
  per customer and handles several offers with different costs.
- Costs and margins in the configs are illustrative assumptions, not Hillstrom data.
- The consistency checker verifies numbers, not wording; a person must still review any
  memo before it is shared.
- Hillstrom data is from 2008 and is used for demonstration only; it carries no explicit
  licence, so it is downloaded from the source and never redistributed. The optional
  Criteo uplift dataset is not bundled (CC BY-NC-SA 4.0, non-commercial terms).

## Roadmap

Full-sample cross-fitting, policy trees on doubly robust scores, a Criteo scale benchmark
and overlap diagnostics. See [ROADMAP.md](ROADMAP.md).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Changes are recorded
in [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use this project, please cite it via [CITATION.cff](CITATION.cff):

```bibtex
@software{khan_uplift_decision_lab_2026,
  author  = {Khan, Abdullah},
  title   = {Uplift Decision Lab},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/abdullahkhan-data/uplift-decision-lab},
  license = {Apache-2.0}
}
```

Data: Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge* (2008).

## License

Apache-2.0. See [LICENSE](LICENSE).
