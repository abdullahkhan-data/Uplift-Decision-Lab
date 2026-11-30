# Playbook: using Uplift Decision Lab in a customer-value-management engagement

This is how a consulting team would use the toolkit with a retail or e-commerce client,
from the first data request to a measured roll-out. Each phase lists the questions to
answer, what to run, and what to hand to the client.

## Phase 0 - Frame the decision (week 1)

**Questions.** Which decision are we improving (who gets which offer, through which
channel)? What is the budget or capacity limit? What does a contact cost, fully loaded
(creative, channel, incentive, fulfilment)? What is the margin on incremental revenue?
Which customers must never be contacted (opt-outs, complaints, recent purchasers)?

**Output.** A one-page decision brief that fixes the outcome (for example 14-day revenue),
the treatments, the economics and the exclusion rules. These become the `decision` block
of the YAML config, with every assumption labelled as such.

## Phase 1 - Data audit (weeks 1-2)

Uplift needs **randomised** data: past campaigns with a true control group, or a new test.

- Confirm randomisation: arm sizes match the design and pre-treatment features are
  balanced across arms (`UpliftDataset.summary()` plus standardised mean differences).
- Confirm the outcome window, attribution rule and that features are measured *before*
  the contact (no leakage from post-campaign behaviour).
- Check volume: a few thousand customers per arm is the practical minimum for
  heterogeneous effects; use `sample_size_means` / `sample_size_proportions` to size a new
  test when history is not good enough.
- If only observational history exists, say so. Use model-based propensities and the
  DR-learner, report overlap, and treat results as hypotheses for a test, not decisions.

**Output.** Data audit note: sources, row counts, randomisation check, known gaps.

## Phase 2 - Model and evaluate (weeks 2-3)

```bash
uplift fit --config configs/client.yaml --out runs/client
uplift evaluate --run runs/client
```

- Compare all estimators on held-out data. Look at the Qini coefficient **interval**, not
  only the point estimate. An interval that includes zero means the model does not rank
  better than random for that treatment.
- Check calibration by decile: do the top deciles really respond more on held-out data?
- Use the synthetic run (`configs/synthetic.yaml`) to show the client that the method
  recovers known effects before showing results on their data.

**Output.** Model comparison table and Qini curves with confidence bands.

## Phase 3 - Decide (week 3)

```bash
uplift optimize --run runs/client --budget 250000
uplift memo --run runs/client
```

- Compare the recommended plan against the obvious alternatives the client is using today
  (contact everyone, random selection at the same budget, a single offer for all).
- Walk through the sensitivity analysis with finance: what if contact costs are 20%
  higher, margins lower, or the true effects 20% smaller than predicted?
- Review the guardrails with legal and the business owner: exclusions, the fairness screen
  across regions or other relevant groups, and minimum segment sizes for any rule shown in
  a presentation.
- Use the segments ("Persuadables", "Sleeping dogs") to explain the plan in business
  terms, but execute the individual-level targeting, which captures more value.

**Output.** The one-page memo (every number verified against the run), with the budget
frontier and policy comparison as backup.

## Phase 4 - Pilot design (week 4)

- Do not roll out to everyone at once. Run the recommended policy on a pilot region or
  share of the base, **with a holdout drawn from the customers the policy selects** (the
  memo sizes it for 80% power at the expected effect).
- Pre-register the primary metric, the analysis (difference in means between targeted-and-
  contacted and targeted-but-held-out) and the decision rule for scale-up.

**Output.** Pilot plan: population, holdout size, duration, success criterion.

## Phase 5 - Scale-up and ongoing measurement

- Keep a permanent holdout (5-10% of selected customers) so incremental value is measured
  every cycle; it is the only defence against model drift and over-claiming.
- Refit on new randomised data each cycle (the holdout and pilot provide it); re-run the
  synthetic validation in CI so code changes cannot silently break the estimators.
- Track realised versus predicted incremental revenue by decile; if the top deciles stop
  out-performing, retrain or revert to the simpler policy.
- Hand over: the config, the run directory, the scheduled job (`uplift run`), the scoring
  API if needed, and this playbook.

## Common pitfalls

- **Targeting on response instead of uplift.** High-propensity buyers often buy anyway
  ("sure things"); contacting them wastes budget.
- **Evaluating on training data.** Always report held-out numbers; the pipeline enforces it.
- **Model-based ROI claims.** Sums of predicted uplift are optimistic after selection;
  report the doubly robust policy value with its interval instead.
- **Ignoring sleeping dogs.** Some customers react negatively; the optimiser never
  contacts customers with negative expected net value.
- **No control group after launch.** Without a holdout the effect can never be measured
  again.
