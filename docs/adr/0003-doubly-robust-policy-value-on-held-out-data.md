# ADR 0003: Report policy value with doubly robust estimates on held-out customers

- Status: Accepted
- Date: 2026-11-30

## Context

Executives care about the incremental revenue and profit of the *decision*, not the
model's fit. Model-based projections ("sum of predicted uplift for the people we target")
inherit the model's bias and usually overstate the gain, because selecting on predicted
uplift favours customers whose uplift was over-estimated (the winner's curse).

## Decision

- Split the experiment into train and test before anything else. Models never see test.
- Value every policy (the recommendation and the baselines) on test with AIPW/DR scores:
  cross-fitted outcome models plus the known randomisation probabilities.
- Report totals with normal-approximation 95% intervals from the per-customer scores, and
  compare policies through paired score differences.
- Keep the model-based expected profit only as a secondary number (used for sensitivity
  analysis) and label it as such.

## Consequences

- Headline numbers are unbiased for the experiment population when propensities are
  known, and come with honest uncertainty.
- Halving the data for evaluation reduces training size; with 64,000 customers that is
  acceptable. Smaller studies should cross-fit the whole pipeline (roadmap).
