# ADR 0002: Build a decision layer on our own meta-learners, not on causalml or EconML

- Status: Accepted
- Date: 2026-11-30

## Context

Mature libraries already estimate uplift: causalml and EconML are active and broad;
scikit-uplift and pylift are no longer maintained. None of them answers the question a
marketing or customer-value-management team actually asks: *given a budget, who should get
which offer, what is it worth, and how will we measure it?* That needs constrained
optimisation, policy-value estimation with intervals, guardrails and reporting.

We could wrap causalml/EconML estimators or implement the meta-learners ourselves.

## Decision

Implement the five standard meta-learners (S, T, X, transformed outcome, DR) behind one
scikit-learn compatible protocol, and spend the rest of the effort on the decision layer.
The protocol (`fit(X, y, treatment)`, `predict(X) -> (n, K)`) is small enough that any
external estimator can be adapted with a thin wrapper.

## Alternatives considered

- **Depend on causalml.** Heavy dependency tree with compiled extensions, version churn,
  and multi-treatment conventions that differ by learner. We would still need our own
  evaluation and decision code.
- **Depend on EconML.** Excellent for inference on observational data, but heavier than
  needed for randomised marketing tests and oriented to research rather than operations.

## Consequences

- Full control over multi-treatment semantics, cross-fitting and testability; every
  learner is tested against exact linear cases and the synthetic ground truth.
- Fewer exotic estimators (no causal forest or R-learner yet); see the roadmap.
