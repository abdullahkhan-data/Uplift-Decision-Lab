# ADR 0004: Model targeting as a multiple-choice knapsack; greedy with a bound, MILP to verify

- Status: Accepted
- Date: 2026-11-30

## Context

Each customer gets at most one of K treatments (or none), treatments have different
costs, and the campaign has a budget and possibly contact or per-channel capacity limits.
Sorting customers by predicted uplift is only optimal for one treatment with equal costs.

## Decision

Formulate the problem as a multiple-choice knapsack and ship two solvers:

- **Greedy (default for large problems).** Build each customer's upper convex hull of
  (cost, value) options and take hull increments in order of value per unit cost
  (Sinha & Zoltners, 1979). This is exact without a budget, exact for one treatment with
  equal costs, and otherwise within one item of the LP relaxation, which it reports as a
  proven upper bound.
- **Exact (HiGHS via `scipy.optimize.milp`).** Used automatically up to 20,000 candidate
  variables, and in tests to verify the greedy solver.

## Alternatives considered

- Top-k by predicted uplift: ignores costs and multiple treatments.
- Always MILP: slow and memory-hungry for hundreds of thousands of customers.

## Consequences

- Property tests assert feasibility, greedy <= exact <= LP bound, and monotonicity of the
  exact value in the budget.
- Optimality gaps are visible in `results.json` (`allocation.optimality_gap`).
