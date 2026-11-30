# Roadmap

Priorities are ordered by value to someone making a real targeting decision. Items move to
the changelog when they ship.

## Next (0.2)

- **Full-sample cross-fitting of the pipeline.** Fit/evaluate across K outer folds instead
  of a single 50/50 split, so smaller experiments keep all data for training and still get
  honest policy values.
- **Policy learning directly on DR scores** (Athey & Wager, 2021): a shallow policy tree
  that maximises estimated value, as an interpretable alternative to "rank by uplift".
- **Criteo uplift sample loader** for a scale benchmark, with its CC BY-NC-SA 4.0 terms
  stated next to the loader and in every derived output.
- **Overlap diagnostics** for observational data: propensity histograms, effective sample
  size, trimming report.

## Later

- R-learner and causal forest adapters (behind the same `UpliftModel` protocol).
- Multi-period budgets and contact-fatigue constraints (at most N contacts per customer
  per month).
- Uplift for time-to-event outcomes (churn retention) and for multiple outcomes with a
  profit function.
- Conformal or bootstrap intervals for individual uplift predictions.
- A `uplift report` command that renders the full technical appendix (curves, calibration,
  segments) as one HTML page.

## Not planned

- A GUI for model training. The CLI, configs and the static site cover the workflow; a
  notebook is a better place for exploration.
- Storing customer-level data or predictions in the repository or on the site.
