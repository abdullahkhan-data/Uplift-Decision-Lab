# ADR 0006: Results as versioned JSON; static site with no build step

- Status: Accepted
- Date: 2026-11-30

## Context

Results must be reproducible and reviewable in pull requests, and the public demo must be
cheap to host and impossible to break with a dependency update.

## Decision

- Every run writes one `results.json` with run metadata (seed, config hash, git SHA,
  library versions, timestamp, dataset checksum). Curated runs are copied to `results/`.
- `uplift export-site` writes compact, rounded JSON (plus a `.js` wrapper so pages also
  work from disk) into `site/data/`. The site is plain HTML, CSS and JavaScript with no
  build step and no chart library; GitHub Pages serves it via Actions.
- Only aggregates are published (curves, deciles, segments, memo). Models and
  customer-level predictions stay in the git-ignored `runs/` folder.

## Consequences

- Diffs of results are human-readable; the site cannot drift from the committed results.
- The browser ROI simulator uses held-out per-decile results, so it is coarser than the
  Python optimiser; the site says so.
