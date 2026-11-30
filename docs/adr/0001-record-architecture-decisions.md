# ADR 0001: Record architecture decisions

- Status: Accepted
- Date: 2026-11-30

## Context

The project makes statistical and product choices that are easy to second-guess later:
which estimators to ship, how to evaluate them, how decisions are optimised. Reviewers and
future maintainers need to see *why* a choice was made, not only what the code does.

## Decision

Keep short Architecture Decision Records in `docs/adr/`, numbered and never rewritten. A
changed decision gets a new ADR that supersedes the old one.

## Consequences

- Each ADR states context, decision, alternatives and consequences in about one page.
- Pull requests that change a recorded decision must add an ADR (see the PR template).
