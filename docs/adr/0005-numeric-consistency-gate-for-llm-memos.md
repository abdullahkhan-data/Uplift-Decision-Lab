# ADR 0005: Deterministic memo first; LLM polishing only behind a numeric-consistency gate

- Status: Accepted
- Date: 2026-11-30

## Context

Leaders read the memo, not the JSON. LLMs write fluent prose but can silently change,
re-round or invent numbers, which is unacceptable in a document that drives a budget.

## Decision

- Render the memo deterministically from `results.json`. Every number goes through a
  `FactSheet` that records its value, unit and display precision.
- A checker extracts every number from any version of the memo and accepts it only if it
  is a correct rounding of a registered fact with a compatible unit; headline facts must
  still be present.
- Optional polishing calls any OpenAI-compatible endpoint (default: local Ollama, settings
  from environment variables, no keys in code). The polished text is kept only if it
  passes the checker; otherwise the deterministic memo is used and the reason is printed.

## Consequences

- The memo is reproducible and auditable; the LLM is an editor, never a source of numbers.
- The checker cannot judge wording (for example a changed recommendation). Human review of
  the final memo remains required before it is shared.
