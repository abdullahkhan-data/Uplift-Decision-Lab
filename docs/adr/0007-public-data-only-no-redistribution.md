# ADR 0007: Public data only; download and verify instead of redistributing

- Status: Accepted
- Date: 2026-11-30

## Context

The Hillstrom e-mail dataset is the standard public multi-treatment uplift dataset with a
revenue outcome, but it is published without an explicit licence. The Criteo uplift
dataset is CC BY-NC-SA 4.0. Employer or client data must never be used.

## Decision

- Download Hillstrom from its original source on first use, verify a pinned SHA-256 and
  cache it outside the repository. Never commit the raw file.
- Publish only aggregate results derived from it, with a citation.
- Provide a synthetic generator with known effects for tests and validation.
- Criteo is not bundled. If it is added, its non-commercial ShareAlike terms will be
  documented next to the loader and in any derived outputs.

## Consequences

- Reproduction needs network access to minethatdata.com, or a pre-seeded cache via
  `UPLIFT_LAB_CACHE`. If the source disappears, the checksum still lets users verify an
  independently obtained copy.
