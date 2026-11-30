# Contributing

Thanks for helping. This project is for analysts and engineers who make targeting
decisions, so **numbers must be right**. Every change that touches a number needs a
test that shows it is right.

## Set up

```bash
uv sync --all-extras          # Python 3.12+, installs dev tools and optional extras
uv run pre-commit install     # ruff, format and mypy on every commit
make check                    # what CI runs: ruff, format check, mypy --strict, pytest + coverage
```

If your network intercepts TLS, use your organisation's trusted certificate store
(`uv sync --system-certs`), not flags that disable verification.

## What a good change looks like

- **Small and focused.** One behaviour per pull request.
- **Typed.** `mypy --strict` must pass; avoid `Any` in public signatures.
- **Tested at the right level.**
  - Metrics and decision rules: a small case worked out by hand in the test's comments.
  - Statistical behaviour: recovery of the ground truth from `make_synthetic`, with a
    fixed seed and a tolerance justified in the test.
  - Invariants (bounds, feasibility, monotonicity): a Hypothesis property test.
- **Coverage stays at or above 90%.** The gate is enforced in CI.
- **Documented.** Public functions have Google-style docstrings. Method changes update
  `docs/methodology.md`; design changes add or supersede an ADR in `docs/adr/`.

## Results are generated, never edited

Files under `results/` and `site/data/` are produced by `make reproduce`. If your change
moves a number, re-run it and commit the regenerated files in the same pull request,
and explain the change in the description. Never edit those files by hand.

## Data

Do not commit raw datasets, customer-level outputs or fitted models. The Hillstrom file
is downloaded and checksum-verified on demand; synthetic data is generated from a seed.
Never use employer or client data in issues, tests or examples.

## Commit messages

Imperative mood, a short subject line (under 72 characters) and a body that explains
*why*. Reference issues where relevant.
