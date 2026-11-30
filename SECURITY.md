# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | Yes |

## Reporting a vulnerability

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/abdullahkhan-data/uplift-decision-lab/security/advisories/new),
not as public issues. Include the affected version, a description and, if possible, a
minimal reproduction. You can expect an acknowledgement within five working days.

## Security notes for users

- **Model files are pickles.** `models.joblib` in a run directory is loaded with
  joblib/pickle, which can execute code. Only load run directories you created, and
  mount them read-only in containers (as the Dockerfile example does).
- **No secrets in code or config.** The optional LLM step reads its endpoint and key
  from `UPLIFT_LLM_BASE_URL`, `UPLIFT_LLM_MODEL` and `UPLIFT_LLM_API_KEY`. The default
  endpoint is a local Ollama server, so nothing leaves the machine unless you configure
  a remote endpoint. Only the aggregate memo text is sent, never customer records.
  Check your organisation's data-classification rules before pointing it at an
  external service.
- **Downloads are verified.** Dataset downloads are checked against a pinned SHA-256
  checksum and rejected on mismatch.
- **The scoring API has no authentication.** It binds to `127.0.0.1` by default. Put
  it behind your platform's gateway (authentication, TLS, rate limits) before exposing
  it on a network.
- **Container.** The image runs as a non-root user and needs no write access.

CI runs ruff's flake8-bandit (`S`) rules on every change and `pip-audit` on the locked
dependencies; Dependabot keeps dependencies and actions current.
