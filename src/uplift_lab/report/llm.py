"""Optional LLM polishing of the memo through any OpenAI-compatible endpoint.

Defaults target a local Ollama server (``http://localhost:11434/v1``), so nothing
leaves the machine unless you configure a remote endpoint. Settings come from
environment variables - no key is ever stored in code or config files:

* ``UPLIFT_LLM_BASE_URL`` (default ``http://localhost:11434/v1``)
* ``UPLIFT_LLM_MODEL`` (default ``llama3.1:8b``)
* ``UPLIFT_LLM_API_KEY`` (optional; sent as a Bearer token)

Only the memo text (aggregate results) is sent. The polished text is accepted only
if it passes the numeric-consistency check; otherwise the deterministic memo is
kept and the reason is reported.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from uplift_lab.report.consistency import ConsistencyReport
from uplift_lab.report.memo import Memo

Transport = Callable[[str, dict[str, str], bytes, float], bytes]

SYSTEM_PROMPT = (
    "You are an editor for executive memos written for marketing and finance leaders. "
    "Improve clarity and flow of the Markdown memo you are given. Rules: keep every "
    "number exactly as written (same digits, units and rounding); do not add any new "
    "number, percentage, date or estimate; keep all headings, tables and the "
    "recommendation; keep it to one page; return only the revised Markdown."
)


@dataclass(frozen=True)
class LLMSettings:
    """Connection settings for an OpenAI-compatible chat-completions endpoint."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3.1:8b"
    api_key: str | None = None
    timeout: float = 120.0
    temperature: float = 0.2

    @classmethod
    def from_env(cls) -> LLMSettings:
        """Read settings from ``UPLIFT_LLM_*`` environment variables."""
        return cls(
            base_url=os.environ.get("UPLIFT_LLM_BASE_URL", cls.base_url),
            model=os.environ.get("UPLIFT_LLM_MODEL", cls.model),
            api_key=os.environ.get("UPLIFT_LLM_API_KEY") or None,
        )


def _urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"refusing non-HTTP LLM endpoint {url!r}")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return bytes(resp.read())


def chat(
    settings: LLMSettings, system: str, user: str, *, transport: Transport | None = None
) -> str:
    """Send one chat-completions request and return the assistant message."""
    url = settings.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    payload: dict[str, Any] = {
        "model": settings.model,
        "temperature": settings.temperature,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    raw = (transport or _urllib_transport)(
        url, headers, json.dumps(payload).encode(), settings.timeout
    )
    try:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("unexpected response from the LLM endpoint") from exc
    if not isinstance(content, str) or not content.strip():
        raise ValueError("the LLM returned an empty message")
    return content.strip()


@dataclass(frozen=True)
class PolishResult:
    """Outcome of an attempted polish."""

    markdown: str
    polished: bool
    report: ConsistencyReport | None
    reason: str


def _strip_fences(text: str) -> str:
    lines = text.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].startswith("```"):
        lines = lines[1:-1]
    return "\n".join(lines).strip() + "\n"


def polish_memo(
    memo: Memo, settings: LLMSettings | None = None, *, transport: Transport | None = None
) -> PolishResult:
    """Ask an LLM to improve the memo's wording, keeping it only if every number checks out."""
    settings = settings or LLMSettings.from_env()
    try:
        candidate = _strip_fences(chat(settings, SYSTEM_PROMPT, memo.markdown, transport=transport))
    except (OSError, ValueError) as exc:
        return PolishResult(memo.markdown, False, None, f"LLM call failed: {exc}")
    report = memo.check(candidate)
    if not report.ok:
        return PolishResult(memo.markdown, False, report, f"rejected: {report.summary()}")
    return PolishResult(candidate, True, report, report.summary())
