"""Numeric-consistency checker: every number in a memo must come from the run.

The checker extracts each number from the text (currency, percentages, multiples
and plain numbers), then accepts it only if it is a correct rounding, at the
precision shown, of a registered fact with a compatible unit. It also confirms
that required headline facts are still present. It is used to gate LLM-polished
memos: a rewrite that changes, invents or drops a number is rejected.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from uplift_lab.report.facts import Fact, FactSheet, Unit, format_value

_NUMBER = re.compile(
    r"(?<![\w.])"  # not glued to a word (e.g. "X5", "v1.2")
    r"(?P<sign>[-\u2212\u2013])?"  # hyphen, Unicode minus or en dash used as a minus sign
    r"(?P<cur>\$)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    # Magnitudes ("$5k", "1.2M", "3 million") scale the value instead of being ignored.
    r"(?P<scale>(?:[kKMB]|bn|\s?(?:thousand|million|billion))(?![A-Za-z]))?"
    r"(?P<suffix>%|\s?percent(?![A-Za-z])|x(?![A-Za-z]))?"
)

#: Multipliers for the magnitude group of :data:`_NUMBER`.
_SCALES: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
}

#: Units a token of each kind may match.
_COMPATIBLE: dict[str, tuple[Unit, ...]] = {
    "money": ("money",),
    "pct": ("pct",),
    "ratio": ("ratio", "number"),
    "plain": ("count", "number", "ratio"),
}


@dataclass(frozen=True)
class NumberToken:
    """A number found in text."""

    text: str
    value: float
    decimals: int
    kind: str
    position: int
    scale: float = 1.0


@dataclass(frozen=True)
class ConsistencyReport:
    """Outcome of a consistency check."""

    checked: int
    unmatched: list[NumberToken] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every number is backed by a fact and no required fact is missing."""
        return not self.unmatched and not self.missing_required

    def summary(self) -> str:
        """One-line human-readable summary."""
        if self.ok:
            return f"OK: all {self.checked} numbers match the run results"
        parts = []
        if self.unmatched:
            parts.append("unsupported numbers: " + ", ".join(t.text for t in self.unmatched))
        if self.missing_required:
            parts.append("missing facts: " + ", ".join(self.missing_required))
        return "FAILED: " + "; ".join(parts)


def extract_numbers(text: str) -> list[NumberToken]:
    """Find every number in ``text``."""
    tokens = []
    for m in _NUMBER.finditer(text):
        raw = m.group("num")
        scale = _SCALES[m.group("scale").strip().lower()] if m.group("scale") else 1.0
        value = float(raw.replace(",", "")) * scale
        if m.group("sign"):
            value = -value
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        suffix = (m.group("suffix") or "").strip()
        if m.group("cur"):
            kind = "money"
        elif suffix in {"%", "percent"}:
            kind = "pct"
        elif suffix == "x":
            kind = "ratio"
        else:
            kind = "plain"
        tokens.append(NumberToken(m.group(0), value, decimals, kind, m.start(), scale))
    return tokens


def _matches(token: NumberToken, fact: Fact) -> bool:
    if fact.unit not in _COMPATIBLE[token.kind]:
        return False
    # Half a unit in the last digit shown, at the token's magnitude ("$1.2M" is +/- $50k).
    tolerance = 0.5 * 10.0 ** (-token.decimals) * token.scale + 1e-9
    return abs(fact.display_value - token.value) <= tolerance


def check_consistency(
    text: str,
    facts: FactSheet,
    *,
    required: Iterable[str] = (),
    allowed_literals: Iterable[float] = (),
) -> ConsistencyReport:
    """Check that every number in ``text`` is supported by ``facts``.

    Args:
        text: Memo text (Markdown or HTML).
        facts: The facts registered while rendering the deterministic memo.
        required: Fact keys whose formatted value must appear in the text.
        allowed_literals: Plain numbers that are always acceptable (for example a
            confidence level written as "95").
    """
    tokens = extract_numbers(text)
    literals = set(allowed_literals)
    candidates = list(facts.facts.values())
    unmatched = [
        t
        for t in tokens
        if not (t.kind == "plain" and t.value in literals)
        and not any(_matches(t, f) for f in candidates)
    ]
    missing = []
    for key in required:
        fact = facts.facts.get(key)
        if fact is None:
            missing.append(key)
            continue
        if format_value(fact.value, fact.unit, fact.decimals) not in text:
            missing.append(key)
    return ConsistencyReport(len(tokens), unmatched, missing)
