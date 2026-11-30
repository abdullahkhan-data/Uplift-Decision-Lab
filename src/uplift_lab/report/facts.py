"""Facts: the numbers a memo is allowed to state, with their display formats.

Every number in a generated memo is produced through a :class:`FactSheet`, which
records the value, unit and formatted text. The numeric-consistency checker later
verifies that every number in a (possibly LLM-edited) memo is a correct rounding of
one of these facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Unit = Literal["money", "pct", "count", "number", "ratio"]


@dataclass(frozen=True)
class Fact:
    """One reportable number."""

    key: str
    value: float
    unit: Unit
    decimals: int

    @property
    def display_value(self) -> float:
        """The value on the scale it is printed on (percentages x 100)."""
        return self.value * 100.0 if self.unit == "pct" else self.value


def format_value(value: float, unit: Unit, decimals: int) -> str:
    """Format ``value`` the way it appears in memos."""
    if unit == "money":
        sign = "-" if value < 0 else ""
        return f"{sign}${abs(value):,.{decimals}f}"
    if unit == "pct":
        return f"{value * 100:.{decimals}f}%"
    if unit == "count":
        return f"{round(value):,}"
    if unit == "ratio":
        return f"{value:.{decimals}f}x"
    return f"{value:,.{decimals}f}"


@dataclass
class FactSheet:
    """Registry of facts, keyed by name."""

    facts: dict[str, Fact] = field(default_factory=dict)

    def add(self, key: str, value: float, unit: Unit, decimals: int = 0) -> str:
        """Register a fact and return its formatted text."""
        if key in self.facts and self.facts[key].value != value:
            raise ValueError(f"fact {key!r} registered twice with different values")
        self.facts[key] = Fact(key, float(value), unit, 0 if unit == "count" else decimals)
        return format_value(value, unit, self.facts[key].decimals)

    def money(self, key: str, value: float, decimals: int = 0) -> str:
        """Register and format a currency amount."""
        return self.add(key, value, "money", decimals)

    def pct(self, key: str, value: float, decimals: int = 1) -> str:
        """Register and format a share given as a fraction (0.25 -> 25.0%)."""
        return self.add(key, value, "pct", decimals)

    def count(self, key: str, value: float) -> str:
        """Register and format an integer count."""
        return self.add(key, value, "count")

    def number(self, key: str, value: float, decimals: int = 2) -> str:
        """Register and format a plain number."""
        return self.add(key, value, "number", decimals)

    def ratio(self, key: str, value: float, decimals: int = 2) -> str:
        """Register and format a multiple (ROI 1.5 -> 1.50x)."""
        return self.add(key, value, "ratio", decimals)

    def to_dict(self) -> dict[str, dict[str, object]]:
        """JSON-friendly representation."""
        return {
            k: {"value": f.value, "unit": f.unit, "decimals": f.decimals}
            for k, f in self.facts.items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, Any]]) -> FactSheet:
        """Inverse of :meth:`to_dict`."""
        sheet = cls()
        for k, d in data.items():
            unit = str(d["unit"])
            if unit not in ("money", "pct", "count", "number", "ratio"):
                raise ValueError(f"unknown unit {unit!r}")
            sheet.facts[k] = Fact(k, float(d["value"]), unit, int(d["decimals"]))  # type: ignore[arg-type]
        return sheet
