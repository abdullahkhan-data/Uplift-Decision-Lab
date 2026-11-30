from __future__ import annotations

import json
from typing import Any

import pytest

from uplift_lab.report import (
    Bullets,
    Document,
    FactSheet,
    Heading,
    LLMSettings,
    Paragraph,
    Table,
    check_consistency,
    extract_numbers,
    format_value,
    html_to_text,
    polish_memo,
)
from uplift_lab.report.llm import _urllib_transport, chat
from uplift_lab.report.memo import Memo


class TestFacts:
    def test_formats(self) -> None:
        assert format_value(1234.5, "money", 0) == "$1,234"  # banker's rounding of .5 -> even
        assert (
            format_value(-12.345, "money", 2) == "-$12.35"
            or format_value(-12.345, "money", 2) == "-$12.34"
        )
        assert format_value(0.1234, "pct", 1) == "12.3%"
        assert format_value(12345.0, "count", 0) == "12,345"
        assert format_value(1.5, "ratio", 2) == "1.50x"
        assert format_value(0.25, "number", 2) == "0.25"

    def test_sheet_registration_and_round_trip(self) -> None:
        f = FactSheet()
        assert f.money("rev", 1000.4) == "$1,000"
        assert f.pct("share", 0.5) == "50.0%"
        assert f.count("n", 3.0) == "3"
        assert f.number("q", 0.123) == "0.12"
        assert f.ratio("roi", 2.0) == "2.00x"
        f.money("rev", 1000.4)  # same value again is fine
        with pytest.raises(ValueError, match="twice"):
            f.money("rev", 5.0)
        again = FactSheet.from_dict(json.loads(json.dumps(f.to_dict())))
        assert again.facts == f.facts
        with pytest.raises(ValueError, match="unknown unit"):
            FactSheet.from_dict({"x": {"value": 1, "unit": "furlong", "decimals": 0}})


class TestConsistency:
    def test_extract_numbers(self) -> None:
        tokens = extract_numbers(
            "Send 12,345 e-mails for $1,500.25 (-$3 loss), lift 12.5%, ROI 1.50x; X5 v1.2 a_1"
        )
        assert [(t.value, t.kind, t.decimals) for t in tokens] == [
            (12345.0, "plain", 0),
            (1500.25, "money", 2),
            (-3.0, "money", 0),
            (12.5, "pct", 1),
            (1.5, "ratio", 2),
        ]

    def test_matching_respects_rounding_and_units(self) -> None:
        f = FactSheet()
        f.money("rev", 1234.4)
        f.pct("share", 0.257)
        f.count("n", 500)
        assert check_consistency("We expect $1,234 from 500 customers (25.7%).", f).ok
        assert check_consistency("About $1,200 in revenue", f).unmatched  # wrong rounding
        assert check_consistency("We expect 1,234 dollars", f).unmatched  # plain vs money
        assert check_consistency("Share 26%", f).ok  # coarser rounding of the same fact
        report = check_consistency("Share 30%", f)
        assert not report.ok
        assert "30%" in report.summary()

    @pytest.mark.parametrize(
        "text",
        [
            "Profit of $5k",  # magnitude suffix used to be ignored -> read as $5
            "Profit of $5 million",
            "Profit of 5M dollars",
            "Loss of \u2212$12",  # Unicode minus sign flip
            "Loss of \u2013$12",  # en dash used as a minus
            "a .5% lift",  # leading-dot numbers used to be skipped entirely
            "lift of 25 percent",
        ],
    )
    def test_wrong_numbers_cannot_slip_through(self, text: str) -> None:
        f = FactSheet()
        f.money("profit", 5.0)
        f.money("cost", 12.0)
        f.pct("lift", 0.20)
        f.count("n", 45)
        assert not check_consistency(text, f).ok

    def test_magnitudes_and_percent_words_match_correct_facts(self) -> None:
        f = FactSheet()
        f.money("rev", 1_234_000.0)
        f.pct("lift", 0.25)
        f.money("loss", -12.0)
        text = "Revenue $1.2M ($1,234k), lift 25 percent, loss \u2212$12"
        report = check_consistency(text, f)
        assert report.ok, report.summary()
        assert report.checked == 4

    def test_required_facts_and_literals(self) -> None:
        f = FactSheet()
        f.money("rev", 100.0)
        report = check_consistency("No numbers here.", f, required=["rev", "missing"])
        assert report.missing_required == ["rev", "missing"]
        assert "missing facts" in report.summary()
        assert check_consistency("Top 3 picks", f, allowed_literals=[3]).ok
        assert check_consistency("All good: $100", f, required=["rev"]).summary().startswith("OK")


class TestDocument:
    doc = Document(
        "Title",
        [
            Heading("Section"),
            Paragraph("Some **bold** text & more"),
            Bullets(["one", "two"]),
            Table(["a", "b"], [["1", "2"]], ["l", "r"]),
            Heading("Sub", level=3),
            Table(["x"], [["y"]]),
        ],
    )

    def test_markdown(self) -> None:
        md = self.doc.to_markdown()
        assert md.startswith("# Title\n")
        assert "## Section" in md
        assert "- one" in md
        assert "|---|---:|" in md
        assert "### Sub" in md

    def test_html(self) -> None:
        page = self.doc.to_html()
        assert "<strong>bold</strong>" in page
        assert "&amp; more" in page
        assert '<td class="num">2</td>' in page
        text = html_to_text(page)
        assert "Some bold text & more" in text
        assert "font" not in text  # styles are stripped


@pytest.fixture
def memo() -> Memo:
    f = FactSheet()
    doc = Document("Memo")
    doc.add(
        Paragraph(
            f"Contact {f.count('rec.n_targeted', 1200)} customers for "
            f"{f.money('rec.revenue', 5000)} ({f.money('rec.revenue_lo', 1000)} to "
            f"{f.money('rec.revenue_hi', 9000)}), profit {f.money('rec.profit', 800)}."
        )
    )
    return Memo(doc, f)


def _transport_returning(content: str) -> Any:
    calls: list[dict[str, Any]] = []

    def transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
        calls.append({"url": url, "headers": headers, "body": json.loads(body)})
        return json.dumps({"choices": [{"message": {"content": content}}]}).encode()

    return transport, calls


class TestLLMPolish:
    def test_faithful_rewrite_is_accepted(self, memo: Memo) -> None:
        text = "```markdown\n" + memo.markdown.replace("Contact", "Please contact") + "\n```"
        transport, calls = _transport_returning(text)
        settings = LLMSettings(base_url="http://llm.local/v1", model="m", api_key="k")
        result = polish_memo(memo, settings, transport=transport)
        assert result.polished
        assert result.markdown.startswith("# Memo")
        assert "Please contact" in result.markdown
        assert calls[0]["url"] == "http://llm.local/v1/chat/completions"
        assert calls[0]["headers"]["Authorization"] == "Bearer k"
        assert calls[0]["body"]["model"] == "m"

    def test_changed_number_is_rejected(self, memo: Memo) -> None:
        transport, _ = _transport_returning(memo.markdown.replace("$5,000", "$6,000"))
        result = polish_memo(memo, LLMSettings(), transport=transport)
        assert not result.polished
        assert result.markdown == memo.markdown
        assert "rejected" in result.reason

    def test_dropped_headline_is_rejected(self, memo: Memo) -> None:
        transport, _ = _transport_returning("# Memo\n\nWe recommend a campaign.\n")
        result = polish_memo(memo, LLMSettings(), transport=transport)
        assert not result.polished
        assert result.report is not None
        assert "rec.revenue" in result.report.missing_required

    def test_transport_failures_fall_back(self, memo: Memo) -> None:
        def broken(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
            raise OSError("connection refused")

        result = polish_memo(memo, LLMSettings(), transport=broken)
        assert not result.polished
        assert "connection refused" in result.reason
        garbage, _ = _transport_returning("")
        assert not polish_memo(memo, LLMSettings(), transport=garbage).polished

        def not_json(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
            return b"<html>"

        with pytest.raises(ValueError, match="unexpected response"):
            chat(LLMSettings(), "s", "u", transport=not_json)

    def test_settings_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("UPLIFT_LLM_BASE_URL", "http://x/v1")
        monkeypatch.setenv("UPLIFT_LLM_MODEL", "qwen")
        monkeypatch.delenv("UPLIFT_LLM_API_KEY", raising=False)
        s = LLMSettings.from_env()
        assert (s.base_url, s.model, s.api_key) == ("http://x/v1", "qwen", None)

    def test_urllib_transport_rejects_non_http(self) -> None:
        with pytest.raises(ValueError, match="non-HTTP"):
            _urllib_transport("file:///x", {}, b"", 1.0)
