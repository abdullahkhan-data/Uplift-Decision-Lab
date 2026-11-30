"""Executive memo: deterministic templating, numeric-consistency checks, optional LLM polish."""

from uplift_lab.report.consistency import ConsistencyReport, check_consistency, extract_numbers
from uplift_lab.report.document import Bullets, Document, Heading, Paragraph, Table
from uplift_lab.report.facts import Fact, FactSheet, format_value
from uplift_lab.report.llm import LLMSettings, PolishResult, polish_memo
from uplift_lab.report.memo import REQUIRED_FACTS, Memo, build_memo, html_to_text

__all__ = [
    "REQUIRED_FACTS",
    "Bullets",
    "ConsistencyReport",
    "Document",
    "Fact",
    "FactSheet",
    "Heading",
    "LLMSettings",
    "Memo",
    "Paragraph",
    "PolishResult",
    "Table",
    "build_memo",
    "check_consistency",
    "extract_numbers",
    "format_value",
    "html_to_text",
    "polish_memo",
]
