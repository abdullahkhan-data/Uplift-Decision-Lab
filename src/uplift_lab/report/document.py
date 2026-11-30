"""A tiny document model rendered to both Markdown and standalone HTML.

Keeping the memo as structured blocks (instead of Markdown text converted to
HTML) means both outputs are produced from one source and no Markdown parser is
needed. Inline ``**bold**`` is the only inline markup supported.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

_BOLD = re.compile(r"\*\*(.+?)\*\*")


@dataclass(frozen=True)
class Heading:
    """Section heading (level 1-3)."""

    text: str
    level: int = 2


@dataclass(frozen=True)
class Paragraph:
    """A paragraph of text."""

    text: str


@dataclass(frozen=True)
class Bullets:
    """An unordered list."""

    items: list[str]


@dataclass(frozen=True)
class Table:
    """A simple table; ``align`` holds "l" or "r" per column."""

    header: list[str]
    rows: list[list[str]]
    align: list[str] = field(default_factory=list)


Block = Heading | Paragraph | Bullets | Table


@dataclass
class Document:
    """An ordered list of blocks with a title."""

    title: str
    blocks: list[Block] = field(default_factory=list)

    def add(self, block: Block) -> Document:
        """Append a block and return ``self`` for chaining."""
        self.blocks.append(block)
        return self

    # ------------------------------------------------------------------ markdown
    def to_markdown(self) -> str:
        """Render as GitHub-flavoured Markdown."""
        out = [f"# {self.title}", ""]
        for b in self.blocks:
            if isinstance(b, Heading):
                out += ["#" * max(1, min(b.level, 3)) + " " + b.text, ""]
            elif isinstance(b, Paragraph):
                out += [b.text, ""]
            elif isinstance(b, Bullets):
                out += [f"- {item}" for item in b.items] + [""]
            else:
                align = b.align or ["l"] * len(b.header)
                out.append("| " + " | ".join(b.header) + " |")
                out.append("|" + "|".join("---:" if a == "r" else "---" for a in align) + "|")
                out += ["| " + " | ".join(r) + " |" for r in b.rows]
                out.append("")
        return "\n".join(out).rstrip() + "\n"

    # ------------------------------------------------------------------ html
    @staticmethod
    def _inline(text: str) -> str:
        return _BOLD.sub(r"<strong>\1</strong>", html.escape(text, quote=False))

    def to_html(self) -> str:
        """Render as a standalone, print-friendly HTML page."""
        body: list[str] = [f"<h1>{self._inline(self.title)}</h1>"]
        for b in self.blocks:
            if isinstance(b, Heading):
                level = max(2, min(b.level, 3))
                body.append(f"<h{level}>{self._inline(b.text)}</h{level}>")
            elif isinstance(b, Paragraph):
                body.append(f"<p>{self._inline(b.text)}</p>")
            elif isinstance(b, Bullets):
                items = "".join(f"<li>{self._inline(i)}</li>" for i in b.items)
                body.append(f"<ul>{items}</ul>")
            else:
                align = b.align or ["l"] * len(b.header)
                cls = ['class="num"' if a == "r" else "" for a in align]
                head = "".join(
                    f"<th {c}>{self._inline(h)}</th>" for h, c in zip(b.header, cls, strict=True)
                )
                rows = "".join(
                    "<tr>"
                    + "".join(
                        f"<td {c}>{self._inline(v)}</td>" for v, c in zip(r, cls, strict=True)
                    )
                    + "</tr>"
                    for r in b.rows
                )
                body.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        content = "\n".join(body)
        return _HTML_TEMPLATE.format(title=html.escape(self.title), content=content)


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ color-scheme: light dark; --fg:#1b1f24; --bg:#ffffff; --muted:#5b6470; --line:#d9dee4;
          --accent:#0f8f80; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --fg:#e6e9ee; --bg:#0d1117; --muted:#9aa4b2; --line:#2a313b; --accent:#34d3be; }}
  }}
  body {{ font: 15px/1.55 Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
          color: var(--fg); background: var(--bg); max-width: 860px; margin: 2rem auto;
          padding: 0 16px; }}
  h1 {{ font-size: 1.6rem; margin-bottom: .25rem; }}
  h2 {{ font-size: 1.1rem; margin-top: 1.6rem; border-bottom: 1px solid var(--line);
        padding-bottom: .25rem; color: var(--accent); }}
  table {{ border-collapse: collapse; width: 100%; margin: .5rem 0 1rem; font-size: .92rem; }}
  th, td {{ border-bottom: 1px solid var(--line); padding: .35rem .5rem; text-align: left;
            vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  @media print {{ body {{ margin: 0; max-width: none; }} }}
</style>
</head>
<body>
<main>
{content}
</main>
</body>
</html>
"""
