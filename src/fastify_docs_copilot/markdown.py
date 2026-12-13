"""Pure Markdown helpers: cleaning, heading extraction and title detection.

Parsing uses markdown-it-py (CommonMark) instead of regexes so that lines
such as ``# install deps`` inside code fences are never mistaken for headings,
even when the fence is indented inside a list item.
"""

import re
from collections.abc import Iterator
from typing import NamedTuple, TypedDict

from markdown_it import MarkdownIt
from markdown_it.token import Token

# Most Fastify doc pages open with `<h1 align="center">Fastify</h1>`. It is
# site chrome, not the page title, so it is dropped during cleaning.
SITE_BANNER = "Fastify"

# CommonMark plus GFM tables, so table rows can be told apart when chunking.
_parser = MarkdownIt("commonmark").enable("table")

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_ANCHOR = re.compile(r"<a\s+(?:id|name)=\"[^\"]*\"\s*>(.*?)</a>", re.IGNORECASE)
_HTML_H1 = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
# Two or more consecutive blank lines. Line-based (not "\n{3,}") so it also
# works at the start of a segment that follows a code block.
_BLANK_LINE_RUNS = re.compile(r"^(?:\n){2,}", re.MULTILINE)


class Heading(TypedDict):
    level: int
    text: str
    children: list["Heading"]


class HeadingLine(NamedTuple):
    """A heading and where it sits: `line` is 0-based in the source text."""

    line: int
    level: int
    text: str
    nested: bool  # inside a list item or blockquote, not a section boundary


def parse(markdown: str) -> list[Token]:
    """Parse into markdown-it block tokens; `token.map` holds line ranges."""
    return _parser.parse(markdown)


def heading_lines(tokens: list[Token]) -> list[HeadingLine]:
    """Return every heading in document order, with its line number."""
    return [
        HeadingLine(
            line=token.map[0],
            level=int(token.tag[1:]),
            text=_plain_text(tokens[index + 1]),
            nested=token.level > 0,
        )
        for index, token in enumerate(tokens)
        if token.type == "heading_open" and token.map
    ]


def code_line_ranges(tokens: list[Token]) -> list[tuple[int, int]]:
    """Return [start, end) line ranges of fenced and indented code blocks."""
    return [
        (token.map[0], token.map[1])
        for token in tokens
        if token.type in ("fence", "code_block") and token.map
    ]


def clean_markdown(raw: str) -> str:
    """Return a normalized copy of `raw`, leaving code blocks byte-for-byte intact.

    Outside code blocks it removes HTML comments, unwraps `<a id>` anchors,
    drops the site banner, turns other HTML `<h1>` tags into Markdown `#`
    headings, strips trailing whitespace and collapses runs of blank lines.
    """
    text = raw.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    parts = [
        segment if is_code else _clean_prose(segment)
        for is_code, segment in _split_code_segments(text)
    ]
    return "".join(parts).strip("\n") + "\n"


def extract_headings(markdown: str) -> list[Heading]:
    """Return the heading hierarchy as a tree.

    A heading becomes a child of the closest previous heading with a lower
    level, so skipped levels (H2 followed by H4) still nest correctly.
    """
    roots: list[Heading] = []
    stack: list[Heading] = []
    for line in heading_lines(parse(markdown)):
        heading: Heading = {"level": line.level, "text": line.text, "children": []}
        while stack and stack[-1]["level"] >= heading["level"]:
            stack.pop()
        (stack[-1]["children"] if stack else roots).append(heading)
        stack.append(heading)
    return roots


def extract_title(headings: list[Heading], fallback: str) -> str:
    """Return the first H1, else the first heading of any level, else `fallback`."""
    ordered = [h for h in iter_headings(headings) if h["text"]]
    first_h1 = next((h["text"] for h in ordered if h["level"] == 1), None)
    if first_h1:
        return first_h1
    return ordered[0]["text"] if ordered else fallback


def iter_headings(headings: list[Heading]) -> Iterator[Heading]:
    """Yield every heading of the tree in document order (depth-first)."""
    for heading in headings:
        yield heading
        yield from iter_headings(heading["children"])


def _split_code_segments(text: str) -> list[tuple[bool, str]]:
    """Split `text` into consecutive (is_code, segment) pieces, in order."""
    lines = text.splitlines(keepends=True)
    segments: list[tuple[bool, str]] = []
    cursor = 0
    for start, end in code_line_ranges(parse(text)):
        if start > cursor:
            segments.append((False, "".join(lines[cursor:start])))
        segments.append((True, "".join(lines[start:end])))
        cursor = end
    if cursor < len(lines):
        segments.append((False, "".join(lines[cursor:])))
    return segments


def _clean_prose(text: str) -> str:
    text = _HTML_COMMENT.sub("", text)
    text = _ANCHOR.sub(r"\1", text)
    text = _HTML_H1.sub(_html_h1_to_markdown, text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANK_LINE_RUNS.sub("\n", text)


def _html_h1_to_markdown(match: re.Match[str]) -> str:
    title = re.sub(r"<[^>]+>", "", match.group(1)).strip()
    return "" if title == SITE_BANNER else f"# {title}"


def _plain_text(inline: Token) -> str:
    """Flatten an inline token to plain text (drops link targets, backticks)."""
    children = inline.children or []
    return "".join(
        child.content for child in children if child.type in ("text", "code_inline")
    ).strip()
