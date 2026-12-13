"""Split a document into retrieval chunks. Pure: no I/O, no database.

Splitting uses Markdown-aware split points, coarsest first:

1. headings of level <= `split_level` (always): one section per heading;
2. deeper headings (H4, then H5...), only for sections over `max_tokens`;
3. top-level blocks (paragraph, list, table, code...), packed up to
   `target_tokens`, with ~`overlap_tokens` of trailing lines repeated;
4. inside an oversized block: list items, table rows (header repeated),
   then single lines.

A code block is never split, even if it exceeds `max_tokens`. Chunks never
span two headings, so each chunk's `heading_path` is exact.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from markdown_it.token import Token

from fastify_docs_copilot.documents import Document
from fastify_docs_copilot.hashing import canonical_hash
from fastify_docs_copilot.markdown import HeadingLine, code_line_ranges, heading_lines, parse

HEADING_PATH_SEPARATOR = " > "


@dataclass(frozen=True)
class ChunkConfig:
    """Every chunking limit, in one place. Tokens are estimated, see below."""

    target_tokens: int = 400
    max_tokens: int = 800
    overlap_tokens: int = 50
    chars_per_token: int = 4
    split_level: int = 3


DEFAULT_CONFIG = ChunkConfig()


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    heading_path: str
    content: str
    token_count: int
    content_hash: str


def estimate_tokens(text: str, config: ChunkConfig = DEFAULT_CONFIG) -> int:
    """Cheap token estimate (~4 chars per token): no tokenizer dependency."""
    return math.ceil(len(text) / config.chars_per_token)


def chunk_document(doc: Document, config: ChunkConfig = DEFAULT_CONFIG) -> list[Chunk]:
    return chunk_markdown(doc.content, config)


def chunk_markdown(markdown: str, config: ChunkConfig = DEFAULT_CONFIG) -> list[Chunk]:
    ctx = _Context.build(markdown, config)
    root = _Section(path=(), start=0, end=len(ctx.lines), has_heading=False)
    boundaries = [h for h in ctx.headings if h.level <= config.split_level]
    drafts = [
        draft
        for section in _subsections(root, boundaries, ctx)
        for draft in _chunk_section(section, ctx)
    ]
    return [_make_chunk(index, path, content, config) for index, (path, content) in enumerate(drafts)]


# --- internals -------------------------------------------------------------

PieceKind = Literal["text", "code", "table"]


@dataclass(frozen=True)
class _Section:
    """Lines [start, end) under one heading; `path` is that heading's path."""

    path: tuple[str, ...]
    start: int
    end: int
    has_heading: bool  # False only for text before the first heading


@dataclass(frozen=True)
class _Piece:
    """The smallest unit packed into chunks: whole lines of the source."""

    text: str
    kind: PieceKind


@dataclass(frozen=True)
class _Context:
    lines: list[str]
    tokens: list[Token]
    headings: list[HeadingLine]  # top-level only: nested ones are not boundaries
    paths: dict[int, tuple[str, ...]]  # heading line -> path from the root
    code_ranges: list[tuple[int, int]]
    config: ChunkConfig

    @classmethod
    def build(cls, markdown: str, config: ChunkConfig) -> "_Context":
        tokens = parse(markdown)
        headings = [h for h in heading_lines(tokens) if not h.nested]
        return cls(
            lines=markdown.splitlines(keepends=True),
            tokens=tokens,
            headings=headings,
            paths=_heading_paths(headings),
            code_ranges=code_line_ranges(tokens),
            config=config,
        )

    def text(self, start: int, end: int) -> str:
        return "".join(self.lines[start:end])

    def tokens_of(self, text: str) -> int:
        return estimate_tokens(text, self.config)


def _heading_paths(headings: Sequence[HeadingLine]) -> dict[int, tuple[str, ...]]:
    """Map each heading's line to its ancestors' texts plus its own."""
    stack: list[HeadingLine] = []
    paths: dict[int, tuple[str, ...]] = {}
    for heading in headings:
        while stack and stack[-1].level >= heading.level:
            stack.pop()
        stack.append(heading)
        paths[heading.line] = tuple(h.text for h in stack)
    return paths


def _subsections(
    section: _Section, boundaries: Sequence[HeadingLine], ctx: _Context
) -> list[_Section]:
    """Cut `section` at `boundaries`; text before the first one keeps `section.path`."""
    cuts = [h for h in boundaries if section.start <= h.line < section.end]
    if section.has_heading:
        cuts = [h for h in cuts if h.line != section.start]
    first = cuts[0].line if cuts else section.end
    parts = [_Section(section.path, section.start, first, section.has_heading)]
    for heading, nxt in zip(cuts, [*cuts[1:], None]):
        end = nxt.line if nxt else section.end
        parts.append(_Section(ctx.paths[heading.line], heading.line, end, has_heading=True))
    return parts


def _chunk_section(section: _Section, ctx: _Context) -> list[tuple[tuple[str, ...], str]]:
    body_start = section.start + 1 if section.has_heading else section.start
    if not ctx.text(body_start, section.end).strip():
        return []  # heading only: it still appears in its subsections' paths

    text = ctx.text(section.start, section.end)
    if ctx.tokens_of(text) <= ctx.config.max_tokens:
        return [(section.path, _normalize(text))]

    deeper = [
        h
        for h in ctx.headings
        if section.start <= h.line < section.end
        and not (section.has_heading and h.line == section.start)
    ]
    if deeper:
        level = min(h.level for h in deeper)
        return [
            draft
            for sub in _subsections(section, [h for h in deeper if h.level == level], ctx)
            for draft in _chunk_section(sub, ctx)
        ]

    pieces = _block_pieces(section, ctx)
    return [(section.path, content) for content in _pack(pieces, ctx)]


def _block_pieces(section: _Section, ctx: _Context) -> list[_Piece]:
    """Top-level blocks of `section`, oversized ones split into smaller pieces.

    Each block spans from its first line to the next block's first line, so
    concatenating the pieces reproduces the section text exactly.
    """
    blocks = [
        token
        for token in ctx.tokens
        if token.level == 0
        and token.nesting >= 0
        and token.map
        and section.start <= token.map[0] < section.end
    ]
    starts = [b.map[0] for b in blocks if b.map]
    pieces: list[_Piece] = []
    if not starts or starts[0] > section.start:
        lead_end = starts[0] if starts else section.end
        pieces.extend(_line_pieces(section.start, lead_end, ctx))
    for block, end in zip(blocks, [*starts[1:], section.end]):
        assert block.map is not None
        pieces.extend(_split_block(block, block.map[0], end, ctx))
    if section.has_heading and len(pieces) > 1:
        # Glue the heading line to the next piece so it never ends up alone
        # in a chunk (e.g. a heading followed by a huge code block).
        heading, first = pieces[0], pieces[1]
        pieces[0:2] = [_Piece(heading.text + first.text, first.kind)]
    return pieces


def _split_block(block: Token, start: int, end: int, ctx: _Context) -> list[_Piece]:
    text = ctx.text(start, end)
    if block.type in ("fence", "code_block"):
        return [_Piece(text, "code")]
    kind: PieceKind = "table" if block.type == "table_open" else "text"
    if ctx.tokens_of(text) <= ctx.config.max_tokens:
        return [_Piece(text, kind)]
    if block.type == "table_open":
        return _table_pieces(start, end, ctx)
    if block.type in ("bullet_list_open", "ordered_list_open"):
        return _list_item_pieces(start, end, ctx)
    return _line_pieces(start, end, ctx)


def _list_item_pieces(start: int, end: int, ctx: _Context) -> list[_Piece]:
    """One piece per top-level item; an oversized item falls back to lines."""
    item_starts = [
        t.map[0]
        for t in ctx.tokens
        if t.type == "list_item_open" and t.level == 1 and t.map and start <= t.map[0] < end
    ]
    pieces: list[_Piece] = []
    for item_start, item_end in zip(item_starts, [*item_starts[1:], end]):
        text = ctx.text(item_start, item_end)
        if ctx.tokens_of(text) <= ctx.config.max_tokens:
            pieces.append(_Piece(text, "text"))
        else:
            pieces.extend(_line_pieces(item_start, item_end, ctx))
    return pieces


def _table_pieces(start: int, end: int, ctx: _Context) -> list[_Piece]:
    """Groups of rows near `target_tokens`, each starting with the header rows."""
    header = ctx.text(start, start + 2)  # header row + delimiter row
    rows = ctx.lines[start + 2 : end]
    pieces: list[_Piece] = []
    group: list[str] = []
    for row in rows:
        candidate = header + "".join([*group, row])
        if group and ctx.tokens_of(candidate) > ctx.config.target_tokens:
            pieces.append(_Piece(header + "".join(group), "table"))
            group = []
        group.append(row)
    if group:
        pieces.append(_Piece(header + "".join(group), "table"))
    return pieces


def _line_pieces(start: int, end: int, ctx: _Context) -> list[_Piece]:
    """One piece per line, except code blocks, which stay whole."""
    pieces: list[_Piece] = []
    line = start
    while line < end:
        code = next((r for r in ctx.code_ranges if r[0] <= line < r[1]), None)
        stop = min(code[1], end) if code else line + 1
        pieces.append(_Piece(ctx.text(line, stop), "code" if code else "text"))
        line = stop
    return pieces


def _pack(pieces: Sequence[_Piece], ctx: _Context) -> list[str]:
    """Greedily group pieces up to `target_tokens`, adding overlap between groups."""
    groups: list[list[_Piece]] = []
    current: list[_Piece] = []
    fresh = 0  # pieces in `current` that are not overlap
    for piece in pieces:
        size = ctx.tokens_of(piece.text)
        if fresh and ctx.tokens_of("".join(p.text for p in current)) + size > ctx.config.target_tokens:
            groups.append(current)
            current = _overlap(current[-1], ctx)
            fresh = 0
        current.append(piece)
        fresh += 1
    if fresh:
        groups.append(current)
    return [_normalize("".join(p.text for p in group)) for group in groups]


def _overlap(last: _Piece, ctx: _Context) -> list[_Piece]:
    """Trailing whole lines of `last`, up to `overlap_tokens`; none after code/tables."""
    if last.kind != "text":
        return []
    lines = last.text.splitlines(keepends=True)
    taken: list[str] = []
    budget = ctx.config.overlap_tokens
    for line in reversed(lines):
        cost = ctx.tokens_of(line) if line.strip() else 0
        if cost > budget:
            break
        budget -= cost
        taken.insert(0, line)
    text = "".join(taken)
    return [_Piece(text, "text")] if text.strip() else []


def _normalize(text: str) -> str:
    return text.strip("\n") + "\n"


def _make_chunk(
    index: int, path: tuple[str, ...], content: str, config: ChunkConfig
) -> Chunk:
    heading_path = HEADING_PATH_SEPARATOR.join(part for part in path if part)
    return Chunk(
        chunk_index=index,
        heading_path=heading_path,
        content=content,
        token_count=estimate_tokens(content, config),
        content_hash=canonical_hash({"heading_path": heading_path, "content": content}),
    )
