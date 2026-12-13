from pathlib import Path

import pytest

from fastify_docs_copilot.chunking import (
    Chunk,
    ChunkConfig,
    chunk_document,
    chunk_markdown,
    estimate_tokens,
)
from fastify_docs_copilot.documents import discover_markdown_files, load_document
from fastify_docs_copilot.markdown import code_line_ranges, parse

# Tiny limits (in tokens of ~4 chars) so short inputs exercise every split rule.
SMALL = ChunkConfig(target_tokens=40, max_tokens=80, overlap_tokens=10)


def code_blocks(markdown: str) -> list[str]:
    lines = markdown.splitlines(keepends=True)
    return ["".join(lines[a:b]) for a, b in code_line_ranges(parse(markdown))]


def paths(chunks: list[Chunk]) -> list[str]:
    return [c.heading_path for c in chunks]


def paragraphs(count: int) -> str:
    return "".join(f"Paragraph {i} line one.\nParagraph {i} line two.\n\n" for i in range(count))


def test_small_document_produces_exactly_one_chunk() -> None:
    markdown = "# Getting Started\n\nInstall it.\n\n#### Note\n\nAn H4 is not a boundary.\n"

    chunks = chunk_markdown(markdown)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert (chunk.chunk_index, chunk.heading_path, chunk.content) == (0, "Getting Started", markdown)
    assert chunk.token_count == estimate_tokens(markdown)


def test_heading_paths_follow_nested_headings() -> None:
    markdown = "# A\n\nintro\n\n## B\n\nb\n\n### C\n\nc\n\n## D\n\nd\n"

    assert paths(chunk_markdown(markdown)) == ["A", "A > B", "A > B > C", "A > D"]


def test_text_before_first_heading_has_empty_path() -> None:
    assert paths(chunk_markdown("Preface.\n\n## B\n\nb\n")) == ["", "B"]


def test_heading_only_section_produces_no_chunk_but_stays_in_paths() -> None:
    chunks = chunk_markdown("## Server\n\n### Methods\n\ntext\n")

    assert paths(chunks) == ["Server > Methods"]


def test_oversized_section_is_split_at_deeper_headings() -> None:
    markdown = (
        "## A\n\n### B\n\n"
        + "#### C\n\n" + paragraphs(3)
        + "#### D\n\n" + paragraphs(3)
        + "#### E\n\n" + paragraphs(3)
    )

    chunks = chunk_markdown(markdown, SMALL)

    assert estimate_tokens(markdown) > SMALL.max_tokens  # B alone is oversized
    assert paths(chunks) == ["A > B > C", "A > B > D", "A > B > E"]
    assert chunks[0].content.startswith("#### C\n")


def test_no_chunk_splits_a_code_fence() -> None:
    # Blank lines inside the fence are a trap for blank-line splitting.
    big_fence = "```js\n" + "".join(f"const v{i} = {i}\n\n" for i in range(40)) + "```\n"
    markdown = "## Code\n\n" + paragraphs(3) + big_fence + "\n" + paragraphs(3)

    chunks = chunk_markdown(markdown, SMALL)

    assert len(chunks) > 1
    holders = [c for c in chunks if big_fence in c.content]
    assert len(holders) == 1
    assert holders[0].token_count > SMALL.max_tokens  # kept whole despite the limit


@pytest.mark.parametrize("config", [ChunkConfig(), SMALL], ids=["default", "small"])
def test_fixture_code_blocks_are_never_split(fixtures_root: Path, config: ChunkConfig) -> None:
    for path in discover_markdown_files(fixtures_root / "docs"):
        doc = load_document(path, fixtures_root)
        chunks = chunk_document(doc, config)
        for block in code_blocks(doc.content):
            assert sum(block in c.content for c in chunks) == 1, (doc.source_path, block)


def test_oversized_section_is_packed_by_paragraphs_with_overlap() -> None:
    markdown = "## A\n\n" + paragraphs(8)

    chunks = chunk_markdown(markdown, SMALL)

    assert len(chunks) > 1
    assert all(c.heading_path == "A" for c in chunks)
    assert all(c.token_count <= SMALL.max_tokens for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        # The next chunk starts by repeating the previous chunk's last line.
        assert current.content.splitlines()[0] == previous.content.splitlines()[-1]


def test_oversized_table_repeats_its_header_in_every_piece() -> None:
    header = "| Code | Description |\n|------|-------------|\n"
    rows = [f"| FST_ERR_{i:03} | Something went wrong number {i} |\n" for i in range(20)]
    markdown = "## Errors\n\n" + header + "".join(rows)

    chunks = chunk_markdown(markdown, SMALL)

    assert len(chunks) > 1
    assert chunks[0].content.startswith("## Errors\n\n" + header)
    assert all(c.content.startswith(header) for c in chunks[1:])
    assert all(sum(row in c.content for c in chunks) == 1 for row in rows)


def test_chunking_is_deterministic(fixtures_root: Path) -> None:
    for path in discover_markdown_files(fixtures_root / "docs"):
        doc = load_document(path, fixtures_root)
        assert chunk_document(doc, SMALL) == chunk_document(doc, SMALL)
    markdown = "## A\n\n" + paragraphs(8)
    assert chunk_markdown(markdown, SMALL) == chunk_markdown(markdown, SMALL)


def test_chunk_hash_depends_on_heading_path() -> None:
    first = chunk_markdown("## A\n\nsame text\n")[0]
    second = chunk_markdown("## B\n\nsame text\n")[0]

    assert first.content_hash != second.content_hash
