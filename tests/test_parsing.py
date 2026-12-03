from pathlib import Path

import pytest

from fastify_docs_copilot.documents import build_url, load_document, sha256_hex
from fastify_docs_copilot.markdown import clean_markdown, extract_headings, extract_title


def test_load_document_extracts_title_headings_and_url(fixtures_root: Path) -> None:
    doc = load_document(fixtures_root / "docs/Reference/Routes.md", fixtures_root)

    assert doc.source_path == "docs/Reference/Routes.md"
    assert doc.url == "https://fastify.dev/docs/latest/Reference/Routes/"
    # The page has no real H1 (only the "Fastify" banner), so the file name wins.
    assert doc.title == "Routes"
    assert doc.headings == [
        {
            "level": 2,
            "text": "Routes",
            "children": [
                {"level": 3, "text": "Full declaration", "children": []},
                {"level": 3, "text": "Routes options", "children": []},
                {
                    "level": 3,
                    "text": "Constraints",
                    "children": [
                        {"level": 4, "text": "Version Constraints", "children": []}
                    ],
                },
            ],
        }
    ]
    assert doc.content_hash == sha256_hex(doc.content)


def test_load_document_uses_first_markdown_h1_as_title(fixtures_root: Path) -> None:
    doc = load_document(fixtures_root / "docs/Guides/Getting-Started.md", fixtures_root)

    assert doc.title == "Getting Started"
    assert [h["text"] for h in doc.headings] == ["Getting Started"]
    assert doc.headings[0]["children"][0]["text"] == "Install"


def test_clean_markdown_removes_noise_and_keeps_code_blocks(fixtures_root: Path) -> None:
    raw = (fixtures_root / "docs/Reference/Routes.md").read_text()

    content = clean_markdown(raw)

    assert "Fastify</h1>" not in content
    assert "<a id=" not in content
    assert "<!--" not in content
    assert "\n\n\n" not in content
    assert content.startswith("## Routes\n")
    assert "```js\nfastify.route(options)\n```" in content
    # Indented fence inside a list item is kept verbatim, indentation included.
    assert "  # Not a heading: this is a comment inside an indented code fence\n" in content


def test_html_h1_other_than_banner_becomes_the_title() -> None:
    content = clean_markdown('<h1 align="center">Serverless</h1>\n\nRun it.\n')

    assert content.startswith("# Serverless\n")
    assert extract_title(extract_headings(content), fallback="x") == "Serverless"


def test_anchor_with_text_is_unwrapped() -> None:
    content = clean_markdown('| <a id="FSTWRN001">FSTWRN001</a> | Missing schema |\n')

    assert content == "| FSTWRN001 | Missing schema |\n"


def test_headings_skip_levels_and_strip_inline_markup() -> None:
    headings = extract_headings("## `Content-Type` [Parser](#x)\n\n#### Body\n")

    assert headings == [
        {
            "level": 2,
            "text": "Content-Type Parser",
            "children": [{"level": 4, "text": "Body", "children": []}],
        }
    ]


def test_title_falls_back_when_there_is_no_h1() -> None:
    assert extract_title(extract_headings("## Only H2\n"), fallback="Routes") == "Routes"


@pytest.mark.parametrize(
    ("source_path", "expected"),
    [
        ("docs/Reference/Routes.md", "https://fastify.dev/docs/latest/Reference/Routes/"),
        (
            "docs/Guides/Write-Type-Provider.md",
            "https://fastify.dev/docs/latest/Guides/Write-Type-Provider/",
        ),
        ("docs/Reference/Index.md", "https://fastify.dev/docs/latest/Reference/"),
        ("docs/index.md", "https://fastify.dev/docs/latest/"),
    ],
)
def test_build_url(source_path: str, expected: str) -> None:
    assert build_url(source_path) == expected
