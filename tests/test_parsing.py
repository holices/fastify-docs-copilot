from pathlib import Path

import pytest

from fastify_docs_copilot.documents import build_url, load_document, record_hash
from fastify_docs_copilot.markdown import clean_markdown, extract_headings, extract_title


def test_load_document_extracts_title_headings_and_url(fixtures_root: Path) -> None:
    doc = load_document(fixtures_root / "docs/Reference/Routes.md", fixtures_root)

    assert doc.source_path == "docs/Reference/Routes.md"
    assert doc.url == "https://fastify.dev/docs/latest/Reference/Routes/"
    # No real H1 (only the "Fastify" banner), so the first heading (an H2) wins.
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
    assert doc.content_hash == record_hash(
        url=doc.url, title=doc.title, headings=doc.headings, content=doc.content
    )


def test_record_hash_covers_every_stored_field() -> None:
    base = {"url": "u", "title": "T", "headings": [], "content": "body\n"}
    variants = [
        {**base, "url": "u2"},
        {**base, "title": "T2"},
        {**base, "headings": [{"level": 1, "text": "T", "children": []}]},
        {**base, "content": "body 2\n"},
    ]

    assert record_hash(**base) == record_hash(**dict(base))
    assert all(record_hash(**variant) != record_hash(**base) for variant in variants)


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


def test_doc_starting_with_h2_takes_its_title_from_that_h2(tmp_path: Path) -> None:
    path = tmp_path / "docs" / "Reference" / "Server.md"
    path.parent.mkdir(parents=True)
    path.write_text('<h1 align="center">Fastify</h1>\n\n## Factory\n\n### Options\n')

    doc = load_document(path, tmp_path)

    assert doc.title == "Factory"


def test_first_h1_wins_over_an_earlier_lower_level_heading() -> None:
    headings = extract_headings("## Intro\n\n# Real Title\n")

    assert extract_title(headings, fallback="file") == "Real Title"


def test_title_falls_back_to_file_name_when_there_are_no_headings() -> None:
    assert extract_title(extract_headings("Just a paragraph.\n"), fallback="Routes") == "Routes"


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
