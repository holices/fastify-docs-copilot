import shutil
from pathlib import Path

import psycopg
import pytest

from fastify_docs_copilot.documents import discover_markdown_files, load_document
from fastify_docs_copilot.ingest import NoMarkdownFilesError, ingest, plan_changes


@pytest.fixture
def docs_dir(fixtures_root: Path, tmp_path: Path) -> Path:
    """A writable copy of the fixture docs, so tests can edit files."""
    target = tmp_path / "fastify" / "docs"
    shutil.copytree(fixtures_root / "docs", target)
    return target


def count_rows(conn: psycopg.Connection) -> tuple[int, int]:
    row = conn.execute(
        "SELECT count(*), count(DISTINCT source_path) FROM documents"
    ).fetchone()
    assert row is not None
    return row[0], row[1]


def test_running_twice_creates_no_duplicates(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    total = len(discover_markdown_files(docs_dir))

    first = ingest(conn, docs_dir)
    second = ingest(conn, docs_dir)

    assert first.summary() == f"inserted: {total} / updated: 0 / unchanged: 0 / deleted: 0"
    assert second.summary() == f"inserted: 0 / updated: 0 / unchanged: {total} / deleted: 0"
    assert count_rows(conn) == (total, total)


def test_changed_file_is_updated_in_place(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    total = len(discover_markdown_files(docs_dir))
    ingest(conn, docs_dir)
    routes = docs_dir / "Reference" / "Routes.md"
    routes.write_text(routes.read_text() + "\nA new paragraph.\n")

    plan = ingest(conn, docs_dir)

    assert plan.summary() == f"inserted: 0 / updated: 1 / unchanged: {total - 1} / deleted: 0"
    assert count_rows(conn) == (total, total)
    row = conn.execute(
        "SELECT content FROM documents WHERE source_path = %s",
        ("docs/Reference/Routes.md",),
    ).fetchone()
    assert row is not None and row[0].endswith("A new paragraph.\n")


def test_parsing_change_updates_rows_even_if_files_are_unchanged(
    conn: psycopg.Connection, docs_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    total = len(discover_markdown_files(docs_dir))
    ingest(conn, docs_dir)
    # Simulate a new title-extraction rule; no file on disk is touched.
    monkeypatch.setattr(
        "fastify_docs_copilot.documents.extract_title",
        lambda headings, fallback: f"New rule: {fallback}",
    )

    plan = ingest(conn, docs_dir)

    assert plan.summary() == f"inserted: 0 / updated: {total} / unchanged: 0 / deleted: 0"
    row = conn.execute(
        "SELECT title FROM documents WHERE source_path = %s",
        ("docs/Reference/Routes.md",),
    ).fetchone()
    assert row == ("New rule: Routes",)


def test_removed_file_is_deleted(conn: psycopg.Connection, docs_dir: Path) -> None:
    total = len(discover_markdown_files(docs_dir))
    ingest(conn, docs_dir)
    (docs_dir / "Reference" / "Routes.md").unlink()

    plan = ingest(conn, docs_dir)

    assert plan.summary() == f"inserted: 0 / updated: 0 / unchanged: {total - 1} / deleted: 1"
    assert count_rows(conn) == (total - 1, total - 1)
    row = conn.execute(
        "SELECT 1 FROM documents WHERE source_path = %s", ("docs/Reference/Routes.md",)
    ).fetchone()
    assert row is None


def test_empty_docs_dir_aborts_without_deleting(
    conn: psycopg.Connection, docs_dir: Path, tmp_path: Path
) -> None:
    total = len(discover_markdown_files(docs_dir))
    ingest(conn, docs_dir)
    empty_dir = tmp_path / "empty" / "docs"
    empty_dir.mkdir(parents=True)

    with pytest.raises(NoMarkdownFilesError):
        ingest(conn, empty_dir)

    assert count_rows(conn) == (total, total)


def test_plan_changes_classifies_by_hash(fixtures_root: Path) -> None:
    routes, started = (
        load_document(fixtures_root / path, fixtures_root)
        for path in ("docs/Reference/Routes.md", "docs/Guides/Getting-Started.md")
    )
    stored = {
        routes.source_path: routes.content_hash,
        started.source_path: "stale",
        "docs/Reference/Removed.md": "gone",
    }
    new = load_document(fixtures_root / "docs/index.md", fixtures_root)

    plan = plan_changes([routes, started, new], stored)

    assert plan.unchanged == [routes]
    assert plan.to_update == [started]
    assert plan.to_insert == [new]
    assert plan.to_delete == ["docs/Reference/Removed.md"]
