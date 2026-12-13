from pathlib import Path

import psycopg
import pytest

from fastify_docs_copilot.chunking import chunk_document
from fastify_docs_copilot.documents import discover_markdown_files, load_document
from fastify_docs_copilot.embedding_input import build_document_input, input_hash
from fastify_docs_copilot.ingest import (
    NoMarkdownFilesError,
    ingest,
    plan_changes,
    plan_rechunk,
)


def doc_count(docs_dir: Path) -> int:
    return len(discover_markdown_files(docs_dir))


def expected_chunks(docs_dir: Path) -> int:
    return sum(
        len(chunk_document(load_document(path, docs_dir.parent)))
        for path in discover_markdown_files(docs_dir)
    )


def count_rows(conn: psycopg.Connection) -> tuple[int, int]:
    row = conn.execute(
        "SELECT count(*), count(DISTINCT source_path) FROM documents"
    ).fetchone()
    assert row is not None
    return row[0], row[1]


def chunk_rows(conn: psycopg.Connection, source_path: str | None = None) -> list[tuple]:
    """Every stored chunk, ids included, in a stable order."""
    return conn.execute(
        """
        SELECT c.id, d.source_path, c.chunk_index, c.heading_path, c.content_hash
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE %(path)s::text IS NULL OR d.source_path = %(path)s
        ORDER BY d.source_path, c.chunk_index
        """,
        {"path": source_path},
    ).fetchall()


def test_running_twice_creates_no_duplicates(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    total, chunks = doc_count(docs_dir), expected_chunks(docs_dir)

    first = ingest(conn, docs_dir)
    second = ingest(conn, docs_dir)

    assert (first.inserted, first.rechunked_docs, first.chunks_written) == (total, total, chunks)
    assert second.summary() == (
        f"inserted: 0 / updated: 0 / unchanged: {total} / deleted: 0 / "
        f"rechunked docs: 0 / chunks written: 0 (total: {chunks}) / inputs changed: 0"
    )
    assert first.inputs_changed == chunks
    assert count_rows(conn) == (total, total)


def test_running_twice_does_not_change_chunks(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    ingest(conn, docs_dir)
    before = chunk_rows(conn)

    ingest(conn, docs_dir)

    assert chunk_rows(conn) == before  # same rows, same ids: nothing rewritten
    assert len(before) == expected_chunks(docs_dir)


def test_changed_file_is_updated_and_only_it_is_rechunked(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    total = doc_count(docs_dir)
    ingest(conn, docs_dir)
    untouched = chunk_rows(conn, "docs/Guides/Getting-Started.md")
    routes = docs_dir / "Reference" / "Routes.md"
    routes.write_text(routes.read_text() + "\nA new paragraph.\n")

    report = ingest(conn, docs_dir)

    assert (report.updated, report.unchanged, report.rechunked_docs) == (1, total - 1, 1)
    assert count_rows(conn) == (total, total)
    row = conn.execute(
        "SELECT content FROM documents WHERE source_path = %s",
        ("docs/Reference/Routes.md",),
    ).fetchone()
    assert row is not None and row[0].endswith("A new paragraph.\n")
    assert chunk_rows(conn, "docs/Guides/Getting-Started.md") == untouched


def test_parsing_change_updates_rows_even_if_files_are_unchanged(
    conn: psycopg.Connection, docs_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    total = doc_count(docs_dir)
    ingest(conn, docs_dir)
    # Simulate a new title-extraction rule; no file on disk is touched.
    monkeypatch.setattr(
        "fastify_docs_copilot.documents.extract_title",
        lambda headings, fallback: f"New rule: {fallback}",
    )

    report = ingest(conn, docs_dir)

    assert (report.updated, report.unchanged) == (total, 0)
    assert report.rechunked_docs == 0  # titles are not part of the chunks
    row = conn.execute(
        "SELECT title FROM documents WHERE source_path = %s",
        ("docs/Reference/Routes.md",),
    ).fetchone()
    assert row == ("New rule: Routes",)


def test_removed_file_is_deleted_with_its_chunks(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    total = doc_count(docs_dir)
    ingest(conn, docs_dir)
    routes_chunks = len(chunk_rows(conn, "docs/Reference/Routes.md"))
    chunks_before = len(chunk_rows(conn))
    (docs_dir / "Reference" / "Routes.md").unlink()

    report = ingest(conn, docs_dir)

    assert (report.deleted, report.unchanged, report.rechunked_docs) == (1, total - 1, 0)
    assert count_rows(conn) == (total - 1, total - 1)
    assert routes_chunks > 0
    assert report.total_chunks == chunks_before - routes_chunks  # ON DELETE CASCADE


def test_empty_docs_dir_aborts_without_deleting(
    conn: psycopg.Connection, docs_dir: Path, tmp_path: Path
) -> None:
    total = doc_count(docs_dir)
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


def test_plan_rechunk_keeps_only_documents_whose_chunks_differ(fixtures_root: Path) -> None:
    chunks_by_path = {
        path: chunk_document(load_document(fixtures_root / path, fixtures_root))
        for path in ("docs/Reference/Routes.md", "docs/Guides/Getting-Started.md", "docs/index.md")
    }
    stored = {
        "docs/Reference/Routes.md": [c.content_hash for c in chunks_by_path["docs/Reference/Routes.md"]],
        "docs/Guides/Getting-Started.md": ["stale"],
        # docs/index.md was never chunked
    }

    to_rechunk = plan_rechunk(chunks_by_path, stored)

    assert sorted(to_rechunk) == ["docs/Guides/Getting-Started.md", "docs/index.md"]


def test_ingest_sets_the_embedding_input_hash_of_every_chunk(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    ingest(conn, docs_dir)

    rows = conn.execute(
        """
        SELECT d.title, c.heading_path, c.content, c.input_hash
        FROM chunks c JOIN documents d ON d.id = c.document_id
        """
    ).fetchall()

    assert rows
    assert all(
        stored == input_hash(build_document_input(title, path, content))
        for title, path, content, stored in rows
    )
