import shutil
from pathlib import Path

import psycopg
import pytest

from fastify_docs_copilot.documents import discover_markdown_files, load_document
from fastify_docs_copilot.ingest import ingest, plan_changes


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

    assert first.summary() == f"inserted: {total} / updated: 0 / unchanged: 0"
    assert second.summary() == f"inserted: 0 / updated: 0 / unchanged: {total}"
    assert count_rows(conn) == (total, total)


def test_changed_file_is_updated_in_place(
    conn: psycopg.Connection, docs_dir: Path
) -> None:
    total = len(discover_markdown_files(docs_dir))
    ingest(conn, docs_dir)
    routes = docs_dir / "Reference" / "Routes.md"
    routes.write_text(routes.read_text() + "\nA new paragraph.\n")

    plan = ingest(conn, docs_dir)

    assert plan.summary() == f"inserted: 0 / updated: 1 / unchanged: {total - 1}"
    assert count_rows(conn) == (total, total)
    row = conn.execute(
        "SELECT content FROM documents WHERE source_path = %s",
        ("docs/Reference/Routes.md",),
    ).fetchone()
    assert row is not None and row[0].endswith("A new paragraph.\n")


def test_plan_changes_classifies_by_hash(fixtures_root: Path) -> None:
    routes, started = (
        load_document(fixtures_root / path, fixtures_root)
        for path in ("docs/Reference/Routes.md", "docs/Guides/Getting-Started.md")
    )
    stored = {routes.source_path: routes.content_hash, started.source_path: "stale"}
    new = load_document(fixtures_root / "docs/index.md", fixtures_root)

    plan = plan_changes([routes, started, new], stored)

    assert plan.unchanged == [routes]
    assert plan.to_update == [started]
    assert plan.to_insert == [new]
