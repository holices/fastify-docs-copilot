"""Idempotent ingestion of the Fastify docs: `uv run ingest`.

The `documents` table mirrors `docs_dir`: new files are inserted, changed
files updated, unchanged files skipped and rows for removed files deleted.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from fastify_docs_copilot.db import (
    database_url,
    delete_documents,
    ensure_schema,
    fetch_content_hashes,
    upsert_documents,
)
from fastify_docs_copilot.documents import (
    Document,
    discover_markdown_files,
    load_document,
)

DEFAULT_DOCS_DIR = Path("data/fastify/docs")


class NoMarkdownFilesError(RuntimeError):
    """Raised instead of syncing an empty docs dir, which would delete every row."""


@dataclass
class IngestPlan:
    """What to do with each document, decided by comparing content hashes."""

    to_insert: list[Document] = field(default_factory=list)
    to_update: list[Document] = field(default_factory=list)
    unchanged: list[Document] = field(default_factory=list)
    to_delete: list[str] = field(default_factory=list)  # source paths

    def summary(self) -> str:
        return (
            f"inserted: {len(self.to_insert)} / "
            f"updated: {len(self.to_update)} / "
            f"unchanged: {len(self.unchanged)} / "
            f"deleted: {len(self.to_delete)}"
        )


def plan_changes(
    documents: Sequence[Document], stored_hashes: dict[str, str]
) -> IngestPlan:
    """Classify documents as new, changed, unchanged or deleted. Pure: no I/O."""
    plan = IngestPlan()
    for doc in documents:
        stored = stored_hashes.get(doc.source_path)
        if stored is None:
            plan.to_insert.append(doc)
        elif stored != doc.content_hash:
            plan.to_update.append(doc)
        else:
            plan.unchanged.append(doc)
    on_disk = {doc.source_path for doc in documents}
    plan.to_delete = sorted(set(stored_hashes) - on_disk)
    return plan


def ingest(conn: psycopg.Connection, docs_dir: Path) -> IngestPlan:
    """Sync every Markdown file under `docs_dir` into `documents`, atomically.

    `source_path` is relative to the parent of `docs_dir`, so files under
    `data/fastify/docs` are stored as `docs/...`.
    """
    paths = discover_markdown_files(docs_dir)
    if not paths:
        raise NoMarkdownFilesError(
            f"no .md files found under {docs_dir}; refusing to delete every document"
        )
    root = docs_dir.parent
    documents = [load_document(path, root) for path in paths]
    with conn.transaction():
        ensure_schema(conn)
        plan = plan_changes(documents, fetch_content_hashes(conn))
        upsert_documents(conn, plan.to_insert + plan.to_update)
        delete_documents(conn, plan.to_delete)
    return plan


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ingest the Fastify docs into PostgreSQL.")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help=f"directory scanned recursively for .md files (default: {DEFAULT_DOCS_DIR})",
    )
    args = parser.parse_args(argv)
    if not args.docs_dir.is_dir():
        parser.error(f"docs directory not found: {args.docs_dir}")

    try:
        with psycopg.connect(database_url()) as conn:
            plan = ingest(conn, args.docs_dir)
    except NoMarkdownFilesError as exc:
        parser.exit(1, f"ingest: error: {exc}\n")
    print(plan.summary())


if __name__ == "__main__":
    main()
