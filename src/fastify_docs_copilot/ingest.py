"""Idempotent ingestion of the Fastify docs: `uv run ingest`.

The `documents` table mirrors `docs_dir`: new files are inserted, changed
files updated, unchanged files skipped and rows for removed files deleted.
The `chunks` table mirrors the chunker's output: a document is re-chunked
only when its freshly computed chunks differ from the stored ones.
`chunks.input_hash` links each chunk to its embedding input (title, heading
path, content). Ingest keeps it current so a title change can never leave a
chunk joined to a stale vector. Ingest never calls the embedding model.
"""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from fastify_docs_copilot.chunking import Chunk, chunk_document
from fastify_docs_copilot.db import (
    ChunkKey,
    count_chunks,
    database_url,
    delete_documents,
    ensure_schema,
    fetch_chunk_hashes,
    fetch_content_hashes,
    fetch_document_ids,
    fetch_input_hashes,
    replace_chunks,
    update_input_hashes,
    upsert_documents,
)
from fastify_docs_copilot.documents import (
    Document,
    discover_markdown_files,
    load_document,
)
from fastify_docs_copilot.embedding_input import build_document_input, input_hash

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


@dataclass(frozen=True)
class IngestReport:
    inserted: int
    updated: int
    unchanged: int
    deleted: int
    rechunked_docs: int
    chunks_written: int
    total_chunks: int
    inputs_changed: int

    def summary(self) -> str:
        return (
            f"inserted: {self.inserted} / updated: {self.updated} / "
            f"unchanged: {self.unchanged} / deleted: {self.deleted} / "
            f"rechunked docs: {self.rechunked_docs} / "
            f"chunks written: {self.chunks_written} (total: {self.total_chunks}) / "
            f"inputs changed: {self.inputs_changed}"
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


def plan_rechunk(
    chunks_by_path: Mapping[str, list[Chunk]], stored_hashes: Mapping[str, list[str]]
) -> dict[str, list[Chunk]]:
    """Keep the documents whose computed chunks differ from the stored ones. Pure.

    Comparing chunk hashes (not "was the document updated?") also catches
    documents that were never chunked and changes to the chunker itself.
    """
    return {
        path: chunks
        for path, chunks in chunks_by_path.items()
        if [c.content_hash for c in chunks] != stored_hashes.get(path, [])
    }


def expected_input_hashes(
    documents: Sequence[Document], chunks_by_path: Mapping[str, list[Chunk]]
) -> dict[ChunkKey, str]:
    """The embedding input hash every chunk should have. Pure."""
    return {
        (doc.source_path, chunk.chunk_index): input_hash(
            build_document_input(doc.title, chunk.heading_path, chunk.content)
        )
        for doc in documents
        for chunk in chunks_by_path[doc.source_path]
    }


def plan_input_hashes(
    expected: Mapping[ChunkKey, str], stored: Mapping[ChunkKey, str | None]
) -> dict[ChunkKey, str]:
    """Keep the chunks whose stored input hash is missing or different. Pure."""
    return {key: value for key, value in expected.items() if stored.get(key) != value}


def ingest(conn: psycopg.Connection, docs_dir: Path) -> IngestReport:
    """Sync `docs_dir` into `documents` and `chunks`, in one transaction.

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
    chunks_by_path = {doc.source_path: chunk_document(doc) for doc in documents}

    with conn.transaction():
        ensure_schema(conn)
        plan = plan_changes(documents, fetch_content_hashes(conn))
        upsert_documents(conn, plan.to_insert + plan.to_update)
        delete_documents(conn, plan.to_delete)  # their chunks go via ON DELETE CASCADE

        to_rechunk = plan_rechunk(chunks_by_path, fetch_chunk_hashes(conn))
        ids = fetch_document_ids(conn, list(to_rechunk))
        written = replace_chunks(conn, {ids[path]: chunks for path, chunks in to_rechunk.items()})
        total = count_chunks(conn)

        changed_inputs = plan_input_hashes(
            expected_input_hashes(documents, chunks_by_path), fetch_input_hashes(conn)
        )
        update_input_hashes(conn, changed_inputs)

    return IngestReport(
        inserted=len(plan.to_insert),
        updated=len(plan.to_update),
        unchanged=len(plan.unchanged),
        deleted=len(plan.to_delete),
        rechunked_docs=len(to_rechunk),
        chunks_written=written,
        total_chunks=total,
        inputs_changed=len(changed_inputs),
    )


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
            report = ingest(conn, args.docs_dir)
    except NoMarkdownFilesError as exc:
        parser.exit(1, f"ingest: error: {exc}\n")
    print(report.summary())


if __name__ == "__main__":
    main()
