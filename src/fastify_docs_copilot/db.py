"""PostgreSQL access for the `documents` and `chunks` tables (psycopg 3)."""

import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import psycopg
from psycopg.types.json import Jsonb

from fastify_docs_copilot.chunking import Chunk
from fastify_docs_copilot.documents import Document

# Local development credentials from docker-compose.yml, not a secret.
DEFAULT_DATABASE_URL = "postgresql://copilot:copilot@localhost:5433/copilot"

CREATE_DOCUMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS documents (
    id           bigserial   PRIMARY KEY,
    source_path  text        NOT NULL UNIQUE,
    url          text        NOT NULL,
    title        text        NOT NULL,
    headings     jsonb       NOT NULL DEFAULT '[]'::jsonb,
    content      text        NOT NULL,
    content_hash text        NOT NULL,
    ingested_at  timestamptz NOT NULL DEFAULT now()
)
"""

CREATE_CHUNKS_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    document_id  bigint    NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  integer   NOT NULL,
    heading_path text      NOT NULL,
    content      text      NOT NULL,
    token_count  integer   NOT NULL,
    content_hash text      NOT NULL,
    UNIQUE (document_id, chunk_index)
)
"""

UPSERT_DOCUMENT = """
INSERT INTO documents (source_path, url, title, headings, content, content_hash)
VALUES (%(source_path)s, %(url)s, %(title)s, %(headings)s, %(content)s, %(content_hash)s)
ON CONFLICT (source_path) DO UPDATE SET
    url          = EXCLUDED.url,
    title        = EXCLUDED.title,
    headings     = EXCLUDED.headings,
    content      = EXCLUDED.content,
    content_hash = EXCLUDED.content_hash,
    ingested_at  = now()
"""

INSERT_CHUNK = """
INSERT INTO chunks (document_id, chunk_index, heading_path, content, token_count, content_hash)
VALUES (%(document_id)s, %(chunk_index)s, %(heading_path)s, %(content)s,
        %(token_count)s, %(content_hash)s)
"""


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(CREATE_DOCUMENTS_TABLE)
    conn.execute(CREATE_CHUNKS_TABLE)


def fetch_content_hashes(conn: psycopg.Connection) -> dict[str, str]:
    """Return {source_path: content_hash} for every stored document."""
    rows = conn.execute("SELECT source_path, content_hash FROM documents").fetchall()
    return dict(rows)


def upsert_documents(conn: psycopg.Connection, documents: Iterable[Document]) -> None:
    params = [
        {
            "source_path": doc.source_path,
            "url": doc.url,
            "title": doc.title,
            "headings": Jsonb(doc.headings),
            "content": doc.content,
            "content_hash": doc.content_hash,
        }
        for doc in documents
    ]
    if not params:
        return
    with conn.cursor() as cur:
        cur.executemany(UPSERT_DOCUMENT, params)


def delete_documents(conn: psycopg.Connection, source_paths: Sequence[str]) -> None:
    if not source_paths:
        return
    conn.execute(
        "DELETE FROM documents WHERE source_path = ANY(%s)", (list(source_paths),)
    )


def fetch_document_ids(conn: psycopg.Connection, source_paths: Sequence[str]) -> dict[str, int]:
    rows = conn.execute(
        "SELECT source_path, id FROM documents WHERE source_path = ANY(%s)",
        (list(source_paths),),
    ).fetchall()
    return dict(rows)


def fetch_chunk_hashes(conn: psycopg.Connection) -> dict[str, list[str]]:
    """Return {source_path: [chunk content_hash, ...]} in chunk_index order."""
    rows = conn.execute(
        """
        SELECT d.source_path, c.content_hash
        FROM chunks c JOIN documents d ON d.id = c.document_id
        ORDER BY d.source_path, c.chunk_index
        """
    ).fetchall()
    hashes: dict[str, list[str]] = defaultdict(list)
    for source_path, content_hash in rows:
        hashes[source_path].append(content_hash)
    return dict(hashes)


def replace_chunks(
    conn: psycopg.Connection, chunks_by_document: Mapping[int, Sequence[Chunk]]
) -> int:
    """Delete then re-insert all chunks of each given document id.

    Every chunk of a replaced document gets a new id, even if its content is
    unchanged: match chunks across runs by `content_hash`, never by `id`.
    Returns the number of chunks written.
    """
    if not chunks_by_document:
        return 0
    conn.execute(
        "DELETE FROM chunks WHERE document_id = ANY(%s)", (list(chunks_by_document),)
    )
    params = [
        {
            "document_id": document_id,
            "chunk_index": chunk.chunk_index,
            "heading_path": chunk.heading_path,
            "content": chunk.content,
            "token_count": chunk.token_count,
            "content_hash": chunk.content_hash,
        }
        for document_id, chunks in chunks_by_document.items()
        for chunk in chunks
    ]
    if params:
        with conn.cursor() as cur:
            cur.executemany(INSERT_CHUNK, params)
    return len(params)


def count_chunks(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT count(*) FROM chunks").fetchone()
    return row[0] if row else 0
