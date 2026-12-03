"""PostgreSQL access for the `documents` table (psycopg 3)."""

import os
from collections.abc import Iterable, Sequence

import psycopg
from psycopg.types.json import Jsonb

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


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(CREATE_DOCUMENTS_TABLE)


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
