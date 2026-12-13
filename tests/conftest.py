import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from fastify_docs_copilot.db import database_url

FIXTURES_ROOT = Path(__file__).parent / "fixtures" / "fastify"


@pytest.fixture
def fixtures_root() -> Path:
    return FIXTURES_ROOT


@pytest.fixture
def docs_dir(fixtures_root: Path, tmp_path: Path) -> Path:
    """A writable copy of the fixture docs, so tests can edit files."""
    target = tmp_path / "fastify" / "docs"
    shutil.copytree(fixtures_root / "docs", target)
    return target


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection whose `search_path` points at a throwaway schema.

    Each test gets its own empty schema, so tests never touch the real
    `documents` table and cannot leak state into each other.
    """
    try:
        connection = psycopg.connect(database_url(), autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable (run `docker compose up -d`): {exc}")

    schema = f"test_{uuid.uuid4().hex}"
    with connection:
        connection.execute(f'CREATE SCHEMA "{schema}"')
        # `public` second: tables resolve to the test schema first, while the
        # pgvector `vector` type (installed in public) stays visible.
        connection.execute(f'SET search_path TO "{schema}", public')
        try:
            yield connection
        finally:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')
