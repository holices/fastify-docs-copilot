import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import psycopg
import pytest

from fastify_docs_copilot import documents
from fastify_docs_copilot.db import EMBEDDING_DIMENSIONS
from fastify_docs_copilot.embed import (
    EmbeddingResult,
    StaleInputHashError,
    embed_chunks,
)
from fastify_docs_copilot.ingest import ingest

ROUTES = "docs/Reference/Routes.md"


class FakeEmbedder:
    """Deterministic, offline embedder: the vector is derived from the text's sha256."""

    def __init__(
        self,
        model: str = "fake-model",
        dimensions: int = EMBEDDING_DIMENSIONS,
        truncate_if: Callable[[str], bool] = lambda text: False,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.truncate_if = truncate_if
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[EmbeddingResult]:
        self.calls.append(list(texts))
        return [EmbeddingResult(self._vector(t), self.truncate_if(t)) for t in texts]

    @property
    def texts(self) -> list[str]:
        return [text for call in self.calls for text in call]

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        repeated = digest * (self.dimensions // len(digest) + 1)
        return [byte / 255 for byte in repeated[: self.dimensions]]


def joined_chunks(conn: psycopg.Connection, model: str, source_path: str) -> int:
    """Chunks of `source_path` that find a vector through chunks.input_hash."""
    row = conn.execute(
        """
        SELECT count(*)
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        JOIN embeddings e ON e.model = %s AND e.input_hash = c.input_hash
        WHERE d.source_path = %s
        """,
        (model, source_path),
    ).fetchone()
    assert row is not None
    return row[0]


def chunk_count(conn: psycopg.Connection, source_path: str) -> int:
    row = conn.execute(
        "SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE d.source_path = %s",
        (source_path,),
    ).fetchone()
    assert row is not None
    return row[0]


def rename_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Change only the Routes title, as a new title rule would; files stay the same."""
    original = documents.extract_title
    monkeypatch.setattr(
        documents,
        "extract_title",
        lambda headings, fallback: "Routing" if fallback == "Routes" else original(headings, fallback),
    )


@pytest.fixture
def ingested(conn: psycopg.Connection, docs_dir: Path) -> Path:
    ingest(conn, docs_dir)
    return docs_dir


def test_second_run_embeds_nothing(conn: psycopg.Connection, ingested: Path) -> None:
    first = embed_chunks(conn, FakeEmbedder())
    embedder = FakeEmbedder()

    second = embed_chunks(conn, embedder)

    assert first.embedded == first.total > 0
    assert (second.embedded, second.reused, second.total) == (0, first.total, first.total)
    assert embedder.calls == []
    assert second.summary().startswith(
        f"embedded: 0 / reused: {first.total} / total: {first.total} (from {second.chunks} chunks)"
    )


def test_identical_inputs_are_embedded_once(conn: psycopg.Connection, tmp_path: Path) -> None:
    docs_dir = tmp_path / "fastify" / "docs"
    for name in ("A.md", "B.md"):
        path = docs_dir / "Guides" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Same Title\n\nSame text.\n")
    ingest(conn, docs_dir)
    embedder = FakeEmbedder()

    report = embed_chunks(conn, embedder)

    assert (report.embedded, report.total, report.chunks) == (1, 1, 2)
    assert len(embedder.texts) == 1


def test_changing_a_document_title_re_embeds_its_chunks(
    conn: psycopg.Connection, ingested: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = embed_chunks(conn, FakeEmbedder())
    rename_routes(monkeypatch)
    ingest(conn, ingested)
    embedder = FakeEmbedder()

    report = embed_chunks(conn, embedder)

    routes_chunks = chunk_count(conn, ROUTES)
    assert (report.embedded, report.reused) == (routes_chunks, first.total - routes_chunks)
    assert all(text.startswith("search_document: Routing") for text in embedder.texts)


def test_title_change_unlinks_old_vectors_until_embed_runs(
    conn: psycopg.Connection, ingested: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embed_chunks(conn, FakeEmbedder())
    routes_chunks = chunk_count(conn, ROUTES)
    assert joined_chunks(conn, "fake-model", ROUTES) == routes_chunks
    rename_routes(monkeypatch)

    report = ingest(conn, ingested)

    # Ingest updated the link at once: no chunk joins the vector of its old title.
    assert report.inputs_changed == routes_chunks
    assert joined_chunks(conn, "fake-model", ROUTES) == 0
    embed_chunks(conn, FakeEmbedder())
    assert joined_chunks(conn, "fake-model", ROUTES) == routes_chunks


def test_changing_the_model_embeds_again_and_keeps_old_vectors(
    conn: psycopg.Connection, ingested: Path
) -> None:
    first = embed_chunks(conn, FakeEmbedder(model="model-a"))
    snapshot_query = (
        "SELECT input_hash, embedding::text, created_at FROM embeddings "
        "WHERE model = 'model-a' ORDER BY input_hash"
    )
    before = conn.execute(snapshot_query).fetchall()

    second = embed_chunks(conn, FakeEmbedder(model="model-b"))

    assert (second.embedded, second.reused) == (first.total, 0)
    assert conn.execute(snapshot_query).fetchall() == before
    row = conn.execute("SELECT count(*) FROM embeddings WHERE model = 'model-b'").fetchone()
    assert row == (first.total,)


def test_batches_never_exceed_batch_size(conn: psycopg.Connection, ingested: Path) -> None:
    embedder = FakeEmbedder()

    report = embed_chunks(conn, embedder, batch_size=2)

    assert all(len(call) <= 2 for call in embedder.calls)
    assert len(embedder.texts) == report.total


def test_truncated_inputs_are_stored_and_reported_on_every_run(
    conn: psycopg.Connection, ingested: Path
) -> None:
    def truncate_if(text: str) -> bool:
        return "Routes > Routes options" in text

    first = embed_chunks(conn, FakeEmbedder(truncate_if=truncate_if))
    second = embed_chunks(conn, FakeEmbedder())  # everything reused

    expected = [(ROUTES, "Routes > Routes options")]
    assert first.truncated == second.truncated == expected
    assert f"  truncated: {ROUTES} [Routes > Routes options]" in second.summary()


@pytest.mark.parametrize("stale_value", [None, "outdated"])
def test_stale_input_hash_aborts_before_embedding(
    conn: psycopg.Connection, ingested: Path, stale_value: str | None
) -> None:
    conn.execute(
        "UPDATE chunks SET input_hash = %s WHERE chunk_index = 0", (stale_value,)
    )
    embedder = FakeEmbedder()

    with pytest.raises(StaleInputHashError, match="uv run ingest"):
        embed_chunks(conn, embedder)

    assert embedder.calls == []


def test_wrong_dimensions_fail_without_writing(conn: psycopg.Connection, ingested: Path) -> None:
    with pytest.raises(ValueError, match="768"):
        embed_chunks(conn, FakeEmbedder(dimensions=3))

    assert conn.execute("SELECT count(*) FROM embeddings").fetchone() == (0,)
