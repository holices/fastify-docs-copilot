"""Fill the embeddings cache for every chunk: `uv run embed`.

The cache is keyed by (model, input_hash), where input_hash is the sha256 of
the exact text sent to the model. Only inputs missing for the current model
are embedded; everything else is reused. `uv run ingest` must run first: it
owns `chunks.input_hash`.
"""

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched
from typing import Protocol

import httpx
import psycopg

from fastify_docs_copilot.db import (
    EMBEDDING_DIMENSIONS,
    count_chunks,
    database_url,
    ensure_schema,
    fetch_cached_hashes,
    fetch_chunk_inputs,
    fetch_truncated_chunks,
    insert_embeddings,
)
from fastify_docs_copilot.embedding_input import build_document_input, input_hash

DEFAULT_OLLAMA_URL = "http://localhost:11434"
# Pinned tag, not `latest`: the model name is part of the cache key, and
# `latest` could silently point at new weights.
DEFAULT_EMBED_MODEL = "nomic-embed-text:v1.5"
EMBED_BATCH_SIZE = 32
OLLAMA_TIMEOUT_SECONDS = 120.0  # the first call also loads the model


@dataclass(frozen=True)
class EmbeddingResult:
    vector: list[float]
    truncated: bool = False


class Embedder(Protocol):
    @property
    def model(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[EmbeddingResult]: ...


class OllamaError(RuntimeError):
    """Ollama answered with an error (model missing, bad request...)."""


class ContextLengthExceeded(OllamaError):
    """An input is longer than the model's context window."""


class StaleInputHashError(RuntimeError):
    """`chunks.input_hash` does not match the input embed would send."""


class OllamaEmbedder:
    """Embeds through Ollama's `/api/embed`, never truncating silently.

    Each batch is sent with `truncate: false`. If Ollama rejects it for
    context length, the batch is retried one input at a time; an input that
    still does not fit is embedded truncated and flagged, so it can be
    reported instead of silently losing its end.
    """

    def __init__(
        self, model: str, base_url: str, client: httpx.Client | None = None
    ) -> None:
        self._model = model
        self._client = client or httpx.Client(
            base_url=base_url, timeout=OLLAMA_TIMEOUT_SECONDS
        )

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> list[EmbeddingResult]:
        try:
            return [EmbeddingResult(v) for v in self._request(texts, truncate=False)]
        except ContextLengthExceeded:
            if len(texts) > 1:
                return [result for text in texts for result in self.embed([text])]
            return [EmbeddingResult(self._request(texts, truncate=True)[0], truncated=True)]

    def _request(self, texts: Sequence[str], *, truncate: bool) -> list[list[float]]:
        response = self._client.post(
            "/api/embed",
            json={"model": self._model, "input": list(texts), "truncate": truncate},
        )
        if response.is_error:
            message = _error_message(response)
            if "context length" in message.lower():
                raise ContextLengthExceeded(message)
            raise OllamaError(f"Ollama returned {response.status_code}: {message}")
        embeddings: list[list[float]] = response.json()["embeddings"]
        if len(embeddings) != len(texts):
            raise OllamaError(f"expected {len(texts)} embeddings, got {len(embeddings)}")
        return embeddings


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", response.text))
    except ValueError:
        return response.text


@dataclass(frozen=True)
class EmbedReport:
    embedded: int
    reused: int
    total: int  # distinct inputs needed by the current chunks
    chunks: int
    truncated: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"embedded: {self.embedded} / reused: {self.reused} / "
            f"total: {self.total} (from {self.chunks} chunks) / "
            f"truncated: {len(self.truncated)}"
        ]
        lines += [f"  truncated: {path} [{heading}]" for path, heading in self.truncated]
        return "\n".join(lines)


def embed_chunks(
    conn: psycopg.Connection, embedder: Embedder, batch_size: int = EMBED_BATCH_SIZE
) -> EmbedReport:
    """Embed every chunk input missing from the cache for `embedder.model`.

    Each batch is committed on its own: cache rows are independent, so an
    interrupted run keeps its progress and the next run resumes. `conn` must
    be in autocommit mode for those commits to be real.
    """
    texts_by_hash = _inputs_by_hash(conn)
    cached = fetch_cached_hashes(conn, embedder.model, list(texts_by_hash))
    missing = [h for h in texts_by_hash if h not in cached]

    for batch in batched(missing, batch_size):
        results = embedder.embed([texts_by_hash[h] for h in batch])
        _check_dimensions(results, embedder.model)
        with conn.transaction():
            insert_embeddings(
                conn,
                embedder.model,
                [(h, r.vector, r.truncated) for h, r in zip(batch, results, strict=True)],
            )

    return EmbedReport(
        embedded=len(missing),
        reused=len(texts_by_hash) - len(missing),
        total=len(texts_by_hash),
        chunks=count_chunks(conn),
        truncated=fetch_truncated_chunks(conn, embedder.model),
    )


def _inputs_by_hash(conn: psycopg.Connection) -> dict[str, str]:
    """Distinct input texts of the current chunks, keyed by hash, in chunk order.

    Fails if any chunk's stored `input_hash` is missing or differs from the
    text rebuilt here: the join chunks -> embeddings would then be wrong.
    """
    texts_by_hash: dict[str, str] = {}
    stale = 0
    for chunk in fetch_chunk_inputs(conn):
        text = build_document_input(chunk.title, chunk.heading_path, chunk.content)
        digest = input_hash(text)
        stale += chunk.input_hash != digest
        texts_by_hash.setdefault(digest, text)
    if stale:
        raise StaleInputHashError(
            f"{stale} chunks have a missing or outdated input_hash: "
            "run `uv run ingest` first"
        )
    return texts_by_hash


def _check_dimensions(results: Sequence[EmbeddingResult], model: str) -> None:
    for result in results:
        if len(result.vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"model {model!r} returned {len(result.vector)} dimensions, "
                f"the embeddings table expects {EMBEDDING_DIMENSIONS}"
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Embed every chunk missing from the embeddings cache (Ollama)."
    )
    parser.parse_args(argv)
    ollama_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)
    embedder = OllamaEmbedder(
        model=os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL), base_url=ollama_url
    )
    try:
        # autocommit: each batch's `conn.transaction()` is then a real commit.
        with psycopg.connect(database_url(), autocommit=True) as conn:
            ensure_schema(conn)
            report = embed_chunks(conn, embedder)
    except (StaleInputHashError, OllamaError) as exc:
        parser.exit(1, f"embed: error: {exc}\n")
    except httpx.TransportError as exc:
        parser.exit(1, f"embed: error: cannot reach Ollama at {ollama_url} ({exc})\n")
    print(report.summary())


if __name__ == "__main__":
    main()
