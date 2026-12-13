import json
from collections.abc import Callable

import httpx
import pytest

from fastify_docs_copilot.embed import ContextLengthExceeded, OllamaEmbedder, OllamaError

# Error body for an input over the context window with `truncate: false`.
# NOT yet captured from a real server (the model could not be pulled): the
# client only relies on the substring "context length". Verify against Ollama.
CONTEXT_ERROR = {"error": "the input length exceeds the context length"}


def embedder_with(handler: Callable[[dict], httpx.Response]) -> tuple[OllamaEmbedder, list[dict]]:
    """An OllamaEmbedder whose HTTP calls go to `handler`; returns the sent payloads too."""
    sent: list[dict] = []

    def transport(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        payload = json.loads(request.content)
        sent.append(payload)
        return handler(payload)

    client = httpx.Client(transport=httpx.MockTransport(transport), base_url="http://ollama.test")
    return OllamaEmbedder(model="nomic-embed-text:v1.5", base_url="unused", client=client), sent


def vectors_for(payload: dict) -> httpx.Response:
    return httpx.Response(200, json={"embeddings": [[float(len(t))] for t in payload["input"]]})


def test_sends_one_batched_request_without_silent_truncation() -> None:
    embedder, sent = embedder_with(vectors_for)

    results = embedder.embed(["a", "bb"])

    assert sent == [{"model": "nomic-embed-text:v1.5", "input": ["a", "bb"], "truncate": False}]
    assert [(r.vector, r.truncated) for r in results] == [([1.0], False), ([2.0], False)]


def test_context_error_retries_per_input_and_flags_the_truncated_one() -> None:
    def handler(payload: dict) -> httpx.Response:
        too_long = any(text.startswith("long") for text in payload["input"])
        if too_long and not payload["truncate"]:
            return httpx.Response(400, json=CONTEXT_ERROR)
        return vectors_for(payload)

    embedder, sent = embedder_with(handler)

    results = embedder.embed(["short", "long input"])

    assert [(r.vector, r.truncated) for r in results] == [([5.0], False), ([10.0], True)]
    assert [(p["input"], p["truncate"]) for p in sent] == [
        (["short", "long input"], False),  # whole batch rejected
        (["short"], False),
        (["long input"], False),  # still too long on its own
        (["long input"], True),  # embedded truncated, and flagged
    ]


def test_other_errors_are_reported_not_retried() -> None:
    def handler(payload: dict) -> httpx.Response:
        return httpx.Response(404, json={"error": 'model "nomic-embed-text:v1.5" not found'})

    embedder, sent = embedder_with(handler)

    with pytest.raises(OllamaError, match="not found") as error:
        embedder.embed(["a", "b"])

    assert not isinstance(error.value, ContextLengthExceeded)
    assert len(sent) == 1
