# fastify-docs-copilot

RAG copilot for the Fastify docs, with evals. Work in progress.

## Requirements

- [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed by uv)
- Docker with Compose (PostgreSQL 17 + pgvector)
- [Ollama](https://ollama.com/) running locally (embeddings)

## How to run

```sh
# 1. Database
docker compose up -d

# 2. Fastify docs: a checkout of github.com/fastify/fastify in data/fastify
git clone --depth 1 https://github.com/fastify/fastify.git data/fastify

# 3. Documents and chunks (database only, idempotent)
uv run ingest

# 4. Embeddings (only chunks missing from the cache are embedded)
ollama pull nomic-embed-text:v1.5
uv run embed
```

Both commands are safe to re-run: unchanged documents, chunks and embeddings
are skipped, and each prints a summary of what it did.

## Configuration

| variable       | default                                                |
|----------------|--------------------------------------------------------|
| `DATABASE_URL` | `postgresql://copilot:copilot@localhost:5433/copilot`  |
| `OLLAMA_URL`   | `http://localhost:11434`                               |
| `EMBED_MODEL`  | `nomic-embed-text:v1.5`                                |

## Tests

```sh
uv run pytest
```

Database tests need `docker compose up -d` (each test uses a throwaway
schema) and are skipped otherwise. No test needs Ollama: embeddings are
tested with a deterministic fake embedder and a mocked HTTP transport.
