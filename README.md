# fastify-docs-copilot

RAG copilot for the Fastify docs, with evals. Work in progress.

## Model choices

| Role | Model | Price (input / output, per 1M tokens) | Why |
|------|-------|----------------------------------------|-----|
| Embeddings | `nomic-embed-text:v1.5` (Ollama, local) | free | The Claude API has no embedding model. Runs on a laptop, 768 dims, and handled every chunk of the docs without truncation (2K context). |
| Generator | Claude Haiku 5.5 (`claude-haiku-5-5`) | $0.10 / $0.50 | Answering from retrieved chunks is mostly reading and summarizing, so the cheapest model is the starting point. A typical answer (~3K tokens in, ~500 out) costs about $0.0006. |
| Judge (evals) | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | $2 / $10 | The judge must be stronger than the model it grades. Grading 50 golden-set answers costs about $0.55 per eval run. |
| Not used | Claude Opus 5.5 | $4 / $20 | Kept as a reference point: 40x the generator's price for a task that doesn't need it. |

These are starting points, not conclusions: the evals decide. If Haiku's
answers score below the bar, the generator moves up to Sonnet, and the
judge is checked against hand-labeled answers before its scores are trusted.
Prices are from the Claude pricing page, December 2026.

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
