# fastify-docs-copilot

## Goal
RAG copilot that answers questions about the Fastify docs with cited sources.
Quality is measured with evals (golden set, recall@k, LLM-as-judge).
This is a portfolio project: code must be clean, tested and easy to explain.

## Stack
- Python 3.12, managed with uv (`uv add`, `uv run`)
- PostgreSQL 17 + pgvector via Docker Compose (host port 5433)
- Ollama (local) for embeddings: nomic-embed-text v1.5, 768 dimensions
- pytest for tests
- FastAPI for the API (later phase)

## Commands
- Start DB: `docker compose up -d`
- Run tests: `uv run pytest`
- Ingest docs: `uv run ingest` (reads `data/fastify/docs`, idempotent, database-only)
- Embed chunks: `uv run embed` (needs Ollama + `ollama pull nomic-embed-text:v1.5`)
- psql: `docker compose exec db psql -U copilot -d copilot`

Env vars (with defaults): `DATABASE_URL`
(`postgresql://copilot:copilot@localhost:5433/copilot`), `OLLAMA_URL`
(`http://localhost:11434`), `EMBED_MODEL` (`nomic-embed-text:v1.5`).

## Data model
### documents
| column       | type        | notes                                  |
|--------------|-------------|----------------------------------------|
| id           | bigserial   | primary key                            |
| source_path  | text        | unique, e.g. docs/Reference/Routes.md  |
| url          | text        | public docs URL, used to cite sources  |
| title        | text        |                                        |
| headings     | jsonb       | heading hierarchy                      |
| content      | text        | clean markdown                         |
| content_hash | text        | sha256 of the full record (see below)  |
| ingested_at  | timestamptz | default now()                          |

`content_hash` is the sha256 of canonical JSON of `url`, `title`, `headings`
and `content` (not just the file content). Ingestion skips a row only when
this hash is unchanged, so a change in the parsing logic updates existing rows
without manual intervention. Changing which fields are hashed (or how) will
update every row once on the next run.

### chunks
| column       | type      | notes                                           |
|--------------|-----------|-------------------------------------------------|
| id           | bigserial | primary key; NOT stable across re-chunking      |
| document_id  | bigint    | FK documents(id) ON DELETE CASCADE              |
| chunk_index  | integer   | position in the document; unique per document   |
| heading_path | text      | e.g. `Instance > Server Methods > listen`, `""` before the first heading |
| content      | text      | raw markdown slice of the document              |
| token_count  | integer   | estimate: ceil(len(content) / 4)                |
| content_hash | text      | sha256 of canonical JSON of heading_path + content |

Unique (document_id, chunk_index).

Chunking (`src/fastify_docs_copilot/chunking.py`, pure, all limits in `ChunkConfig`):
- Always split at H1–H3. A section over `max_tokens` (800) is split at its
  next deeper heading level (H4, H5…), then into top-level blocks packed up
  to `target_tokens` (400) with ~`overlap_tokens` (50) of trailing lines
  repeated. An oversized list splits by item, an oversized table by rows
  (header repeated in each piece), anything else by lines.
- Code blocks are never split, even above `max_tokens`. Chunks never span
  two headings, so `heading_path` is exact.

Re-chunking: each ingest run chunks every document and re-chunks only those
whose chunk hashes differ from the stored ones (new or changed docs, docs
never chunked, chunker or config changes). A re-chunked document's chunks are
all deleted and re-inserted, so **every chunk of that document gets a new
id**, even the unchanged ones. Embeddings are therefore never keyed by chunk
`id` (nor by chunk `content_hash`, which does not cover the document title):
see `input_hash` below.

`chunks.input_hash` (text, nullable only for the `ALTER` migration) is the
sha256 of the exact text sent to the embedding model (see `embeddings`). It is
**owned by ingest**: every run recomputes it for every chunk and updates the
rows where it differs, in the same transaction. A title-only change therefore
re-points the chunk at once: the join to `embeddings` finds nothing ("not
embedded yet") until `uv run embed` runs, instead of returning a stale vector.

### embeddings (a cache)
| column     | type        | notes                                             |
|------------|-------------|---------------------------------------------------|
| model      | text        | e.g. `nomic-embed-text:v1.5` (a pinned tag)       |
| input_hash | text        | sha256 of the exact model input                   |
| embedding  | vector(768) | fixed dimension: a future index needs one         |
| truncated  | boolean     | input exceeded the model context and was cut      |
| created_at | timestamptz | default now()                                     |

Primary key (model, input_hash). Join: `chunks.input_hash = embeddings.input_hash
AND embeddings.model = <current model>`.

Model input (`src/fastify_docs_copilot/embedding_input.py`, shared by ingest
and embed): `search_document: {title} > {heading_path}\n\n{content}` (no
` > ` when `heading_path` is empty). nomic-embed-text requires the
`search_document: ` / `search_query: ` task prefixes. The hash covers the
prefix, so changing the format re-embeds everything once.

`uv run embed` rebuilds each chunk's input, aborts if it no longer matches
`chunks.input_hash` (run ingest first), embeds only (model, input_hash) pairs
missing from the cache in batches of 32 sent to Ollama with
`truncate: false`, and commits per batch so an interrupted run resumes. An
input over the context window (Ollama advertises 2K for this model) is
embedded truncated, flagged, and listed on every run. Old rows (previous
titles or models) stay in the cache; pruning is not implemented.

**No vector index yet (decision to revisit with evals):** at ~700 vectors an
exact scan is fast and gives exact results. Add HNSW only if evals show
latency matters at a larger corpus; an index trades recall for speed.

## Conventions
- Code lives in `src/fastify_docs_copilot/`, tests in `tests/`
- Type hints everywhere; small, focused functions
- Config via env vars (`DATABASE_URL`), never hardcoded secrets
- No new dependency without explaining why
- Code, docs and commit messages in English

## Rules
- Always run the tests before saying a task is done
- Explain trade-offs when making a design choice: I must defend it in interviews
- Do not implement later phases (chunking, embeddings, retrieval) unless asked
