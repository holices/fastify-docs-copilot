# fastify-docs-copilot

## Goal
RAG copilot that answers questions about the Fastify docs with cited sources.
Quality is measured with evals (golden set, recall@k, LLM-as-judge).
This is a portfolio project: code must be clean, tested and easy to explain.

## Stack
- Python 3.12, managed with uv (`uv add`, `uv run`)
- PostgreSQL 17 + pgvector via Docker Compose (host port 5433)
- pytest for tests
- FastAPI for the API (later phase)

## Commands
- Start DB: `docker compose up -d`
- Run tests: `uv run pytest`
- Ingest docs: `uv run ingest` (reads `data/fastify/docs`, idempotent)
- psql: `docker compose exec db psql -U copilot -d copilot`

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
id**, even the unchanged ones. The embeddings phase must therefore reuse
embeddings by chunk `content_hash`, never by chunk `id`.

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
