"""The exact text sent to the embedding model for a chunk, and its hash.

Shared by `ingest` (which stores `chunks.input_hash`) and `embed` (which
sends the text): both must agree byte for byte, so it lives in one place.
"""

from fastify_docs_copilot.hashing import sha256_hex

# nomic-embed-text requires a task prefix: "search_document: " for indexed
# passages, "search_query: " for user questions (Hugging Face model card,
# nomic-ai/nomic-embed-text-v1.5). Ollama does not add it.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def build_document_input(title: str, heading_path: str, content: str) -> str:
    """`search_document: {title} > {heading_path}\\n\\n{content}`.

    The title and heading path give the chunk its context (a continuation
    chunk has no heading line of its own). With an empty heading path, the
    separator is dropped rather than left dangling.
    """
    context = f"{title} > {heading_path}" if heading_path else title
    return f"{DOCUMENT_PREFIX}{context}\n\n{content}"


def input_hash(text: str) -> str:
    """sha256 of the exact text sent to the model, prefix included."""
    return sha256_hex(text)
