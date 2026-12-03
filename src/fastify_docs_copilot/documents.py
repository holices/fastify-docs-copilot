"""Turn Markdown files on disk into `Document` records ready to store."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from fastify_docs_copilot.markdown import (
    Heading,
    clean_markdown,
    extract_headings,
    extract_title,
)

DOCS_BASE_URL = "https://fastify.dev/docs/latest"


@dataclass(frozen=True)
class Document:
    source_path: str
    url: str
    title: str
    headings: list[Heading]
    content: str
    content_hash: str


def discover_markdown_files(docs_dir: Path) -> list[Path]:
    """Return every `.md` file under `docs_dir`, recursively, in a stable order."""
    return sorted(docs_dir.rglob("*.md"))


def load_document(path: Path, root: Path) -> Document:
    """Read and parse one Markdown file; `source_path` is relative to `root`."""
    source_path = path.relative_to(root).as_posix()
    content = clean_markdown(path.read_text(encoding="utf-8"))
    headings = extract_headings(content)
    url = build_url(source_path)
    title = extract_title(headings, fallback=title_from_filename(path))
    return Document(
        source_path=source_path,
        url=url,
        title=title,
        headings=headings,
        content=content,
        content_hash=record_hash(url=url, title=title, headings=headings, content=content),
    )


def record_hash(*, url: str, title: str, headings: list[Heading], content: str) -> str:
    """sha256 over every stored field derived from the file, not just its content.

    A change in the parsing logic (title, url, headings) therefore changes the
    hash and the row gets updated, even if the Markdown file itself did not.
    Canonical JSON (sorted keys, fixed separators) keeps the hash deterministic
    and unambiguous between fields.
    """
    payload = {"url": url, "title": title, "headings": headings, "content": content}
    return sha256_hex(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    )


def build_url(source_path: str) -> str:
    """Map `docs/Reference/Routes.md` to its public fastify.dev URL.

    `Index.md` / `index.md` pages are served at their folder URL
    (`docs/Reference/Index.md` -> `.../Reference/`), as on the live site.
    """
    parts = list(PurePosixPath(source_path).relative_to("docs").with_suffix("").parts)
    if parts and parts[-1].lower() == "index":
        parts.pop()
    return "/".join([DOCS_BASE_URL, *parts]) + "/"


def title_from_filename(path: Path) -> str:
    """`Write-Type-Provider.md` -> `Write Type Provider`."""
    return path.stem.replace("-", " ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
