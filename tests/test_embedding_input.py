from fastify_docs_copilot.embedding_input import (
    DOCUMENT_PREFIX,
    build_document_input,
    input_hash,
)
from fastify_docs_copilot.hashing import sha256_hex


def test_document_input_has_prefix_title_and_heading_path() -> None:
    text = build_document_input("Routes", "Routes > Routes options", "* `url`: the path.\n")

    assert text == (
        "search_document: Routes > Routes > Routes options\n\n* `url`: the path.\n"
    )


def test_empty_heading_path_leaves_no_dangling_separator() -> None:
    text = build_document_input("Prototype Poisoning", "", "Intro.\n")

    assert text == "search_document: Prototype Poisoning\n\nIntro.\n"


def test_input_hash_covers_the_exact_text_including_the_prefix() -> None:
    text = build_document_input("T", "A", "body\n")

    assert input_hash(text) == sha256_hex(text)
    assert input_hash(text) != sha256_hex(text.removeprefix(DOCUMENT_PREFIX))
