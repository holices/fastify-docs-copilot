"""Deterministic hashing shared by documents and chunks."""

import hashlib
import json
from collections.abc import Mapping


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(payload: Mapping[str, object]) -> str:
    """sha256 of canonical JSON: sorted keys and fixed separators.

    The same payload always yields the same hash, and field boundaries stay
    unambiguous (moving text from one field to another changes the hash).
    """
    return sha256_hex(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    )
