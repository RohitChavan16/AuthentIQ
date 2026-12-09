"""Deterministic canonical JSON serialization and content-hash ID helpers.

Canonicalization rules (per ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §4.1):
1. Supported inputs are JSON primitives (``None``, ``bool``, ``int``, finite
   ``float``, ``str``), ordered sequences (``list``, ``tuple``), string-keyed
   mappings (``dict`` / ``Mapping``), and Pydantic ``BaseModel`` instances.
2. Unordered collections (``set``, ``frozenset``), wall-clock / non-JSON types,
   and non-string mapping keys raise ``TypeError`` so iteration order never
   influences IDs.
3. Non-finite floats (``NaN``, ``+inf``, ``-inf``) raise ``ValueError``;
   ``-0.0`` is normalized to ``0.0``.
4. Sequence (``list`` / ``tuple``) order is preserved; mapping keys are sorted
   lexicographically with zero whitespace (``separators=(",", ":")``) and
   UTF-8 encoding (``ensure_ascii=False``).
5. ``content_hash_id`` returns the first 12 lowercase hexadecimal characters
   of the SHA-256 digest of the canonical UTF-8 JSON bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

_HASH_HEX_LENGTH = 12


def _normalize_for_canonical_json(value: Any) -> Any:
    """Recursively validate and normalize *value* for canonical JSON encoding."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not permitted in canonical JSON: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, BaseModel):
        return _normalize_for_canonical_json(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        normalized_dict: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Canonical JSON mappings require str keys, got {type(key).__name__}"
                )
            normalized_dict[key] = _normalize_for_canonical_json(item)
        return normalized_dict
    if isinstance(value, (list, tuple)):
        return [_normalize_for_canonical_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        raise TypeError(
            f"Unordered collection {type(value).__name__} is not permitted in canonical JSON"
        )
    raise TypeError(
        f"Unsupported type for canonical JSON hashing: {type(value).__name__}"
    )


def canonical_json(payload: Any) -> str:
    """Serialize *payload* to deterministic compact canonical JSON."""
    normalized = _normalize_for_canonical_json(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def content_hash_id(payload: Any) -> str:
    """Return the first 12 lowercase hex chars of SHA-256 over canonical JSON."""
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:_HASH_HEX_LENGTH]
