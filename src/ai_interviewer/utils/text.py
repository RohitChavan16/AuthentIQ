"""Dependency-neutral text normalization utilities."""

from __future__ import annotations

import re


def sanitize_single_line(text: str) -> str:
    """Collapse line breaks and surrounding whitespace to a single non-empty line."""
    cleaned = re.sub(r"[ \t\r\n]+", " ", text).strip(" ")
    if not cleaned:
        raise ValueError("Single-line text must contain at least one non-whitespace character")
    return cleaned


__all__ = ["sanitize_single_line"]
