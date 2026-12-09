"""Local development entry point for the AuthentIQ package scaffold.

This module provides a standalone status CLI for local verification during
development. It is separate from ``ai_interviewer.harness_adapter`` and does
not implement or replace the organiser's seven-method harness protocol.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Sequence

from ai_interviewer import __version__

IMPLEMENTED_STATUS = "Phase 0 / T-0.2 repository foundation scaffold"
UNIMPLEMENTED_NOTE = (
    "AuthentIQ is currently under development. Candidate ingestion, repository "
    "intelligence, claim verification, interview planning, answer evaluation, "
    "judgment, ranking, and local LLM gateway modules are not implemented yet."
)
HARNESS_NOTE = (
    "Local entry point only (separate from the organiser's 7-method "
    "starter-kit harness)."
)


def format_status_message() -> str:
    """Build the human-readable local status message for AuthentIQ."""
    py_version = platform.python_version()
    lines = [
        f"AuthentIQ v{__version__}",
        f"Status: {IMPLEMENTED_STATUS}",
        f"Python: {py_version} ({sys.platform})",
        UNIMPLEMENTED_NOTE,
        HARNESS_NOTE,
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local AuthentIQ development entry point."""
    _ = argv
    print(format_status_message())
    return 0
