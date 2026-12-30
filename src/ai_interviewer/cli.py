"""Local development entry point for the AuthentIQ package.

This module provides a standalone status CLI for local verification during
development. It is separate from ``ai_interviewer.harness_adapter`` and does
not implement or replace the organiser's seven-method harness protocol.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Sequence

from ai_interviewer import __version__

IMPLEMENTED_STATUS = "Core 11-module interview, evidence, judgment, and ranking platform implemented"
RUNTIME_NOTE = (
    "Default runtime backend is deterministic mock mode (MockLLMRuntime); "
    "configure AUTHENTIQ_RUNTIME_BACKEND=llama_cpp with AUTHENTIQ_MODEL_PATH for local GGUF inference."
)
HARNESS_NOTE = (
    "Local status CLI only — run assessments via ai_interviewer.copilot:AuthentIQCopilot "
    "or ai_interviewer.harness_adapter.stdio_server with the starter-kit harness."
)


def format_status_message() -> str:
    """Build the human-readable local status message for AuthentIQ."""
    py_version = platform.python_version()
    lines = [
        f"AuthentIQ v{__version__}",
        f"Status: {IMPLEMENTED_STATUS}",
        f"Python: {py_version} ({sys.platform})",
        RUNTIME_NOTE,
        HARNESS_NOTE,
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local AuthentIQ development entry point."""
    _ = argv
    print(format_status_message())
    return 0
