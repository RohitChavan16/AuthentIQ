"""Deterministic output rendering and standalone candidate ranking."""

from __future__ import annotations

from ai_interviewer.report_rank.brief_renderer import (
    BRIEF_PRODUCER_ID,
    BriefRenderResult,
    render_brief,
)

__all__ = [
    "BRIEF_PRODUCER_ID",
    "BriefRenderResult",
    "render_brief",
]
