"""Deterministic output rendering and standalone candidate ranking."""

from __future__ import annotations

from ai_interviewer.report_rank.brief_renderer import (
    BRIEF_PRODUCER_ID,
    BriefRenderResult,
    render_brief,
)
from ai_interviewer.report_rank.notes_renderer import (
    NOTES_PRODUCER_ID,
    NotesRenderResult,
    render_notes,
)
from ai_interviewer.report_rank.ranker import (
    PROJECTION_VERSION,
    RANKER_PRODUCER_ID,
    CandidateProjection,
    JobFitCompareResult,
    RankedCandidateRecord,
    RankResult,
    SkillCompareResult,
    canonical_report_digest,
    compare_job_fit_pareto,
    compare_optional_skill,
    extract_candidate_projection,
    rank_candidates,
    rank_candidates_from_reports,
    ranking_projection,
)
from ai_interviewer.report_rank.report_renderer import (
    REPORT_PRODUCER_ID,
    ReportRenderResult,
    render_report,
)

__all__ = [
    "BRIEF_PRODUCER_ID",
    "BriefRenderResult",
    "CandidateProjection",
    "JobFitCompareResult",
    "NOTES_PRODUCER_ID",
    "NotesRenderResult",
    "PROJECTION_VERSION",
    "RANKER_PRODUCER_ID",
    "REPORT_PRODUCER_ID",
    "RankResult",
    "RankedCandidateRecord",
    "ReportRenderResult",
    "SkillCompareResult",
    "canonical_report_digest",
    "compare_job_fit_pareto",
    "compare_optional_skill",
    "extract_candidate_projection",
    "rank_candidates",
    "rank_candidates_from_reports",
    "ranking_projection",
    "render_brief",
    "render_notes",
    "render_report",
]
