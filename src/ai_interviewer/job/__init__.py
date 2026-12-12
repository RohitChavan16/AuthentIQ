"""Job description requirement extraction and project relevance ranking."""

from __future__ import annotations

from ai_interviewer.job.extractor import (
    DEFAULT_MAX_REQUIREMENTS,
    JDExtractionResult,
    extract_jd_requirements,
    extract_requirement_lines_fallback,
)
from ai_interviewer.job.relevance import (
    RELEVANCE_POLICY_NOTE,
    JDPreparationResult,
    ProjectRelevanceRecord,
    RelevanceRankingResult,
    RequirementMatchDetail,
    VerifiedProjectFact,
    collect_verified_project_facts,
    prepare_projects_with_jd_relevance,
    rank_projects_by_relevance,
)

__all__ = [
    "DEFAULT_MAX_REQUIREMENTS",
    "JDExtractionResult",
    "JDPreparationResult",
    "ProjectRelevanceRecord",
    "RELEVANCE_POLICY_NOTE",
    "RelevanceRankingResult",
    "RequirementMatchDetail",
    "VerifiedProjectFact",
    "collect_verified_project_facts",
    "extract_jd_requirements",
    "extract_requirement_lines_fallback",
    "prepare_projects_with_jd_relevance",
    "rank_projects_by_relevance",
]
