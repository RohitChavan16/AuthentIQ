"""Dependency-neutral starter-kit wire schema models and mapping helpers.

Contains only ``ai_interviewer.models``-level external schema validation and
anchor/level serialization helpers so lower-layer modules (``planner``,
``report_rank``, ``harness_adapter``) share a single source of truth without
importing ``harness_adapter.adapter`` and creating package import cycles.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Union

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from typing_extensions import Annotated

from ai_interviewer.models import (
    AnswerAnchor,
    AreaAssessment,
    AreaName,
    BuildAnchor,
    BuildResultInput,
    BuildStatus,
    ClaimState,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    EvidenceItem,
    HeuristicRecord,
    InterviewInput,
    InterviewMode,
    JobDescriptionAnchor,
    JobFitScore,
    NonEmptyText,
    RankingEntry,
    RepoInput,
    ResumeAnchor,
    SingleLineText,
    SkillLevel,
    VerdictLabel,
)
from ai_interviewer.utils.text import sanitize_single_line

MAX_JSON_NESTING = 100
_COMMIT_HASH_RE = re.compile(r"^[0-9a-f]{7,40}$")
_FORBIDDEN_HEURISTIC_VERDICTS = frozenset({"Author", "Not Author", "Inconclusive"})


def read_text_utf8_replace(path: str | Path) -> str:
    """Read a text file using UTF-8 with replacement, matching ``reference.py``."""
    try:
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""


def map_internal_level(level: int) -> int | None:
    """Map internal level ``0..4`` to external schema level ``1..4 | None``."""
    if isinstance(level, bool) or not isinstance(level, int):
        raise TypeError(f"Internal level must be int 0..4, got {type(level).__name__}")
    if level < 0 or level > 4:
        raise ValueError(f"Internal level out of range 0..4: {level}")
    return None if level == 0 else level


def map_claim_state(state: ClaimState) -> Literal["verified", "contradicted", "unverifiable"]:
    """Map internal claim state (``unclear``) to external Brief claim status (``unverifiable``)."""
    if state == "unclear":
        return "unverifiable"
    if state in ("verified", "contradicted"):
        return state
    raise ValueError(f"Unknown internal claim state: {state!r}")


def map_anchor_to_external(anchor: EvidenceAnchor) -> dict[str, Any]:
    """Convert an internal ``EvidenceAnchor`` into an external evidence dict."""
    if isinstance(anchor, CodeAnchor):
        return {
            "type": "code",
            "repo": anchor.repo,
            "path": anchor.path,
            "start_line": anchor.start_line,
            "end_line": anchor.end_line,
        }
    if isinstance(anchor, CommitAnchor):
        return {
            "type": "commit",
            "repo": anchor.repo,
            "commit": anchor.commit,
        }
    if isinstance(anchor, BuildAnchor):
        payload: dict[str, Any] = {"type": "build", "repo": anchor.repo}
        if anchor.quote is not None:
            payload["quote"] = anchor.quote
        return payload
    if isinstance(anchor, AnswerAnchor):
        return {
            "type": "answer",
            "turn": anchor.turn,
            "quote": anchor.quote,
        }
    if isinstance(anchor, ResumeAnchor):
        return {
            "type": "resume",
            "quote": anchor.quote,
        }
    if isinstance(anchor, JobDescriptionAnchor):
        return {
            "type": "job_description",
            "quote": anchor.quote,
        }
    raise TypeError(f"Unsupported anchor type: {type(anchor).__name__}")


def map_evidence_items_to_external(items: Sequence[EvidenceItem]) -> list[dict[str, Any]]:
    """Flatten internal ``EvidenceItem`` anchors into deduplicated external evidence dicts."""
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        for anchor in item.anchors:
            ext = map_anchor_to_external(anchor)
            key = json.dumps(ext, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                result.append(ext)
    return result


# ---------------------------------------------------------------------------
# Strict External Schema Models (matching starter-kit/schemas/*.json)
# ---------------------------------------------------------------------------


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Boolean is not permitted where integer or number is expected")
    return value


def _check_finite_number(value: int | float | str) -> int | float | str:
    if isinstance(value, bool):
        raise ValueError("Boolean is not valid here")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite float is not permitted: {value!r}")
    return value


_StrictInt = Annotated[int, BeforeValidator(_reject_bool)]
_ExternalScalar = Annotated[Union[_StrictInt, float, NonEmptyText], AfterValidator(_check_finite_number)]


class _ExternalModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )


class ExternalCodeEvidence(_ExternalModel):
    type: Literal["code"] = "code"
    repo: NonEmptyText
    path: NonEmptyText
    start_line: _StrictInt = Field(ge=1)
    end_line: _StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def _check_lines(self) -> ExternalCodeEvidence:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class ExternalCommitEvidence(_ExternalModel):
    type: Literal["commit"] = "commit"
    repo: NonEmptyText
    commit: str = Field(pattern=_COMMIT_HASH_RE)


class ExternalBuildEvidence(_ExternalModel):
    type: Literal["build"] = "build"
    repo: NonEmptyText
    quote: NonEmptyText | None = None


class ExternalAnswerEvidence(_ExternalModel):
    type: Literal["answer"] = "answer"
    turn: _StrictInt = Field(ge=1)
    quote: NonEmptyText


class ExternalResumeEvidence(_ExternalModel):
    type: Literal["resume"] = "resume"
    quote: NonEmptyText


class ExternalJobDescriptionEvidence(_ExternalModel):
    type: Literal["job_description"] = "job_description"
    quote: NonEmptyText


ExternalEvidence = Annotated[
    Union[
        ExternalCodeEvidence,
        ExternalCommitEvidence,
        ExternalBuildEvidence,
        ExternalAnswerEvidence,
        ExternalResumeEvidence,
        ExternalJobDescriptionEvidence,
    ],
    Field(discriminator="type"),
]


class ExternalBriefClaim(_ExternalModel):
    claim: NonEmptyText
    status: Literal["verified", "contradicted", "unverifiable"]
    evidence: list[ExternalEvidence]


class ExternalBriefStatement(_ExternalModel):
    text: NonEmptyText
    evidence: list[ExternalEvidence] = Field(min_length=1)


class ExternalBriefProject(_ExternalModel):
    name: NonEmptyText
    repo: NonEmptyText | None
    overview: NonEmptyText
    relevance: NonEmptyText
    build_status: BuildStatus
    claims: list[ExternalBriefClaim]
    statements: list[ExternalBriefStatement]


class ExternalPlanStep(_ExternalModel):
    area: AreaName
    focus: NonEmptyText


class ExternalBrief(_ExternalModel):
    summary: NonEmptyText
    projects: list[ExternalBriefProject]
    plan: list[ExternalPlanStep]


class ExternalSuggestion(_ExternalModel):
    question: SingleLineText | None
    reason: SingleLineText
    area: AreaName | None = None
    project: NonEmptyText | None = None
    evidence: list[ExternalEvidence] | None = None


class ExternalFeedback(_ExternalModel):
    assessment: NonEmptyText
    follow_up: NonEmptyText | None
    evidence: list[ExternalEvidence] | None = None


class ExternalNoteItem(_ExternalModel):
    text: NonEmptyText
    evidence: list[ExternalEvidence]


class ExternalNotes(_ExternalModel):
    verified: list[ExternalNoteItem]
    contradicted: list[ExternalNoteItem]
    unclear: list[ExternalNoteItem]

    @model_validator(mode="after")
    def _check_evidence_required(self) -> ExternalNotes:
        for group_name, entries in (("verified", self.verified), ("contradicted", self.contradicted)):
            for idx, entry in enumerate(entries):
                if not entry.evidence:
                    raise ValueError(f"notes.{group_name}[{idx}] requires non-empty evidence")
        return self


class ExternalReportProject(_ExternalModel):
    name: NonEmptyText
    repo: NonEmptyText | None
    verdict: VerdictLabel
    evidence: list[ExternalEvidence]


class ExternalSkill(_ExternalModel):
    level: SkillLevel | None
    evidence: list[ExternalEvidence]

    @model_validator(mode="after")
    def _check_evidence_for_level(self) -> ExternalSkill:
        if self.level is not None and not self.evidence:
            raise ValueError("Skill with non-null level requires non-empty evidence")
        return self


class ExternalSkills(_ExternalModel):
    ownership: ExternalSkill
    understanding: ExternalSkill
    design_reasoning: ExternalSkill


class ExternalJobFitEntry(_ExternalModel):
    requirement: NonEmptyText
    level: SkillLevel | None
    evidence: list[ExternalEvidence]
    # Optional additive transparency field: report.schema.json permits extra
    # fields, while the wire model validates fields it knows about strictly.
    assessment_status: Literal[
        "evidenced",
        "partially_evidenced",
        "not_demonstrated",
        "insufficient_evidence",
        "not_assessed",
    ] | None = None

    @model_validator(mode="after")
    def _check_evidence_for_level(self) -> ExternalJobFitEntry:
        if self.level is not None and not self.evidence:
            raise ValueError("job_fit entry with non-null level requires non-empty evidence")
        return self


class ExternalHeuristic(_ExternalModel):
    name: NonEmptyText
    raw_value: _ExternalScalar
    threshold: _ExternalScalar
    verdict: NonEmptyText
    source: NonEmptyText

    @model_validator(mode="after")
    def _check_free_text_verdict(self) -> ExternalHeuristic:
        if self.verdict in _FORBIDDEN_HEURISTIC_VERDICTS:
            raise ValueError(
                f"Heuristic verdict must be free text, not {self.verdict!r}"
            )
        return self


class ExternalReport(_ExternalModel):
    verdict: VerdictLabel
    evidence: list[ExternalEvidence]
    summary: NonEmptyText
    projects: list[ExternalReportProject]
    skills: ExternalSkills
    job_fit: list[ExternalJobFitEntry]
    heuristics: list[ExternalHeuristic]


class ExternalRankingItem(_ExternalModel):
    candidate: NonEmptyText
    reason: SingleLineText


class ExternalRanking(_ExternalModel):
    ranking: list[ExternalRankingItem]


# ---------------------------------------------------------------------------
# Input Parsers & Outgoing Validation Helpers
# ---------------------------------------------------------------------------


def parse_start_input(
    resume: Mapping[str, Any],
    repos: Sequence[Mapping[str, Any]],
    job_description: Mapping[str, Any],
    build_results: Sequence[Mapping[str, Any]],
    mode: InterviewMode,
) -> InterviewInput:
    """Convert raw ``start()`` keyword parameters into validated ``InterviewInput``."""
    if not isinstance(resume, Mapping):
        raise TypeError("resume must be a mapping")
    if not isinstance(job_description, Mapping):
        raise TypeError("job_description must be a mapping")

    pdf_path = resume.get("pdf_path")
    text_path = resume.get("text_path")
    jd_path = job_description.get("path")
    if not isinstance(text_path, str) or not text_path.strip():
        raise ValueError("resume.text_path must be non-whitespace text")
    if not isinstance(pdf_path, str) or not pdf_path.strip():
        raise ValueError("resume.pdf_path must be non-whitespace text")
    if not isinstance(jd_path, str) or not jd_path.strip():
        raise ValueError("job_description.path must be non-whitespace text")

    parsed_repos = [RepoInput.model_validate(dict(r)) for r in repos]
    parsed_builds = [BuildResultInput.model_validate(dict(b)) for b in build_results]

    return InterviewInput(
        mode=mode,
        resume_text=read_text_utf8_replace(text_path),
        resume_pdf_path=pdf_path,
        jd_text=read_text_utf8_replace(jd_path),
        repos=parsed_repos,
        build_results=parsed_builds,
    )


def parse_rank_params(
    job_description: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    """Validate raw ``rank()`` arguments against ``rank_params.schema.json``."""
    if not isinstance(job_description, Mapping):
        raise TypeError("job_description must be a mapping")
    jd_path = job_description.get("path")
    if not isinstance(jd_path, str) or not jd_path.strip():
        raise ValueError("job_description.path must be non-whitespace text")
    if not isinstance(reports, Sequence) or isinstance(reports, (str, bytes)):
        raise TypeError("reports must be a sequence of {candidate, report} mappings")

    parsed_reports: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for idx, entry in enumerate(reports):
        if not isinstance(entry, Mapping):
            raise TypeError(f"reports[{idx}] must be a mapping")
        cand = entry.get("candidate")
        rep = entry.get("report")
        if not isinstance(cand, str) or not cand.strip():
            raise ValueError(f"reports[{idx}].candidate must be non-whitespace text")
        if cand in seen:
            raise ValueError(f"Duplicate candidate in rank reports: {cand!r}")
        if not isinstance(rep, Mapping):
            raise TypeError(f"reports[{idx}].report must be a mapping")
        seen.add(cand)
        parsed_reports.append((cand, dict(rep)))
    return jd_path, parsed_reports


def _nested_too_deeply(value: Any) -> bool:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict):
            children = item.values()
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth > MAX_JSON_NESTING:
            return True
        stack.extend((child, depth + 1) for child in children)
    return False


def ensure_json_safe(payload: dict[str, Any]) -> dict[str, Any]:
    """Round-trip *payload* through finite-strict JSON and enforce nesting <= 100."""
    serialized = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    decoded = json.loads(serialized)
    if _nested_too_deeply(decoded):
        raise ValueError(f"Payload exceeds maximum JSON nesting depth of {MAX_JSON_NESTING}")
    return decoded


def map_heuristic_record_to_external(record: HeuristicRecord) -> dict[str, Any]:
    """Map an internal ``HeuristicRecord`` into a validated ``ExternalHeuristic`` dict."""
    payload = {
        "name": record.name,
        "raw_value": record.raw_value,
        "threshold": record.threshold,
        "verdict": record.verdict_text,
        "source": record.source,
    }
    ExternalHeuristic.model_validate(payload)
    return payload


def map_area_assessment_to_external(
    assessment: AreaAssessment | None,
    evidence_items: Sequence[EvidenceItem] = (),
) -> dict[str, Any]:
    """Map internal ``AreaAssessment`` (0..4) to external Skill dict (1..4 | None)."""
    level = None if assessment is None else map_internal_level(assessment.internal_level)
    return {
        "level": level,
        "evidence": map_evidence_items_to_external(evidence_items),
    }


def map_job_fit_to_external(
    score: JobFitScore,
    evidence_items: Sequence[EvidenceItem] = (),
) -> dict[str, Any]:
    """Map internal ``JobFitScore`` (0..4) to external ``job_fit[]`` entry (1..4 | None)."""
    return {
        "requirement": score.requirement,
        "level": map_internal_level(score.internal_level),
        "evidence": map_evidence_items_to_external(evidence_items),
    }


def map_ranking_entry_to_external(entry: RankingEntry) -> dict[str, Any]:
    """Map internal ``RankingEntry`` to external ``ranking[]`` entry."""
    return {
        "candidate": entry.candidate_id,
        "reason": sanitize_single_line(entry.reason),
    }


def validate_brief_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize a ``Brief`` reply against starter-kit rules."""
    validated = ExternalBrief.model_validate(payload).model_dump(mode="json")
    return ensure_json_safe(validated)


def validate_suggestion_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize a ``Suggestion`` reply, preserving optional-field omission."""
    model = ExternalSuggestion.model_validate(payload)
    dumped = model.model_dump(mode="json", exclude_none=True)
    # 'question' is required even when None.
    dumped["question"] = model.question
    return ensure_json_safe(dumped)


def validate_feedback_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize a ``Feedback`` reply, always keeping ``follow_up``."""
    model = ExternalFeedback.model_validate(payload)
    dumped = model.model_dump(mode="json", exclude_none=True)
    # 'follow_up' key MUST be present even when None.
    dumped["follow_up"] = model.follow_up
    return ensure_json_safe(dumped)


def validate_notes_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize a ``Notes`` reply against starter-kit rules."""
    validated = ExternalNotes.model_validate(payload).model_dump(mode="json")
    return ensure_json_safe(validated)


def validate_report_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize a ``Report`` reply against starter-kit rules."""
    validated = ExternalReport.model_validate(payload).model_dump(mode="json")
    # Preserve byte-for-byte shape for legacy reports that omit the optional
    # additive per-requirement status field.
    for entry in validated["job_fit"]:
        if entry.get("assessment_status") is None:
            entry.pop("assessment_status", None)
    return ensure_json_safe(validated)


def validate_ranking_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and serialize a ``Ranking`` reply against starter-kit rules."""
    validated = ExternalRanking.model_validate(payload).model_dump(mode="json")
    return ensure_json_safe(validated)


__all__ = [
    "MAX_JSON_NESTING",
    "ExternalAnswerEvidence",
    "ExternalBrief",
    "ExternalBriefClaim",
    "ExternalBriefProject",
    "ExternalBriefStatement",
    "ExternalBuildEvidence",
    "ExternalCodeEvidence",
    "ExternalCommitEvidence",
    "ExternalEvidence",
    "ExternalFeedback",
    "ExternalHeuristic",
    "ExternalJobDescriptionEvidence",
    "ExternalJobFitEntry",
    "ExternalNoteItem",
    "ExternalNotes",
    "ExternalPlanStep",
    "ExternalRanking",
    "ExternalRankingItem",
    "ExternalReport",
    "ExternalReportProject",
    "ExternalResumeEvidence",
    "ExternalSkill",
    "ExternalSkills",
    "ExternalSuggestion",
    "ensure_json_safe",
    "map_anchor_to_external",
    "map_area_assessment_to_external",
    "map_claim_state",
    "map_evidence_items_to_external",
    "map_heuristic_record_to_external",
    "map_internal_level",
    "map_job_fit_to_external",
    "map_ranking_entry_to_external",
    "parse_rank_params",
    "parse_start_input",
    "read_text_utf8_replace",
    "sanitize_single_line",
    "validate_brief_payload",
    "validate_feedback_payload",
    "validate_notes_payload",
    "validate_ranking_payload",
    "validate_report_payload",
    "validate_suggestion_payload",
]
