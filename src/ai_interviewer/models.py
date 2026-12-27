"""Internal AuthentIQ Pydantic v2 domain models.

All schemas here reflect ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §4
and approved decisions in ``docs/07_DECISION_RECORDS.md`` (including ``D-019``:
``JobRequirement`` has no ``tier`` field). External starter-kit wire shapes are
intentionally excluded and belong in ``ai_interviewer.harness_adapter``.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

_COMMIT_HASH_RE = re.compile(r"^[0-9a-f]{7,40}$")
_TURN_ID_RE = re.compile(r"^t(10|[1-9])$")
_FORBIDDEN_HEURISTIC_VERDICTS = frozenset({"Author", "Not Author", "Inconclusive"})


def _require_non_whitespace(value: str) -> str:
    """Ensure a string contains at least one non-whitespace character."""
    if not value.strip():
        raise ValueError("Text value must contain at least one non-whitespace character")
    return value


def _require_single_line(value: str) -> str:
    """Ensure text is non-empty and contains no newline or carriage return."""
    _require_non_whitespace(value)
    if "\n" in value or "\r" in value:
        raise ValueError("Single-line text must not contain '\\n' or '\\r'")
    return value


def _reject_bool(value: object) -> object:
    """Reject Python bool values where integer literals are expected."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for integer level")
    return value


def _require_finite_scalar(value: int | float | str) -> int | float | str:
    """Reject bools and non-finite floats in union scalar fields."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid here")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite float is not permitted: {value!r}")
    return value


NonEmptyText = Annotated[str, Field(min_length=1), AfterValidator(_require_non_whitespace)]
SingleLineText = Annotated[str, AfterValidator(_require_single_line)]
SkillLevel = Annotated[Literal[1, 2, 3, 4], BeforeValidator(_reject_bool)]
InternalLevel = Annotated[Literal[0, 1, 2, 3, 4], BeforeValidator(_reject_bool)]
FiniteScalar = Annotated[Union[int, float, NonEmptyText], AfterValidator(_require_finite_scalar)]

AreaName = Literal["ownership", "understanding", "design_reasoning", "job_fit"]
InterviewMode = Literal["copilot", "ai_only"]
BuildStatus = Literal["success", "failure", "unknown"]
ClaimState = Literal["verified", "contradicted", "unclear"]
VerdictLabel = Literal["Author", "Not Author", "Inconclusive"]
StructuralValidationStatus = Literal[
    "valid",
    "missing_excerpt",
    "invalid_anchor",
    "scope_mismatch",
    "empty_evidence",
]
SemanticSupportStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "insufficient_evidence",
    "contradicted",
    "unvalidated",
]
FactCategory = Literal[
    "implementation",
    "control_flow",
    "data_flow",
    "error_handling",
    "security",
    "performance",
    "design_reasoning",
    "integration",
]


class _StrictModel(BaseModel):
    """Base configuration enforcing strict typing, no extras, and finite numbers."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )


# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------


class RepoInput(_StrictModel):
    """Repository descriptor supplied inside ``InterviewInput``."""

    name: NonEmptyText
    url: NonEmptyText
    path: NonEmptyText


class BuildResultInput(_StrictModel):
    """Build/run outcome supplied for one repository in ``InterviewInput``."""

    repo: NonEmptyText
    status: Literal["success", "failure"]
    environment: NonEmptyText
    build_command: NonEmptyText
    build_exit_code: int
    build_log_path: NonEmptyText
    run_command: NonEmptyText | None = None
    run_exit_code: int | None = None
    run_output_path: NonEmptyText | None = None


class InterviewInput(_StrictModel):
    """Normalized internal representation of ``start()`` inputs."""

    mode: InterviewMode
    resume_text: str
    resume_pdf_path: NonEmptyText
    jd_text: str
    repos: list[RepoInput] = Field(default_factory=list)
    build_results: list[BuildResultInput] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Repository & Project intelligence models
# ---------------------------------------------------------------------------


class GitFacts(_StrictModel):
    """Read-only git history facts computed on ``main``."""

    available: bool
    commit_count: int = Field(default=0, ge=0)
    distinct_author_count: int = Field(default=0, ge=0)
    bulk_commit_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    path_commits: dict[str, list[str]] = Field(default_factory=dict)
    author_match: float | None = Field(default=None, ge=0.0, le=1.0)
    anomalies: list[str] = Field(default_factory=list)


class BuildFacts(_StrictModel):
    """Parsed build and execution facts derived from ``build_results``."""

    status: BuildStatus
    build_exit_code: int | None = None
    run_exit_code: int | None = None
    error_refs: list[str] = Field(default_factory=list)
    run_output_ref: str | None = None
    mapped_paths: list[str] = Field(default_factory=list)


class Repository(_StrictModel):
    """Analyzed repository profile combining static, git, and build facts."""

    repo_name: NonEmptyText
    file_count: int = Field(ge=0)
    parsed_file_count: int = Field(ge=0)
    languages: dict[str, int] = Field(default_factory=dict)
    limits: list[
        Literal[
            "unsupported_language",
            "truncated",
            "timeout",
            "no_git",
            "limited_analysis",
            "broken",
        ]
    ] = Field(default_factory=list)
    git: GitFacts
    build: BuildFacts

    @model_validator(mode="after")
    def _validate_counts(self) -> Repository:
        if self.parsed_file_count > self.file_count:
            raise ValueError("parsed_file_count cannot exceed file_count")
        for lang, count in self.languages.items():
            if not lang.strip():
                raise ValueError("Language key must not be blank")
            if count < 0:
                raise ValueError(f"Language count must be >= 0 for {lang!r}")
        return self


class CodeSymbol(_StrictModel):
    """Indexed symbol extracted from a file committed on ``main``."""

    symbol_id: NonEmptyText
    repo_name: NonEmptyText
    path: NonEmptyText
    name: NonEmptyText
    kind: NonEmptyText
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content_hash: NonEmptyText
    rank_score: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_line_range(self) -> CodeSymbol:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class Project(_StrictModel):
    """Resume project matched against repositories and ranked for JD relevance."""

    project_id: NonEmptyText
    name: NonEmptyText
    source_span: tuple[int, int]
    technologies: list[NonEmptyText] = Field(default_factory=list)
    repo_name: NonEmptyText | None = None
    match_score: float = Field(default=0.0, ge=0.0)
    match_reasons: list[str] = Field(default_factory=list)
    match_status: Literal["matched", "ambiguous", "unmatched"]
    relevance_score: float = Field(default=0.0, ge=0.0)
    relevance_rank: int = Field(default=0, ge=0)
    build_status: BuildStatus

    @model_validator(mode="after")
    def _validate_span(self) -> Project:
        start, end = self.source_span
        if start < 0 or end < start:
            raise ValueError("source_span must satisfy 0 <= start <= end")
        return self


# ---------------------------------------------------------------------------
# Claims & Job requirements models
# ---------------------------------------------------------------------------


class ResumeClaim(_StrictModel):
    """Atomic resume claim and its verification state."""

    claim_id: NonEmptyText
    project_id: NonEmptyText
    quote: NonEmptyText
    claim_type: Literal["feature", "technology", "metric", "role", "outcome"]
    state: ClaimState
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    reason_code: NonEmptyText


class JobRequirement(_StrictModel):
    """Concrete job-description requirement without invented tiers (per D-019)."""

    req_id: NonEmptyText
    text: NonEmptyText
    jd_quote: NonEmptyText
    assessable: bool
    skills: list[NonEmptyText] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Evidence anchors & ledger item
# ---------------------------------------------------------------------------


class CodeAnchor(_StrictModel):
    """Anchor referencing a line span on branch ``main``."""

    type: Literal["code"] = "code"
    repo: NonEmptyText
    path: NonEmptyText
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_line_range(self) -> CodeAnchor:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class CommitAnchor(_StrictModel):
    """Anchor referencing a commit on branch ``main``."""

    type: Literal["commit"] = "commit"
    repo: NonEmptyText
    commit: str = Field(pattern=_COMMIT_HASH_RE)


class BuildAnchor(_StrictModel):
    """Anchor referencing build results and an optional log/output quote."""

    type: Literal["build"] = "build"
    repo: NonEmptyText
    quote: NonEmptyText | None = None


class AnswerAnchor(_StrictModel):
    """Anchor referencing a normalized substring of a recorded turn answer."""

    type: Literal["answer"] = "answer"
    turn: int = Field(ge=1)
    quote: NonEmptyText


class ResumeAnchor(_StrictModel):
    """Anchor referencing a normalized substring of ``resume.txt``."""

    type: Literal["resume"] = "resume"
    quote: NonEmptyText


class JobDescriptionAnchor(_StrictModel):
    """Anchor referencing a normalized substring of ``job_description.md``."""

    type: Literal["job_description"] = "job_description"
    quote: NonEmptyText


EvidenceAnchor = Annotated[
    Union[
        CodeAnchor,
        CommitAnchor,
        BuildAnchor,
        AnswerAnchor,
        ResumeAnchor,
        JobDescriptionAnchor,
    ],
    Field(discriminator="type"),
]


class FactGroundingResult(_StrictModel):
    """Distinguishes structural anchor validity from semantic evidence support."""

    fact_id: NonEmptyText
    structural_valid: bool
    structural_status: StructuralValidationStatus
    semantic_status: SemanticSupportStatus
    assessable: bool
    full_coverage_allowed: bool
    verified_excerpt_ids: list[NonEmptyText] = Field(default_factory=list)
    supporting_span: str | None = None
    explanation: str | None = None
    contradiction_detected: bool = False
    project_id: NonEmptyText | None = None
    repo_name: NonEmptyText | None = None
    validation_method: Literal[
        "deterministic_template", "llm_semantic", "lexical_fallback", "none"
    ] = "none"
    failure_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_grounding_invariants(self) -> FactGroundingResult:
        if not self.structural_valid:
            if self.assessable or self.full_coverage_allowed:
                raise ValueError(
                    "Structurally invalid facts cannot be assessable or allow full coverage"
                )
        if self.semantic_status not in ("supported", "partially_supported"):
            if self.assessable or self.full_coverage_allowed:
                raise ValueError(
                    f"semantic_status={self.semantic_status!r} cannot be assessable or allow full coverage"
                )
        if self.semantic_status == "partially_supported" and self.full_coverage_allowed:
            raise ValueError("Partially supported facts cannot allow full coverage")
        if self.semantic_status == "contradicted" and not self.contradiction_detected:
            raise ValueError("semantic_status='contradicted' requires contradiction_detected=True")
        return self


class EvidenceItem(_StrictModel):
    """Validated evidence ledger item."""

    evidence_id: NonEmptyText
    source_type: Literal["code", "commit", "build", "answer", "resume", "job_description"]
    polarity: Literal["supports", "contradicts", "neutral"]
    strength: Literal["strong", "moderate", "weak"]
    strength_rule_id: NonEmptyText
    target: tuple[NonEmptyText, NonEmptyText]
    area: AreaName
    level: SkillLevel
    anchors: list[EvidenceAnchor] = Field(default_factory=list)
    produced_by: NonEmptyText
    turn_index: int | None = Field(default=None, ge=1, le=10)
    grounding: FactGroundingResult | None = None


# ---------------------------------------------------------------------------
# Planning, Turn, and Evaluation models
# ---------------------------------------------------------------------------


class ExpectedFact(_StrictModel):
    """Checklist fact expected in an answer to a planned or ad-hoc question."""

    fact_id: NonEmptyText
    text: NonEmptyText
    anchors: list[EvidenceAnchor] = Field(default_factory=list)
    required: bool
    grounding: FactGroundingResult | None = None
    category: FactCategory | None = None
    parent_pq_id: NonEmptyText | None = None


class PlannedQuestion(_StrictModel):
    """Precomputed or follow-up anchored interview question."""

    pq_id: NonEmptyText
    project_id: NonEmptyText | None = None
    area: AreaName
    level: SkillLevel
    question_type: Literal["explain", "how", "why", "adapt", "history", "probe"]
    text: SingleLineText
    reason: SingleLineText
    anchors: list[EvidenceAnchor] = Field(default_factory=list)
    expected_facts: list[ExpectedFact] = Field(default_factory=list)
    targets: list[NonEmptyText] = Field(default_factory=list)
    followup_of: NonEmptyText | None = None
    status: Literal["pending", "used", "skipped"] = "pending"


class FactResult(_StrictModel):
    """Per-fact grading label produced during answer evaluation."""

    fact_id: NonEmptyText
    status: Literal["covered", "partial", "absent", "contradicted"]


class AssertionItem(_StrictModel):
    """Factual assertion extracted from a candidate answer."""

    text: NonEmptyText
    kind: NonEmptyText


class FeedbackContent(_StrictModel):
    """Structured feedback content rendered for ``record()``."""

    assessment: NonEmptyText
    follow_up: NonEmptyText | None = None


class Evaluation(_StrictModel):
    """Evaluation result produced for a single recorded turn answer."""

    fact_results: list[FactResult] = Field(default_factory=list)
    specificity: Literal[
        "generic",
        "vague",
        "specific_correct",
        "specific_incorrect",
        "no_answer",
    ]
    demonstrated: list[NonEmptyText] = Field(default_factory=list)
    assertions: list[AssertionItem] = Field(default_factory=list)
    manipulation_flags: list[NonEmptyText] = Field(default_factory=list)
    fallback_used: bool = False
    feedback: FeedbackContent


class Turn(_StrictModel):
    """Recorded interview turn pairing asked question, answer, and evaluation."""

    turn_id: str = Field(pattern=_TURN_ID_RE)
    asked_text: SingleLineText
    source: Literal["suggested_verbatim", "suggested_modified", "interviewer_own"]
    matched_pq_id: NonEmptyText | None = None
    similarity: float = Field(ge=0.0, le=1.0)
    area: AreaName
    level: SkillLevel
    answer_text: str
    answer_status: Literal["answered", "empty"]
    evaluation: Evaluation | None = None

    @model_validator(mode="after")
    def _validate_answer_consistency(self) -> Turn:
        has_content = bool(self.answer_text.strip())
        if self.answer_status == "empty" and has_content:
            raise ValueError("answer_status 'empty' requires blank answer_text")
        if self.answer_status == "answered" and not has_content:
            raise ValueError("answer_status 'answered' requires non-blank answer_text")
        return self


# ---------------------------------------------------------------------------
# Judgment, Heuristics, and Ranking models
# ---------------------------------------------------------------------------


class AreaAssessment(_StrictModel):
    """Deterministic assessment of a skill area (internal level 0..4)."""

    area: AreaName
    project_id: NonEmptyText | None = None
    internal_level: InternalLevel
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    ceiling: InternalLevel | None = None
    uncertainty: NonEmptyText | None = None


class JobFitScore(_StrictModel):
    """Deterministic score for one concrete job-description requirement."""

    req_id: NonEmptyText
    requirement: NonEmptyText
    jd_quote: NonEmptyText
    internal_level: InternalLevel
    verified: bool
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)


class Verdict(_StrictModel):
    """Deterministic authorship verdict (overall or per-project)."""

    verdict: VerdictLabel
    project_id: NonEmptyText | None = None
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    reason: NonEmptyText | None = None


class HeuristicRecord(_StrictModel):
    """Registered heuristic measurement emitted in ``report.heuristics[]``."""

    heuristic_id: NonEmptyText
    name: NonEmptyText
    raw_value: FiniteScalar
    threshold: FiniteScalar
    verdict_text: NonEmptyText
    source: NonEmptyText

    @model_validator(mode="after")
    def _validate_verdict_text(self) -> HeuristicRecord:
        if self.verdict_text in _FORBIDDEN_HEURISTIC_VERDICTS:
            raise ValueError(
                "HeuristicRecord.verdict_text must be descriptive text, not an "
                f"authorship verdict word ({self.verdict_text!r})"
            )
        return self


class TierKeys(_StrictModel):
    """Deterministic comparison keys used by ``RankingEntry``."""

    ownership_class: VerdictLabel
    jobfit_lower: float = Field(ge=0.0, le=4.0)
    jobfit_upper: float = Field(ge=0.0, le=4.0)
    understanding: InternalLevel
    design_reasoning: InternalLevel

    @model_validator(mode="after")
    def _validate_bounds(self) -> TierKeys:
        if self.jobfit_upper < self.jobfit_lower:
            raise ValueError("jobfit_upper must be >= jobfit_lower")
        return self


class RankingEntry(_StrictModel):
    """Single candidate entry in deterministic ``rank()`` output."""

    position: int = Field(ge=1)
    candidate_id: NonEmptyText
    tier_keys: TierKeys
    uncertainty_note: NonEmptyText | None = None
    reason: SingleLineText
    report_hash: NonEmptyText


__all__ = [
    "AnswerAnchor",
    "AreaAssessment",
    "AreaName",
    "AssertionItem",
    "BuildAnchor",
    "BuildFacts",
    "BuildResultInput",
    "BuildStatus",
    "ClaimState",
    "CodeAnchor",
    "CodeSymbol",
    "CommitAnchor",
    "Evaluation",
    "EvidenceAnchor",
    "EvidenceItem",
    "ExpectedFact",
    "FactCategory",
    "FactGroundingResult",
    "FactResult",
    "FeedbackContent",
    "GitFacts",
    "HeuristicRecord",
    "InternalLevel",
    "InterviewInput",
    "InterviewMode",
    "JobDescriptionAnchor",
    "JobFitScore",
    "JobRequirement",
    "PlannedQuestion",
    "Project",
    "RankingEntry",
    "RepoInput",
    "Repository",
    "ResumeAnchor",
    "ResumeClaim",
    "SemanticSupportStatus",
    "SkillLevel",
    "StructuralValidationStatus",
    "TierKeys",
    "Turn",
    "Verdict",
    "VerdictLabel",
]
