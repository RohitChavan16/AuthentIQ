"""Internal D8 Pydantic v2 models for the T-5.1 Judgment Engine (Stage 1 foundation).

Implements the approved data-retention structures from:
- ``docs/engineering/designs/T-5.1_JUDGMENT_ENGINE_DESIGN.md`` (§4, §15)
- ``docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`` (B-01..B-21, D1..D9)
- ``docs/07_DECISION_RECORDS.md`` (D-006, D-017, D-018, D-019, D-020)

All schemas enforce ``_StrictModel`` (``strict=True, extra="forbid", allow_inf_nan=False``).
Unresolved policy decisions (D5 candidate aggregation, external ``skills.ownership.level``,
``job_fit[].level``, D6 ``Not Author`` gate, qualitative ``strongly_supported`` sufficiency,
and D2 automated capping) are represented explicitly as ``[OPEN]`` / inactive boundaries.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.models import (
    AnswerAnchor,
    AreaAssessment,
    AssertionItem,
    BuildAnchor,
    BuildStatus,
    CodeAnchor,
    CommitAnchor,
    Evaluation,
    EvidenceAnchor,
    HeuristicRecord,
    InternalLevel,
    JobDescriptionAnchor,
    NonEmptyText,
    ResumeAnchor,
    SingleLineText,
    SkillLevel,
    Verdict,
    _StrictModel,
)

# ---------------------------------------------------------------------------
# Controlled Enumerations (Approved Policy & Unresolved Boundaries)
# ---------------------------------------------------------------------------

ParticipationMode = Literal["individual", "shared", "unclear"]

AttributionState = Literal[
    "strongly_supported",
    "partially_supported",
    "inconclusive",
    "contradicted",
]  # B-15

InternalNullReason = Literal[
    "not_assessed",
    "insufficient_evidence",
    "not_demonstrated",
]  # B-07

ProjectRelevanceState = Literal[
    "matched_and_relevant",
    "matched_but_irrelevant",
    "ambiguous",
    "unmatched",
    "resume_only_fallback",
    "inconclusive_verification",
]  # D4

AssessmentDimension = Literal[
    "contribution_process",
    "attribution_confidence",
    "project_understanding",
    "design_reasoning",
    "job_fit",
]  # B-01 / B-06 / B-12 / D-006 / D8

EvidenceSourceOrigin = Literal[
    "candidate_resume",
    "candidate_answer",
    "candidate_clarification",
    "repo_source_code",
    "repo_test_code",
    "repo_git_commit",
    "repo_git_metadata",
    "repo_build_run_log",
    "repo_readme_or_prose",
    "repo_design_doc",
    "job_description",
    "non_repo_artifact",
]  # B-08

IndependenceStatus = Literal[
    "unverified",
    "derived_or_duplicated",
    "self_reported_only",
    "identity_metadata_only",
    "independent",
]  # B-08 / B-13 / B-17 (Stage 2 structural tracking never auto-promotes to 'independent')

SemanticRelevanceStatus = Literal[
    "topically_bound",
    "unrelated",
    "unverified",
]

SemanticRelationStatus = Literal[
    "topically_bound",
    "model_labeled_supports",
    "deterministically_supported",
    "relevant_neutral",
    "unrelated",
    "unverified",
]  # L-0027 / B-08 — distinct from structural validity & D6 contradiction

ContradictionStatus = Literal[
    "none",
    "unresolved_conflict",
    "d6_confirmed_inactive",
]  # D6 / B-15 / B-21

EpistemicCapability = Literal[
    "component_existence",
    "component_behavior",
    "candidate_understanding",
    "personal_contribution",
    "technical_decision_rationale",
]

AttributionSufficiencyStatus = Literal[
    "insufficient_or_open",
    "self_reported_only",
    "derived_only",
    "unresolved_conflict",
]  # [OPEN] UQ-5 / T-5.1B OPEN #3

CriterionStatus = Literal[
    "demonstrated",
    "partially_demonstrated",
    "not_demonstrated",
    "insufficient_evidence",
    "not_assessed",
]

JobFitPolicyType = Literal[
    "repository_demonstrable",
    "non_repository",
]  # D7

JobFitAssessmentStatus = Literal[
    "evidenced",
    "partially_evidenced",
    "not_demonstrated",
    "insufficient_evidence",
    "not_assessed",
]  # D7 / D-019 — qualitative assessment without invented 1..4 requirement scale


# ---------------------------------------------------------------------------
# 1. Claim, Contribution, Clarification & Project Context Models (D8, D4)
# ---------------------------------------------------------------------------


class OriginalClaimRecord(_StrictModel):
    """Exact immutable record of an original candidate claim (B-19, B-20, D8)."""

    original_claim_id: NonEmptyText
    project_id: NonEmptyText
    source_origin: Literal["candidate_resume", "candidate_answer", "candidate_clarification"]
    raw_text: NonEmptyText
    source_anchor: ResumeAnchor | AnswerAnchor | None = None
    created_turn: int = Field(default=0, ge=0, le=10)
    decomposition_method: Literal[
        "hybrid_mt02_plus_rules",
        "deterministic_fallback",
        "clarification_update",
    ]


class AtomicClaimRecord(_StrictModel):
    """Atomic decomposed claim preserving parent claim & contribution scope (B-18..B-20)."""

    claim_id: NonEmptyText
    parent_claim_id: NonEmptyText
    original_claim_id: NonEmptyText
    project_id: NonEmptyText
    proposition_id: NonEmptyText
    claim_text: NonEmptyText
    claim_type: Literal["feature", "technology", "metric", "role", "outcome"]
    contribution_category: NonEmptyText | None = None
    contribution_scope: NonEmptyText
    participation_mode: ParticipationMode = "unclear"
    candidate_specific_attribution: NonEmptyText | None = None
    supersedes_claim_id: NonEmptyText | None = None
    active: bool = True
    decomposition_validated: bool = True
    upstream_state: Literal["verified", "contradicted", "unclear"] = "unclear"


class ClaimClarificationEvent(_StrictModel):
    """Neutral clarification / correction history record (B-20, B-21, D3, D8)."""

    event_id: NonEmptyText
    project_id: NonEmptyText
    target_claim_id: NonEmptyText
    proposition_id: NonEmptyText
    turn_index: int = Field(ge=1, le=10)
    trigger: Literal[
        "ambiguous_scope",
        "broader_than_evidenced",
        "apparent_conflict",
        "candidate_correction",
    ]
    neutral_prompt_text: SingleLineText
    expected_fact_disclosed: Literal[False] = False
    prior_statement_ref: NonEmptyText
    prior_anchor: ResumeAnchor | AnswerAnchor | None = None
    clarification_text: NonEmptyText
    clarification_anchor: AnswerAnchor | None = None
    updated_scope: NonEmptyText | None = None
    resolution_status: Literal[
        "resolved_consistent",
        "resolved_scoped_down",
        "unresolved_material_conflict",
        "insufficient_answer",
    ]
    rationale: NonEmptyText


class ProjectAssessmentContext(_StrictModel):
    """Per-project match, D4 relevance state, and non-adverse repo constraints."""

    project_id: NonEmptyText
    project_name: NonEmptyText
    repo_name: NonEmptyText | None = None
    match_status: Literal["matched", "ambiguous", "unmatched"]
    relevance_state: ProjectRelevanceState
    build_status: BuildStatus
    repo_limits: list[NonEmptyText] = Field(default_factory=list)
    has_git_history: bool = False
    has_repo_artifacts: bool = False
    matched_requirement_count: int = Field(default=0, ge=0)
    total_requirement_count: int = Field(default=0, ge=0)
    verified_fact_count: int = Field(default=0, ge=0)
    evidence_quality_note: NonEmptyText


# ---------------------------------------------------------------------------
# 2. Evidence Provenance, Relationship & Inactive D6 Contradiction Models
# ---------------------------------------------------------------------------


class EvidenceProvenanceRecord(_StrictModel):
    """Structural provenance, reuse, and derivation metadata for an artifact (B-08, B-13, B-17)."""

    provenance_id: NonEmptyText
    evidence_id: NonEmptyText | None = None
    artifact_fingerprint: NonEmptyText
    source_origin: EvidenceSourceOrigin
    origin_entity: NonEmptyText
    normalized_content: str | None = None
    structural_valid: bool
    structural_reason: str | None = None
    derived_from_provenance_id: NonEmptyText | None = None
    reused_across_claim_ids: list[NonEmptyText] = Field(default_factory=list)
    independence_status: IndependenceStatus = "unverified"
    epistemic_capabilities: list[EpistemicCapability] = Field(default_factory=list)


class EvidenceClaimLink(_StrictModel):
    """Per-relationship validation link separating structural, semantic, and attribution status."""

    link_id: NonEmptyText
    provenance_id: NonEmptyText
    evidence_id: NonEmptyText | None = None
    claim_id: NonEmptyText | None = None
    project_id: NonEmptyText | None = None
    contribution_category: NonEmptyText | None = None
    contribution_scope: NonEmptyText | None = None
    proposition_id: NonEmptyText | None = None
    req_id: NonEmptyText | None = None
    dimension: AssessmentDimension
    epistemic_capability: EpistemicCapability
    structural_valid: bool
    semantic_relevance: SemanticRelevanceStatus = "unverified"
    semantic_relation: SemanticRelationStatus = "unverified"
    contradiction_status: ContradictionStatus = "none"
    independence_status: IndependenceStatus = "unverified"
    attribution_sufficiency: AttributionSufficiencyStatus = "insufficient_or_open"
    validation_method: NonEmptyText
    rationale: NonEmptyText


class ContradictionValidationRecord(_StrictModel):
    """D6 contradiction record schema with operational confirmation kept strictly inactive."""

    record_id: NonEmptyText
    project_id: NonEmptyText | None = None
    specific_claim_id: NonEmptyText
    proposition_id: NonEmptyText
    claim_anchor: AnswerAnchor | ResumeAnchor
    conflicting_evidence_id: NonEmptyText | None = None
    conflicting_provenance_id: NonEmptyText | None = None
    conflicting_anchor: EvidenceAnchor | None = None
    provenance_and_scope_valid: bool = False
    semantic_link_validated: Literal[False] = False
    clarification_event_id: NonEmptyText | None = None
    rationale: NonEmptyText
    confirmed: Literal[False] = False


# ---------------------------------------------------------------------------
# 3. Separate Assessment Dimension Models (B-01, B-02, B-06, B-07, D1, D2, D7)
# ---------------------------------------------------------------------------


class LevelCriterionRecord(_StrictModel):
    """Status of one approved D1 ownership criterion (what / how / why / historical evolution)."""

    level: SkillLevel
    criterion_name: Literal["what", "how", "why", "historical_evolution"]
    status: CriterionStatus = "not_assessed"
    null_reason: InternalNullReason | None = "not_assessed"
    supporting_link_ids: list[NonEmptyText] = Field(default_factory=list)
    rationale: NonEmptyText


class ScopeLevelCap(_StrictModel):
    """D2 same-scope prerequisite cap record (automated heuristic capping inactive)."""

    cap_id: NonEmptyText
    project_id: NonEmptyText
    contribution_category: NonEmptyText
    contribution_scope: NonEmptyText
    concept_id: NonEmptyText
    prerequisite_level: SkillLevel
    demonstrated_failure: bool = False
    auto_cap_active: Literal[False] = False
    max_allowed_level: SkillLevel
    triggering_evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    clarification_event_id: NonEmptyText | None = None
    rationale: NonEmptyText


class ContributionProcessAssessment(_StrictModel):
    """Per-(project, category, scope) D1 process knowledge assessment (separate from attribution)."""

    project_id: NonEmptyText
    contribution_category: NonEmptyText
    contribution_scope: NonEmptyText
    participation_mode: ParticipationMode = "unclear"
    level_1_what: LevelCriterionRecord
    level_2_how: LevelCriterionRecord
    level_3_why: LevelCriterionRecord
    level_4_historical_evolution: LevelCriterionRecord
    uncapped_level: InternalLevel = 0
    demonstrated_process_level: InternalLevel = 0
    null_reason: InternalNullReason | None = "not_assessed"
    applied_caps: list[ScopeLevelCap] = Field(default_factory=list)
    rationale: NonEmptyText

    @model_validator(mode="after")
    def _validate_levels(self) -> ContributionProcessAssessment:
        if self.demonstrated_process_level > self.uncapped_level:
            raise ValueError("demonstrated_process_level cannot exceed uncapped_level")
        return self


class AttributionConfidenceAssessment(_StrictModel):
    """Per-(project, category, scope) attribution confidence record (B-12..B-16, B-21)."""

    project_id: NonEmptyText
    contribution_category: NonEmptyText
    contribution_scope: NonEmptyText
    participation_mode: ParticipationMode = "unclear"
    state: AttributionState = "inconclusive"
    sufficiency_status: AttributionSufficiencyStatus = "insufficient_or_open"
    null_or_inconclusive_reason: str | None = "insufficient_independent_corroboration"
    participating_claim_ids: list[NonEmptyText] = Field(default_factory=list)
    corroboration_candidate_link_ids: list[NonEmptyText] = Field(default_factory=list)
    implementation_only_link_ids: list[NonEmptyText] = Field(default_factory=list)
    derived_or_self_only_link_ids: list[NonEmptyText] = Field(default_factory=list)
    contradiction_records: list[ContradictionValidationRecord] = Field(default_factory=list)
    unresolved_conflict_ids: list[NonEmptyText] = Field(default_factory=list)
    rationale: NonEmptyText


class ProjectUnderstandingAssessment(_StrictModel):
    """Project understanding dimension kept strictly separate from ownership (D-006, B-06)."""

    project_id: NonEmptyText
    demonstrated_level: InternalLevel = 0
    null_reason: InternalNullReason | None = "not_assessed"
    supporting_link_ids: list[NonEmptyText] = Field(default_factory=list)
    rationale: NonEmptyText


class HypotheticalAdaptationRecord(_StrictModel):
    """Hypothetical design adaptation record (QT-4), never mapped to D1 Level 4 ownership (B-02)."""

    record_id: NonEmptyText
    project_id: NonEmptyText | None = None
    turn_index: int = Field(ge=1, le=10)
    constraint_topic: NonEmptyText
    is_historical_ownership: Literal[False] = False
    supporting_link_ids: list[NonEmptyText] = Field(default_factory=list)
    rationale: NonEmptyText


class DesignReasoningAssessment(_StrictModel):
    """Design reasoning dimension separating L3 trade-offs & L4 hypothetical adaptation."""

    project_id: NonEmptyText
    level_3_why_status: CriterionStatus = "not_assessed"
    level_4_hypothetical_status: CriterionStatus = "not_assessed"
    demonstrated_level: InternalLevel = 0
    null_reason: InternalNullReason | None = "not_assessed"
    hypothetical_adaptations: list[HypotheticalAdaptationRecord] = Field(default_factory=list)
    supporting_link_ids: list[NonEmptyText] = Field(default_factory=list)
    rationale: NonEmptyText


class JobFitRequirementAssessment(_StrictModel):
    """Requirement-specific D7 assessment preserving flat D-019 policy without invented 1..4 levels."""

    req_id: NonEmptyText
    requirement_text: NonEmptyText
    jd_anchor: JobDescriptionAnchor
    skills: list[NonEmptyText] = Field(default_factory=list)
    evidence_policy: JobFitPolicyType
    assessment_status: JobFitAssessmentStatus = "not_assessed"
    linked_project_ids: list[NonEmptyText] = Field(default_factory=list)
    linked_claim_ids: list[NonEmptyText] = Field(default_factory=list)
    linked_evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    linked_link_ids: list[NonEmptyText] = Field(default_factory=list)
    repo_evidence_present: bool = False
    answer_explanation_present: bool = False
    answer_explanation_project_ids: list[NonEmptyText] = Field(default_factory=list)
    non_repo_artifact_present: bool = False
    external_level_derivation: Literal["unresolved_open_policy"] = "unresolved_open_policy"
    null_reason: InternalNullReason | None = "not_assessed"
    rationale: NonEmptyText


# ---------------------------------------------------------------------------
# 4. In-Memory Session Turn History & Engine Session / Result Models
# ---------------------------------------------------------------------------


class AssertionVerificationRecord(_StrictModel):
    """Serializable per-turn MT-09 assertion verification observation (diagnostic only)."""

    assertion: AssertionItem
    status: Literal["supported", "contradicted", "unverifiable"]
    anchors: list[CodeAnchor | CommitAnchor | BuildAnchor] = Field(default_factory=list)


class TurnEvaluationRecord(_StrictModel):
    """In-memory session turn record retained across one copilot interview lifecycle."""

    turn_index: int = Field(ge=1, le=10)
    asked_record: AskedTurnRecord
    candidate_answer: str
    answer_status: Literal["answered", "empty"]
    evaluation: Evaluation | None = None
    evaluation_provenance: Literal[
        "mock_derived", "runtime_declared", "unverified"
    ] = "unverified"
    assertion_verifications: list[AssertionVerificationRecord] = Field(default_factory=list)
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str | None = None
    non_evidentiary: bool = False
    non_evidentiary_reason: str | None = None
    matched_template_id: NonEmptyText | None = None
    matched_question_type: NonEmptyText | None = None
    matched_targets: list[NonEmptyText] = Field(default_factory=list)
    unassigned_reason: str | None = None
    semantic_criterion_tags: list[NonEmptyText] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_answer_status(self) -> TurnEvaluationRecord:
        has_content = bool(self.candidate_answer.strip())
        if self.answer_status == "empty" and has_content:
            raise ValueError("answer_status 'empty' requires blank candidate_answer")
        if self.answer_status == "answered" and not has_content:
            raise ValueError("answer_status 'answered' requires non-blank candidate_answer")
        return self


class OwnershipAggregationResult(_StrictModel):
    """Isolated [OPEN] boundary stub for candidate-level ownership & D5 aggregation."""

    aggregation_status: Literal["unresolved_open_policy"] = "unresolved_open_policy"
    external_ownership_level: None = None
    per_project_scope_count: int = Field(default=0, ge=0)
    rationale: NonEmptyText


class CandidateSkillAssessment(_StrictModel):
    """Candidate-level assessment for non-ownership dimensions (understanding, design_reasoning).

    Kept strictly separate from ``ownership`` (B-06 / D-006) and preserves B-07
    ``InternalNullReason`` distinctions when ``internal_level == 0`` (external ``null``).
    """

    area: Literal["understanding", "design_reasoning"]
    internal_level: InternalLevel = 0
    external_level: SkillLevel | None = None
    null_reason: InternalNullReason | None = "not_assessed"
    assessed_project_ids: list[NonEmptyText] = Field(default_factory=list)
    supporting_link_ids: list[NonEmptyText] = Field(default_factory=list)
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    rationale: NonEmptyText

    @model_validator(mode="after")
    def _validate_external_consistency(self) -> CandidateSkillAssessment:
        if self.internal_level == 0:
            if self.external_level is not None:
                raise ValueError("external_level must be None when internal_level == 0")
            if self.null_reason is None:
                raise ValueError("null_reason is required when internal_level == 0")
        else:
            if self.external_level != self.internal_level:
                raise ValueError("external_level must equal internal_level when demonstrated")
            if self.null_reason is not None:
                raise ValueError("null_reason must be None when external_level is 1..4")
        return self


class SnapshotNoteEntry(_StrictModel):
    """Structured mid-interview snapshot item pairing bucketed note text with ledger evidence IDs."""

    bucket: Literal["verified", "contradicted", "unclear"]
    text: NonEmptyText
    dimension: AssessmentDimension | Literal["claim_verification", "clarification"]
    project_id: NonEmptyText | None = None
    contribution_scope: NonEmptyText | None = None
    evidence_ids: list[NonEmptyText] = Field(default_factory=list)
    link_ids: list[NonEmptyText] = Field(default_factory=list)


class JudgmentSnapshot(_StrictModel):
    """Read-only mid-interview projection used for internal notes inspection."""

    turn_count: int = Field(ge=0, le=10)
    verified_entries: list[NonEmptyText] = Field(default_factory=list)
    contradicted_entries: list[NonEmptyText] = Field(default_factory=list)
    unclear_entries: list[NonEmptyText] = Field(default_factory=list)
    note_entries: list[SnapshotNoteEntry] = Field(default_factory=list)
    evidence_links: list[EvidenceClaimLink] = Field(default_factory=list)
    project_contexts: list[ProjectAssessmentContext] = Field(default_factory=list)
    attribution_summary: dict[NonEmptyText, AttributionState] = Field(default_factory=dict)


class JudgmentResult(_StrictModel):
    """Complete conservative judgment output retaining per-project & per-scope records."""

    projects: list[ProjectAssessmentContext] = Field(default_factory=list)
    original_claims: list[OriginalClaimRecord] = Field(default_factory=list)
    atomic_claims: list[AtomicClaimRecord] = Field(default_factory=list)
    clarification_events: list[ClaimClarificationEvent] = Field(default_factory=list)
    provenance_records: list[EvidenceProvenanceRecord] = Field(default_factory=list)
    evidence_links: list[EvidenceClaimLink] = Field(default_factory=list)
    contradiction_records: list[ContradictionValidationRecord] = Field(default_factory=list)
    contribution_assessments: list[ContributionProcessAssessment] = Field(default_factory=list)
    attribution_assessments: list[AttributionConfidenceAssessment] = Field(default_factory=list)
    understanding_assessments: list[ProjectUnderstandingAssessment] = Field(default_factory=list)
    design_reasoning_assessments: list[DesignReasoningAssessment] = Field(default_factory=list)
    candidate_understanding: CandidateSkillAssessment | None = None
    candidate_design_reasoning: CandidateSkillAssessment | None = None
    candidate_area_assessments: list[AreaAssessment] = Field(default_factory=list)
    job_fit_assessments: list[JobFitRequirementAssessment] = Field(default_factory=list)
    ownership_aggregation: OwnershipAggregationResult
    verdict: Verdict
    per_project_verdicts: list[Verdict] = Field(default_factory=list)
    not_author_gate_enabled: Literal[False] = False
    heuristics: list[HeuristicRecord] = Field(default_factory=list)
    open_policy_boundaries: list[NonEmptyText] = Field(default_factory=list)


class JudgmentSessionState(_StrictModel):
    """In-memory session container tracking internal D8 state within one copilot instance."""

    projects: dict[NonEmptyText, ProjectAssessmentContext] = Field(default_factory=dict)
    original_claims: list[OriginalClaimRecord] = Field(default_factory=list)
    atomic_claims: list[AtomicClaimRecord] = Field(default_factory=list)
    clarification_events: list[ClaimClarificationEvent] = Field(default_factory=list)
    provenance_records: dict[NonEmptyText, EvidenceProvenanceRecord] = Field(default_factory=dict)
    evidence_links: list[EvidenceClaimLink] = Field(default_factory=list)
    contradiction_records: list[ContradictionValidationRecord] = Field(default_factory=list)
    contribution_assessments: dict[NonEmptyText, ContributionProcessAssessment] = Field(
        default_factory=dict
    )
    attribution_assessments: dict[NonEmptyText, AttributionConfidenceAssessment] = Field(
        default_factory=dict
    )
    understanding_assessments: dict[NonEmptyText, ProjectUnderstandingAssessment] = Field(
        default_factory=dict
    )
    design_reasoning_assessments: dict[NonEmptyText, DesignReasoningAssessment] = Field(
        default_factory=dict
    )
    job_fit_assessments: dict[NonEmptyText, JobFitRequirementAssessment] = Field(
        default_factory=dict
    )
    asked_turns: dict[int, AskedTurnRecord] = Field(default_factory=dict)
    turn_history: list[TurnEvaluationRecord] = Field(default_factory=list)
    scope_caps: list[ScopeLevelCap] = Field(default_factory=list)
    fact_roles_by_id: dict[NonEmptyText, NonEmptyText] = Field(default_factory=dict)
    template_by_pq_id: dict[NonEmptyText, NonEmptyText] = Field(default_factory=dict)
    targets_by_pq_id: dict[NonEmptyText, list[NonEmptyText]] = Field(default_factory=dict)
    unassigned_turn_evaluations: list[int] = Field(default_factory=list)


__all__ = [
    "AssertionVerificationRecord",
    "AssessmentDimension",
    "AtomicClaimRecord",
    "AttributionConfidenceAssessment",
    "AttributionState",
    "AttributionSufficiencyStatus",
    "CandidateSkillAssessment",
    "ClaimClarificationEvent",
    "ContradictionStatus",
    "ContradictionValidationRecord",
    "ContributionProcessAssessment",
    "CriterionStatus",
    "DesignReasoningAssessment",
    "EpistemicCapability",
    "EvidenceClaimLink",
    "EvidenceProvenanceRecord",
    "EvidenceSourceOrigin",
    "HypotheticalAdaptationRecord",
    "IndependenceStatus",
    "InternalNullReason",
    "JobFitAssessmentStatus",
    "JobFitPolicyType",
    "JobFitRequirementAssessment",
    "JudgmentResult",
    "JudgmentSessionState",
    "JudgmentSnapshot",
    "LevelCriterionRecord",
    "OriginalClaimRecord",
    "OwnershipAggregationResult",
    "ParticipationMode",
    "ProjectAssessmentContext",
    "ProjectRelevanceState",
    "ProjectUnderstandingAssessment",
    "ScopeLevelCap",
    "SemanticRelationStatus",
    "SemanticRelevanceStatus",
    "SnapshotNoteEntry",
    "TurnEvaluationRecord",
]
