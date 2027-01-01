"""Deterministic adaptive question selection and AI-only stopping rule (T-4.2).

Follows:
- ``docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`` §8 (outcome transitions, need order, AIO-3)
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §2.2 & §4.2
- ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §3–§5 (H-08 threshold, fairness)
- ``starter-kit/docs/PROTOCOL.md`` & ``starter-kit/schemas/suggestion.schema.json``

Design invariants:
- Pure deterministic selection over frozen T-4.1 ``QuestionPoolResult`` / ``CoverageMatrix`` /
  ``PlannedQuestion`` contracts; zero LLM calls, zero git calls, zero repo rescanning.
- Grounding safety: ``resume_only_fallback`` questions NEVER count as repository-backed
  assessment coverage and are checked via both ``QuestionPoolResult`` metadata and
  ``PlannedQuestion.targets`` / ``anchors``.
- Idempotency: ``suggest()`` never consumes questions, increments ``turn``, increments
  cell attempts/failures, or mutates coverage state; state advances only when an actual
  question is recorded via ``asked()`` / ``apply_turn_evaluation()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field

from ai_interviewer.utils.wire_contracts import (
    map_anchor_to_external,
    sanitize_single_line,
    validate_suggestion_payload,
)
from ai_interviewer.models import (
    AnswerAnchor,
    AreaName,
    CodeAnchor,
    CommitAnchor,
    Evaluation,
    EvidenceAnchor,
    ExpectedFact,
    FactResult,
    InterviewMode,
    NonEmptyText,
    PlannedQuestion,
    SingleLineText,
    SkillLevel,
    _StrictModel,
)
from ai_interviewer.state_evidence.validators import normalize
from ai_interviewer.planner.pool_builder import (
    CoverageCell,
    CoverageMatrix,
    QuestionGroundingMode,
    QuestionPoolResult,
)
from ai_interviewer.planner.templates import (
    QT10_GATE_ENABLED,
    TemplateId,
    ensure_single_line,
    make_expected_fact,
    render_qt10,
)
from ai_interviewer.registry import REGISTRY, HeuristicRegistry
from ai_interviewer.state_evidence.state import MAX_INTERVIEW_TURNS
from ai_interviewer.state_evidence.validators import ValidationContext, validate_anchor

SelectionDirective = Literal[
    "hard_cap_stop",
    "ai_only_stop",
    "pool_exhausted",
    "advance_level",
    "qt9_probe",
    "qt10_clarification",
    "need_order",
    "zero_repo_fallback",
]

AdaptiveAction = Literal[
    "ADVANCE_DIFFICULTY",
    "TARGETED_FOLLOWUP",
    "REQUEST_CLARIFICATION",
    "MOVE_TO_NEXT_TOPIC",
    "ABSTAIN_OR_SKIP",
]

DEFAULT_MAX_FOLLOWUP_DEPTH = 2
MAX_CONTEXT_ANSWER_EXCERPT_CHARS = 240
MAX_CONTEXT_TOTAL_CHARS = 1800


class ConsistencyIndicator(_StrictModel):
    """Non-punitive record of a later answer conflicting with earlier evidence."""

    turn_index: int = Field(ge=1)
    root_pq_id: NonEmptyText
    fact_id: NonEmptyText | None = None
    kind: Literal["fact_contradiction", "assertion_conflict"]
    detail: SingleLineText


class CompactTurnSummary(_StrictModel):
    """Bounded per-turn summary stored in InterviewMemory for follow-up context."""

    turn_index: int = Field(ge=1)
    pq_id: NonEmptyText
    parent_pq_id: NonEmptyText | None = None
    root_pq_id: NonEmptyText
    asked_question: SingleLineText
    answer_excerpt: str = ""
    area: AreaName | None = None
    level: SkillLevel | None = None
    specificity: str
    covered_fact_ids: list[NonEmptyText] = Field(default_factory=list)
    unresolved_fact_ids: list[NonEmptyText] = Field(default_factory=list)
    action_taken: AdaptiveAction | None = None


class InterviewMemory(_StrictModel):
    """Compact, deterministic interview memory maintained by application code."""

    covered_topics: list[NonEmptyText] = Field(default_factory=list)
    unresolved_facts: dict[NonEmptyText, list[NonEmptyText]] = Field(default_factory=dict)
    asked_questions: list[SingleLineText] = Field(default_factory=list)
    followup_depth: int = Field(default=0, ge=0)
    followup_root_pq_id: NonEmptyText | None = None
    turn_history: list[CompactTurnSummary] = Field(default_factory=list)

    asked_question_ids: list[NonEmptyText] = Field(default_factory=list)
    lineage_by_pq_id: dict[NonEmptyText, tuple[NonEmptyText | None, NonEmptyText]] = Field(
        default_factory=dict
    )
    depth_by_pq_id: dict[NonEmptyText, int] = Field(default_factory=dict)
    committed_turns: list[int] = Field(default_factory=list)
    consistency_flags: list[ConsistencyIndicator] = Field(default_factory=list)
    current_topic: NonEmptyText | None = None
    current_question_id: NonEmptyText | None = None
    current_expected_fact_ids: list[NonEmptyText] = Field(default_factory=list)
    last_action: AdaptiveAction | None = None
    difficulty_level: SkillLevel | None = None
    topic_attempt_counts: dict[NonEmptyText, int] = Field(default_factory=dict)


@dataclass(frozen=True)
class AdaptiveDecision:
    """Deterministic adaptive action decision derived from validated turn evaluation."""

    action: AdaptiveAction
    reason: str
    target_level: SkillLevel | None = None
    unresolved_required_fact_ids: tuple[str, ...] = ()
    all_required_covered: bool = False


@dataclass(frozen=True)
class BoundedFollowupContext:
    """Compact bounded context passed to MT-10 / MT-08 without leaking full history."""

    original_question: str
    recent_turn_summary: str
    covered_fact_ids: tuple[str, ...]
    unresolved_fact_ids: tuple[str, ...]
    total_chars: int


@dataclass(frozen=True)
class QT10ClarificationEvidence:
    """Validated evidence slots required by ``render_qt10`` for ``specific_incorrect``.

    Supplied by future T-4.4 evaluation when an answer contains a verified
    factual contradiction against repository code. Never fabricated by the selector.
    """

    project_id: str | None
    area: AreaName
    level: SkillLevel
    component_id: str
    assertion_kind: str
    path: str
    anchor_fact_kind: str
    code_anchor: CodeAnchor
    answer_anchor: AnswerAnchor
    followup_of: str | None = None
    targets: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnEvaluationContext:
    """Typed outcome from one completed interview turn (asked + recorded evaluation)."""

    turn_index: int
    matched_pq_id: str | None
    project_id: str | None
    area: AreaName
    level: SkillLevel
    evaluation: Evaluation
    qt10_evidence: QT10ClarificationEvidence | None = None


@dataclass(frozen=True)
class SelectedSuggestion:
    """Deterministic selector decision prior to external harness mapping."""

    question: PlannedQuestion | None
    reason: str
    directive: SelectionDirective
    template_id: TemplateId | None
    is_repo_grounded: bool
    grounding_mode: QuestionGroundingMode | None
    fallback_reason: str | None = None


class AdaptiveSelectorState(_StrictModel):
    """Mutable interview-scoped coverage & history tracker synchronized to turns.

    Tracks coverage progress over a deep copy of ``QuestionPoolResult.coverage_matrix``.
    Never mutates ``PreparationSessionState.question_pool`` itself and never advances
    coverage when ``suggest()`` merely previews an outstanding question.
    """

    coverage_matrix: CoverageMatrix
    project_names_by_id: dict[NonEmptyText, NonEmptyText] = field(default_factory=dict)
    used_pq_ids: list[NonEmptyText] = field(default_factory=list)
    overridden_pq_ids: list[NonEmptyText] = field(default_factory=list)
    used_probe_parent_ids: list[NonEmptyText] = field(default_factory=list)
    clarified_turns: list[int] = field(default_factory=list)
    fallback_attempt_count: int = 0
    ownership_verdict_decided: bool = False
    outstanding_pq_id: NonEmptyText | None = None
    memory: InterviewMemory = Field(default_factory=InterviewMemory)

    @classmethod
    def from_question_pool(
        cls,
        pool: QuestionPoolResult,
        *,
        project_names_by_id: Mapping[str, str] | None = None,
        ownership_verdict_decided: bool = False,
    ) -> AdaptiveSelectorState:
        """Create fresh per-interview selector state from T-4.1 ``QuestionPoolResult``."""
        return cls(
            coverage_matrix=pool.coverage_matrix.model_copy(deep=True),
            project_names_by_id={
                str(k): sanitize_single_line(v)
                for k, v in (project_names_by_id or {}).items()
                if str(k).strip() and str(v).strip()
            },
            ownership_verdict_decided=bool(ownership_verdict_decided),
        )


def resolve_min_q(
    registry: HeuristicRegistry | None = None,
    *,
    min_q_override: int | None = None,
) -> int | None:
    """Resolve ``H-08`` minimum-question threshold from ``HeuristicRegistry`` without inventing a constant.

    Returns ``None`` when ``H-08.threshold`` is still provisional ``"TBD (<= 10)"`` so
    Condition B cannot trigger premature early stops prior to ``T-6.4`` calibration.
    """
    if min_q_override is not None:
        if isinstance(min_q_override, bool) or not isinstance(min_q_override, int):
            raise TypeError(f"min_q_override must be an int, got {type(min_q_override).__name__}")
        if min_q_override < 0 or min_q_override > MAX_INTERVIEW_TURNS:
            raise ValueError(
                f"min_q_override must be between 0 and {MAX_INTERVIEW_TURNS}, got {min_q_override}"
            )
        return min_q_override

    active_registry = REGISTRY if registry is None else registry
    defn = active_registry.get("H-08")
    threshold = defn.threshold
    if isinstance(threshold, (int, float)) and not isinstance(threshold, bool):
        val = int(threshold)
        return max(0, min(MAX_INTERVIEW_TURNS, val))
    return None


def is_question_resume_only_fallback(
    question: PlannedQuestion,
    pool: QuestionPoolResult,
) -> bool:
    """Defense-in-depth check ensuring fallback questions never count as repo-grounded."""
    if question.pq_id in pool.fallback_pq_ids:
        return True
    if pool.grounding_modes_by_pq_id.get(question.pq_id) == "resume_only_fallback":
        return True
    if "grounding:resume_only_fallback" in question.targets:
        return True
    # Only CodeAnchor or CommitAnchor proves repository grounding on a question.
    if not any(isinstance(anc, (CodeAnchor, CommitAnchor)) for anc in question.anchors):
        return True
    return False


def _question_grounding_mode(
    question: PlannedQuestion,
    pool: QuestionPoolResult,
) -> QuestionGroundingMode:
    if is_question_resume_only_fallback(question, pool):
        return "resume_only_fallback"
    return "repo_grounded"


def _pool_question_lookup(pool: QuestionPoolResult) -> dict[str, PlannedQuestion]:
    mapping: dict[str, PlannedQuestion] = {}
    for pq in pool.questions:
        mapping[pq.pq_id] = pq
    for pq in pool.all_candidates:
        mapping.setdefault(pq.pq_id, pq)
    for pq in pool.standby_probes:
        mapping.setdefault(pq.pq_id, pq)
    return mapping


def _ordered_repo_candidates(pool: QuestionPoolResult) -> list[PlannedQuestion]:
    """Return unique candidate questions preferring budgeted ``pool.questions`` first."""
    seen: set[str] = set()
    ordered: list[PlannedQuestion] = []
    for pq in (*pool.questions, *pool.all_candidates):
        if pq.pq_id in seen:
            continue
        seen.add(pq.pq_id)
        if is_question_resume_only_fallback(pq, pool):
            continue
        ordered.append(pq)
    return ordered


def _ordered_fallback_candidates(pool: QuestionPoolResult) -> list[PlannedQuestion]:
    """Return unique zero-repo fallback questions ONLY when no repo-assessable cell exists."""
    if pool.coverage_matrix.assessable_cells():
        return []
    seen: set[str] = set()
    ordered: list[PlannedQuestion] = []
    for pq in (*pool.questions, *pool.all_candidates):
        if pq.pq_id in seen:
            continue
        seen.add(pq.pq_id)
        if pq.pq_id in pool.fallback_pq_ids or "grounding:resume_only_fallback" in pq.targets:
            ordered.append(pq)
    return ordered


def _area_has_ceiling(matrix: CoverageMatrix, project_id: str | None, area: AreaName) -> bool:
    for lvl in (1, 2, 3, 4):
        cell = matrix.get_cell(project_id, area, lvl)
        if cell is not None and (cell.ceiling_reached or cell.status == "ceiling"):
            return True
    return False


def _is_cell_selectable(
    cell: CoverageCell | None,
    matrix: CoverageMatrix,
) -> bool:
    """Return True iff *cell* is repo-assessable and neither covered, ceiling, nor exhausted."""
    if cell is None:
        return False
    if not cell.assessable or cell.grounding_mode != "repo_grounded":
        return False
    if cell.ceiling_reached or cell.status in ("covered", "ceiling", "exhausted", "ineligible"):
        return False
    if _area_has_ceiling(matrix, cell.project_id, cell.area):
        return False
    return True


def _is_question_eligible(
    pq: PlannedQuestion,
    *,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
    allow_higher_in_covered_cell: bool = False,
) -> bool:
    """Check whether *pq* can be selected given used IDs, grounding, and cell state."""
    if pq.pq_id in state.used_pq_ids or pq.status != "pending":
        return False
    if is_question_resume_only_fallback(pq, pool):
        return False
    cell = state.coverage_matrix.get_cell(pq.project_id, pq.area, pq.level)
    if cell is None or not cell.assessable or cell.grounding_mode != "repo_grounded":
        return False
    if cell.ceiling_reached or cell.status in ("ceiling", "exhausted", "ineligible"):
        return False
    if _area_has_ceiling(state.coverage_matrix, pq.project_id, pq.area):
        return False
    if cell.status == "covered" and not allow_higher_in_covered_cell:
        return False
    return True


def _has_remaining_repo_questions_for_area(
    project_id: str | None,
    area: AreaName,
    *,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
) -> bool:
    if _area_has_ceiling(state.coverage_matrix, project_id, area):
        return False
    return any(
        pq.project_id == project_id
        and pq.area == area
        and _is_question_eligible(pq, pool=pool, state=state)
        for pq in _ordered_repo_candidates(pool)
    )


def _has_unused_standby_probe_for_cell(
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
    project_id: str | None,
    area: AreaName,
    level: SkillLevel,
) -> bool:
    """Return True if an eligible unconsumed ``QT-9`` probe exists for a previously asked parent."""
    for probe in pool.standby_probes:
        if probe.pq_id in state.used_pq_ids or probe.status != "pending":
            continue
        if probe.project_id != project_id or probe.area != area or probe.level != level:
            continue
        if probe.followup_of is None or probe.followup_of in state.used_probe_parent_ids:
            continue
        if probe.followup_of not in state.used_pq_ids:
            continue
        if is_question_resume_only_fallback(probe, pool):
            continue
        return True
    return False


def _sync_exhausted_cells(
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
) -> None:
    """Mark assessable cells with 0 remaining primary or probe candidates as exhausted."""
    repo_candidates = _ordered_repo_candidates(pool)
    for cell in state.coverage_matrix.assessable_cells():
        if cell.ceiling_reached or cell.status in ("covered", "ceiling", "ineligible"):
            continue
        has_unused_primary = any(
            pq.project_id == cell.project_id
            and pq.area == cell.area
            and pq.level == cell.level
            and pq.pq_id not in state.used_pq_ids
            and pq.status == "pending"
            for pq in repo_candidates
        )
        has_unused_probe = _has_unused_standby_probe_for_cell(
            pool,
            state,
            cell.project_id,
            cell.area,
            cell.level,
        )
        if not has_unused_primary and not has_unused_probe and cell.attempt_count > 0:
            cell.status = "exhausted"


def reconcile_asked_question(
    state: AdaptiveSelectorState,
    pool: QuestionPoolResult,
    *,
    asked_question: str,
    outstanding: SelectedSuggestion | None,
) -> str | None:
    """Reconcile ``asked(question)`` against the outstanding suggestion (non-mutating on ``suggest``).

    If *asked_question* exactly matches ``outstanding.question.text``, records that ``pq_id``
    as used and increments ``attempt_count`` on the relevant cell (or ``fallback_attempt_count``
    for zero-repo fallbacks). If *asked_question* differs (interviewer modified or asked own
    question, deferred to T-4.3), clears ``outstanding_pq_id`` without counting the unasked
    suggestion as attempted.
    """
    state.outstanding_pq_id = None
    if outstanding is None or outstanding.question is None:
        return None
    pq = outstanding.question
    if asked_question != pq.text:
        return None

    if pq.pq_id not in state.used_pq_ids:
        state.used_pq_ids.append(pq.pq_id)
    if pq.followup_of and pq.followup_of not in state.used_probe_parent_ids:
        state.used_probe_parent_ids.append(pq.followup_of)
    if pool.template_ids_by_pq_id.get(pq.pq_id) == "QT-10" or any(
        isinstance(anc, AnswerAnchor) for anc in pq.anchors
    ):
        for anc in pq.anchors:
            if isinstance(anc, AnswerAnchor) and anc.turn not in state.clarified_turns:
                state.clarified_turns.append(anc.turn)

    if is_question_resume_only_fallback(pq, pool):
        state.fallback_attempt_count += 1
        return pq.pq_id

    cell = state.coverage_matrix.get_cell(pq.project_id, pq.area, pq.level)
    if cell is not None and cell.assessable and cell.grounding_mode == "repo_grounded":
        cell.attempt_count += 1
        if cell.status == "uncovered":
            cell.status = "probed"
    _sync_exhausted_cells(pool, state)
    return pq.pq_id


def apply_turn_evaluation(
    state: AdaptiveSelectorState,
    pool: QuestionPoolResult,
    outcome: TurnEvaluationContext,
) -> None:
    """Apply a validated completed-turn evaluation to ``AdaptiveSelectorState``.

    Only updates repository coverage when the turned question targets an assessable
    repository-grounded cell (never promotes resume-only fallback questions).
    """
    pq_map = _pool_question_lookup(pool)
    matched_pq = pq_map.get(outcome.matched_pq_id) if outcome.matched_pq_id else None

    if outcome.matched_pq_id and outcome.matched_pq_id not in state.used_pq_ids:
        state.used_pq_ids.append(outcome.matched_pq_id)

    if matched_pq is not None and matched_pq.followup_of:
        if matched_pq.followup_of not in state.used_probe_parent_ids:
            state.used_probe_parent_ids.append(matched_pq.followup_of)

    if matched_pq is not None and is_question_resume_only_fallback(matched_pq, pool):
        state.fallback_attempt_count += 1
        return

    cell = state.coverage_matrix.get_cell(outcome.project_id, outcome.area, outcome.level)
    if cell is None or not cell.assessable or cell.grounding_mode != "repo_grounded":
        return

    if cell.attempt_count == 0:
        cell.attempt_count = 1

    spec = outcome.evaluation.specificity
    if cell.status == "covered":
        # Once covered, subsequent probes must never demote or overwrite covered status.
        pass
    elif spec == "specific_correct":
        if not cell.ceiling_reached:
            cell.status = "covered"
    elif spec in ("vague", "generic", "specific_incorrect"):
        cell.failure_count += 1
        if cell.failure_count >= 2:
            cell.ceiling_reached = True
            cell.status = "ceiling"
        elif not cell.ceiling_reached:
            cell.status = "probed"
    elif spec == "no_answer":
        if not cell.ceiling_reached and cell.status == "uncovered":
            cell.status = "probed"

    _sync_exhausted_cells(pool, state)


def _select_qt9_probe(
    outcome: TurnEvaluationContext,
    *,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
    validation_context: ValidationContext | None,
) -> PlannedQuestion | None:
    """Select matching unconsumed ``QT-9`` probe at same ``(project, area, level)``."""
    cell = state.coverage_matrix.get_cell(outcome.project_id, outcome.area, outcome.level)
    if not _is_cell_selectable(cell, state.coverage_matrix):
        return None
    parent_id = outcome.matched_pq_id
    if parent_id is None or parent_id in state.used_probe_parent_ids:
        return None

    for probe in pool.standby_probes:
        if probe.pq_id in state.used_pq_ids:
            continue
        if probe.followup_of != parent_id:
            continue
        if (
            probe.project_id != outcome.project_id
            or probe.area != outcome.area
            or probe.level != outcome.level
        ):
            continue
        if is_question_resume_only_fallback(probe, pool):
            continue
        code_anchors = [a for a in probe.anchors if isinstance(a, CodeAnchor)]
        if not code_anchors:
            continue
        if validation_context is not None and not all(
            validate_anchor(anc, validation_context, in_brief=False).valid
            for anc in probe.anchors
        ):
            continue
        return probe
    return None


def _build_qt10_clarification(
    outcome: TurnEvaluationContext,
    *,
    state: AdaptiveSelectorState,
    current_turn: int,
    validation_context: ValidationContext | None,
) -> tuple[PlannedQuestion | None, str | None]:
    """Construct validated ``QT-10`` clarification when approved; currently gated off (D3)."""
    if not QT10_GATE_ENABLED:
        return None, "qt10_gated_pending_d3_approval"
    cell = state.coverage_matrix.get_cell(outcome.project_id, outcome.area, outcome.level)
    if (
        cell is None
        or not cell.assessable
        or cell.grounding_mode != "repo_grounded"
        or cell.ceiling_reached
        or cell.status in ("covered", "ceiling", "ineligible")
        or _area_has_ceiling(state.coverage_matrix, outcome.project_id, outcome.area)
    ):
        return None, "qt10_target_cell_not_selectable"
    if outcome.turn_index in state.clarified_turns:
        return None, "qt10_already_attempted_for_turn"

    ev = outcome.qt10_evidence
    if ev is None:
        return None, "qt10_missing_validated_answer_and_code_evidence"
    if (
        ev.project_id != outcome.project_id
        or ev.area != outcome.area
        or ev.level != outcome.level
    ):
        return None, "qt10_evidence_scope_mismatch"
    if ev.answer_anchor.turn > current_turn:
        return None, "qt10_answer_anchor_turn_out_of_bounds"

    if validation_context is not None:
        if not validate_anchor(ev.code_anchor, validation_context, in_brief=False).valid:
            return None, "qt10_invalid_code_anchor"
        if not validate_anchor(ev.answer_anchor, validation_context, in_brief=False).valid:
            return None, "qt10_invalid_answer_anchor"

    try:
        fact = make_expected_fact(
            pq_seed=f"{ev.project_id or 'global'}:QT-10:{outcome.turn_index}:{ev.component_id}",
            fact_tag="contradiction_reconcile",
            text=(
                f"Reconcile candidate assertion ({ev.assertion_kind}) with code evidence in "
                f"{ev.path} (lines {ev.code_anchor.start_line}-{ev.code_anchor.end_line})."
            ),
            anchors=[ev.code_anchor, ev.answer_anchor],
            required=True,
        )
        rendered = render_qt10(
            project_id=ev.project_id,
            area=ev.area,
            level=ev.level,
            component_id=ev.component_id,
            assertion_kind=ev.assertion_kind,
            path=ev.path,
            anchor_fact_kind=ev.anchor_fact_kind,
            anchors=[ev.code_anchor, ev.answer_anchor],
            expected_facts=[fact],
            followup_of=ev.followup_of or outcome.matched_pq_id,
            targets=ev.targets or ((ev.project_id,) if ev.project_id else ()),
        )
        return rendered.question, None
    except ValueError as exc:
        return None, f"qt10_validation_rejected:{type(exc).__name__}"


def _active_project_area_done_or_exhausted(
    project_id: str | None,
    area: AreaName,
    *,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
) -> bool:
    """True when active `(project, area)` reached ceiling, L4 covered, or no unused questions."""
    if _area_has_ceiling(state.coverage_matrix, project_id, area):
        return True
    l4 = state.coverage_matrix.get_cell(project_id, area, 4)
    if l4 is not None and l4.assessable and l4.status == "covered":
        return True
    return not _has_remaining_repo_questions_for_area(project_id, area, pool=pool, state=state)


def _should_ai_only_stop(
    *,
    mode: InterviewMode,
    turn: int,
    min_q: int | None,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
    last_outcome: TurnEvaluationContext | None,
    validation_context: ValidationContext | None,
) -> tuple[bool, str | None]:
    """Evaluate documented Condition B for ``ai_only`` early stop (``docs/05`` §8 L285)."""
    if mode != "ai_only" or min_q is None or turn < min_q:
        return False, None

    assessable = state.coverage_matrix.assessable_cells()
    if not assessable:
        return False, None

    # Do not early-stop while an immediate follow-up directive from the previous answer is open
    if last_outcome is not None:
        spec = last_outcome.evaluation.specificity
        if spec in ("vague", "generic") and _select_qt9_probe(
            last_outcome,
            pool=pool,
            state=state,
            validation_context=validation_context,
        ) is not None:
            return False, None
        if spec == "specific_incorrect":
            qt10, _ = _build_qt10_clarification(
                last_outcome,
                state=state,
                current_turn=turn,
                validation_context=validation_context,
            )
            if qt10 is not None:
                return False, None

    active_pairs = sorted(
        {(cell.project_id, cell.area) for cell in assessable},
        key=lambda pair: (
            state.coverage_matrix.project_order.index(pair[0])
            if pair[0] in state.coverage_matrix.project_order
            else 10**6,
            pair[1],
        ),
    )
    all_areas_done = all(
        _active_project_area_done_or_exhausted(pid, area, pool=pool, state=state)
        for pid, area in active_pairs
    )
    if not all_areas_done:
        return False, None

    has_remaining_ownership = any(
        pq.area == "ownership" and _is_question_eligible(pq, pool=pool, state=state)
        for pq in _ordered_repo_candidates(pool)
    )
    if not (state.ownership_verdict_decided or not has_remaining_ownership):
        return False, None

    return (
        True,
        f"AI-only interview complete at turn {turn} (>= H-08 threshold {min_q}): active coverage and ownership resolved or exhausted.",
    )


def _select_by_need_order(
    *,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
) -> PlannedQuestion | None:
    """Pick next unused repo-grounded question in exact ``docs/05`` §8 need order."""
    candidates = _ordered_repo_candidates(pool)
    if not candidates:
        return None

    project_order = list(state.coverage_matrix.project_order)
    top_project = project_order[0] if project_order else None
    asked_norms = {normalize(q) for q in state.memory.asked_questions if normalize(q)}
    overridden_set = set(state.overridden_pq_ids)

    def _pick(predicate, *, allow_overridden: bool = False) -> PlannedQuestion | None:
        # Prefer budgeted primary pool questions before overflow candidates in pool.all_candidates
        primary_ids = {q.pq_id for q in pool.questions}
        for pq in candidates:
            if (
                pq.pq_id in primary_ids
                and predicate(pq)
                and _is_question_eligible(pq, pool=pool, state=state)
                and normalize(pq.text) not in asked_norms
                and (allow_overridden or pq.pq_id not in overridden_set)
            ):
                return pq
        for pq in candidates:
            if (
                pq.pq_id not in primary_ids
                and predicate(pq)
                and _is_question_eligible(pq, pool=pool, state=state)
                and normalize(pq.text) not in asked_norms
                and (allow_overridden or pq.pq_id not in overridden_set)
            ):
                return pq
        return None

    # 1. Understanding L1-L2 on top-relevance project
    if top_project is not None:
        for lvl in (1, 2):
            hit = _pick(lambda q, p=top_project, l=lvl: q.project_id == p and q.area == "understanding" and q.level == l)
            if hit is not None:
                return hit

    # 2. Ownership process/history probes across projects (L1 QT-5/QT-6, then L2 QT-7)
    for lvl in (1, 2):
        for proj_id in project_order:
            for tid in (("QT-5", "QT-6") if lvl == 1 else ("QT-7",)):
                hit = _pick(
                    lambda q, p=proj_id, l=lvl, t=tid: (
                        q.project_id == p
                        and q.area == "ownership"
                        and q.level == l
                        and pool.template_ids_by_pq_id.get(q.pq_id) == t
                    )
                )
                if hit is not None:
                    return hit

    # 3. design_reasoning L3 across projects (top-relevance first)
    for proj_id in project_order:
        hit = _pick(lambda q, p=proj_id: q.project_id == p and q.area == "design_reasoning" and q.level == 3)
        if hit is not None:
            return hit

    # 4. job_fit uncovered concrete requirements across projects (top-relevance first)
    covered_reqs: set[str] = set()
    pq_map = _pool_question_lookup(pool)
    for used_id in state.used_pq_ids:
        used_pq = pq_map.get(used_id)
        if used_pq is not None and used_pq.area == "job_fit":
            covered_reqs.update(used_pq.targets)

    for proj_id in project_order:
        hit = _pick(
            lambda q, p=proj_id: (
                q.project_id == p
                and q.area == "job_fit"
                and any(t.startswith("req_") and t not in covered_reqs for t in q.targets)
            )
        )
        if hit is not None:
            return hit
    for proj_id in project_order:
        hit = _pick(lambda q, p=proj_id: q.project_id == p and q.area == "job_fit")
        if hit is not None:
            return hit

    # 5. design_reasoning L4 adaptation across projects (top-relevance first)
    for proj_id in project_order:
        hit = _pick(lambda q, p=proj_id: q.project_id == p and q.area == "design_reasoning" and q.level == 4)
        if hit is not None:
            return hit

    # 6. Secondary projects' understanding (L1-L2) & any remaining eligible repo-grounded cells
    for proj_id in project_order[1:]:
        for lvl in (1, 2):
            hit = _pick(lambda q, p=proj_id, l=lvl: q.project_id == p and q.area == "understanding" and q.level == l)
            if hit is not None:
                return hit

    for proj_id in project_order:
        hit = _pick(lambda q, p=proj_id: q.project_id == p)
        if hit is not None:
            return hit

    fallback_pick = _pick(lambda _q: True)
    if fallback_pick is not None:
        return fallback_pick
    return _pick(lambda _q: True, allow_overridden=True)


def select_next_question(
    *,
    pool: QuestionPoolResult,
    state: AdaptiveSelectorState,
    mode: InterviewMode,
    turn: int,
    last_outcome: TurnEvaluationContext | None = None,
    validation_context: ValidationContext | None = None,
    registry: HeuristicRegistry | None = None,
    min_q_override: int | None = None,
) -> SelectedSuggestion:
    """Deterministically select the next ``PlannedQuestion`` or stop decision.

    Pure selector step: does NOT mutate ``turn`` or increment cell attempts/failures.
    """
    _sync_exhausted_cells(pool, state)

    # Condition A: Hard cap at MAX_INTERVIEW_TURNS (10)
    if turn >= MAX_INTERVIEW_TURNS:
        return SelectedSuggestion(
            question=None,
            reason=f"Maximum {MAX_INTERVIEW_TURNS}-question interview limit reached.",
            directive="hard_cap_stop",
            template_id=None,
            is_repo_grounded=False,
            grounding_mode=None,
        )

    effective_min_q = resolve_min_q(registry, min_q_override=min_q_override)

    # Condition B: ai_only minimum-question early stop
    should_stop, stop_reason = _should_ai_only_stop(
        mode=mode,
        turn=turn,
        min_q=effective_min_q,
        pool=pool,
        state=state,
        last_outcome=last_outcome,
        validation_context=validation_context,
    )
    if should_stop and stop_reason is not None:
        return SelectedSuggestion(
            question=None,
            reason=stop_reason,
            directive="ai_only_stop",
            template_id=None,
            is_repo_grounded=False,
            grounding_mode=None,
        )

    qt10_fallback_note: str | None = None

    # Outcome-driven adaptation from the latest recorded evaluation
    if last_outcome is not None:
        spec = last_outcome.evaluation.specificity
        if spec == "specific_correct" and last_outcome.level < 4:
            next_level: SkillLevel = last_outcome.level + 1  # type: ignore[assignment]
            target_cell = state.coverage_matrix.get_cell(
                last_outcome.project_id,
                last_outcome.area,
                next_level,
            )
            if _is_cell_selectable(target_cell, state.coverage_matrix):
                repo_candidates = _ordered_repo_candidates(pool)
                asked_norms = {normalize(q) for q in state.memory.asked_questions if normalize(q)}
                overridden_set = set(state.overridden_pq_ids)
                for pq in repo_candidates:
                    if (
                        pq.project_id == last_outcome.project_id
                        and pq.area == last_outcome.area
                        and pq.level == next_level
                        and _is_question_eligible(pq, pool=pool, state=state)
                        and pq.pq_id not in overridden_set
                        and normalize(pq.text) not in asked_norms
                    ):
                        tid = pool.template_ids_by_pq_id.get(pq.pq_id)
                        return SelectedSuggestion(
                            question=pq,
                            reason=ensure_single_line(
                                f"Advancing {pq.area} from level {last_outcome.level} to level {next_level} after specific_correct answer."
                            ),
                            directive="advance_level",
                            template_id=tid,
                            is_repo_grounded=True,
                            grounding_mode="repo_grounded",
                        )

        elif spec in ("vague", "generic"):
            probe = _select_qt9_probe(
                last_outcome,
                pool=pool,
                state=state,
                validation_context=validation_context,
            )
            if probe is not None:
                return SelectedSuggestion(
                    question=probe,
                    reason=ensure_single_line(probe.reason),
                    directive="qt9_probe",
                    template_id="QT-9",
                    is_repo_grounded=True,
                    grounding_mode="repo_grounded",
                )

        elif spec == "specific_incorrect":
            qt10_q, qt10_note = _build_qt10_clarification(
                last_outcome,
                state=state,
                current_turn=turn,
                validation_context=validation_context,
            )
            if qt10_q is not None:
                return SelectedSuggestion(
                    question=qt10_q,
                    reason=ensure_single_line(qt10_q.reason),
                    directive="qt10_clarification",
                    template_id="QT-10",
                    is_repo_grounded=True,
                    grounding_mode="repo_grounded",
                )
            qt10_fallback_note = qt10_note

    # Need-priority selection over repository-grounded assessable cells
    need_q = _select_by_need_order(pool=pool, state=state)
    if need_q is not None:
        tid = pool.template_ids_by_pq_id.get(need_q.pq_id)
        return SelectedSuggestion(
            question=need_q,
            reason=ensure_single_line(need_q.reason),
            directive="need_order",
            template_id=tid,
            is_repo_grounded=True,
            grounding_mode="repo_grounded",
            fallback_reason=qt10_fallback_note,
        )

    # Zero-repository resume-only fallback (permitted strictly when zero assessable repo cells exist)
    if pool.zero_repo_fallback_used and not state.coverage_matrix.assessable_cells():
        for fb_q in _ordered_fallback_candidates(pool):
            if fb_q.pq_id not in state.used_pq_ids and fb_q.status == "pending":
                return SelectedSuggestion(
                    question=fb_q,
                    reason=ensure_single_line(fb_q.reason),
                    directive="zero_repo_fallback",
                    template_id=pool.template_ids_by_pq_id.get(fb_q.pq_id, "QT-7"),
                    is_repo_grounded=False,
                    grounding_mode="resume_only_fallback",
                    fallback_reason=qt10_fallback_note or "zero_matched_repositories_resume_fallback",
                )

    return SelectedSuggestion(
        question=None,
        reason="No further eligible planned questions remain in the pool.",
        directive="pool_exhausted",
        template_id=None,
        is_repo_grounded=False,
        grounding_mode=None,
        fallback_reason=qt10_fallback_note,
    )


def render_suggestion_payload(
    selection: SelectedSuggestion,
    *,
    project_names_by_id: Mapping[str, str] | None = None,
    validation_context: ValidationContext | None = None,
) -> dict[str, Any]:
    """Convert ``SelectedSuggestion`` to a strictly validated external ``Suggestion`` dict."""
    reason_line = sanitize_single_line(selection.reason)
    if selection.question is None:
        return validate_suggestion_payload(
            {
                "question": None,
                "reason": reason_line,
            }
        )

    pq = selection.question
    question_line = ensure_single_line(sanitize_single_line(pq.text))

    valid_anchors: list[EvidenceAnchor] = []
    for anc in pq.anchors:
        if validation_context is None or validate_anchor(anc, validation_context, in_brief=False).valid:
            valid_anchors.append(anc)

    project_name: str | None = None
    if pq.project_id is not None:
        raw_name = (project_names_by_id or {}).get(pq.project_id)
        if raw_name is not None and raw_name.strip():
            project_name = sanitize_single_line(raw_name)

    payload: dict[str, Any] = {
        "question": question_line,
        "reason": reason_line,
        "area": pq.area,
    }
    if project_name is not None:
        payload["project"] = project_name
    if valid_anchors:
        payload["evidence"] = [map_anchor_to_external(anc) for anc in valid_anchors]

    return validate_suggestion_payload(payload)


def _topic_key(project_id: str | None, area: AreaName | None) -> str | None:
    if area is None:
        return None
    return f"{project_id or 'global'}:{area}"


def _topic_cell_key(project_id: str | None, area: AreaName | None, level: SkillLevel | None) -> str | None:
    if area is None or level is None:
        return None
    return f"{project_id or 'global'}:{area}:{level}"


def resolve_lineage(
    memory: InterviewMemory,
    *,
    pq_id: str,
    parent_pq_id: str | None = None,
) -> tuple[str | None, str, int]:
    """Resolve explicit ``(parent_pq_id, root_pq_id, depth)`` without topic/text inference."""
    if pq_id in memory.lineage_by_pq_id and pq_id in memory.depth_by_pq_id:
        existing_parent, existing_root = memory.lineage_by_pq_id[pq_id]
        return existing_parent, existing_root, memory.depth_by_pq_id[pq_id]
    if parent_pq_id is not None and parent_pq_id in memory.lineage_by_pq_id:
        _, root_id = memory.lineage_by_pq_id[parent_pq_id]
        depth = memory.depth_by_pq_id.get(parent_pq_id, 0) + 1
        return parent_pq_id, root_id, depth
    if parent_pq_id is not None:
        return parent_pq_id, parent_pq_id, 1
    return None, pq_id, 0


def record_asked_in_memory(
    state: AdaptiveSelectorState,
    *,
    pq_id: str,
    asked_question: str,
    parent_pq_id: str | None = None,
    area: AreaName | None = None,
    level: SkillLevel | None = None,
    project_id: str | None = None,
    expected_fact_ids: Sequence[str] = (),
) -> None:
    """Atomically record an asked question and its explicit lineage in ``state.memory``."""
    clean_q = sanitize_single_line(asked_question)
    norm_q = normalize(clean_q)
    next_mem = state.memory.model_copy(deep=True)

    resolved_parent, root_pq_id, depth = resolve_lineage(
        next_mem,
        pq_id=pq_id,
        parent_pq_id=parent_pq_id,
    )
    next_mem.lineage_by_pq_id[pq_id] = (resolved_parent, root_pq_id)
    next_mem.depth_by_pq_id[pq_id] = depth

    if pq_id not in next_mem.asked_question_ids:
        next_mem.asked_question_ids.append(pq_id)
    if norm_q and norm_q not in next_mem.asked_questions:
        next_mem.asked_questions.append(norm_q)

    next_mem.current_question_id = pq_id
    next_mem.followup_root_pq_id = root_pq_id
    next_mem.followup_depth = depth
    next_mem.difficulty_level = level
    next_mem.current_expected_fact_ids = [str(fid) for fid in expected_fact_ids if str(fid).strip()]

    t_key = _topic_key(project_id, area)
    if t_key is not None:
        next_mem.current_topic = t_key
        next_mem.topic_attempt_counts[t_key] = next_mem.topic_attempt_counts.get(t_key, 0) + 1

    validated = InterviewMemory.model_validate(next_mem.model_dump(mode="python"))
    state.memory = validated


def decide_next_adaptive_action(
    *,
    state: AdaptiveSelectorState,
    turn: int,
    evaluation: Evaluation | None,
    expected_facts: Sequence[ExpectedFact],
    project_id: str | None,
    area: AreaName | None,
    level: SkillLevel | None,
    checklist_available: bool,
    fallback_used: bool,
    evaluation_provenance: str,
    qt10_evidence: QT10ClarificationEvidence | None = None,
    max_followup_depth: int = DEFAULT_MAX_FOLLOWUP_DEPTH,
    has_eligible_next_topic: bool = True,
) -> AdaptiveDecision:
    """Pure, deterministic adaptive decision engine over validated MT-08 enums."""
    if turn >= MAX_INTERVIEW_TURNS:
        return AdaptiveDecision(
            action="ABSTAIN_OR_SKIP",
            reason=f"Maximum {MAX_INTERVIEW_TURNS}-question interview limit reached.",
        )

    if (
        not checklist_available
        or fallback_used
        or evaluation is None
        or evaluation_provenance != "runtime_declared"
    ):
        return AdaptiveDecision(
            action="ABSTAIN_OR_SKIP" if not has_eligible_next_topic else "MOVE_TO_NEXT_TOPIC",
            reason="Insufficient validated evidence or fallback evaluation; advancing without penalty.",
        )

    by_id: dict[str, FactResult] = {fr.fact_id: fr for fr in evaluation.fact_results}
    required_facts = [f for f in expected_facts if f.required]
    unresolved_required = tuple(
        f.fact_id
        for f in required_facts
        if f.fact_id not in by_id or by_id[f.fact_id].status in ("partial", "absent", "contradicted")
    )
    all_required_covered = bool(required_facts) and all(
        f.fact_id in by_id and by_id[f.fact_id].status == "covered"
        for f in required_facts
    )
    has_contradicted_fact = any(fr.status == "contradicted" for fr in evaluation.fact_results)

    spec = evaluation.specificity
    if spec == "no_answer":
        return AdaptiveDecision(
            action="MOVE_TO_NEXT_TOPIC" if has_eligible_next_topic else "ABSTAIN_OR_SKIP",
            reason="Candidate provided no answer; moving to next topic without follow-up loop.",
            unresolved_required_fact_ids=unresolved_required,
            all_required_covered=all_required_covered,
        )

    if spec == "specific_correct" and all_required_covered:
        if project_id is not None and area is not None and level is not None and level < 4:
            next_lvl: SkillLevel = level + 1  # type: ignore[assignment]
            next_cell = state.coverage_matrix.get_cell(project_id, area, next_lvl)
            if _is_cell_selectable(next_cell, state.coverage_matrix):
                return AdaptiveDecision(
                    action="ADVANCE_DIFFICULTY",
                    reason=f"All required facts covered; advancing {area} to level {next_lvl}.",
                    target_level=next_lvl,
                    unresolved_required_fact_ids=(),
                    all_required_covered=True,
                )
        return AdaptiveDecision(
            action="MOVE_TO_NEXT_TOPIC" if has_eligible_next_topic else "ABSTAIN_OR_SKIP",
            reason="All required facts covered at current ceiling/max level; moving to next topic.",
            unresolved_required_fact_ids=(),
            all_required_covered=True,
        )

    if spec == "specific_incorrect" or has_contradicted_fact:
        if QT10_GATE_ENABLED and qt10_evidence is not None:
            return AdaptiveDecision(
                action="REQUEST_CLARIFICATION",
                reason="Validated contradiction evidence available for QT-10 clarification.",
                unresolved_required_fact_ids=unresolved_required,
                all_required_covered=all_required_covered,
            )

    current_cell = (
        state.coverage_matrix.get_cell(project_id, area, level)
        if (project_id is not None and area is not None and level is not None)
        else None
    )
    cell_blocked = (
        current_cell is not None
        and (
            current_cell.ceiling_reached
            or current_cell.status in ("ceiling", "ineligible")
            or _area_has_ceiling(state.coverage_matrix, project_id, area)  # type: ignore[arg-type]
        )
    )

    if (
        not cell_blocked
        and state.memory.followup_depth < max_followup_depth
        and unresolved_required
        and spec in ("vague", "generic", "specific_correct", "specific_incorrect")
    ):
        return AdaptiveDecision(
            action="TARGETED_FOLLOWUP",
            reason="Required expected facts remain unresolved within follow-up depth budget.",
            unresolved_required_fact_ids=unresolved_required,
            all_required_covered=all_required_covered,
        )

    return AdaptiveDecision(
        action="MOVE_TO_NEXT_TOPIC" if has_eligible_next_topic else "ABSTAIN_OR_SKIP",
        reason="Follow-up depth exhausted or cell ineligible; moving to next topic.",
        unresolved_required_fact_ids=unresolved_required,
        all_required_covered=all_required_covered,
    )


def update_memory_after_turn(
    state: AdaptiveSelectorState,
    *,
    turn_index: int,
    pq_id: str,
    asked_question: str,
    candidate_answer: str,
    evaluation: Evaluation | None,
    expected_facts: Sequence[ExpectedFact],
    decision: AdaptiveDecision,
    project_id: str | None,
    area: AreaName | None,
    level: SkillLevel | None,
    parent_pq_id: str | None = None,
) -> bool:
    """Atomically construct, validate, and commit a new ``InterviewMemory`` for *turn_index*.

    Idempotent: returns ``False`` if *turn_index* was already committed.
    """
    if turn_index in state.memory.committed_turns:
        return False

    next_mem = state.memory.model_copy(deep=True)
    resolved_parent, root_pq_id, depth = resolve_lineage(
        next_mem,
        pq_id=pq_id,
        parent_pq_id=parent_pq_id,
    )
    next_mem.lineage_by_pq_id[pq_id] = (resolved_parent, root_pq_id)
    next_mem.depth_by_pq_id[pq_id] = depth

    clean_q = sanitize_single_line(asked_question)
    norm_q = normalize(clean_q)
    if pq_id not in next_mem.asked_question_ids:
        next_mem.asked_question_ids.append(pq_id)
    if norm_q and norm_q not in next_mem.asked_questions:
        next_mem.asked_questions.append(norm_q)

    covered_ids: list[str] = []
    unresolved_ids: list[str] = []
    prior_covered = {
        fid
        for summary in next_mem.turn_history
        if summary.root_pq_id == root_pq_id
        for fid in summary.covered_fact_ids
    }
    if evaluation is not None:
        by_id = {fr.fact_id: fr for fr in evaluation.fact_results}
        for fact in expected_facts:
            res = by_id.get(fact.fact_id)
            if res is None:
                if fact.required and fact.fact_id not in prior_covered:
                    unresolved_ids.append(fact.fact_id)
                continue
            if res.status == "covered":
                covered_ids.append(fact.fact_id)
            elif res.status == "contradicted":
                if fact.fact_id in prior_covered:
                    next_mem.consistency_flags.append(
                        ConsistencyIndicator(
                            turn_index=turn_index,
                            root_pq_id=root_pq_id,
                            fact_id=fact.fact_id,
                            kind="fact_contradiction",
                            detail=sanitize_single_line(
                                f"Turn {turn_index} conflicted with previously covered fact {fact.fact_id}."
                            ),
                        )
                    )
                elif fact.required:
                    unresolved_ids.append(fact.fact_id)
            elif fact.required and fact.fact_id not in prior_covered:
                unresolved_ids.append(fact.fact_id)

        if evaluation.specificity == "specific_incorrect" and prior_covered:
            next_mem.consistency_flags.append(
                ConsistencyIndicator(
                    turn_index=turn_index,
                    root_pq_id=root_pq_id,
                    fact_id=None,
                    kind="assertion_conflict",
                    detail=sanitize_single_line(
                        f"Turn {turn_index} graded specific_incorrect on {root_pq_id} after prior coverage."
                    ),
                )
            )

    prev_unresolved = list(next_mem.unresolved_facts.get(root_pq_id, ()))
    all_covered_now = prior_covered | set(covered_ids)
    merged_unresolved = [
        fid
        for fid in dict.fromkeys([*prev_unresolved, *unresolved_ids])
        if fid not in all_covered_now
    ]
    next_mem.unresolved_facts[root_pq_id] = merged_unresolved

    if decision.all_required_covered:
        cell_key = _topic_cell_key(project_id, area, level)
        if cell_key is not None and cell_key not in next_mem.covered_topics:
            next_mem.covered_topics.append(cell_key)

    excerpt = sanitize_single_line(candidate_answer)[:MAX_CONTEXT_ANSWER_EXCERPT_CHARS]
    next_mem.turn_history.append(
        CompactTurnSummary(
            turn_index=turn_index,
            pq_id=pq_id,
            parent_pq_id=resolved_parent,
            root_pq_id=root_pq_id,
            asked_question=clean_q,
            answer_excerpt=excerpt,
            area=area,
            level=level,
            specificity=evaluation.specificity if evaluation is not None else "no_answer",
            covered_fact_ids=covered_ids,
            unresolved_fact_ids=unresolved_ids,
            action_taken=decision.action,
        )
    )
    next_mem.last_action = decision.action
    next_mem.followup_root_pq_id = root_pq_id
    next_mem.followup_depth = depth
    next_mem.committed_turns.append(turn_index)

    validated = InterviewMemory.model_validate(next_mem.model_dump(mode="python"))
    state.memory = validated
    return True


def recover_memory_after_failed_evaluation(
    state: AdaptiveSelectorState,
    *,
    turn_index: int,
    pq_id: str,
    asked_question: str,
    project_id: str | None,
    area: AreaName | None,
    level: SkillLevel | None,
    parent_pq_id: str | None = None,
) -> bool:
    """Idempotently record turn metadata on failed/mock evaluation without mutating fact/topic scores."""
    if turn_index in state.memory.committed_turns:
        return False

    next_mem = state.memory.model_copy(deep=True)
    resolved_parent, root_pq_id, depth = resolve_lineage(
        next_mem,
        pq_id=pq_id,
        parent_pq_id=parent_pq_id,
    )
    next_mem.lineage_by_pq_id[pq_id] = (resolved_parent, root_pq_id)
    next_mem.depth_by_pq_id[pq_id] = depth

    clean_q = sanitize_single_line(asked_question)
    norm_q = normalize(clean_q)
    if pq_id not in next_mem.asked_question_ids:
        next_mem.asked_question_ids.append(pq_id)
    if norm_q and norm_q not in next_mem.asked_questions:
        next_mem.asked_questions.append(norm_q)

    next_mem.turn_history.append(
        CompactTurnSummary(
            turn_index=turn_index,
            pq_id=pq_id,
            parent_pq_id=resolved_parent,
            root_pq_id=root_pq_id,
            asked_question=clean_q,
            answer_excerpt="",
            area=area,
            level=level,
            specificity="fallback_unverified",
            covered_fact_ids=[],
            unresolved_fact_ids=[],
            action_taken="ABSTAIN_OR_SKIP",
        )
    )
    next_mem.last_action = "ABSTAIN_OR_SKIP"
    next_mem.followup_root_pq_id = root_pq_id
    next_mem.followup_depth = depth
    next_mem.committed_turns.append(turn_index)

    validated = InterviewMemory.model_validate(next_mem.model_dump(mode="python"))
    state.memory = validated
    return True


def build_bounded_followup_context(
    memory: InterviewMemory,
    *,
    root_pq_id: str,
    original_question: str,
    max_turns: int = 2,
    max_total_chars: int = MAX_CONTEXT_TOTAL_CHARS,
) -> BoundedFollowupContext:
    """Build a compact bounded context for MT-10 / MT-08 from ``InterviewMemory``."""
    root_turns = [t for t in memory.turn_history if t.root_pq_id == root_pq_id]
    recent = root_turns[-max(1, max_turns) :]
    covered_ids = tuple(
        dict.fromkeys(fid for t in root_turns for fid in t.covered_fact_ids)
    )
    unresolved_ids = tuple(memory.unresolved_facts.get(root_pq_id, ()))[:3]

    clean_orig = sanitize_single_line(original_question)[:400]
    parts: list[str] = []
    remaining = max(200, max_total_chars - len(clean_orig))
    for item in recent:
        line = (
            f"T{item.turn_index} [{item.specificity}]: "
            f"Q={item.asked_question[:160]} | A={item.answer_excerpt[:MAX_CONTEXT_ANSWER_EXCERPT_CHARS]}"
        )
        if len(line) + 2 > remaining:
            break
        parts.append(line)
        remaining -= len(line) + 1
    summary_text = "\n".join(parts)
    total_chars = len(clean_orig) + len(summary_text)
    return BoundedFollowupContext(
        original_question=clean_orig,
        recent_turn_summary=summary_text,
        covered_fact_ids=covered_ids,
        unresolved_fact_ids=unresolved_ids,
        total_chars=total_chars,
    )


__all__ = [
    "AdaptiveAction",
    "AdaptiveDecision",
    "AdaptiveSelectorState",
    "BoundedFollowupContext",
    "CompactTurnSummary",
    "ConsistencyIndicator",
    "DEFAULT_MAX_FOLLOWUP_DEPTH",
    "InterviewMemory",
    "QT10ClarificationEvidence",
    "SelectedSuggestion",
    "SelectionDirective",
    "TurnEvaluationContext",
    "apply_turn_evaluation",
    "build_bounded_followup_context",
    "decide_next_adaptive_action",
    "is_question_resume_only_fallback",
    "reconcile_asked_question",
    "record_asked_in_memory",
    "recover_memory_after_failed_evaluation",
    "render_suggestion_payload",
    "resolve_lineage",
    "resolve_min_q",
    "select_next_question",
    "update_memory_after_turn",
]
