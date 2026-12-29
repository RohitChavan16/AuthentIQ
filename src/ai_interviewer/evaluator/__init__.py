"""Asked-question classification, ad-hoc checklist extraction, and answer evaluation (T-4.3)."""

from __future__ import annotations

from ai_interviewer.evaluator.asked_handler import (
    DEFAULT_ASKED_MT06_TIMEOUT_SECONDS,
    DEFAULT_RECORD_MT07_TIMEOUT_SECONDS,
    PROVISIONAL_H02_SIMILARITY_CUTOFF,
    AskedHandlingOutcome,
    AskedSource,
    AskedTurnRecord,
    ChecklistMode,
    ClassificationScope,
    PendingChecklistSpec,
    compute_h02_token_similarity,
    detect_p21_personal_or_off_topic,
    ensure_record_checklist,
    handle_asked_question,
    resolve_adhoc_checklist,
    resolve_h02_threshold,
)
from ai_interviewer.evaluator.feedback_renderer import render_feedback
from ai_interviewer.evaluator.followup_validator import (
    FollowupValidationResult,
    validate_mt10_output,
)
from ai_interviewer.evaluator.grader import (
    AnswerEvidenceSpan,
    AssertionExtractionResult,
    AssertionVerification,
    GradingResult,
    answer_evidence_quote,
    detect_answer_manipulation,
    extract_assertions,
    extract_clean_answer_evidence_span,
    grade_answer,
    has_valid_repository_anchor,
    verify_assertions,
)

__all__ = [
    "DEFAULT_ASKED_MT06_TIMEOUT_SECONDS",
    "DEFAULT_RECORD_MT07_TIMEOUT_SECONDS",
    "PROVISIONAL_H02_SIMILARITY_CUTOFF",
    "AnswerEvidenceSpan",
    "AskedHandlingOutcome",
    "AskedSource",
    "AskedTurnRecord",
    "AssertionExtractionResult",
    "AssertionVerification",
    "ChecklistMode",
    "ClassificationScope",
    "FollowupValidationResult",
    "PendingChecklistSpec",
    "GradingResult",
    "answer_evidence_quote",
    "compute_h02_token_similarity",
    "detect_p21_personal_or_off_topic",
    "ensure_record_checklist",
    "detect_answer_manipulation",
    "extract_assertions",
    "extract_clean_answer_evidence_span",
    "grade_answer",
    "has_valid_repository_anchor",
    "handle_asked_question",
    "resolve_adhoc_checklist",
    "resolve_h02_threshold",
    "render_feedback",
    "validate_mt10_output",
    "verify_assertions",
]
