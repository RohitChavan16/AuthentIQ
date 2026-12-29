"""Deterministic validation and PlannedQuestion construction for MT-10 follow-ups."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ai_interviewer.evaluator.asked_handler import compute_h02_token_similarity
from ai_interviewer.llm_gateway.tasks import MT10Output
from ai_interviewer.models import (
    AreaName,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    ExpectedFact,
    PlannedQuestion,
    SkillLevel,
)
from ai_interviewer.planner.templates import ensure_single_line, has_injection_risk
from ai_interviewer.state_evidence.validators import normalize
from ai_interviewer.utils.hashing import content_hash_id

MIN_FOLLOWUP_CHARS = 12
MAX_FOLLOWUP_CHARS = 220
DUPLICATE_SIMILARITY_THRESHOLD = 0.85
ECHO_NGRAM_SIZE = 6

_PATH_OR_EXT_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|"
    r"\b[A-Za-z0-9_.-]+\.(?:py|js|ts|tsx|jsx|java|go|rs|c|cc|cpp|h|hpp|rb|php|sh|sql|yaml|yml|json|toml)\b",
    re.IGNORECASE,
)
_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_TECH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./+#-]{3,}")
_STOPWORDS = frozenset(
    {
        "about",
        "and",
        "are",
        "behavior",
        "can",
        "class",
        "code",
        "component",
        "could",
        "data",
        "details",
        "does",
        "error",
        "explain",
        "file",
        "for",
        "from",
        "function",
        "handle",
        "how",
        "implementation",
        "input",
        "into",
        "logic",
        "method",
        "module",
        "more",
        "output",
        "process",
        "project",
        "repo",
        "repository",
        "request",
        "response",
        "server",
        "service",
        "state",
        "system",
        "that",
        "the",
        "this",
        "value",
        "walk",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)
_IDENT_OR_COMPOUND_RE = re.compile(r"\b(?:[A-Za-z]+_[A-Za-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b")


@dataclass(frozen=True)
class FollowupValidationResult:
    """Result of validating an MT-10 follow-up output."""

    valid: bool
    question: PlannedQuestion | None = None
    rejection_reason: str | None = None


def _meaningful_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TECH_TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS
    }


def _shares_candidate_echo(question_norm: str, candidate_answer: str) -> bool:
    ans_tokens = normalize(candidate_answer).split()
    q_tokens = question_norm.split()
    if len(ans_tokens) < ECHO_NGRAM_SIZE or len(q_tokens) < ECHO_NGRAM_SIZE:
        return False
    ans_ngrams = {
        tuple(ans_tokens[i : i + ECHO_NGRAM_SIZE])
        for i in range(len(ans_tokens) - ECHO_NGRAM_SIZE + 1)
    }
    for i in range(len(q_tokens) - ECHO_NGRAM_SIZE + 1):
        if tuple(q_tokens[i : i + ECHO_NGRAM_SIZE]) in ans_ngrams:
            return True
    return False


def validate_mt10_output(
    output: MT10Output,
    *,
    parent_pq_id: str,
    parent_question_text: str,
    parent_expected_facts: Sequence[ExpectedFact],
    unresolved_fact_ids: Sequence[str],
    asked_questions: Sequence[str],
    candidate_answer: str,
    project_id: str | None,
    area: AreaName,
    level: SkillLevel,
    parent_targets: Sequence[str] = (),
) -> FollowupValidationResult:
    """Validate MT-10 output and build a ``PlannedQuestion`` with exact targeted facts.

    Note: ``output.rationale`` is treated strictly as untrusted diagnostic output
    and is never persisted into ``PlannedQuestion``, ``ExpectedFact``, or memory.
    """
    _ = output.rationale  # explicitly ignored beyond schema validation

    try:
        clean_q = ensure_single_line(output.followup_question, field_name="followup_question")
    except (TypeError, ValueError):
        return FollowupValidationResult(False, None, "invalid_single_line")

    if len(clean_q) < MIN_FOLLOWUP_CHARS or len(clean_q) > MAX_FOLLOWUP_CHARS:
        return FollowupValidationResult(False, None, "followup_length_out_of_bounds")
    if has_injection_risk(clean_q):
        return FollowupValidationResult(False, None, "prompt_injection_risk")

    norm_q = normalize(clean_q)
    if not norm_q:
        return FollowupValidationResult(False, None, "empty_normalized_question")

    if norm_q == normalize(parent_question_text):
        return FollowupValidationResult(False, None, "duplicate_of_parent_question")

    for prev in asked_questions:
        if norm_q == normalize(prev):
            return FollowupValidationResult(False, None, "duplicate_of_asked_question")
        if compute_h02_token_similarity(clean_q, prev) >= DUPLICATE_SIMILARITY_THRESHOLD:
            return FollowupValidationResult(False, None, "near_duplicate_of_asked_question")

    if _shares_candidate_echo(norm_q, candidate_answer):
        return FollowupValidationResult(False, None, "candidate_answer_echo")

    unresolved_set = set(unresolved_fact_ids)
    if not output.target_expected_fact_ids:
        return FollowupValidationResult(False, None, "empty_target_fact_ids")
    for fid in output.target_expected_fact_ids:
        if fid not in unresolved_set:
            return FollowupValidationResult(False, None, f"invalid_or_covered_fact_id:{fid}")

    facts_by_id = {fact.fact_id: fact for fact in parent_expected_facts}
    selected_facts: list[ExpectedFact] = []
    seen_fids: set[str] = set()
    for fid in output.target_expected_fact_ids:
        if fid in seen_fids:
            continue
        fact = facts_by_id.get(fid)
        if fact is None:
            return FollowupValidationResult(False, None, f"missing_parent_fact:{fid}")
        seen_fids.add(fid)
        selected_facts.append(fact.model_copy(deep=True))

    # Unsupported premise check: paths/hashes in question must appear in parent anchors/text.
    allowed_premise_text = " ".join(
        [
            parent_question_text,
            *(f.text for f in selected_facts),
            *(
                anc.path
                for f in selected_facts
                for anc in f.anchors
                if isinstance(anc, CodeAnchor)
            ),
            *(
                anc.commit
                for f in selected_facts
                for anc in f.anchors
                if isinstance(anc, CommitAnchor)
            ),
        ]
    ).lower()
    for path_match in _PATH_OR_EXT_RE.findall(clean_q):
        if path_match.lower() not in allowed_premise_text:
            return FollowupValidationResult(
                False, None, f"unsupported_path_premise:{path_match}"
            )
    for hash_match in _HASH_RE.findall(clean_q.lower()):
        if hash_match not in allowed_premise_text:
            return FollowupValidationResult(
                False, None, f"unsupported_commit_premise:{hash_match}"
            )

    # Conservative relevance screening heuristic (not semantic proof).
    q_tokens = _meaningful_tokens(clean_q)
    target_text = " ".join(
        [
            *(f.text for f in selected_facts),
            *(
                anc.path.replace("/", " ").replace(".", " ")
                for f in selected_facts
                for anc in f.anchors
                if isinstance(anc, CodeAnchor)
            ),
        ]
    )
    target_tokens = _meaningful_tokens(target_text)
    ident_tokens = {
        *(tok.lower() for tok in _IDENT_OR_COMPOUND_RE.findall(target_text)),
        *(
            anc.path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            for f in selected_facts
            for anc in f.anchors
            if isinstance(anc, CodeAnchor)
            and anc.path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower() not in _STOPWORDS
            and len(anc.path.rsplit("/", 1)[-1].rsplit(".", 1)[0]) >= 3
        ),
    }
    has_ident_overlap = bool(q_tokens & ident_tokens)
    concept_overlap = q_tokens & target_tokens
    if not has_ident_overlap and len(concept_overlap) < 2:
        return FollowupValidationResult(False, None, "irrelevant_to_target_facts")

    combined_anchors: list[EvidenceAnchor] = []
    seen_anchor_keys: set[str] = set()
    for fact in selected_facts:
        for anc in fact.anchors:
            key = repr(anc.model_dump(mode="json"))
            if key not in seen_anchor_keys:
                seen_anchor_keys.add(key)
                combined_anchors.append(anc.model_copy(deep=True))

    pq_id = "pq_mt10_" + content_hash_id(
        {
            "parent": parent_pq_id,
            "question": norm_q,
            "targets": [f.fact_id for f in selected_facts],
        }
    )
    pq = PlannedQuestion(
        pq_id=pq_id,
        project_id=project_id,
        area=area,
        level=level,
        question_type="probe",
        text=clean_q,
        reason=ensure_single_line(
            f"Targeted follow-up on unresolved fact(s): {', '.join(f.fact_id for f in selected_facts)}."
        ),
        anchors=combined_anchors,
        expected_facts=selected_facts,
        targets=list(parent_targets),
        followup_of=parent_pq_id,
        status="pending",
    )
    return FollowupValidationResult(True, pq, None)


__all__ = [
    "FollowupValidationResult",
    "validate_mt10_output",
]
