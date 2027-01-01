"""T-4.3: Asked-question classification, coverage update, and ad-hoc checklist builder.

Follows:
- ``docs/01_PROBLEM_ANALYSIS.md`` §4.2 (Asked vs Suggested; judge answer against asked)
- ``docs/02_REQUIREMENTS_AND_CONSTRAINTS.md`` SUG-4, TRU-3, TRU-4, INT-1, INT-2
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §2.3, §4.2, §5 (MT-06, MT-07)
- ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §§2–5 (H-02, L2, L4, V-12)
- ``docs/09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`` §4 (P21)
- ``docs/15_PHASE_WISE_IMPLEMENTATION_PLAN.md`` T-4.3 & §H latency mitigation
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from ai_interviewer.claims.matcher import MatchedProjectRecord
from ai_interviewer.claims.verifier import (
    ClaimExcerptProvenance,
    retrieve_claim_excerpts,
)
from ai_interviewer.utils.text import sanitize_single_line
from ai_interviewer.llm_gateway import LLMGateway, MT06Output, MT07Output, RankedExcerpt
from ai_interviewer.models import (
    AreaName,
    CodeAnchor,
    CommitAnchor,
    ExpectedFact,
    NonEmptyText,
    PlannedQuestion,
    SingleLineText,
    SkillLevel,
    _StrictModel,
)
from ai_interviewer.planner.pool_builder import CoverageCell, QuestionPoolResult
from ai_interviewer.planner.selector import (
    AdaptiveSelectorState,
    SelectedSuggestion,
    is_question_resume_only_fallback,
    reconcile_asked_question,
)
from ai_interviewer.planner.templates import (
    ALLOWED_SKILL_TOKENS,
    has_injection_risk,
    is_prose_doc_path,
    make_expected_fact,
)
from ai_interviewer.registry import REGISTRY, HeuristicRegistry
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence import (
    DEFAULT_TURN_GROUNDING_BUDGET_SECONDS,
    FactGroundingValidator,
    ValidationContext,
    build_lexical_fallback_grounding,
    deduplicate_grounded_facts,
    normalize,
    validate_anchor,
)

AskedSource = Literal["suggested_verbatim", "suggested_modified", "interviewer_own"]
ClassificationScope = Literal["technical_mapped", "unclassified", "personal_off_topic"]
ChecklistMode = Literal[
    "reused_suggested",
    "adhoc_pending",
    "adhoc_mt07",
    "adhoc_lexical_fallback",
    "insufficient_evidence",
    "not_applicable_off_topic",
]

logger = logging.getLogger(__name__)

# Provisional cutoff used ONLY while H-02 threshold in registry/heuristics.py is "TBD".
# Must never be marked calibrated until T-6.4 experimental calibration completes.
PROVISIONAL_H02_SIMILARITY_CUTOFF = 0.25
DEFAULT_ASKED_MT06_TIMEOUT_SECONDS = 4.0
DEFAULT_RECORD_MT07_TIMEOUT_SECONDS = 8.5
DEFAULT_MT07_MAX_EXCERPT_CHARS = 800

_WORD_OR_IDENT_RE = re.compile(r"[A-Za-z0-9_./+#-]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "can",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "how",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)

# Protected/personal/off-topic interviewer cues (P21) — used ONLY to keep personal
# questions non-evidentiary and zero-weight, never for candidate attribute scoring.
_PERSONAL_OFF_TOPIC_TERMS: frozenset[str] = frozenset(
    {
        "age",
        "address",
        "birthday",
        "birthplace",
        "born",
        "boyfriend",
        "caste",
        "children",
        "citizen",
        "citizenship",
        "ethnicity",
        "family",
        "gender",
        "girlfriend",
        "hobby",
        "hobbies",
        "hometown",
        "husband",
        "kids",
        "marital",
        "married",
        "nationality",
        "pregnant",
        "race",
        "religion",
        "salary",
        "spouse",
        "weekend",
        "wife",
    }
)

_TECHNICAL_INTENT_CUES: frozenset[str] = frozenset(
    {
        "algorithm",
        "api",
        "architecture",
        "async",
        "branch",
        "bug",
        "build",
        "cache",
        "class",
        "cli",
        "code",
        "commit",
        "compile",
        "complexity",
        "component",
        "concurrency",
        "config",
        "constraint",
        "database",
        "data",
        "debug",
        "design",
        "endpoint",
        "error",
        "exception",
        "execution",
        "file",
        "flow",
        "function",
        "git",
        "handler",
        "history",
        "http",
        "implement",
        "implementation",
        "input",
        "interface",
        "lock",
        "log",
        "method",
        "module",
        "output",
        "parser",
        "performance",
        "persist",
        "persistence",
        "project",
        "query",
        "repo",
        "repository",
        "request",
        "response",
        "route",
        "scale",
        "schema",
        "server",
        "sqlite",
        "sql",
        "state",
        "storage",
        "store",
        "struct",
        "system",
        "table",
        "test",
        "tests",
        "thread",
        "tradeoff",
        "transaction",
        "wal",
    }
)


def _normalize_similarity_tokens(text: str) -> tuple[str, ...]:
    """Extract normalized alphanumeric/identifier tokens for H-02 similarity."""
    raw = [tok.strip(".,!?;:\"'()[]{}").lower() for tok in _WORD_OR_IDENT_RE.findall(text)]
    non_empty = [tok for tok in raw if tok]
    content = [tok for tok in non_empty if tok not in _STOPWORDS]
    return tuple(content if content else non_empty)


def compute_h02_token_similarity(asked_text: str, suggested_text: str | None) -> float:
    """Compute H-02 normalised token-set similarity in ``[0.0, 1.0]``."""
    if not suggested_text or not suggested_text.strip() or not asked_text.strip():
        return 0.0
    if normalize(asked_text) == normalize(suggested_text):
        return 1.0
    a = set(_normalize_similarity_tokens(asked_text))
    b = set(_normalize_similarity_tokens(suggested_text))
    if not a or not b:
        return 0.0
    return round(len(a & b) / len(a | b), 6)


def resolve_h02_threshold(
    registry: HeuristicRegistry | None = None,
    *,
    threshold_override: float | None = None,
) -> tuple[float | None, bool]:
    """Resolve ``H-02`` threshold from ``HeuristicRegistry``.

    Returns ``(numeric_threshold_or_none, calibrated)``. When ``H-02.threshold`` is
    still provisional ``"TBD"``, returns ``(None, False)`` without claiming calibration.
    """
    if threshold_override is not None:
        if isinstance(threshold_override, bool) or not isinstance(threshold_override, (int, float)):
            raise TypeError("threshold_override must be numeric")
        val = float(threshold_override)
        if not (0.0 < val <= 1.0):
            raise ValueError("threshold_override must satisfy 0.0 < threshold <= 1.0")
        return val, True

    active_registry = REGISTRY if registry is None else registry
    defn = active_registry.get("H-02")
    raw_threshold = defn.threshold
    if isinstance(raw_threshold, (int, float)) and not isinstance(raw_threshold, bool):
        val = float(raw_threshold)
        if 0.0 < val <= 1.0:
            return val, bool(defn.calibrated)
    return None, False


def detect_p21_personal_or_off_topic(
    question_text: str,
    *,
    matched_records: Sequence[MatchedProjectRecord] = (),
    profiles: Mapping[str, ProjectProfile] = (),
) -> tuple[bool, tuple[str, ...]]:
    """Detect P21 off-topic/personal interviewer questions conservatively.

    Returns ``(is_p21_off_topic, matched_personal_terms)``. If the question references
    any matched project name, repository file/symbol, allowed technical token, or
    software-engineering cue, it is NOT flagged as personal/off-topic so genuine
    technical questions (e.g., about ``user_location`` or ``age`` model fields) are
    never suppressed.
    """
    lowered = question_text.lower()
    raw_tokens = {tok.strip(".,!?;:\"'()[]{}") for tok in _WORD_OR_IDENT_RE.findall(lowered)}
    raw_tokens.discard("")

    personal_hits = tuple(sorted(tok for tok in raw_tokens if tok in _PERSONAL_OFF_TOPIC_TERMS))
    has_tech_signal = bool(raw_tokens & _TECHNICAL_INTENT_CUES) or bool(
        raw_tokens & {t.lower() for t in ALLOWED_SKILL_TOKENS}
    )

    if not has_tech_signal:
        for rec in matched_records:
            p_name = rec.project.name.lower()
            r_name = (rec.project.repo_name or "").lower()
            if p_name and p_name in lowered:
                has_tech_signal = True
                break
            if r_name and r_name in lowered:
                has_tech_signal = True
                break

    if not has_tech_signal:
        for prof in profiles.values():
            for sym in prof.symbols:
                if sym.name.lower() in raw_tokens or sym.name in question_text:
                    has_tech_signal = True
                    break
            if has_tech_signal:
                break
            for rf in prof.ranked_files:
                if rf.path.lower() in lowered:
                    has_tech_signal = True
                    break
            if has_tech_signal:
                break

    if has_tech_signal:
        return False, ()

    if personal_hits:
        return True, personal_hits

    # Purely social/non-technical chitchat (e.g., weather/weekend) with zero engineering cues
    if len(raw_tokens) >= 2 and any(
        phrase in lowered
        for phrase in (
            "favorite food",
            "favorite movie",
            "how was your weekend",
            "tell me about your personal",
            "what do you do for fun",
            "where do you live",
            "which city are you from",
        )
    ):
        return True, ("off_topic_chitchat",)

    return False, ()


_CUE_OWNERSHIP_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:commit|commits|wrote|built|debug|debugged|broke|history|initial)(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
_CUE_DESIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:why|trade-off|tradeoff|alternative|alternatives|scale|scaling|change|adapt)(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
_CUE_JOB_FIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:requirement|requirements|role|job|production)(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)
_CUE_L4_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:adapt|if|constraint|constraints|scale|scaling|change)(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
_CUE_L3_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:why|trade-off|tradeoff)(?![A-Za-z0-9_.])", re.IGNORECASE)
_CUE_L2_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:how|walk me through|flow)(?![A-Za-z0-9_.])", re.IGNORECASE)


def _heuristic_area_and_level_cues(question_text: str) -> tuple[AreaName, SkillLevel]:
    """Deterministic structural cue detector matching T-1.3 _fallback_mt06 rules."""
    if _CUE_OWNERSHIP_RE.search(question_text):
        area: AreaName = "ownership"
    elif _CUE_DESIGN_RE.search(question_text):
        area = "design_reasoning"
    elif _CUE_JOB_FIT_RE.search(question_text):
        area = "job_fit"
    else:
        area = "understanding"

    if _CUE_L4_RE.search(question_text):
        level: SkillLevel = 4
    elif _CUE_L3_RE.search(question_text):
        level = 3
    elif _CUE_L2_RE.search(question_text):
        level = 2
    else:
        level = 1
    return area, level


def _find_repo_identifiers_in_question(
    question_text: str,
    *,
    matched_records: Sequence[MatchedProjectRecord],
    profiles: Mapping[str, ProjectProfile],
    preferred_project_id: str | None = None,
) -> tuple[str | None, list[str]]:
    """Resolve unambiguous matched project_id and mentioned repo identifiers."""
    lowered = question_text.lower()
    raw_tokens = {tok.strip(".,!?;:\"'()[]{}") for tok in _WORD_OR_IDENT_RE.findall(lowered)}
    raw_tokens.discard("")

    scores_by_project: dict[str, int] = {}
    matched_idents: list[str] = []
    seen_idents: set[str] = set()

    def _note_ident(proj_id: str, ident: str, weight: int) -> None:
        scores_by_project[proj_id] = scores_by_project.get(proj_id, 0) + weight
        if ident not in seen_idents:
            seen_idents.add(ident)
            matched_idents.append(ident)

    for rec in matched_records:
        proj = rec.project
        if proj.match_status != "matched" or proj.repo_name is None:
            continue
        prof = profiles.get(proj.repo_name)
        if prof is None:
            continue

        repo_low = proj.repo_name.lower()
        repo_phrase = re.sub(r"[-_]+", " ", repo_low).strip()
        base_proj_name = re.split(r"\s+(?:\(#\d+\)|[-—:])\s*", proj.name.lower(), maxsplit=1)[0].strip()
        if (
            proj.name.lower() in lowered
            or repo_low in lowered
            or (len(base_proj_name) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(base_proj_name)}(?![a-z0-9])", lowered))
            or (len(repo_phrase) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(repo_phrase)}(?![a-z0-9])", lowered))
        ):
            _note_ident(proj.project_id, proj.repo_name, 5)

        for sym in prof.symbols:
            if sym.name in question_text or sym.name.lower() in raw_tokens:
                _note_ident(proj.project_id, sym.name, 4)

        for rf in prof.ranked_files:
            if is_prose_doc_path(rf.path):
                continue
            path_low = rf.path.lower()
            base_low = Path(path_low).name
            if path_low in lowered or (len(base_low) >= 5 and base_low in lowered):
                _note_ident(proj.project_id, rf.path, 4)

        hex_tokens = [tok for tok in raw_tokens if re.fullmatch(r"[0-9a-f]{7,40}", tok)]
        if hex_tokens:
            for hx in hex_tokens:
                for path, commit_list in sorted(prof.repository.git.path_commits.items()):
                    if any(ch.startswith(hx) for ch in commit_list):
                        _note_ident(proj.project_id, hx, 4)
                        if not is_prose_doc_path(path):
                            _note_ident(proj.project_id, path, 2)
                        break

    if not scores_by_project:
        return None, []

    ranked = sorted(scores_by_project.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        if preferred_project_id and any(pid == preferred_project_id and sc == ranked[0][1] for pid, sc in ranked):
            return preferred_project_id, matched_idents[:20]
        # Ambiguous project tie across multiple repositories -> stay unclassified
        return None, matched_idents[:20]

    return ranked[0][0], matched_idents[:20]


class PendingChecklistSpec(_StrictModel):
    """Deferred MT-07 specification built deterministically during ``asked()``."""

    question_text: SingleLineText
    project_id: NonEmptyText
    repo_name: NonEmptyText
    project_name: str | None = None
    area: AreaName | None = None
    level: SkillLevel | None = None
    excerpts: list[RankedExcerpt] = Field(default_factory=list)
    anchors_by_excerpt_id: dict[NonEmptyText, CodeAnchor | CommitAnchor] = Field(
        default_factory=dict
    )
    reasons_by_excerpt_id: dict[NonEmptyText, NonEmptyText] = Field(default_factory=dict)


class AskedTurnRecord(_StrictModel):
    """T-4.3 record pairing one ``asked(question)`` event with classification & checklist state."""

    turn_index: int = Field(ge=1, le=10)
    asked_text: SingleLineText
    source: AskedSource
    matched_pq_id: NonEmptyText | None = None
    matched_targets: list[NonEmptyText] = Field(default_factory=list)
    suggested_text: SingleLineText | None = None
    similarity: float = Field(ge=0.0, le=1.0)
    h02_calibrated: bool
    h02_threshold_used: float | None = None
    topic_changed: bool
    classification_scope: ClassificationScope
    mapped_project_id: NonEmptyText | None = None
    mapped_area: AreaName | None = None
    mapped_level: SkillLevel | None = None
    grounding_mode: Literal["repo_grounded", "resume_only_fallback", "ungrounded"]
    mt06_invoked: bool = False
    mt06_fallback_used: bool = False
    mt06_area: AreaName | None = None
    mt06_level: SkillLevel | None = None
    mt06_identifiers: list[NonEmptyText] = Field(default_factory=list)
    disagreement_detected: bool = False
    disagreement_reason: str | None = None
    p21_off_topic: bool = False
    protected_attribute_terms: list[NonEmptyText] = Field(default_factory=list)
    neutral_handling: bool = False
    coverage_updated: bool = False
    checklist_mode: ChecklistMode
    expected_facts: list[ExpectedFact] = Field(default_factory=list)
    insufficient_evidence: bool = False
    checklist_reason: str | None = None
    pending_checklist: PendingChecklistSpec | None = None


@dataclass(frozen=True)
class AskedHandlingOutcome:
    """Result returned by ``handle_asked_question`` for adapter & telemetry tracking."""

    record: AskedTurnRecord
    external_reply: dict[str, object]
    mt06_calls_made: int
    mt07_calls_made: int


def _retrieve_code_excerpts_for_question(
    *,
    question_text: str,
    matched_record: MatchedProjectRecord,
    profile: ProjectProfile,
    validation_context: ValidationContext,
    max_excerpts: int = 3,
) -> tuple[list[RankedExcerpt], dict[str, ClaimExcerptProvenance]]:
    """Retrieve strictly validated non-prose code/commit excerpts for an ad-hoc question."""
    repo_name = profile.repo_name
    if not repo_name or not validation_context.has_repo(repo_name):
        return [], {}
    repo_path = validation_context._repo_paths.get(repo_name)  # noqa: SLF001
    # Remove project/repo label words from retrieval query so repo folder prefixes (e.g., alpha/)
    # do not falsely match completely off-stack questions mentioning the project name.
    proj_words = {
        w.lower()
        for w in _WORD_OR_IDENT_RE.findall(
            f"{matched_record.project.name} {repo_name}"
        )
        if len(w) >= 2
    }
    filtered_words = [
        tok for tok in _WORD_OR_IDENT_RE.findall(question_text) if tok.lower() not in proj_words
    ]
    expanded_words: list[str] = []
    seen_words: set[str] = set()
    for tok in filtered_words:
        low = tok.lower()
        if low not in seen_words:
            seen_words.add(low)
            expanded_words.append(tok)
        for suffix in ("ing", "ed", "es", "s"):
            if len(low) > len(suffix) + 3 and low.endswith(suffix):
                stem = low[: -len(suffix)]
                if stem not in seen_words:
                    seen_words.add(stem)
                    expanded_words.append(stem)
    retrieval_query = " ".join(expanded_words) if expanded_words else question_text
    raw_excerpts, raw_prov = retrieve_claim_excerpts(
        claim_text=retrieval_query,
        claim_type="feature",
        matched_record=matched_record,
        profile=profile,
        validation_context=validation_context,
        repo_path=repo_path,
        max_excerpts=max(4, max_excerpts * 2),
    )

    filtered_excerpts: list[RankedExcerpt] = []
    filtered_prov: dict[str, ClaimExcerptProvenance] = {}
    for ex in raw_excerpts:
        prov = raw_prov.get(ex.excerpt_id)
        if prov is None:
            continue
        if prov.selection_reason == "language_mismatch_stack_evidence":
            continue
        if not isinstance(prov.anchor, (CodeAnchor, CommitAnchor)):
            continue
        if isinstance(prov.anchor, CodeAnchor) and is_prose_doc_path(prov.anchor.path):
            continue
        if not validate_anchor(prov.anchor, validation_context, in_brief=False).valid:
            continue
        filtered_excerpts.append(ex)
        filtered_prov[ex.excerpt_id] = prov
        if len(filtered_excerpts) >= max_excerpts:
            break

    return filtered_excerpts, filtered_prov


def _build_lexical_adhoc_checklist(
    *,
    question_text: str,
    project_id: str,
    repo_name: str,
    excerpts: Sequence[RankedExcerpt],
    anchors_by_excerpt_id: Mapping[str, CodeAnchor | CommitAnchor],
    reasons_by_excerpt_id: Mapping[str, str],
) -> list[ExpectedFact]:
    """Deterministic code-anchored fallback checklist when MT-07 fails/times out/returns empty.

    Never echoes untrusted README, comment, resume, or answer prose (V-12).
    """
    facts: list[ExpectedFact] = []
    seen_anchors: set[str] = set()
    for idx, ex in enumerate(excerpts[:3]):
        anc = anchors_by_excerpt_id.get(ex.excerpt_id)
        if anc is None:
            continue
        anc_key = f"{anc.model_dump(mode='json')}"
        if anc_key in seen_anchors:
            continue
        seen_anchors.add(anc_key)
        reason = reasons_by_excerpt_id.get(ex.excerpt_id, "code_match")
        if isinstance(anc, CodeAnchor):
            fact_text = sanitize_single_line(
                f"Explain the implementation behavior in {anc.path} "
                f"(lines {anc.start_line}-{anc.end_line}, {reason.split(':', 1)[-1]}) "
                f"relevant to the asked question on {repo_name}."
            )
        else:
            fact_text = sanitize_single_line(
                f"Explain commit {anc.commit[:8]} in {repo_name} relevant to the asked question."
            )
        facts.append(
            build_lexical_fallback_grounding(
                make_expected_fact(
                    pq_seed=f"adhoc_lex:{project_id}:{question_text}:{idx}",
                    fact_tag=f"adhoc_lex_{idx}",
                    text=fact_text,
                    anchors=[anc],
                    required=(idx == 0),
                ),
                project_id=project_id,
                repo_name=repo_name,
            )
        )
    return facts


def resolve_adhoc_checklist(
    pending: PendingChecklistSpec,
    *,
    gateway: LLMGateway | None,
    validation_context: ValidationContext | None,
    checklist_cache: dict[tuple[str, str, tuple[str, ...]], tuple[list[ExpectedFact], ChecklistMode, str | None]] | None = None,
    timeout_seconds: float = DEFAULT_RECORD_MT07_TIMEOUT_SECONDS,
) -> tuple[list[ExpectedFact], ChecklistMode, int, str | None]:
    """Resolve and strictly validate an ad-hoc checklist using ``MT-07`` + lexical fallback.

    Returns ``(expected_facts, checklist_mode, mt07_calls_made, reason)``.
    Caches results per ``(project_id, normalized_question, excerpt_ids)`` so repeated
    calls or repeated questions never duplicate ``MT-07`` execution.
    """
    if not pending.excerpts:
        return [], "insufficient_evidence", 0, "no_matching_repository_code_excerpts"

    cache_key = (
        pending.project_id,
        normalize(pending.question_text),
        tuple(ex.excerpt_id for ex in pending.excerpts),
    )
    if checklist_cache is not None and cache_key in checklist_cache:
        cached_facts, cached_mode, cached_reason = checklist_cache[cache_key]
        return list(cached_facts), cached_mode, 0, cached_reason

    valid_anchors_by_id: dict[str, CodeAnchor | CommitAnchor] = {}
    for eid, anc in pending.anchors_by_excerpt_id.items():
        if anc.repo != pending.repo_name:
            continue
        if isinstance(anc, CodeAnchor) and is_prose_doc_path(anc.path):
            continue
        if validation_context is None or validate_anchor(anc, validation_context, in_brief=False).valid:
            valid_anchors_by_id[eid] = anc

    valid_excerpts = [ex for ex in pending.excerpts if ex.excerpt_id in valid_anchors_by_id]
    if not valid_excerpts:
        return [], "insufficient_evidence", 0, "all_retrieved_anchors_failed_validation"

    mt07_calls_made = 0
    validated_mt07_facts: list[ExpectedFact] = []
    mt07_fallback_reason: str | None = None
    grounding_validator = FactGroundingValidator()

    if gateway is not None:
        mt07_calls_made = 1
        try:
            bounded_excerpts = [
                RankedExcerpt(
                    excerpt_id=ex.excerpt_id,
                    source_type=ex.source_type,
                    content=ex.content[:DEFAULT_MT07_MAX_EXCERPT_CHARS],
                )
                for ex in valid_excerpts
            ]
            mt07_payload: dict[str, Any] = {
                "question_text": pending.question_text,
                "excerpts": bounded_excerpts,
            }
            if pending.area is not None:
                mt07_payload["area"] = pending.area
            if pending.level is not None:
                mt07_payload["level"] = pending.level
            if pending.project_name is not None:
                mt07_payload["project_name"] = pending.project_name
            resp = gateway.invoke(
                "MT-07",
                mt07_payload,
                timeout_seconds=timeout_seconds,
            )
            output = resp.output
            if resp.fallback_used or not isinstance(output, MT07Output) or not output.facts:
                mt07_fallback_reason = resp.error_reason or "mt07_empty_or_fallback"
            else:
                seen_texts: set[str] = set()
                excerpts_by_id = {ex.excerpt_id: ex for ex in valid_excerpts}
                candidate_facts: list[ExpectedFact] = []
                excerpts_by_fact_id: dict[str, list[RankedExcerpt]] = {}
                for idx, raw_fact in enumerate(output.facts):
                    clean_text = sanitize_single_line(raw_fact.text)
                    if has_injection_risk(clean_text):
                        continue
                    cited_ids = [eid for eid in raw_fact.excerpt_ids if eid in valid_anchors_by_id]
                    resolved_anchors = [valid_anchors_by_id[eid] for eid in cited_ids]
                    if not resolved_anchors:
                        # Reject model-invented or unresolved excerpt_ids cleanly
                        continue
                    norm_text = clean_text.lower()
                    if norm_text in seen_texts:
                        continue
                    seen_texts.add(norm_text)
                    candidate_fact = make_expected_fact(
                        pq_seed=f"adhoc_mt07:{pending.project_id}:{pending.question_text}:{idx}",
                        fact_tag=f"adhoc_mt07_{idx}",
                        text=clean_text,
                        anchors=resolved_anchors,
                        required=raw_fact.required,
                        category=raw_fact.category,
                    )
                    candidate_facts.append(candidate_fact)
                    excerpts_by_fact_id[candidate_fact.fact_id] = [
                        excerpts_by_id[eid] for eid in cited_ids if eid in excerpts_by_id
                    ]

                if candidate_facts and validation_context is not None:
                    grounded_facts, budget_diag = grounding_validator.validate_facts(
                        candidate_facts,
                        validation_context=validation_context,
                        expected_project_id=pending.project_id,
                        expected_repo_name=pending.repo_name,
                        excerpts_by_fact_id=excerpts_by_fact_id,
                        anchors_by_excerpt_id=valid_anchors_by_id,
                        gateway=gateway,
                        total_budget_seconds=min(
                            DEFAULT_TURN_GROUNDING_BUDGET_SECONDS,
                            max(0.1, float(timeout_seconds)),
                        ),
                    )
                    validated_mt07_facts = []
                    for gf in grounded_facts:
                        if (
                            gf.grounding is None
                            or not gf.grounding.structural_valid
                            or not gf.grounding.assessable
                        ):
                            continue
                        # Deterministic policy: partially supported facts cannot be required gates.
                        if not gf.grounding.full_coverage_allowed and gf.required:
                            gf = gf.model_copy(update={"required": False})
                        validated_mt07_facts.append(gf)
                    validated_mt07_facts = deduplicate_grounded_facts(validated_mt07_facts)
                    fully_supported_indices = [
                        i
                        for i, f in enumerate(validated_mt07_facts)
                        if f.grounding is not None and f.grounding.full_coverage_allowed
                    ]
                    if fully_supported_indices and not any(
                        validated_mt07_facts[i].required for i in fully_supported_indices
                    ):
                        first_full = fully_supported_indices[0]
                        validated_mt07_facts[first_full] = validated_mt07_facts[first_full].model_copy(
                            update={"required": True}
                        )
                    if not validated_mt07_facts:
                        if budget_diag.get("budget_exhausted"):
                            mt07_fallback_reason = "mt07_grounding_budget_exhausted"
                        elif budget_diag.get("cancelled"):
                            mt07_fallback_reason = "mt07_grounding_cancelled"
                        else:
                            mt07_fallback_reason = "mt07_all_facts_rejected_grounding_or_anchors"
                elif candidate_facts:
                    # Fail closed when ValidationContext is unavailable: never promote ungrounded facts.
                    mt07_fallback_reason = "mt07_validation_context_unavailable"
                else:
                    mt07_fallback_reason = "mt07_all_facts_rejected_grounding_or_anchors"
        except Exception as exc:  # noqa: BLE001 - safe fallback on unexpected runtime/gateway error
            mt07_fallback_reason = f"mt07_exception:{type(exc).__name__}"
    else:
        mt07_fallback_reason = "gateway_unavailable"

    if validated_mt07_facts:
        logger.info(
            "Adhoc checklist resolved mode=adhoc_mt07 project_id=%s mt07_calls=%d validated=%d",
            pending.project_id,
            mt07_calls_made,
            len(validated_mt07_facts),
        )
        if checklist_cache is not None:
            checklist_cache[cache_key] = (list(validated_mt07_facts), "adhoc_mt07", None)
        return validated_mt07_facts, "adhoc_mt07", mt07_calls_made, None

    logger.info(
        "Adhoc checklist fallback project_id=%s mt07_calls=%d reason=%s excerpts=%d",
        pending.project_id,
        mt07_calls_made,
        mt07_fallback_reason,
        len(valid_excerpts),
    )

    lexical_facts = _build_lexical_adhoc_checklist(
        question_text=pending.question_text,
        project_id=pending.project_id,
        repo_name=pending.repo_name,
        excerpts=valid_excerpts,
        anchors_by_excerpt_id=valid_anchors_by_id,
        reasons_by_excerpt_id=pending.reasons_by_excerpt_id,
    )
    if lexical_facts:
        if checklist_cache is not None:
            checklist_cache[cache_key] = (
                list(lexical_facts),
                "adhoc_lexical_fallback",
                mt07_fallback_reason,
            )
        return lexical_facts, "adhoc_lexical_fallback", mt07_calls_made, mt07_fallback_reason

    return [], "insufficient_evidence", mt07_calls_made, mt07_fallback_reason or "no_valid_excerpts"


def ensure_record_checklist(
    record: AskedTurnRecord,
    *,
    gateway: LLMGateway | None,
    validation_context: ValidationContext | None,
    checklist_cache: dict[tuple[str, str, tuple[str, ...]], tuple[list[ExpectedFact], ChecklistMode, str | None]] | None = None,
    timeout_seconds: float = DEFAULT_RECORD_MT07_TIMEOUT_SECONDS,
) -> tuple[AskedTurnRecord, int]:
    """Materialize any deferred ad-hoc checklist before ``record()`` needs it."""
    if record.checklist_mode != "adhoc_pending" or record.pending_checklist is None:
        return record, 0

    facts, mode, mt07_calls, reason = resolve_adhoc_checklist(
        record.pending_checklist,
        gateway=gateway,
        validation_context=validation_context,
        checklist_cache=checklist_cache,
        timeout_seconds=timeout_seconds,
    )
    updated = record.model_copy(
        update={
            "checklist_mode": mode,
            "expected_facts": facts,
            "insufficient_evidence": (mode == "insufficient_evidence"),
            "checklist_reason": reason,
            "pending_checklist": None,
        }
    )
    return updated, mt07_calls


def _mark_cell_probed(
    selector_state: AdaptiveSelectorState,
    *,
    project_id: str | None,
    area: AreaName,
    level: SkillLevel,
) -> bool:
    """Increment ``attempt_count`` cleanly ONLY on repo-grounded assessable cells."""
    cell: CoverageCell | None = selector_state.coverage_matrix.get_cell(project_id, area, level)
    if cell is None or not cell.assessable or cell.grounding_mode != "repo_grounded":
        return False
    cell.attempt_count += 1
    if cell.status == "uncovered":
        cell.status = "probed"
    return True


def handle_asked_question(
    *,
    asked_question: str,
    turn_index: int,
    outstanding: SelectedSuggestion | None,
    pool: QuestionPoolResult | None,
    selector_state: AdaptiveSelectorState | None,
    matched_records: Sequence[MatchedProjectRecord] = (),
    profiles: Mapping[str, ProjectProfile] = (),
    validation_context: ValidationContext | None = None,
    gateway: LLMGateway | None = None,
    registry: HeuristicRegistry | None = None,
    h02_threshold_override: float | None = None,
    defer_checklist: bool = True,
    checklist_cache: dict[tuple[str, str, tuple[str, ...]], tuple[list[ExpectedFact], ChecklistMode, str | None]] | None = None,
    mt06_timeout_seconds: float = DEFAULT_ASKED_MT06_TIMEOUT_SECONDS,
    mt07_timeout_seconds: float = DEFAULT_RECORD_MT07_TIMEOUT_SECONDS,
) -> AskedHandlingOutcome:
    """Classify ``asked(question)``, update coverage accurately, and prepare/resolve checklist."""
    if not isinstance(asked_question, str) or not asked_question.strip():
        raise ValueError("asked(question) requires non-whitespace text")
    if "\n" in asked_question or "\r" in asked_question:
        raise ValueError("asked(question) must be single-line without \\n or \\r")

    clean_asked = sanitize_single_line(asked_question)
    suggested_pq: PlannedQuestion | None = (
        outstanding.question if outstanding is not None else None
    )
    suggested_text = suggested_pq.text if suggested_pq is not None else None

    theta, h02_calibrated = resolve_h02_threshold(
        registry, threshold_override=h02_threshold_override
    )
    cutoff = theta if theta is not None else PROVISIONAL_H02_SIMILARITY_CUTOFF
    similarity = compute_h02_token_similarity(clean_asked, suggested_text)

    # 1. Exact or normalized-identical match -> suggested_verbatim (zero LLM calls)
    if suggested_pq is not None and normalize(clean_asked) == normalize(suggested_pq.text):
        is_fb = (
            is_question_resume_only_fallback(suggested_pq, pool)
            if pool is not None
            else (
                "grounding:resume_only_fallback" in suggested_pq.targets
                or not any(isinstance(a, (CodeAnchor, CommitAnchor)) for a in suggested_pq.anchors)
            )
        )
        coverage_updated = False
        if selector_state is not None and pool is not None:
            reconcile_asked_question(
                selector_state,
                pool,
                asked_question=clean_asked,
                outstanding=outstanding,
            )
            coverage_updated = not is_fb
        elif selector_state is not None and not is_fb:
            coverage_updated = _mark_cell_probed(
                selector_state,
                project_id=suggested_pq.project_id,
                area=suggested_pq.area,
                level=suggested_pq.level,
            )

        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source="suggested_verbatim",
            matched_pq_id=suggested_pq.pq_id,
            matched_targets=list(suggested_pq.targets),
            suggested_text=suggested_pq.text,
            similarity=1.0,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=False,
            classification_scope="technical_mapped",
            mapped_project_id=suggested_pq.project_id,
            mapped_area=suggested_pq.area,
            mapped_level=suggested_pq.level,
            grounding_mode="resume_only_fallback" if is_fb else "repo_grounded",
            checklist_mode="reused_suggested",
            expected_facts=list(suggested_pq.expected_facts),
            coverage_updated=coverage_updated,
        )
        return AskedHandlingOutcome(
            record=record, external_reply={}, mt06_calls_made=0, mt07_calls_made=0
        )

    # Clear unasked suggestion marker on selector_state without marking unasked suggestion as asked.
    # If the interviewer overrode a suggested question, record it as overridden so suggest()
    # progresses to uncovered questions instead of repeating the same suggestion.
    if selector_state is not None:
        if suggested_pq is not None and (
            suggested_pq.pq_id not in selector_state.used_pq_ids
            and suggested_pq.pq_id not in selector_state.overridden_pq_ids
        ):
            selector_state.overridden_pq_ids.append(suggested_pq.pq_id)
        selector_state.outstanding_pq_id = None

    # 2. P21 off-topic/personal detection -> neutral zero-LLM, zero-coverage handling
    is_p21, personal_terms = detect_p21_personal_or_off_topic(
        clean_asked, matched_records=matched_records, profiles=profiles
    )
    if is_p21:
        source: AskedSource = (
            "suggested_modified"
            if (suggested_pq is not None and similarity >= cutoff)
            else "interviewer_own"
        )
        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source=source,
            matched_pq_id=suggested_pq.pq_id if source == "suggested_modified" and suggested_pq else None,
            suggested_text=suggested_text,
            similarity=similarity,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=True,
            classification_scope="personal_off_topic",
            mapped_project_id=None,
            mapped_area=None,
            mapped_level=None,
            grounding_mode="ungrounded",
            p21_off_topic=True,
            protected_attribute_terms=list(personal_terms),
            neutral_handling=True,
            coverage_updated=False,
            checklist_mode="not_applicable_off_topic",
            expected_facts=[],
            insufficient_evidence=False,
            checklist_reason="p21_off_topic_neutral_no_assessment_criteria",
        )
        return AskedHandlingOutcome(
            record=record, external_reply={}, mt06_calls_made=0, mt07_calls_made=0
        )

    # 3. Non-verbatim technical question: H-02 source + MT-06 classification (bounded timeout)
    source = (
        "suggested_modified"
        if (suggested_pq is not None and similarity >= cutoff)
        else "interviewer_own"
    )
    cue_area, cue_level = _heuristic_area_and_level_cues(clean_asked)
    resolved_proj_id, repo_idents = _find_repo_identifiers_in_question(
        clean_asked,
        matched_records=matched_records,
        profiles=profiles,
        preferred_project_id=suggested_pq.project_id if suggested_pq is not None else None,
    )

    mt06_invoked = False
    mt06_calls_made = 0
    mt06_fallback_used = False
    mt06_area: AreaName | None = None
    mt06_level: SkillLevel | None = None
    mt06_identifiers: list[str] = []
    mt06_error: str | None = None

    if gateway is not None:
        mt06_invoked = True
        try:
            resp = gateway.invoke(
                "MT-06",
                {"question_text": clean_asked},
                timeout_seconds=mt06_timeout_seconds,
            )
            mt06_calls_made = 0 if resp.cached else 1
            mt06_fallback_used = bool(resp.fallback_used)
            mt06_error = resp.error_reason
            out = resp.output
            if isinstance(out, MT06Output):
                mt06_area = out.area
                mt06_level = out.level
                mt06_identifiers = list(out.identifiers)
        except Exception as exc:  # noqa: BLE001 - conservative deterministic fallback
            mt06_fallback_used = True
            mt06_error = f"mt06_exception:{type(exc).__name__}"
            mt06_area = cue_area
            mt06_level = cue_level
    else:
        mt06_fallback_used = True
        mt06_area = cue_area
        mt06_level = cue_level

    # Reconcile area/level and detect H-02 vs MT-06 disagreements without inflating confidence
    disagreement_reasons: list[str] = []
    if mt06_error:
        disagreement_reasons.append(mt06_error)

    # AuthentIQ design_reasoning is strictly L3 (why/trade-offs) and L4 (adapt/hypothetical).
    # When MT-06 labels an L1-L2 implementation-understanding question as design_reasoning
    # while cues indicate understanding, reconcile to understanding without flagging ambiguity.
    reconciled_mt06_area = mt06_area
    if (
        source == "interviewer_own"
        and not mt06_fallback_used
        and mt06_area == "design_reasoning"
        and cue_area == "understanding"
        and (mt06_level is None or mt06_level <= 2)
    ):
        reconciled_mt06_area = "understanding"

    if reconciled_mt06_area is not None and reconciled_mt06_area != cue_area and not mt06_fallback_used:
        disagreement_reasons.append(f"mt06_area({reconciled_mt06_area})_differs_from_cues({cue_area})")

    if source == "suggested_modified" and suggested_pq is not None:
        if mt06_area is not None and mt06_area != suggested_pq.area:
            disagreement_reasons.append(
                f"high_h02_similarity_with_different_area({suggested_pq.area}->{mt06_area})"
            )
        mapped_area: AreaName | None = mt06_area or suggested_pq.area
        mapped_level: SkillLevel | None = mt06_level or suggested_pq.level
        # Preserve project when rewording unless explicit identifiers name a different matched repo
        mapped_project_id: str | None = resolved_proj_id or suggested_pq.project_id

        # Determine if modification stayed on same intent/targets or changed topic
        suggested_targets_low = {str(t).lower() for t in suggested_pq.targets}
        suggested_paths_low = {
            a.path.lower() for a in suggested_pq.anchors if isinstance(a, CodeAnchor)
        }
        suggested_text_low = suggested_pq.text.lower()
        new_code_idents = [
            ident
            for ident in [*repo_idents, *mt06_identifiers]
            if ident.lower() not in suggested_targets_low
            and ident.lower() not in suggested_paths_low
            and ident.lower() not in suggested_text_low
            and ident.lower() not in (suggested_pq.project_id or "").lower()
        ]
        # Disregard generic repo-name re-mention when identical to project's repo_name
        matched_rec_sugg = next(
            (m for m in matched_records if m.project.project_id == mapped_project_id), None
        )
        if matched_rec_sugg and matched_rec_sugg.project.repo_name:
            new_code_idents = [
                ident
                for ident in new_code_idents
                if ident.lower() != matched_rec_sugg.project.repo_name.lower()
            ]
        topic_changed = bool(
            (mapped_project_id != suggested_pq.project_id)
            or (mapped_area != suggested_pq.area)
            or (abs(int(mapped_level) - int(suggested_pq.level)) >= 2)
            or new_code_idents
        )
    else:
        # interviewer_own: distinct question authored by interviewer; area cues vs MT-06
        # disagreement is still tracked above via ``mt06_area != cue_area`` and ``mt06_error``.
        mapped_project_id = resolved_proj_id
        mapped_area = reconciled_mt06_area or cue_area
        mapped_level = mt06_level or cue_level
        topic_changed = True

    # Determine grounding status and verify whether mapped project actually owns a matched repo
    matched_rec = (
        next((m for m in matched_records if m.project.project_id == mapped_project_id), None)
        if mapped_project_id is not None
        else None
    )
    has_valid_repo = (
        matched_rec is not None
        and matched_rec.project.match_status == "matched"
        and matched_rec.project.repo_name is not None
        and matched_rec.project.repo_name in profiles
        and validation_context is not None
        and validation_context.has_repo(matched_rec.project.repo_name)
    )

    # Check if reusing same-topic suggested fallback question (zero-repo candidate)
    is_sugg_fallback = (
        suggested_pq is not None
        and source == "suggested_modified"
        and not topic_changed
        and (
            is_question_resume_only_fallback(suggested_pq, pool)
            if pool is not None
            else ("grounding:resume_only_fallback" in suggested_pq.targets)
        )
    )

    if source == "suggested_modified" and suggested_pq is not None and not topic_changed:
        # Same-intent rewording: mark suggested question asked & preserve exact grounding/checklist
        coverage_updated = False
        if selector_state is not None:
            if is_sugg_fallback:
                if suggested_pq.pq_id not in selector_state.used_pq_ids:
                    selector_state.used_pq_ids.append(suggested_pq.pq_id)
                selector_state.fallback_attempt_count += 1
            else:
                if suggested_pq.pq_id not in selector_state.used_pq_ids:
                    selector_state.used_pq_ids.append(suggested_pq.pq_id)
                if suggested_pq.followup_of and suggested_pq.followup_of not in selector_state.used_probe_parent_ids:
                    selector_state.used_probe_parent_ids.append(suggested_pq.followup_of)
                coverage_updated = _mark_cell_probed(
                    selector_state,
                    project_id=suggested_pq.project_id,
                    area=suggested_pq.area,
                    level=suggested_pq.level,
                )

        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source=source,
            matched_pq_id=suggested_pq.pq_id,
            matched_targets=list(suggested_pq.targets),
            suggested_text=suggested_text,
            similarity=similarity,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=False,
            classification_scope="technical_mapped",
            mapped_project_id=suggested_pq.project_id,
            mapped_area=suggested_pq.area,
            mapped_level=suggested_pq.level,
            grounding_mode="resume_only_fallback" if is_sugg_fallback else "repo_grounded",
            mt06_invoked=mt06_invoked,
            mt06_fallback_used=mt06_fallback_used,
            mt06_area=mt06_area,
            mt06_level=mt06_level,
            mt06_identifiers=mt06_identifiers,
            disagreement_detected=bool(disagreement_reasons),
            disagreement_reason="; ".join(disagreement_reasons) if disagreement_reasons else None,
            coverage_updated=coverage_updated,
            checklist_mode="reused_suggested",
            expected_facts=list(suggested_pq.expected_facts),
        )
        return AskedHandlingOutcome(
            record=record,
            external_reply={},
            mt06_calls_made=mt06_calls_made,
            mt07_calls_made=0,
        )

    # Topic changed or interviewer_own: map conservatively without inflating ungrounded cells
    if not has_valid_repo or matched_rec is None or matched_rec.project.repo_name is None:
        # Unmappable or non-repo question -> neutral unclassified, never converts fallback to repo_grounded
        is_fallback_project = bool(
            pool is not None and pool.zero_repo_fallback_used and not pool.coverage_matrix.assessable_cells()
        )
        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source=source,
            matched_pq_id=suggested_pq.pq_id if (source == "suggested_modified" and suggested_pq) else None,
            matched_targets=list(suggested_pq.targets) if (source == "suggested_modified" and suggested_pq is not None) else [],
            suggested_text=suggested_text,
            similarity=similarity,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=topic_changed,
            classification_scope="unclassified",
            mapped_project_id=None,
            mapped_area=mapped_area,
            mapped_level=mapped_level,
            grounding_mode="resume_only_fallback" if is_fallback_project else "ungrounded",
            mt06_invoked=mt06_invoked,
            mt06_fallback_used=mt06_fallback_used,
            mt06_area=mt06_area,
            mt06_level=mt06_level,
            mt06_identifiers=mt06_identifiers,
            disagreement_detected=bool(disagreement_reasons),
            disagreement_reason="; ".join(disagreement_reasons) if disagreement_reasons else None,
            neutral_handling=True,
            coverage_updated=False,
            checklist_mode="insufficient_evidence",
            expected_facts=[],
            insufficient_evidence=True,
            checklist_reason="no_matched_repository_for_adhoc_question",
        )
        return AskedHandlingOutcome(
            record=record,
            external_reply={},
            mt06_calls_made=mt06_calls_made,
            mt07_calls_made=0,
        )

    # Repo-matched ad-hoc or significantly modified question:
    # Retrieve repository code excerpts BEFORE mutating cell coverage so
    # ungrounded questions without matching excerpts never mark cells probed.
    repo_name = matched_rec.project.repo_name
    profile = profiles[repo_name]
    assert validation_context is not None
    excerpts, prov_by_id = _retrieve_code_excerpts_for_question(
        question_text=clean_asked,
        matched_record=matched_rec,
        profile=profile,
        validation_context=validation_context,
    )

    if not excerpts:
        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source=source,
            matched_pq_id=suggested_pq.pq_id if (source == "suggested_modified" and suggested_pq) else None,
            matched_targets=list(suggested_pq.targets) if (source == "suggested_modified" and suggested_pq is not None) else [],
            suggested_text=suggested_text,
            similarity=similarity,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=topic_changed,
            classification_scope="technical_mapped",
            mapped_project_id=matched_rec.project.project_id,
            mapped_area=mapped_area,
            mapped_level=mapped_level,
            grounding_mode="ungrounded",
            mt06_invoked=mt06_invoked,
            mt06_fallback_used=mt06_fallback_used,
            mt06_area=mt06_area,
            mt06_level=mt06_level,
            mt06_identifiers=mt06_identifiers,
            disagreement_detected=bool(disagreement_reasons),
            disagreement_reason="; ".join(disagreement_reasons) if disagreement_reasons else None,
            coverage_updated=False,
            checklist_mode="insufficient_evidence",
            expected_facts=[],
            insufficient_evidence=True,
            checklist_reason="no_matching_repository_code_excerpts",
        )
        return AskedHandlingOutcome(
            record=record,
            external_reply={},
            mt06_calls_made=mt06_calls_made,
            mt07_calls_made=0,
        )

    # Update ONLY the newly mapped (mapped_project_id, mapped_area, mapped_level) cell
    # when the turn is eligible to probe that cell (interviewer_own cannot probe ownership
    # or ambiguous disagreement turns without starving QT-5..QT-7 judgment/selection).
    coverage_updated = False
    can_probe_mapped_cell = (
        source != "interviewer_own"
        or (not disagreement_reasons and mapped_area != "ownership")
    )
    if (
        can_probe_mapped_cell
        and selector_state is not None
        and mapped_area is not None
        and mapped_level is not None
    ):
        coverage_updated = _mark_cell_probed(
            selector_state,
            project_id=matched_rec.project.project_id,
            area=mapped_area,
            level=mapped_level,
        )

    pending = PendingChecklistSpec(
        question_text=clean_asked,
        project_id=matched_rec.project.project_id,
        repo_name=repo_name,
        project_name=matched_rec.project.name,
        area=mapped_area,
        level=mapped_level,
        excerpts=excerpts,
        anchors_by_excerpt_id={
            eid: prov.anchor
            for eid, prov in prov_by_id.items()
            if isinstance(prov.anchor, (CodeAnchor, CommitAnchor))
        },
        reasons_by_excerpt_id={eid: prov.selection_reason for eid, prov in prov_by_id.items()},
    )

    mt07_calls_made = 0
    if defer_checklist:
        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source=source,
            matched_pq_id=suggested_pq.pq_id if (source == "suggested_modified" and suggested_pq) else None,
            matched_targets=list(suggested_pq.targets) if (source == "suggested_modified" and suggested_pq is not None) else [],
            suggested_text=suggested_text,
            similarity=similarity,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=topic_changed,
            classification_scope="technical_mapped",
            mapped_project_id=matched_rec.project.project_id,
            mapped_area=mapped_area,
            mapped_level=mapped_level,
            grounding_mode="repo_grounded",
            mt06_invoked=mt06_invoked,
            mt06_fallback_used=mt06_fallback_used,
            mt06_area=mt06_area,
            mt06_level=mt06_level,
            mt06_identifiers=mt06_identifiers,
            disagreement_detected=bool(disagreement_reasons),
            disagreement_reason="; ".join(disagreement_reasons) if disagreement_reasons else None,
            coverage_updated=coverage_updated,
            checklist_mode="adhoc_pending",
            expected_facts=[],
            insufficient_evidence=False,
            pending_checklist=pending,
        )
    else:
        facts, chk_mode, mt07_calls_made, chk_reason = resolve_adhoc_checklist(
            pending,
            gateway=gateway,
            validation_context=validation_context,
            checklist_cache=checklist_cache,
            timeout_seconds=mt07_timeout_seconds,
        )
        record = AskedTurnRecord(
            turn_index=turn_index,
            asked_text=clean_asked,
            source=source,
            matched_pq_id=suggested_pq.pq_id if (source == "suggested_modified" and suggested_pq) else None,
            matched_targets=list(suggested_pq.targets) if (source == "suggested_modified" and suggested_pq is not None) else [],
            suggested_text=suggested_text,
            similarity=similarity,
            h02_calibrated=h02_calibrated,
            h02_threshold_used=cutoff,
            topic_changed=topic_changed,
            classification_scope="technical_mapped",
            mapped_project_id=matched_rec.project.project_id,
            mapped_area=mapped_area,
            mapped_level=mapped_level,
            grounding_mode="repo_grounded" if facts else "ungrounded",
            mt06_invoked=mt06_invoked,
            mt06_fallback_used=mt06_fallback_used,
            mt06_area=mt06_area,
            mt06_level=mt06_level,
            mt06_identifiers=mt06_identifiers,
            disagreement_detected=bool(disagreement_reasons),
            disagreement_reason="; ".join(disagreement_reasons) if disagreement_reasons else None,
            coverage_updated=coverage_updated,
            checklist_mode=chk_mode,
            expected_facts=facts,
            insufficient_evidence=(chk_mode == "insufficient_evidence"),
            checklist_reason=chk_reason,
            pending_checklist=None,
        )

    return AskedHandlingOutcome(
        record=record,
        external_reply={},
        mt06_calls_made=mt06_calls_made,
        mt07_calls_made=mt07_calls_made,
    )


__all__ = [
    "DEFAULT_ASKED_MT06_TIMEOUT_SECONDS",
    "DEFAULT_RECORD_MT07_TIMEOUT_SECONDS",
    "PROVISIONAL_H02_SIMILARITY_CUTOFF",
    "AskedHandlingOutcome",
    "AskedSource",
    "AskedTurnRecord",
    "ChecklistMode",
    "ClassificationScope",
    "PendingChecklistSpec",
    "compute_h02_token_similarity",
    "detect_p21_personal_or_off_topic",
    "ensure_record_checklist",
    "handle_asked_question",
    "resolve_adhoc_checklist",
    "resolve_h02_threshold",
]
