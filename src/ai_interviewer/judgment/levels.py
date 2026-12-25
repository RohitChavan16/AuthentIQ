"""Claims tree, D4 relevance states, clarification history, and dimension assessors (Stage 2).

Follows:
- ``docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`` (D1..D4, D8, B-02..B-21)
- ``docs/07_DECISION_RECORDS.md`` (D-006, D-017, D-018, D-020)
- ``docs/engineering/designs/T-5.1_JUDGMENT_ENGINE_DESIGN.md`` (§4.2, §4.3, §6, §15.3)

Strict Stage 2 invariants:
- D1 four ownership criteria (what / how / why / historical evolution) are NEVER inferred
  directly from question IDs, planner cell levels, ``PlannedQuestion.level``, or noisy
  ``MT-06`` ``mapped_level`` tags.
- Hypothetical adaptation (``QT-4`` / constraint probes) populates ``DesignReasoningAssessment``
  only (``is_historical_ownership=False``) and NEVER sets D1 Level 4 ownership.
- Project understanding stays strictly separate from ownership (``D-006``, ``B-06``).
- D2 automated heuristic lower-level capping remains inactive while ``UQ-1`` is ``[OPEN]``.
- ``AttributionConfidenceAssessment`` never promotes to ``strongly_supported`` or
  ``contradicted`` from code/build/commit/Git-identity/README/explanation alone.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal

from ai_interviewer.claims.matcher import MatchedProjectRecord
from ai_interviewer.claims.verifier import ClaimsVerificationResult, VerifiedClaimRecord
from ai_interviewer.job.relevance import ProjectRelevanceRecord, RelevanceRankingResult
from ai_interviewer.models import (
    AnswerAnchor,
    AreaAssessment,
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    EvidenceItem,
    ExpectedFact,
    InternalLevel,
    ResumeAnchor,
    SkillLevel,
)
from ai_interviewer.repo_intel.git_inspector import (
    BlobTooLargeError,
    GitBlobReadError,
    read_main_blob,
)
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext, normalize
from ai_interviewer.utils.answer_guard import classify_non_substantive_answer
from ai_interviewer.utils.hashing import content_hash_id

from ai_interviewer.judgment.evidence_linker import (
    append_unique_link,
    build_evidence_claim_link,
    canonical_artifact_fingerprint,
    register_evidence_provenance,
    register_repo_git_metadata_provenance,
    structural_validate_anchor,
)
from ai_interviewer.judgment.models import (
    AtomicClaimRecord,
    AttributionConfidenceAssessment,
    CandidateSkillAssessment,
    ClaimClarificationEvent,
    ContributionProcessAssessment,
    DesignReasoningAssessment,
    EpistemicCapability,
    EvidenceClaimLink,
    HypotheticalAdaptationRecord,
    InternalNullReason,
    JudgmentSessionState,
    LevelCriterionRecord,
    OriginalClaimRecord,
    ParticipationMode,
    ProjectAssessmentContext,
    ProjectRelevanceState,
    ProjectUnderstandingAssessment,
    TurnEvaluationRecord,
)

DEFAULT_SCOPE_CATEGORY = "unclassified_contribution"

B09_ILLUSTRATIVE_CATEGORIES: tuple[str, ...] = (
    "implementation",
    "integration",
    "debugging",
    "design",
    "testing",
    "technical_coordination",
    "substantive_technical_review",
)

# Pure conservative B-09 category patterns (optional; never mandatory or mapped to levels 1..4).
_B09_TESTING_RE = re.compile(
    r"\b(?:unit[- ]tests?|integration[- ]tests?|api[- ]tests?|e2e[- ]tests?|fuzz[- ]tests?|"
    r"regression[- ]tests?|test[- ]suite|test[- ]cases?|test[- ]harness|test[- ]coverage|"
    r"automated\s+tests?|pytest|unittest|junit|vitest|jest|benchmarks?)\b|"
    r"\b(?:wrote|built|created|implemented|added|authored)\s+(?:[a-z0-9_.-]+\s+){0,3}tests?\b",
    re.IGNORECASE,
)
_B09_DEBUGGING_RE = re.compile(
    r"\b(?:debug(?:ged|ging)?|troubleshoot(?:ed|ing)?|diagnos(?:e|ed|ing)|root[- ]cause|"
    r"core\s+dumps?|addresssanitizer|valgrind)\b|"
    r"\b(?:fix(?:ed|ing)?|resolv(?:e|ed|ing)|reproduc(?:e|ed|ing)|trac(?:e|ed|ing))\s+"
    r"(?:a|an|the)?\s*(?:[a-z0-9_.-]+\s+){0,2}(?:bugs?|defects?|race\s+conditions?|"
    r"deadlocks?|memory\s+leaks?|leaks?|crashes?|regressions?|failures?)\b",
    re.IGNORECASE,
)
_B09_INTEGRATION_RE = re.compile(
    r"\b(?:integrat(?:e|ed|es|ing|ion)|wired\s+up|hooked\s+up|bridg(?:e|ed|ing)|"
    r"plug(?:ged|ging)?\s+into|webhooks?)\b|"
    r"\bconnect(?:ed|ing)?\s+(?:[a-z0-9_.-]+\s+){0,3}(?:with|to)\s+"
    r"(?:external|third[- ]party|[a-z0-9_.-]+\s+(?:api|apis|sdk|service|services|provider|providers|webhook|webhooks))\b",
    re.IGNORECASE,
)
_B09_REVIEW_RE = re.compile(
    r"\b(?:code\s+reviews?|design\s+reviews?|pr\s+reviews?|peer\s+reviews?|"
    r"technical\s+reviews?|architecture\s+reviews?)\b|"
    r"\breviewed\s+(?:[a-z0-9_.-]+\s+){0,2}(?:pull\s+requests?|prs|patches|code|designs?|architecture)\b",
    re.IGNORECASE,
)
_B09_COORDINATION_RE = re.compile(
    r"\b(?:coordinat(?:e|ed|es|ing|ion)|cross[- ]team\s+(?:release|rollout|migration|triage|planning|coordination)|"
    r"triag(?:e|ed|ing)|facilitat(?:e|ed|ing)\s+(?:planning|triage|design|releases?)|"
    r"led\s+(?:cross[- ]team|release|rollout|triage|sprint|incident\s+response))\b",
    re.IGNORECASE,
)
_B09_DESIGN_RE = re.compile(
    r"\b(?:architect(?:ed|ure)?|system\s+design|schema\s+design|api\s+design|protocol\s+design|"
    r"data\s+model(?:ing|ed)?|rfcs?|design(?:ed|ing)?)\b",
    re.IGNORECASE,
)
_B09_IMPLEMENTATION_VERB_RE = re.compile(
    r"\b(?:implement(?:ed|ing)?|built|coded|wrote|developed|authored|created)\b",
    re.IGNORECASE,
)
_B09_GENERIC_NON_IMPL_OBJECT_RE = re.compile(
    r"^\s*(?:experience|impact|team|teams|process|metrics?|results?|value)\s*$",
    re.IGNORECASE,
)
_B09_TESTING_PHRASE_MASK_RE = re.compile(
    r"\b(?:wrote|built|created|implemented|added|authored)\s+(?:[a-z0-9_.-]+\s+){0,3}tests?\b",
    re.IGNORECASE,
)
_B09_INTEGRATION_PHRASE_MASK_RE = re.compile(
    r"\b(?:built|created|implemented|wrote|added|authored)\s+(?:[a-z0-9_.-]+\s+){0,3}integrations?\b",
    re.IGNORECASE,
)
_B09_REVIEW_PHRASE_MASK_RE = re.compile(
    r"\b(?:conducted|performed|did|wrote|implemented|built|created)\s+(?:[a-z0-9_.-]+\s+){0,3}reviews?\b",
    re.IGNORECASE,
)
_B09_DESIGN_PHRASE_MASK_RE = re.compile(
    r"\b(?:created|wrote|authored)\s+(?:[a-z0-9_.-]+\s+){0,2}(?:architecture|rfcs?|design\s+docs?)\b",
    re.IGNORECASE,
)

# Conservative participation-mode patterns (never infer individual from bare action verbs).
_SHARED_PARTICIPATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bwith\s+(?:my|our|the|a)?\s*(?:team|teammates?|peers?|colleagues?|group|partner)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:collaborat(?:e|ed|es|ing|ion|ive)|co[- ]?author(?:ed|ing)?|"
        r"pair[- ]?program(?:med|ming)?|paired\s+with)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:as\s+(?:a|part\s+of\s+(?:a|the))\s+team|team\s+project|group\s+project|"
        r"jointly\s+(?:built|designed|implemented|developed|authored)|"
        r"alongside\s+(?:teammates?|colleagues?|engineers?|developers?|others))\b",
        re.IGNORECASE,
    ),
)
_INDIVIDUAL_PARTICIPATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:individually|solely|solo(?:ly)?\s+(?:built|implemented|wrote|designed|developed|"
        r"authored|created|project)|sole\s+(?:author|creator|developer|maintainer|owner)|"
        r"single[- ]handedly|by\s+myself|on\s+my\s+own|exclusively\s+by\s+me)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+personally|(?:personally|independently)\s+(?:built|implemented|wrote|designed|"
        r"debugged|tested|integrated|authored|developed))\b",
        re.IGNORECASE,
    ),
)
_CANDIDATE_ATTRIBUTION_SPAN_RE = re.compile(
    r"\b(?:my\s+(?:specific\s+)?(?:role|part|contribution|responsibility)\s+(?:was|included|focused\s+on)|"
    r"i\s+personally|(?:personally|independently)\s+(?:built|implemented|wrote|designed|debugged|"
    r"tested|integrated|authored|developed))\b[^.;]*",
    re.IGNORECASE,
)
_COLLAB_SPLIT_RE = re.compile(
    r"\b(?:while|whereas|with\s+(?:my|our|the|a)?\s*(?:team|teammates?|peers?|colleagues?|group|partner)|"
    r"collaborat(?:e|ed|ing)|co[- ]?author(?:ed|ing)?|pair[- ]?program(?:med|ming)?|alongside)\b",
    re.IGNORECASE,
)
_SCOPE_SLUG_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Conservative B-18/B-19 clause-level contribution verbs (past tense/participle actions and
# metric outcomes). Nouns/tools (e.g., "Python", "SQLite", "Docker", "pytest", "FastAPI")
# and generic tool-use phrases ("used", "using") are excluded so technology lists never split.
_CLAUSE_CONTRIBUTION_VERBS: tuple[str, ...] = (
    "achieved",
    "added",
    "architected",
    "authored",
    "automated",
    "boosted",
    "built",
    "co-authored",
    "coded",
    "configured",
    "connected",
    "coordinated",
    "created",
    "cut",
    "debugged",
    "delivered",
    "deployed",
    "designed",
    "developed",
    "diagnosed",
    "eliminated",
    "engineered",
    "facilitated",
    "fixed",
    "hooked",
    "implemented",
    "improved",
    "increased",
    "integrated",
    "led",
    "lowered",
    "managed",
    "mentored",
    "migrated",
    "modeled",
    "monitored",
    "optimized",
    "orchestrated",
    "owned",
    "pair-programmed",
    "partnered",
    "patched",
    "performed",
    "prototyped",
    "published",
    "reduced",
    "refactored",
    "released",
    "reproduced",
    "resolved",
    "reviewed",
    "scaled",
    "shipped",
    "simplified",
    "solved",
    "spearheaded",
    "streamlined",
    "tested",
    "traced",
    "triaged",
    "troubleshot",
    "tuned",
    "upgraded",
    "validated",
    "wired",
    "wrote",
)
_CLAUSE_CONTRIBUTION_VERB_SET = frozenset(_CLAUSE_CONTRIBUTION_VERBS)
_CLAUSE_PREFIX_ADVERBS: tuple[str, ...] = (
    "also",
    "co",
    "independently",
    "individually",
    "jointly",
    "personally",
    "separately",
    "solely",
    "subsequently",
    "then",
)
_CLAUSE_PREFIX_ADVERB_SET = frozenset(_CLAUSE_PREFIX_ADVERBS)
_CLAUSE_VERB_ALTERNATION = "|".join(
    sorted((re.escape(v) for v in _CLAUSE_CONTRIBUTION_VERBS), key=len, reverse=True)
)
_CLAUSE_ADV_ALTERNATION = "|".join(
    sorted((re.escape(a) for a in _CLAUSE_PREFIX_ADVERBS), key=len, reverse=True)
)
_CLAUSE_CONJ_SPLIT_RE = re.compile(
    rf"(?:\s*,\s*and\s+|\s+and\s+)(?=(?:(?:{_CLAUSE_ADV_ALTERNATION})\s+)?(?:{_CLAUSE_VERB_ALTERNATION})\b)",
    re.IGNORECASE,
)
_CLAUSE_SERIAL_COMMA_SPLIT_RE = re.compile(
    rf"\s*,\s+(?=(?:(?:{_CLAUSE_ADV_ALTERNATION})\s+)?(?:{_CLAUSE_VERB_ALTERNATION})\b)",
    re.IGNORECASE,
)
_CLAUSE_DANGLING_TAIL_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "our",
        "their",
        "its",
        "with",
        "using",
        "via",
        "for",
        "of",
        "to",
        "in",
        "on",
        "by",
        "from",
        "into",
        "over",
        "under",
        "and",
        "or",
    }
)
_CLAUSE_TRAILING_PUNCT_RE = re.compile(r"[,;\.\s]+$")
_CLAUSE_LEADING_PUNCT_RE = re.compile(r"^[,;\s]+")


def scope_key(project_id: str, category: str, scope: str) -> str:
    """Return canonical deterministic map key for a ``(project, category, scope)`` cell."""
    return f"{project_id}::{category}::{scope}"


def _empty_criterion(
    level: SkillLevel,
    criterion_name: str,
    rationale: str = "Criterion has not yet been probed in interview turns.",
) -> LevelCriterionRecord:
    return LevelCriterionRecord(
        level=level,
        criterion_name=criterion_name,  # type: ignore[arg-type]
        status="not_assessed",
        null_reason="not_assessed",
        supporting_link_ids=[],
        rationale=rationale,
    )


def default_contribution_process_assessment(
    *,
    project_id: str,
    contribution_category: str,
    contribution_scope: str,
    participation_mode: ParticipationMode = "unclear",
) -> ContributionProcessAssessment:
    """Create an initial unassessed ``ContributionProcessAssessment`` for one scope."""
    return ContributionProcessAssessment(
        project_id=project_id,
        contribution_category=contribution_category,
        contribution_scope=contribution_scope,
        participation_mode=participation_mode,
        level_1_what=_empty_criterion(1, "what"),
        level_2_how=_empty_criterion(2, "how"),
        level_3_why=_empty_criterion(3, "why"),
        level_4_historical_evolution=_empty_criterion(4, "historical_evolution"),
        uncapped_level=0,
        demonstrated_process_level=0,
        null_reason="not_assessed",
        applied_caps=[],
        rationale=(
            "Per-(project, category, scope) D1 process assessment initialized; "
            "no process evidence has been evaluated yet."
        ),
    )


def default_attribution_assessment(
    *,
    project_id: str,
    contribution_category: str,
    contribution_scope: str,
    participation_mode: ParticipationMode = "unclear",
    participating_claim_ids: Sequence[str] = (),
) -> AttributionConfidenceAssessment:
    """Create an initial ``inconclusive`` attribution assessment for one scope."""
    return AttributionConfidenceAssessment(
        project_id=project_id,
        contribution_category=contribution_category,
        contribution_scope=contribution_scope,
        participation_mode=participation_mode,
        state="inconclusive",
        sufficiency_status="insufficient_or_open",
        null_or_inconclusive_reason="insufficient_independent_corroboration",
        participating_claim_ids=sorted(set(participating_claim_ids)),
        corroboration_candidate_link_ids=[],
        implementation_only_link_ids=[],
        derived_or_self_only_link_ids=[],
        contradiction_records=[],
        unresolved_conflict_ids=[],
        rationale=(
            "Attribution defaults conservatively to inconclusive; code/build/commit/"
            "Git-identity/self-reports cannot prove personal authorship alone."
        ),
    )


# ---------------------------------------------------------------------------
# D4 Project Relevance State Derivation
# ---------------------------------------------------------------------------


def derive_project_relevance_context(
    matched_record: MatchedProjectRecord,
    profile: ProjectProfile | None,
    relevance_record: ProjectRelevanceRecord | None,
    *,
    zero_repo_fallback_used: bool = False,
) -> ProjectAssessmentContext:
    """Derive conservative D4 ``ProjectRelevanceState`` from inspected evidence only."""
    proj = matched_record.project
    limits = tuple(profile.repository.limits) if profile is not None else ()
    has_git = bool(profile.repository.git.available) if profile is not None else False
    has_repo_artifacts = (
        profile is not None
        and (
            profile.repository.parsed_file_count > 0
            or bool(profile.symbols)
            or bool(profile.decisions)
        )
    )
    matched_reqs = relevance_record.matched_requirement_count if relevance_record is not None else 0
    total_reqs = relevance_record.total_requirement_count if relevance_record is not None else 0
    verified_facts = relevance_record.verified_fact_count if relevance_record is not None else 0

    if proj.match_status == "ambiguous":
        rel_state: ProjectRelevanceState = "ambiguous"
        note = "Project matched multiple candidate repositories ambiguously (D4 ambiguous)."
    elif proj.match_status == "unmatched":
        if zero_repo_fallback_used:
            rel_state = "resume_only_fallback"
            note = "No repository matched; retained strictly under D4 resume_only_fallback."
        else:
            rel_state = "unmatched"
            note = "No supplied repository matched this resume project (D4 unmatched)."
    else:
        has_analysis_blocker = (
            profile is None
            or profile.truncated
            or "broken" in limits
            or "timeout" in limits
            or "truncated" in limits
            or (
                "limited_analysis" in limits
                and (profile.repository.parsed_file_count == 0 or matched_reqs == 0)
            )
            or ("unsupported_language" in limits and matched_reqs == 0)
            or total_reqs == 0
            or verified_facts == 0
        )
        # Note: 'no_git' alone does NOT block static code verification (B-03).
        if has_analysis_blocker:
            rel_state = "inconclusive_verification"
            note = (
                "Matched project retained as D4 inconclusive_verification due to missing JD "
                "requirements, zero verified repo facts, or repository analysis limits."
            )
        elif matched_reqs > 0:
            rel_state = "matched_and_relevant"
            note = (
                f"Matched repository has clean verification and {matched_reqs}/{total_reqs} "
                "matched JD requirement(s)."
            )
        else:
            rel_state = "matched_but_irrelevant"
            note = (
                f"Matched repository has clean verification ({verified_facts} verified facts) "
                f"with 0/{total_reqs} overlapping JD requirements."
            )

    return ProjectAssessmentContext(
        project_id=proj.project_id,
        project_name=proj.name,
        repo_name=proj.repo_name,
        match_status=proj.match_status,
        relevance_state=rel_state,
        build_status=proj.build_status,
        repo_limits=sorted(set(limits)),
        has_git_history=has_git,
        has_repo_artifacts=has_repo_artifacts,
        matched_requirement_count=matched_reqs,
        total_requirement_count=total_reqs,
        verified_fact_count=verified_facts,
        evidence_quality_note=note,
    )


# ---------------------------------------------------------------------------
# Claim Initialization & Provenance Linking
# ---------------------------------------------------------------------------


def classify_contribution_category(
    claim_text: str,
    *,
    parent_bullet_text: str | None = None,
    evidence_items: Sequence[EvidenceItem] = (),
) -> str | None:
    """Conservatively classify an optional B-09 contribution category without inventing one.

    - Uses only illustrative B-09 categories (``implementation``, ``integration``,
      ``debugging``, ``design``, ``testing``, ``technical_coordination``,
      ``substantive_technical_review``).
    - Preserves ``None`` when phrasing is ambiguous, spans multiple categories, or reflects
      non-contribution assertions (such as standalone metrics, outcomes, or skill lists).
    - Never uses T-3.2 ``claim_type`` as category, and never maps categories to D1 levels 1..4
      or authorship confidence.
    """
    _ = parent_bullet_text, evidence_items  # reserved for future verified structural signals
    norm = normalize(claim_text)
    if not norm:
        return None

    matched: set[str] = set()
    if _B09_TESTING_RE.search(norm):
        matched.add("testing")
    if _B09_DEBUGGING_RE.search(norm):
        matched.add("debugging")

    # Strip "integration test*" phrases before checking standalone integration.
    no_int_tests = re.sub(r"\bintegration[- ]tests?\b", " ", norm, flags=re.IGNORECASE)
    if _B09_INTEGRATION_RE.search(no_int_tests):
        matched.add("integration")

    if _B09_REVIEW_RE.search(norm):
        matched.add("substantive_technical_review")
    if _B09_COORDINATION_RE.search(norm):
        matched.add("technical_coordination")

    # Strip review phrases before checking standalone design.
    no_reviews = re.sub(
        r"\b(?:code|design|pr|peer|technical|architecture)\s+reviews?\b",
        " ",
        norm,
        flags=re.IGNORECASE,
    )
    if _B09_DESIGN_RE.search(no_reviews):
        matched.add("design")

    # Mask single-category verb+target wrappers so "wrote unit tests" stays "testing",
    # "implemented OAuth integration" stays "integration", and "wrote code reviews" stays review,
    # while true compound bullets ("Built API and wrote unit tests") trigger both -> None.
    residual = _B09_TESTING_PHRASE_MASK_RE.sub(" ", norm)
    residual = _B09_INTEGRATION_PHRASE_MASK_RE.sub(" ", residual)
    residual = _B09_REVIEW_PHRASE_MASK_RE.sub(" ", residual)
    residual = _B09_DESIGN_PHRASE_MASK_RE.sub(" ", residual)
    if _B09_IMPLEMENTATION_VERB_RE.search(residual):
        after_verb = _B09_IMPLEMENTATION_VERB_RE.sub(" ", residual).strip()
        if after_verb and not _B09_GENERIC_NON_IMPL_OBJECT_RE.match(after_verb):
            matched.add("implementation")

    if len(matched) == 1:
        cat = next(iter(matched))
        if cat in B09_ILLUSTRATIVE_CATEGORIES:
            return cat
    return None


def classify_participation_mode(claim_text: str) -> tuple[ParticipationMode, str | None]:
    """Classify individual vs shared vs unclear participation conservatively.

    Never treats action verbs such as ``built``, ``implemented``, ``designed``, ``created``,
    or ``led`` as proof of individual authorship. Mixed individual/shared wording remains
    ``"unclear"`` until later clause decomposition isolates scopes.
    """
    norm = normalize(claim_text)
    if not norm:
        return "unclear", None

    has_shared = any(pat.search(norm) for pat in _SHARED_PARTICIPATION_PATTERNS)
    has_individual = any(pat.search(norm) for pat in _INDIVIDUAL_PARTICIPATION_PATTERNS)

    cand_span: str | None = None
    span_match = _CANDIDATE_ATTRIBUTION_SPAN_RE.search(norm)
    if span_match is not None:
        raw_span = span_match.group(0).strip(" ,.;:")
        split_match = _COLLAB_SPLIT_RE.search(raw_span)
        if split_match is not None:
            raw_span = raw_span[: split_match.start()].strip(" ,.;:")
        if raw_span and len(raw_span) >= 8:
            cand_span = raw_span

    if has_shared and has_individual:
        return "unclear", cand_span
    if has_shared:
        return "shared", cand_span
    if has_individual:
        return "individual", cand_span
    return "unclear", None


def build_deterministic_contribution_scope(
    *,
    project_id: str,
    claim_id: str,
    proposition_id: str,
    claim_text: str,
    repo_name: str | None = None,
) -> str:
    """Build a deterministic, non-colliding scope identity pairing a readable slug + digest."""
    tokens = _SCOPE_SLUG_TOKEN_RE.findall(normalize(claim_text).lower())
    slug_parts: list[str] = []
    cur_len = 0
    for tok in tokens:
        add_len = len(tok) + (1 if slug_parts else 0)
        if cur_len + add_len > 40:
            break
        slug_parts.append(tok)
        cur_len += add_len
    label_slug = "_".join(slug_parts) or "claim"
    scope_digest = content_hash_id(
        {
            "project_id": project_id,
            "claim_id": claim_id,
            "proposition_id": proposition_id,
            "repo_name": repo_name or "",
        }
    )
    return f"{label_slug}#{scope_digest}"


def _clean_clause_fragment(text: str) -> str:
    norm = normalize(text)
    cleaned = _CLAUSE_LEADING_PUNCT_RE.sub("", norm)
    cleaned = _CLAUSE_TRAILING_PUNCT_RE.sub("", cleaned)
    return cleaned.strip()


def _is_valid_contribution_clause(clause: str) -> bool:
    """Return True only when ``clause`` expresses an action verb plus a concrete object."""
    cleaned = _clean_clause_fragment(clause)
    if not cleaned:
        return False
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned.lower())
    if len(tokens) < 2:
        return False
    if tokens[-1] in _CLAUSE_DANGLING_TAIL_WORDS:
        return False

    # Look for an explicit contribution verb near the clause start (allowing optional
    # pronoun + manner/sequence adverb, e.g. "I personally implemented ...").
    verb_idx: int | None = None
    scan_limit = min(4, len(tokens))
    for i in range(scan_limit):
        tok = tokens[i]
        if tok in _CLAUSE_CONTRIBUTION_VERB_SET:
            # Ensure everything before the verb is only a harmless subject/adverb prefix.
            prefix_ok = all(
                p in _CLAUSE_PREFIX_ADVERB_SET or p == "i" for p in tokens[:i]
            )
            if prefix_ok:
                verb_idx = i
                break
    if verb_idx is None:
        return False

    # Require at least one concrete non-dangling content word after the verb so
    # shared-object compounds like "Designed and implemented X" never split.
    remainder = [t for t in tokens[verb_idx + 1 :] if t not in _CLAUSE_PREFIX_ADVERB_SET]
    if not remainder:
        return False
    if len(remainder) == 1 and remainder[0] in _CLAUSE_DANGLING_TAIL_WORDS:
        return False
    return True


def _split_conjunction_and_serial_clauses(segment: str) -> list[str]:
    """Conservatively split a semicolon-free segment on coordinated/serial action clauses."""
    conj_parts = _CLAUSE_CONJ_SPLIT_RE.split(segment)
    # Collapse any invalid split piece back onto its neighbor so shared-object verb
    # pairs ("Designed and implemented Redis") remain intact.
    if len(conj_parts) > 1:
        merged_conj: list[str] = []
        idx = 0
        while idx < len(conj_parts):
            part = _clean_clause_fragment(conj_parts[idx])
            if not _is_valid_contribution_clause(part):
                return [segment]
            merged_conj.append(part)
            idx += 1
    else:
        merged_conj = [segment]

    # Only expand comma-separated serial clauses when explicit conjunction splitting also
    # established coordinated contribution clauses (or every serial split part is a valid VP)
    # so adjectival lists like "fast, automated recovery" are never mistaken for clauses.
    if len(merged_conj) < 2:
        return merged_conj

    final_parts: list[str] = []
    for part_idx, part in enumerate(merged_conj):
        if part_idx < len(merged_conj) - 1:
            serial = _CLAUSE_SERIAL_COMMA_SPLIT_RE.split(part)
            cleaned_serial = [_clean_clause_fragment(s) for s in serial if _clean_clause_fragment(s)]
            if len(cleaned_serial) >= 2 and all(
                _is_valid_contribution_clause(s) for s in cleaned_serial
            ):
                final_parts.extend(cleaned_serial)
                continue
        final_parts.append(part)
    return final_parts


def _decompose_compound_claim_with_status(claim_text: str) -> tuple[tuple[str, ...], bool]:
    """Return ``(deduped_clauses, was_split)`` under conservative B-18/B-19 rules."""
    cleaned_full = _clean_clause_fragment(claim_text)
    if not cleaned_full:
        return (), False

    # Stage 1: Split on semicolons only when every piece is a valid contribution clause.
    if ";" in cleaned_full:
        semi_parts = [_clean_clause_fragment(p) for p in cleaned_full.split(";")]
        semi_parts = [p for p in semi_parts if p]
        if len(semi_parts) >= 2 and all(_is_valid_contribution_clause(p) for p in semi_parts):
            raw_clauses: list[str] = []
            for sp in semi_parts:
                raw_clauses.extend(_split_conjunction_and_serial_clauses(sp))
        else:
            raw_clauses = _split_conjunction_and_serial_clauses(cleaned_full)
    else:
        raw_clauses = _split_conjunction_and_serial_clauses(cleaned_full)

    raw_clauses = [_clean_clause_fragment(c) for c in raw_clauses if _clean_clause_fragment(c)]
    if len(raw_clauses) < 2 or not all(_is_valid_contribution_clause(c) for c in raw_clauses):
        return (cleaned_full,), False

    deduped: list[str] = []
    seen_norm: set[str] = set()
    for clause in raw_clauses:
        norm_key = normalize(clause).lower()
        if norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)
        deduped.append(clause)
    return tuple(deduped), True


def decompose_compound_claim_clauses(claim_text: str) -> tuple[str, ...]:
    """Conservatively decompose compound contribution text into distinct action clauses.

    Splits only clear independent action clauses (semicolon-separated action clauses or
    coordinated/serial contribution clauses with distinct action verbs), deduplicating
    identical normalized clauses (B-18 / B-19). Technology lists, single actions with
    multiple technologies, and ambiguous or shared-object verb pairs stay unsplit.
    """
    clauses, _ = _decompose_compound_claim_with_status(claim_text)
    return clauses


def _infer_text_scope_and_mode(
    *,
    project_id: str,
    claim_id: str,
    proposition_id: str,
    quote: str,
    parent_bullet_text: str | None = None,
    evidence_items: Sequence[EvidenceItem] = (),
    repo_name: str | None = None,
) -> tuple[str | None, str, ParticipationMode, str | None]:
    """Extract optional category, deterministic scope ID, participation mode, and explicit attribution span."""
    category = classify_contribution_category(
        quote,
        parent_bullet_text=parent_bullet_text,
        evidence_items=evidence_items,
    )
    mode, candidate_part = classify_participation_mode(quote)
    scope = build_deterministic_contribution_scope(
        project_id=project_id,
        claim_id=claim_id,
        proposition_id=proposition_id,
        claim_text=quote,
        repo_name=repo_name,
    )
    return category, scope, mode, candidate_part


def _infer_claim_scope_and_mode(
    claim: VerifiedClaimRecord,
    *,
    claim_id: str | None = None,
    proposition_id: str | None = None,
    repo_name: str | None = None,
) -> tuple[str | None, str, ParticipationMode, str | None]:
    """Extract optional category, deterministic scope ID, participation mode, and explicit attribution span."""
    quote = claim.claim.quote
    cid = claim_id or claim.claim.claim_id
    prop_id = proposition_id or (
        "prop_" + content_hash_id({"project_id": claim.claim.project_id, "quote": normalize(quote)})
    )
    return _infer_text_scope_and_mode(
        project_id=claim.claim.project_id,
        claim_id=cid,
        proposition_id=prop_id,
        quote=quote,
        parent_bullet_text=claim.parent_bullet_text,
        evidence_items=claim.evidence_items,
        repo_name=repo_name,
    )


def _collect_repo_readme_texts(
    matched: MatchedProjectRecord,
    profiles: Mapping[str, ProjectProfile],
    validation_context: ValidationContext | None,
) -> tuple[str, ...]:
    repo_name = matched.project.repo_name
    if not repo_name or validation_context is None:
        return ()
    profile = profiles.get(repo_name)
    if profile is None:
        return ()
    repo_path = validation_context._repo_paths.get(repo_name)  # noqa: SLF001
    if repo_path is None:
        return ()
    texts: list[str] = []
    for candidate_path in ("README.md", "README.txt", "README"):
        try:
            content = read_main_blob(repo_path, candidate_path, max_bytes=16384)
        except (BlobTooLargeError, GitBlobReadError):
            continue
        if content:
            text = content.decode("utf-8", "replace") if isinstance(content, (bytes, bytearray)) else str(content)
            if text.strip():
                texts.append(text)
    return tuple(texts)


def _get_or_create_scope_assessments(
    state: JudgmentSessionState,
    *,
    project_id: str,
    contribution_category: str,
    contribution_scope: str,
    participation_mode: ParticipationMode = "unclear",
    claim_id: str | None = None,
) -> tuple[ContributionProcessAssessment, AttributionConfidenceAssessment]:
    key = scope_key(project_id, contribution_category, contribution_scope)
    proc = state.contribution_assessments.get(key)
    if proc is None:
        proc = default_contribution_process_assessment(
            project_id=project_id,
            contribution_category=contribution_category,
            contribution_scope=contribution_scope,
            participation_mode=participation_mode,
        )
        state.contribution_assessments[key] = proc

    attr = state.attribution_assessments.get(key)
    if attr is None:
        attr = default_attribution_assessment(
            project_id=project_id,
            contribution_category=contribution_category,
            contribution_scope=contribution_scope,
            participation_mode=participation_mode,
            participating_claim_ids=(claim_id,) if claim_id else (),
        )
        state.attribution_assessments[key] = attr
    elif claim_id and claim_id not in attr.participating_claim_ids:
        attr = attr.model_copy(
            update={
                "participating_claim_ids": sorted({*attr.participating_claim_ids, claim_id}),
            }
        )
        state.attribution_assessments[key] = attr
    return proc, attr


def initialize_claims_and_contexts(
    state: JudgmentSessionState,
    *,
    matched_records: Sequence[MatchedProjectRecord],
    verification: ClaimsVerificationResult | None,
    ranking: RelevanceRankingResult | None,
    profiles: Mapping[str, ProjectProfile],
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    zero_repo_fallback_used: bool = False,
) -> None:
    """Populate initial project contexts, claim tree, provenance, and unassessed dimensions."""
    rel_by_project = ranking.records_by_project if ranking is not None else {}
    ver_by_project = (
        {pv.project.project_id: pv for pv in verification.projects}
        if verification is not None
        else {}
    )
    ledger_by_id = {item.evidence_id: item for item in ledger.items()}
    matched_repo_claims: dict[str, list[tuple[str, str, str, str]]] = {}

    for matched_rec in sorted(matched_records, key=lambda r: r.project.project_id):
        pid = matched_rec.project.project_id
        prof = profiles.get(matched_rec.project.repo_name) if matched_rec.project.repo_name else None
        rel_rec = rel_by_project.get(pid)
        ctx = derive_project_relevance_context(
            matched_rec,
            prof,
            rel_rec,
            zero_repo_fallback_used=zero_repo_fallback_used,
        )
        state.projects[pid] = ctx

        state.understanding_assessments.setdefault(
            pid,
            ProjectUnderstandingAssessment(
                project_id=pid,
                demonstrated_level=0,
                null_reason="not_assessed",
                supporting_link_ids=[],
                rationale="Project understanding initialized to not_assessed.",
            ),
        )
        state.design_reasoning_assessments.setdefault(
            pid,
            DesignReasoningAssessment(
                project_id=pid,
                level_3_why_status="not_assessed",
                level_4_hypothetical_status="not_assessed",
                demonstrated_level=0,
                null_reason="not_assessed",
                hypothetical_adaptations=[],
                supporting_link_ids=[],
                rationale="Design reasoning initialized to not_assessed.",
            ),
        )

        # Register bullet-level OriginalClaimRecords.
        resume_quotes: list[str] = []
        orig_id_by_bullet_quote: dict[str, str] = {}
        for bullet in matched_rec.extracted.bullets:
            resume_quotes.append(bullet.quote)
            orig_id = "orig_" + content_hash_id(
                {"project_id": pid, "bullet_quote": normalize(bullet.quote)}
            )
            orig_id_by_bullet_quote[normalize(bullet.quote)] = orig_id
            state.original_claims.append(
                OriginalClaimRecord(
                    original_claim_id=orig_id,
                    project_id=pid,
                    source_origin="candidate_resume",
                    raw_text=bullet.text,
                    source_anchor=bullet.to_resume_anchor(),
                    created_turn=0,
                    decomposition_method="hybrid_mt02_plus_rules",
                )
            )

        readme_texts = _collect_repo_readme_texts(matched_rec, profiles, validation_context)

        pv = ver_by_project.get(pid)
        if pv is None:
            continue

        sorted_crecords = sorted(pv.claim_records, key=lambda item: item.claim.claim_id)
        decomposed_records = [
            (crecord, *_decompose_compound_claim_with_status(crecord.claim.quote))
            for crecord in sorted_crecords
        ]
        # Seed normalized quotes of unsplit single-clause claims first so compound splitting
        # never overrides or collides with an already-isolated T-3.2 claim regardless of hash order.
        seen_project_clause_norms: set[str] = {
            normalize(crecord.claim.quote).lower()
            for crecord, _clauses, was_split in decomposed_records
            if not was_split
        }
        for crecord, clauses, was_compound_split in decomposed_records:
            bullet_norm = normalize(crecord.parent_bullet_quote)
            orig_id = orig_id_by_bullet_quote.get(bullet_norm)
            if orig_id is None:
                orig_id = "orig_" + content_hash_id(
                    {"project_id": pid, "bullet_quote": bullet_norm or crecord.claim.claim_id}
                )
                orig_id_by_bullet_quote[bullet_norm] = orig_id
                state.original_claims.append(
                    OriginalClaimRecord(
                        original_claim_id=orig_id,
                        project_id=pid,
                        source_origin="candidate_resume",
                        raw_text=crecord.parent_bullet_text or crecord.claim.quote,
                        source_anchor=ResumeAnchor(quote=crecord.claim.quote),
                        created_turn=0,
                        decomposition_method=(
                            "hybrid_mt02_plus_rules"
                            if crecord.atomized_via == "mt02"
                            else "deterministic_fallback"
                        ),
                    )
                )

            if was_compound_split:
                # Preserve parent T-3.2 ledger provenance under orig_id without inheriting parent
                # verification states or copying code/build evidence links onto split child claims.
                for ev_id in crecord.claim.evidence_ids:
                    ev_item = ledger_by_id.get(ev_id)
                    if ev_item is None:
                        continue
                    for idx, anc in enumerate(ev_item.anchors):
                        if isinstance(anc, CodeAnchor):
                            ledger_origin = f"{pid}:{ev_id}:a{idx}:code:{anc.repo}:{anc.path}"
                        elif isinstance(anc, CommitAnchor):
                            ledger_origin = f"{pid}:{ev_id}:a{idx}:commit:{anc.repo}:{anc.commit}"
                        elif isinstance(anc, BuildAnchor):
                            ledger_origin = f"{pid}:{ev_id}:a{idx}:build:{anc.repo}"
                        else:
                            ledger_origin = f"{pid}:{ev_id}:a{idx}"
                        register_evidence_provenance(
                            state,
                            anchor=anc,
                            evidence_id=ev_id,
                            origin_entity=ledger_origin,
                            validation_context=validation_context,
                            in_brief=True,
                            claim_id=orig_id,
                            readme_texts=readme_texts,
                            resume_texts=resume_quotes,
                        )

                for clause_idx, clause_text in enumerate(clauses):
                    clause_norm = normalize(clause_text).lower()
                    if clause_norm in seen_project_clause_norms:
                        continue
                    seen_project_clause_norms.add(clause_norm)

                    child_claim_id = "clm_" + content_hash_id(
                        {
                            "project_id": pid,
                            "parent_claim_id": crecord.claim.claim_id,
                            "original_claim_id": orig_id,
                            "clause_index": clause_idx,
                            "quote": normalize(clause_text),
                        }
                    )
                    prop_id = "prop_" + content_hash_id(
                        {"project_id": pid, "quote": normalize(clause_text)}
                    )
                    category, scope, mode, cand_attr = _infer_text_scope_and_mode(
                        project_id=pid,
                        claim_id=child_claim_id,
                        proposition_id=prop_id,
                        quote=clause_text,
                        parent_bullet_text=crecord.parent_bullet_text,
                        evidence_items=(),
                        repo_name=matched_rec.project.repo_name,
                    )
                    cat_key = category or DEFAULT_SCOPE_CATEGORY
                    state.atomic_claims.append(
                        AtomicClaimRecord(
                            claim_id=child_claim_id,
                            parent_claim_id=orig_id,
                            original_claim_id=orig_id,
                            project_id=pid,
                            proposition_id=prop_id,
                            claim_text=clause_text,
                            claim_type=crecord.claim.claim_type,
                            contribution_category=category,
                            contribution_scope=scope,
                            participation_mode=mode,
                            candidate_specific_attribution=cand_attr,
                            supersedes_claim_id=None,
                            active=True,
                            decomposition_validated=True,
                            # Parent MT-03 verification cannot establish individual split clauses.
                            upstream_state="unclear",
                        )
                    )
                    _get_or_create_scope_assessments(
                        state,
                        project_id=pid,
                        contribution_category=cat_key,
                        contribution_scope=scope,
                        participation_mode=mode,
                        claim_id=child_claim_id,
                    )
                    if matched_rec.project.match_status == "matched" and matched_rec.project.repo_name:
                        matched_repo_claims.setdefault(matched_rec.project.repo_name, []).append(
                            (pid, cat_key, scope, child_claim_id)
                        )
                continue

            prop_id = "prop_" + content_hash_id(
                {"project_id": pid, "quote": normalize(crecord.claim.quote)}
            )
            category, scope, mode, cand_attr = _infer_claim_scope_and_mode(
                crecord,
                claim_id=crecord.claim.claim_id,
                proposition_id=prop_id,
                repo_name=matched_rec.project.repo_name,
            )
            cat_key = category or DEFAULT_SCOPE_CATEGORY
            state.atomic_claims.append(
                AtomicClaimRecord(
                    claim_id=crecord.claim.claim_id,
                    parent_claim_id=orig_id,
                    original_claim_id=orig_id,
                    project_id=pid,
                    proposition_id=prop_id,
                    claim_text=crecord.claim.quote,
                    claim_type=crecord.claim.claim_type,
                    contribution_category=category,
                    contribution_scope=scope,
                    participation_mode=mode,
                    candidate_specific_attribution=cand_attr,
                    supersedes_claim_id=None,
                    active=True,
                    decomposition_validated=True,
                    upstream_state=crecord.claim.state,
                )
            )
            _proc, attr = _get_or_create_scope_assessments(
                state,
                project_id=pid,
                contribution_category=cat_key,
                contribution_scope=scope,
                participation_mode=mode,
                claim_id=crecord.claim.claim_id,
            )

            # Register T-3.2 ledger evidence provenance strictly separating existence vs authorship.
            impl_links = list(attr.implementation_only_link_ids)
            self_links = list(attr.derived_or_self_only_link_ids)
            for ev_id in crecord.claim.evidence_ids:
                ev_item = ledger_by_id.get(ev_id)
                if ev_item is None:
                    continue
                for idx, anc in enumerate(ev_item.anchors):
                    if isinstance(anc, CodeAnchor):
                        ledger_origin = f"{pid}:{ev_id}:a{idx}:code:{anc.repo}:{anc.path}"
                    elif isinstance(anc, CommitAnchor):
                        ledger_origin = f"{pid}:{ev_id}:a{idx}:commit:{anc.repo}:{anc.commit}"
                    elif isinstance(anc, BuildAnchor):
                        ledger_origin = f"{pid}:{ev_id}:a{idx}:build:{anc.repo}"
                    else:
                        ledger_origin = f"{pid}:{ev_id}:a{idx}"
                    prov = register_evidence_provenance(
                        state,
                        anchor=anc,
                        evidence_id=ev_id,
                        origin_entity=ledger_origin,
                        validation_context=validation_context,
                        in_brief=True,
                        claim_id=crecord.claim.claim_id,
                        readme_texts=readme_texts,
                        resume_texts=resume_quotes,
                    )
                    cap: EpistemicCapability = (
                        prov.epistemic_capabilities[0]
                        if prov.epistemic_capabilities
                        else "component_existence"
                    )
                    rel_status = (
                        "topically_bound"
                        if (crecord.selected_excerpt_id and not isinstance(anc, ResumeAnchor))
                        else "unverified"
                    )
                    if not prov.structural_valid:
                        sem_rel = "unverified"
                    elif crecord.mt03_label == "supports" and not isinstance(anc, ResumeAnchor):
                        sem_rel = "model_labeled_supports"
                    else:
                        sem_rel = "relevant_neutral"

                    link = append_unique_link(
                        state,
                        build_evidence_claim_link(
                            prov,
                            evidence_id=ev_id,
                            claim_id=crecord.claim.claim_id,
                            project_id=pid,
                            contribution_category=category,
                            contribution_scope=scope,
                            proposition_id=prop_id,
                            dimension="attribution_confidence",
                            epistemic_capability=cap,
                            semantic_relevance=rel_status,
                            semantic_relation=sem_rel,
                            contradiction_status="none",
                            validation_method="t3_2_claim_verification_structural",
                            rationale=(
                                "Code/build/commit/resume anchors tracked structurally; existence "
                                "on main or self-report does not establish personal attribution."
                            ),
                        ),
                    )
                    if prov.independence_status in ("self_reported_only", "derived_or_duplicated", "identity_metadata_only"):
                        if link.link_id not in self_links:
                            self_links.append(link.link_id)
                    else:
                        if link.link_id not in impl_links:
                            impl_links.append(link.link_id)

            if matched_rec.project.match_status == "matched" and matched_rec.project.repo_name:
                matched_repo_claims.setdefault(matched_rec.project.repo_name, []).append(
                    (pid, cat_key, scope, crecord.claim.claim_id)
                )

            key = scope_key(pid, cat_key, scope)
            state.attribution_assessments[key] = state.attribution_assessments[key].model_copy(
                update={
                    "implementation_only_link_ids": sorted(set(impl_links)),
                    "derived_or_self_only_link_ids": sorted(set(self_links)),
                }
            )

    # Wire repository Git identity metadata deterministically for every supplied profile
    # without elevating attribution confidence or adding independent corroboration (B-08 / B-13).
    for repo_name in sorted(profiles.keys()):
        prof = profiles[repo_name]
        git_facts = prof.repository.git if prof is not None else None
        linked_targets = matched_repo_claims.get(repo_name, ())
        if not linked_targets:
            register_repo_git_metadata_provenance(
                state,
                repo_name=repo_name,
                git_facts=git_facts,
                validation_context=validation_context,
                claim_id=None,
            )
            continue

        for claim_pid, cat_key, scope, claim_id in linked_targets:
            git_provs = register_repo_git_metadata_provenance(
                state,
                repo_name=repo_name,
                git_facts=git_facts,
                validation_context=validation_context,
                claim_id=claim_id,
            )
            if not git_provs:
                continue
            key = scope_key(claim_pid, cat_key, scope)
            attr = state.attribution_assessments.get(key)
            if attr is None:
                continue
            self_links = list(attr.derived_or_self_only_link_ids)
            prop_id = next(
                (c.proposition_id for c in state.atomic_claims if c.claim_id == claim_id),
                f"prop_{claim_id}",
            )
            for prov in git_provs:
                link = append_unique_link(
                    state,
                    build_evidence_claim_link(
                        prov,
                        evidence_id=None,
                        claim_id=claim_id,
                        project_id=claim_pid,
                        contribution_category=None if cat_key == DEFAULT_SCOPE_CATEGORY else cat_key,
                        contribution_scope=scope,
                        proposition_id=prop_id,
                        dimension="attribution_confidence",
                        epistemic_capability="component_existence",
                        semantic_relevance="unverified",
                        semantic_relation="relevant_neutral",
                        contradiction_status="none",
                        validation_method="t5_1_stage3a1_git_metadata_structural",
                        rationale=(
                            "Repository Git identity metadata tracked structurally as "
                            "identity_metadata_only (never independent authorship corroboration, B-08/B-13)."
                        ),
                    ),
                )
                if link.link_id not in self_links:
                    self_links.append(link.link_id)
            state.attribution_assessments[key] = attr.model_copy(
                update={"derived_or_self_only_link_ids": sorted(set(self_links))}
            )


# ---------------------------------------------------------------------------
# Non-Destructive Clarification & Correction History (B-20, B-21, D3)
# ---------------------------------------------------------------------------


def _build_clarification_superseding_claim(
    state: JudgmentSessionState,
    *,
    project_id: str,
    target_claim: AtomicClaimRecord,
    turn_index: int,
    clarification_text: str,
    normalized_updated_scope: str,
    updated_category: str | None = None,
    updated_participation_mode: ParticipationMode | None = None,
    repo_name: str | None = None,
) -> AtomicClaimRecord:
    """Build deterministic superseding ``AtomicClaimRecord`` re-running Stage 3A-2A classifiers."""
    classified_category = classify_contribution_category(clarification_text)
    if updated_category is not None:
        if updated_category not in B09_ILLUSTRATIVE_CATEGORIES:
            raise ValueError(
                f"Unsupported updated_category {updated_category!r}; must be one of B-09 illustrative categories"
            )
        new_category: str | None = updated_category
    else:
        new_category = classified_category

    classified_mode, classified_cand_attr = classify_participation_mode(clarification_text)
    new_mode: ParticipationMode = (
        updated_participation_mode
        if updated_participation_mode is not None
        else classified_mode
    )

    resolved_repo = (
        repo_name
        if repo_name is not None
        else (state.projects[project_id].repo_name if project_id in state.projects else None)
    )
    new_prop_id = "prop_" + content_hash_id(
        {
            "project_id": target_claim.project_id,
            "supersedes": target_claim.claim_id,
            "quote": normalize(clarification_text),
            "updated_scope": normalized_updated_scope,
        }
    )
    new_claim_id = "clm_" + content_hash_id(
        {
            "project_id": target_claim.project_id,
            "supersedes": target_claim.claim_id,
            "original_claim_id": target_claim.original_claim_id,
            "turn_index": turn_index,
            "proposition_id": new_prop_id,
        }
    )
    new_scope = build_deterministic_contribution_scope(
        project_id=target_claim.project_id,
        claim_id=new_claim_id,
        proposition_id=new_prop_id,
        claim_text=normalized_updated_scope,
        repo_name=resolved_repo,
    )
    return AtomicClaimRecord(
        claim_id=new_claim_id,
        parent_claim_id=target_claim.claim_id,
        original_claim_id=target_claim.original_claim_id,
        project_id=target_claim.project_id,
        proposition_id=new_prop_id,
        claim_text=clarification_text,
        claim_type=target_claim.claim_type,
        contribution_category=new_category,
        contribution_scope=new_scope,
        participation_mode=new_mode,
        candidate_specific_attribution=classified_cand_attr,
        supersedes_claim_id=target_claim.claim_id,
        active=True,
        decomposition_validated=True,
        # Clarification statements never serve as independent verification for the new scope.
        upstream_state="unclear",
    )


def _assert_consistent_existing_claim(
    existing: AtomicClaimRecord,
    expected: AtomicClaimRecord,
    *,
    event_id: str,
) -> None:
    """Verify an existing superseding claim matches expected content fields (ignoring later active flag)."""
    mismatch = (
        existing.parent_claim_id != expected.parent_claim_id
        or existing.original_claim_id != expected.original_claim_id
        or existing.project_id != expected.project_id
        or existing.proposition_id != expected.proposition_id
        or existing.claim_text != expected.claim_text
        or existing.contribution_category != expected.contribution_category
        or existing.contribution_scope != expected.contribution_scope
        or existing.participation_mode != expected.participation_mode
        or existing.candidate_specific_attribution != expected.candidate_specific_attribution
        or existing.supersedes_claim_id != expected.supersedes_claim_id
        or existing.upstream_state != expected.upstream_state
    )
    if mismatch:
        raise ValueError(
            f"Conflicting superseding claim state for clarification event_id {event_id!r}"
        )


def _register_clarification_anchor_provenance(
    state: JudgmentSessionState,
    *,
    project_id: str,
    event_id: str,
    turn_index: int,
    clarification_anchor: AnswerAnchor,
    affected_claim: AtomicClaimRecord | None,
    resolution_status: str,
    validation_context: ValidationContext | None,
) -> None:
    """Track clarification anchor strictly as self_reported_only without fabricating valid provenance."""
    structural_valid, _reason = structural_validate_anchor(
        clarification_anchor,
        validation_context,
        in_brief=False,
    )
    if validation_context is not None and not structural_valid:
        # Invalid anchor against supplied validation_context: retain text & event without provenance.
        return

    claim_id = affected_claim.claim_id if affected_claim is not None else None
    prov = register_evidence_provenance(
        state,
        anchor=clarification_anchor,
        evidence_id=None,
        origin_entity=f"{project_id}:clarification:{event_id}:t{clarification_anchor.turn}",
        validation_context=validation_context,
        in_brief=False,
        claim_id=claim_id,
        source_origin_override="candidate_clarification",
        resume_texts=(),
        is_clarification=True,
    )
    if not prov.structural_valid or affected_claim is None:
        # Do not create structural_valid=True links or corroboration when unvalidated.
        return

    cat_key = affected_claim.contribution_category or DEFAULT_SCOPE_CATEGORY
    link = append_unique_link(
        state,
        build_evidence_claim_link(
            prov,
            evidence_id=None,
            claim_id=affected_claim.claim_id,
            project_id=project_id,
            contribution_category=affected_claim.contribution_category,
            contribution_scope=affected_claim.contribution_scope,
            proposition_id=affected_claim.proposition_id,
            dimension="attribution_confidence",
            epistemic_capability="candidate_understanding",
            semantic_relevance="unverified",
            semantic_relation="relevant_neutral",
            contradiction_status=(
                "unresolved_conflict"
                if resolution_status == "unresolved_material_conflict"
                else "none"
            ),
            validation_method=f"t5_1_clarification_event:{event_id}",
            rationale=(
                f"Clarification anchor for event {event_id} registered as "
                "self_reported_only under B-20/D3 (never corroboration or proof)."
            ),
        ),
    )
    _proc, attr = _get_or_create_scope_assessments(
        state,
        project_id=project_id,
        contribution_category=cat_key,
        contribution_scope=affected_claim.contribution_scope,
        participation_mode=affected_claim.participation_mode,
        claim_id=affected_claim.claim_id,
    )
    skey = scope_key(project_id, cat_key, affected_claim.contribution_scope)
    state.attribution_assessments[skey] = attr.model_copy(
        update={
            "derived_or_self_only_link_ids": sorted(
                {*attr.derived_or_self_only_link_ids, link.link_id}
            )
        }
    )


def record_clarification_event(
    state: JudgmentSessionState,
    *,
    project_id: str,
    target_claim_id: str,
    turn_index: int,
    trigger: str,
    neutral_prompt_text: str,
    clarification_text: str,
    resolution_status: str,
    rationale: str,
    clarification_anchor: AnswerAnchor | None = None,
    updated_scope: str | None = None,
    event_id: str | None = None,
    updated_category: str | None = None,
    updated_participation_mode: ParticipationMode | None = None,
    validation_context: ValidationContext | None = None,
    repo_name: str | None = None,
) -> ClaimClarificationEvent:
    """Append clarification history idempotently without deleting claims or spreading conflicts."""
    target_claim = next((c for c in state.atomic_claims if c.claim_id == target_claim_id), None)
    proposition_id = target_claim.proposition_id if target_claim is not None else f"prop_{target_claim_id}"
    prior_ref = target_claim.claim_text if target_claim is not None else target_claim_id

    prior_anchor: ResumeAnchor | AnswerAnchor | None = None
    orig = next(
        (
            o
            for o in state.original_claims
            if target_claim is not None and o.original_claim_id == target_claim.original_claim_id
        ),
        None,
    )
    if orig is not None:
        prior_anchor = orig.source_anchor
    else:
        prior_event = next(
            (e for e in reversed(state.clarification_events) if e.target_claim_id == target_claim_id),
            None,
        )
        if prior_event is not None:
            prior_anchor = prior_event.clarification_anchor or prior_event.prior_anchor

    normalized_updated_scope = (
        normalize(updated_scope) if updated_scope is not None and updated_scope.strip() else None
    )
    effective_event_id = (
        event_id.strip()
        if event_id is not None and event_id.strip()
        else "clar_"
        + content_hash_id(
            {
                "project_id": project_id,
                "target_claim_id": target_claim_id,
                "turn_index": turn_index,
                "clarification_text": normalize(clarification_text),
            }
        )
    )
    candidate_event = ClaimClarificationEvent(
        event_id=effective_event_id,
        project_id=project_id,
        target_claim_id=target_claim_id,
        proposition_id=proposition_id,
        turn_index=turn_index,
        trigger=trigger,  # type: ignore[arg-type]
        neutral_prompt_text=neutral_prompt_text.replace("\n", " ").replace("\r", " ").strip(),
        expected_fact_disclosed=False,
        prior_statement_ref=prior_ref,
        prior_anchor=prior_anchor,
        clarification_text=clarification_text,
        clarification_anchor=clarification_anchor,
        updated_scope=normalized_updated_scope,
        resolution_status=resolution_status,  # type: ignore[arg-type]
        rationale=rationale,
    )

    expected_superseding: AtomicClaimRecord | None = None
    if target_claim is not None and normalized_updated_scope is not None:
        expected_superseding = _build_clarification_superseding_claim(
            state,
            project_id=project_id,
            target_claim=target_claim,
            turn_index=turn_index,
            clarification_text=clarification_text,
            normalized_updated_scope=normalized_updated_scope,
            updated_category=updated_category,
            updated_participation_mode=updated_participation_mode,
            repo_name=repo_name,
        )

    existing_event = next(
        (ev for ev in state.clarification_events if ev.event_id == effective_event_id),
        None,
    )
    if existing_event is not None:
        if existing_event != candidate_event:
            raise ValueError(
                f"Conflicting clarification event content for existing event_id {effective_event_id!r}"
            )
        if expected_superseding is not None and target_claim is not None:
            if target_claim.active:
                raise ValueError(
                    f"Inconsistent historical claim state for existing event_id {effective_event_id!r}"
                )
            existing_sup = next(
                (c for c in state.atomic_claims if c.claim_id == expected_superseding.claim_id),
                None,
            )
            if existing_sup is None:
                raise ValueError(
                    f"Missing superseding claim for existing event_id {effective_event_id!r}"
                )
            _assert_consistent_existing_claim(
                existing_sup,
                expected_superseding,
                event_id=effective_event_id,
            )
        return existing_event

    if expected_superseding is not None:
        colliding = next(
            (c for c in state.atomic_claims if c.claim_id == expected_superseding.claim_id),
            None,
        )
        if colliding is not None:
            _assert_consistent_existing_claim(
                colliding,
                expected_superseding,
                event_id=effective_event_id,
            )

    state.clarification_events.append(candidate_event)

    affected_claim = target_claim
    if expected_superseding is not None and target_claim is not None:
        for idx, existing in enumerate(state.atomic_claims):
            if existing.claim_id == target_claim.claim_id:
                state.atomic_claims[idx] = existing.model_copy(update={"active": False})
                break
        if not any(c.claim_id == expected_superseding.claim_id for c in state.atomic_claims):
            state.atomic_claims.append(expected_superseding)
        new_cat_key = expected_superseding.contribution_category or DEFAULT_SCOPE_CATEGORY
        _get_or_create_scope_assessments(
            state,
            project_id=project_id,
            contribution_category=new_cat_key,
            contribution_scope=expected_superseding.contribution_scope,
            participation_mode=expected_superseding.participation_mode,
            claim_id=expected_superseding.claim_id,
        )
        affected_claim = expected_superseding

    if clarification_anchor is not None:
        _register_clarification_anchor_provenance(
            state,
            project_id=project_id,
            event_id=effective_event_id,
            turn_index=turn_index,
            clarification_anchor=clarification_anchor,
            affected_claim=affected_claim,
            resolution_status=resolution_status,
            validation_context=validation_context,
        )

    if resolution_status == "unresolved_material_conflict" and affected_claim is not None:
        cat_key = affected_claim.contribution_category or DEFAULT_SCOPE_CATEGORY
        _proc, attr = _get_or_create_scope_assessments(
            state,
            project_id=project_id,
            contribution_category=cat_key,
            contribution_scope=affected_claim.contribution_scope,
            participation_mode=affected_claim.participation_mode,
            claim_id=affected_claim.claim_id,
        )
        conflicts = sorted({*attr.unresolved_conflict_ids, effective_event_id})
        key = scope_key(project_id, cat_key, affected_claim.contribution_scope)
        state.attribution_assessments[key] = attr.model_copy(
            update={
                "state": "inconclusive",
                "sufficiency_status": "unresolved_conflict",
                "null_or_inconclusive_reason": "unresolved_material_conflict",
                "unresolved_conflict_ids": conflicts,
                "rationale": (
                    f"Unresolved material conflict ({effective_event_id}) keeps affected scope "
                    "inconclusive without generalizing to unrelated scopes or projects (B-21)."
                ),
            }
        )

    return candidate_event


# ---------------------------------------------------------------------------
# Per-Turn Semantic Criterion & Scope Routing (Fixes F-01, F-02, F-06)
# ---------------------------------------------------------------------------

_CLAIM_MATCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "built",
        "by",
        "claim",
        "code",
        "configured",
        "created",
        "designed",
        "developed",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "has",
        "have",
        "how",
        "identify",
        "implemented",
        "in",
        "integrated",
        "into",
        "is",
        "it",
        "its",
        "module",
        "of",
        "on",
        "or",
        "our",
        "own",
        "personally",
        "project",
        "set",
        "system",
        "that",
        "the",
        "this",
        "to",
        "up",
        "used",
        "using",
        "was",
        "were",
        "what",
        "where",
        "with",
        "within",
        "wrote",
        "you",
        "your",
    }
)
_SHORT_TECH_TOKENS: frozenset[str] = frozenset(
    {"ai", "c", "c++", "ci", "db", "go", "io", "js", "ml", "os", "ts", "ui"}
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_.+#-]+")
_CriterionName = Literal["what", "how", "why", "historical_evolution"]


def _classify_fact_d1_criteria(
    fact: ExpectedFact,
    *,
    fact_role: str | None = None,
    template_id: str | None = None,
) -> tuple[_CriterionName, ...]:
    """Classify an ExpectedFact into D1 criteria using structured roles & exact patterns.

    Never relies on bare substring checks like ``"commit "``, ``"before"``, or ``"prior"``,
    and never copies ``PlannedQuestion.level`` or ``MT-06`` ``mapped_level``.
    """
    if fact_role is not None:
        if fact_role in ("QT-6:initial_scope", "QT-7:claim_location", "QT-5:commit_problem"):
            return ("what",)
        if fact_role in ("QT-6:initial_failure_debug", "QT-7:claim_setup"):
            return ("how",)
        if fact_role == "QT-7:resume_only_both":
            return ("what", "how")
        if fact_role == "QT-5:prior_behavior":
            return ("historical_evolution",)
        if fact_role in ("QT-3:design_rationale", "QT-3:design_tradeoff"):
            return ("why",)
        if fact_role.startswith(("QT-1:", "QT-2:", "QT-4:", "QT-8:")):
            return ()

    lower = normalize(fact.text).lower()

    # Exact structural recognition matching real pool_builder.py ExpectedFact templates:
    # QT-6 initial_scope ("Describe what the initial version of ... supported.")
    if "initial version" in lower or "initial working version" in lower:
        return ("what",)
    # QT-6 initial_failure_debug ("Describe an early bug or implementation obstacle...")
    if "early bug" in lower or "implementation obstacle" in lower or "broke first" in lower:
        return ("how",)
    # QT-5 prior_behavior ("Explain how ... differed prior to commit ...")
    if (
        "differed prior to commit" in lower
        or "historically evolved" in lower
        or "actual contribution evolved" in lower
        or "implementation evolved" in lower
        or "evolved across commits" in lower
        or "evolved over commits" in lower
    ):
        return ("historical_evolution",)
    # QT-5 commit_problem ("Describe the problem addressed in ... at commit ...")
    if "problem addressed in " in lower:
        return ("what",)
    # QT-7 resume-only fallback ("Explain where and how ... was used...")
    if "explain where and how " in lower:
        return ("what", "how")
    # QT-7 repo-grounded claim_location & claim_setup
    if lower.startswith("identify where ") and " is implemented " in lower:
        return ("what",)
    if lower.startswith("explain how ") and (
        " was configured" in lower or " was integrated" in lower
    ):
        return ("how",)

    # Conservative ad-hoc personal-contribution patterns (only if explicitly candidate-scoped).
    if template_id is None:
        if any(
            cue in lower
            for cue in (
                "what you personally contributed",
                "what did you personally",
                "personally implemented",
                "personally built",
            )
        ):
            return ("what",)
        if any(
            cue in lower
            for cue in (
                "how you implemented",
                "how you set up",
                "how you debugged",
                "how you performed",
            )
        ):
            return ("how",)
        if any(
            cue in lower
            for cue in (
                "why you chose",
                "why you made",
                "your trade-off decision",
            )
        ):
            return ("why",)

    return ()


def _mark_turn_unassigned(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
    reason: str,
) -> None:
    """Record an ambiguous/unroutable turn cleanly without corrupting any claim or dimension."""
    if turn_record.turn_index not in state.unassigned_turn_evaluations:
        state.unassigned_turn_evaluations.append(turn_record.turn_index)
    for idx, existing in enumerate(state.turn_history):
        if existing.turn_index == turn_record.turn_index:
            state.turn_history[idx] = existing.model_copy(
                update={"unassigned_reason": reason}
            )
            break


def _has_valid_candidate_answer_evidence(
    turn_record: TurnEvaluationRecord,
    links: Sequence[EvidenceClaimLink],
) -> bool:
    """Require actual substantive candidate explanation + structurally valid link when links exist."""
    if (
        turn_record.fallback_used
        or turn_record.non_evidentiary
        or turn_record.answer_status != "answered"
        or turn_record.evaluation is None
        or turn_record.evaluation.specificity == "no_answer"
    ):
        return False
    non_sub = classify_non_substantive_answer(
        turn_record.candidate_answer,
        asked_text=turn_record.asked_record.asked_text,
    )
    if non_sub is not None:
        return False
    if links:
        return any(
            link.structural_valid
            and link.epistemic_capability
            in ("candidate_understanding", "personal_contribution", "technical_decision_rationale", "component_existence", "component_behavior")
            for link in links
        )
    return bool(normalize(turn_record.candidate_answer))


def _effective_matched_targets(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
) -> list[str]:
    """Return preserved question targets from turn record or asked record/pool."""
    asked = turn_record.asked_record
    matched_targets = [t for t in turn_record.matched_targets if t]
    if not matched_targets and asked.matched_targets:
        matched_targets = [t for t in asked.matched_targets if t]
    if (
        not matched_targets
        and asked.matched_pq_id
        and asked.matched_pq_id in state.targets_by_pq_id
    ):
        matched_targets = [t for t in state.targets_by_pq_id[asked.matched_pq_id] if t]
    return matched_targets


def _is_project_wide_qt6_turn(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
) -> bool:
    """Detect project-wide QT-6 initial history turns that must not be forced onto one claim."""
    asked = turn_record.asked_record
    pq_id = asked.matched_pq_id
    tpl_id = turn_record.matched_template_id or (
        state.template_by_pq_id.get(pq_id) if (pq_id and not asked.topic_changed) else None
    )
    if tpl_id == "QT-6" and not asked.topic_changed:
        return True
    fact_roles = [
        state.fact_roles_by_id[f.fact_id]
        for f in asked.expected_facts
        if f.fact_id in state.fact_roles_by_id
    ]
    if fact_roles and all(r.startswith("QT-6:") for r in fact_roles):
        return True
    for fact in asked.expected_facts:
        low = normalize(fact.text).lower()
        if (
            "what the initial version of " in low
            or "early bug or implementation obstacle encountered while building" in low
        ):
            return True
    return False


def _is_meaningful_claim_token(tok: str, project_id: str) -> bool:
    return (
        tok != project_id.lower()
        and tok not in _CLAIM_MATCH_STOPWORDS
        and (len(tok) >= 3 or tok in _SHORT_TECH_TOKENS)
    )


def _claim_structural_tokens(claim: AtomicClaimRecord, project_id: str) -> set[str]:
    """Extract distinctive tokens from a claim's readable scope label and text."""
    scope_label = claim.contribution_scope.split("#", 1)[0].replace("_", " ")
    return {
        tok
        for tok in _WORD_TOKEN_RE.findall(f"{scope_label} {claim.claim_text}".lower())
        if _is_meaningful_claim_token(tok, project_id)
    }


def _score_claim_turn_association(
    state: JudgmentSessionState,
    claim: AtomicClaimRecord,
    *,
    project_id: str,
    asked_norm_lower: str,
    fact_text_joined: str,
    fact_paths: set[str],
    fact_commits: set[str],
    fact_commit_fps: set[str],
    fact_code_fps: set[str],
    fact_resume_quotes: set[str],
    turn_tokens: set[str],
    short_hashes_in_targets: set[str],
    paths_in_targets: set[str],
) -> int:
    """Compute structural association strength between a single claim and actual turn evidence."""
    score = 0
    scope_label = normalize(claim.contribution_scope.split("#", 1)[0].replace("_", " ")).lower()
    if len(scope_label) >= 4 and (scope_label in asked_norm_lower or scope_label in fact_text_joined):
        score += 4

    claim_links = [
        link for link in state.evidence_links if link.claim_id == claim.claim_id
    ]
    seen_provs: set[str] = set()
    for link in claim_links:
        if link.provenance_id in seen_provs:
            continue
        seen_provs.add(link.provenance_id)
        prov = state.provenance_records.get(link.provenance_id)
        if prov is None or prov.source_origin == "repo_git_metadata":
            # Never let repo-wide Git identity metadata blur claim-specific provenance.
            continue
        if fact_code_fps and prov.artifact_fingerprint in fact_code_fps:
            score += 5
        elif any(p in prov.origin_entity for p in fact_paths) or any(
            p in prov.origin_entity for p in paths_in_targets
        ):
            score += 4
        if fact_commit_fps and prov.artifact_fingerprint in fact_commit_fps:
            score += 5
        elif any(c in prov.origin_entity for c in fact_commits) or any(
            sh in prov.origin_entity for sh in short_hashes_in_targets
        ):
            score += 4
        if prov.normalized_content and any(
            rq == prov.normalized_content or rq in prov.normalized_content
            for rq in fact_resume_quotes
        ):
            score += 4

    claim_tokens = _claim_structural_tokens(claim, project_id)
    overlap = turn_tokens & claim_tokens
    score += 2 * len(overlap)
    return score


def _resolve_target_claim_for_ownership_turn(
    state: JudgmentSessionState,
    *,
    project_id: str,
    turn_record: TurnEvaluationRecord,
    matched_targets: Sequence[str],
) -> tuple[AtomicClaimRecord | None, str | None]:
    """Resolve target AtomicClaimRecord unambiguously, returning (None, reason) if ungrounded."""
    asked = turn_record.asked_record
    if asked.source == "interviewer_own":
        return None, "interviewer_own_not_ownership_evidence"

    project_claims = sorted(
        (c for c in state.atomic_claims if c.project_id == project_id and c.active),
        key=lambda c: c.claim_id,
    )
    if not project_claims:
        return None, None

    target_set = {t for t in matched_targets if t}
    # 1. Explicit claim_id or proposition_id target match.
    explicit = [
        c
        for c in project_claims
        if c.claim_id in target_set or c.proposition_id in target_set
    ]
    if len(explicit) > 1:
        return None, "ambiguous_claim_scope_target"

    # Extract actual turn anchors & non-stopword content tokens.
    fact_paths = {
        anc.path
        for fact in asked.expected_facts
        for anc in fact.anchors
        if isinstance(anc, CodeAnchor)
    }
    fact_commits = {
        anc.commit
        for fact in asked.expected_facts
        for anc in fact.anchors
        if isinstance(anc, CommitAnchor)
    }
    fact_code_fps = {
        canonical_artifact_fingerprint(anc)
        for fact in asked.expected_facts
        for anc in fact.anchors
        if isinstance(anc, CodeAnchor)
    }
    fact_commit_fps = {
        canonical_artifact_fingerprint(anc)
        for fact in asked.expected_facts
        for anc in fact.anchors
        if isinstance(anc, CommitAnchor)
    }
    fact_resume_quotes = {
        normalize(anc.quote)
        for fact in asked.expected_facts
        for anc in fact.anchors
        if isinstance(anc, ResumeAnchor)
    }
    asked_norm_lower = normalize(asked.asked_text).lower()
    fact_text_joined = " ".join(normalize(f.text).lower() for f in asked.expected_facts)
    actual_turn_tokens = {
        tok
        for raw in (asked.asked_text, *(f.text for f in asked.expected_facts), *asked.mt06_identifiers)
        for tok in _WORD_TOKEN_RE.findall(raw.lower())
        if _is_meaningful_claim_token(tok, project_id)
    }

    short_hashes_in_targets = {
        t
        for t in target_set
        if len(t) >= 7 and len(t) <= 40 and all(ch in "0123456789abcdef" for ch in t.lower())
    }
    paths_in_targets = {t for t in target_set if "/" in t or "." in t}
    # When topic changed, only honor paths/hashes if actually corroborated in the asked turn text/facts/identifiers.
    if asked.topic_changed:
        actual_text_blob = f"{asked_norm_lower} {fact_text_joined} {' '.join(asked.mt06_identifiers).lower()}"
        short_hashes_in_targets = {sh for sh in short_hashes_in_targets if sh.lower() in actual_text_blob}
        paths_in_targets = {p for p in paths_in_targets if p.lower() in actual_text_blob}
        query_tokens = actual_turn_tokens
    else:
        target_tokens = {
            tok
            for raw in (*matched_targets, *asked.mt06_identifiers)
            for tok in _WORD_TOKEN_RE.findall(raw.lower())
            if _is_meaningful_claim_token(tok, project_id)
            and not tok.startswith(("clm_", "prop_", "grounding:"))
        }
        query_tokens = actual_turn_tokens | target_tokens

    if len(explicit) == 1:
        cand = explicit[0]
        if not asked.topic_changed:
            return cand, None
        # Validate retained target against actual turn content when topic changed.
        cand_score = _score_claim_turn_association(
            state,
            cand,
            project_id=project_id,
            asked_norm_lower=asked_norm_lower,
            fact_text_joined=fact_text_joined,
            fact_paths=fact_paths,
            fact_commits=fact_commits,
            fact_commit_fps=fact_commit_fps,
            fact_code_fps=fact_code_fps,
            fact_resume_quotes=fact_resume_quotes,
            turn_tokens=actual_turn_tokens,
            short_hashes_in_targets=short_hashes_in_targets,
            paths_in_targets=paths_in_targets,
        )
        # Also confirm any non-ID tech token from original targets is still discussed by actual turn if matching candidate.
        if cand_score > 0:
            return cand, None
        return None, "topic_changed_target_mismatch"

    # Project-wide QT-6 historical probes never force claim-level association without explicit claim target.
    if _is_project_wide_qt6_turn(state, turn_record):
        return None, None

    best_score = 0
    best_claims: list[AtomicClaimRecord] = []
    for claim in project_claims:
        score = _score_claim_turn_association(
            state,
            claim,
            project_id=project_id,
            asked_norm_lower=asked_norm_lower,
            fact_text_joined=fact_text_joined,
            fact_paths=fact_paths,
            fact_commits=fact_commits,
            fact_commit_fps=fact_commit_fps,
            fact_code_fps=fact_code_fps,
            fact_resume_quotes=fact_resume_quotes,
            turn_tokens=query_tokens,
            short_hashes_in_targets=short_hashes_in_targets,
            paths_in_targets=paths_in_targets,
        )
        if score > best_score:
            best_score = score
            best_claims = [claim]
        elif score > 0 and score == best_score:
            best_claims.append(claim)

    if len(best_claims) == 1 and best_score > 0:
        return best_claims[0], None
    return None, "topic_changed_target_mismatch" if asked.topic_changed else "ambiguous_claim_scope_target"


def resolve_ownership_turn_target(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
) -> tuple[AtomicClaimRecord | None, str, str, ParticipationMode, str | None]:
    """Deterministically resolve ownership turn target before link creation or updates.

    Returns ``(matched_claim, target_cat, target_scope, participation_mode, unassigned_reason)``.
    """
    asked = turn_record.asked_record
    project_id = asked.mapped_project_id
    if not project_id or project_id not in state.projects:
        return None, DEFAULT_SCOPE_CATEGORY, project_id or "unassigned", "unclear", "missing_project_context"

    if asked.source == "interviewer_own":
        return None, DEFAULT_SCOPE_CATEGORY, project_id, "unclear", "interviewer_own_not_ownership_evidence"

    matched_targets = _effective_matched_targets(state, turn_record)
    matched_claim, claim_err = _resolve_target_claim_for_ownership_turn(
        state,
        project_id=project_id,
        turn_record=turn_record,
        matched_targets=matched_targets,
    )
    if claim_err is not None:
        return None, DEFAULT_SCOPE_CATEGORY, project_id, "unclear", claim_err

    if matched_claim is not None:
        return (
            matched_claim,
            matched_claim.contribution_category or DEFAULT_SCOPE_CATEGORY,
            matched_claim.contribution_scope,
            matched_claim.participation_mode,
            None,
        )
    return None, DEFAULT_SCOPE_CATEGORY, project_id, "unclear", None


def _resolve_turn_route(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
) -> tuple[str | None, str | None]:
    """Resolve dimension route conservatively from structured ExpectedFact/template metadata.

    Returns ``(route_dimension, unassigned_reason)``.
    ``route_dimension`` is one of: ``"design_hypothetical"``, ``"understanding"``,
    ``"design_reasoning"``, ``"ownership"``, ``"job_fit"``, or ``None``.
    """
    asked = turn_record.asked_record
    pq_id = asked.matched_pq_id
    template_id = turn_record.matched_template_id or (
        state.template_by_pq_id.get(pq_id) if pq_id else None
    )

    # 1. Exact PlannedQuestion template metadata (when topic wasn't changed).
    if template_id is not None and not asked.topic_changed:
        if template_id == "QT-4":
            return "design_hypothetical", None
        if template_id in ("QT-1", "QT-2"):
            return "understanding", None
        if template_id == "QT-3":
            return "design_reasoning", None
        if template_id in ("QT-5", "QT-6", "QT-7"):
            return "ownership", None
        if template_id == "QT-8":
            return "job_fit", None

    # 2. Structured fact roles from question pool ExpectedFact IDs.
    fact_roles = [
        state.fact_roles_by_id[f.fact_id]
        for f in asked.expected_facts
        if f.fact_id in state.fact_roles_by_id
    ]
    if fact_roles:
        if any(r.startswith("QT-4:") for r in fact_roles):
            return "design_hypothetical", None
        if all(r.startswith(("QT-1:", "QT-2:")) for r in fact_roles):
            return "understanding", None
        if all(r.startswith("QT-3:") for r in fact_roles):
            return "design_reasoning", None
        if all(r.startswith(("QT-5:", "QT-6:", "QT-7:")) for r in fact_roles):
            return "ownership", None
        if all(r.startswith("QT-8:") for r in fact_roles):
            return "job_fit", None

    # 3. Structural ExpectedFact patterns for QT-4 / understanding / ownership when pool metadata absent.
    fact_texts_lower = [normalize(f.text).lower() for f in asked.expected_facts]
    if any(
        ("is impacted when" in ft or "concrete code adaptation" in ft or "hypothetical" in ft)
        for ft in fact_texts_lower
    ):
        return "design_hypothetical", None

    # If ExpectedFacts match explicit D1 process criteria (QT-5/6/7 patterns), route ownership cleanly.
    if asked.expected_facts and any(
        _classify_fact_d1_criteria(f, template_id=None) for f in asked.expected_facts
    ):
        return "ownership", None

    # 4. Guard against MT-06 disagreement / ambiguous ad-hoc routing (F-06).
    if asked.disagreement_detected and asked.source == "interviewer_own":
        return None, "ambiguous_dimension_routing"

    area = asked.mapped_area
    if area == "understanding":
        return "understanding", None
    if area == "design_reasoning":
        # Note: QT-4 style question_type/text when explicitly hypothetical without overriding QT-5/6/7.
        if turn_record.matched_question_type == "adapt":
            return "design_hypothetical", None
        return "design_reasoning", None
    if area == "ownership":
        return "ownership", None
    if area == "job_fit":
        return "job_fit", None
    return None, "ambiguous_dimension_routing"


def update_dimensions_from_turn(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
    *,
    links: Sequence[EvidenceClaimLink],
) -> None:
    """Update separate dimension records from a session ``TurnEvaluationRecord`` safely."""
    if turn_record.non_evidentiary:
        return

    asked = turn_record.asked_record
    project_id = asked.mapped_project_id
    if not project_id or project_id not in state.projects:
        return

    route, route_err = _resolve_turn_route(state, turn_record)
    if route is None:
        _mark_turn_unassigned(state, turn_record, route_err or "ambiguous_dimension_routing")
        return

    evaluation = turn_record.evaluation
    link_ids = sorted({link.link_id for link in links if link.structural_valid})
    checklist_grounded = (
        bool(asked.expected_facts)
        and not asked.insufficient_evidence
        and not turn_record.fallback_used
        and evaluation is not None
    )
    covered_ids = (
        {res.fact_id for res in evaluation.fact_results if res.status == "covered"}
        if evaluation is not None and not turn_record.fallback_used
        else set()
    )
    partial_ids = (
        {res.fact_id for res in evaluation.fact_results if res.status == "partial"}
        if evaluation is not None and not turn_record.fallback_used
        else set()
    )
    non_sub = classify_non_substantive_answer(
        turn_record.candidate_answer,
        asked_text=asked.asked_text,
    )
    valid_answer_ev = _has_valid_candidate_answer_evidence(turn_record, links)
    required_ids = {f.fact_id for f in asked.expected_facts if f.required}
    all_required_covered = (
        (not required_ids or required_ids.issubset(covered_ids))
        and bool(covered_ids)
    )
    if non_sub is not None:
        covered_ids = set()
        partial_ids = set()
        all_required_covered = False
    # Placeholder / empty turns lack usable candidate evidence (insufficient_evidence rather than not_demonstrated).
    treat_as_insufficient_answer = non_sub in ("empty", "placeholder")

    # 1. Hypothetical adaptation -> DesignReasoningAssessment ONLY (NEVER D1 Level 4, B-02)
    if route == "design_hypothetical":
        current_dr = state.design_reasoning_assessments[project_id]
        dr_links = sorted({*current_dr.supporting_link_ids, *link_ids})
        l4_downgraded = (
            asked.source == "suggested_modified"
            and asked.mapped_level is not None
            and asked.mapped_level < 4
        )
        if all_required_covered and valid_answer_ev and not l4_downgraded:
            rec_id = "hyp_" + content_hash_id(
                {"project_id": project_id, "turn": turn_record.turn_index, "q": normalize(asked.asked_text)}
            )
            adapt_rec = HypotheticalAdaptationRecord(
                record_id=rec_id,
                project_id=project_id,
                turn_index=turn_record.turn_index,
                constraint_topic=normalize(asked.asked_text)[:120],
                is_historical_ownership=False,
                supporting_link_ids=link_ids,
                rationale="Hypothetical constraint adaptation informs design_reasoning only (B-02).",
            )
            new_lvl = max(current_dr.demonstrated_level, 4)
            state.design_reasoning_assessments[project_id] = current_dr.model_copy(
                update={
                    "level_4_hypothetical_status": "demonstrated",
                    "demonstrated_level": new_lvl,
                    "null_reason": None,
                    "hypothetical_adaptations": [*current_dr.hypothetical_adaptations, adapt_rec],
                    "supporting_link_ids": dr_links,
                    "rationale": "Demonstrated hypothetical adaptation (kept separate from D1 historical ownership).",
                }
            )
        elif (
            turn_record.fallback_used
            or turn_record.answer_status == "empty"
            or asked.insufficient_evidence
            or treat_as_insufficient_answer
            or not valid_answer_ev
            or l4_downgraded
            or bool(partial_ids)
            or bool(covered_ids)
        ):
            if current_dr.demonstrated_level == 0:
                state.design_reasoning_assessments[project_id] = current_dr.model_copy(
                    update={"null_reason": "insufficient_evidence"}
                )
        elif checklist_grounded and current_dr.demonstrated_level == 0:
            state.design_reasoning_assessments[project_id] = current_dr.model_copy(
                update={
                    "level_4_hypothetical_status": "not_demonstrated",
                    "null_reason": "not_demonstrated",
                }
            )
        return

    # 2. Understanding-only probes -> ProjectUnderstandingAssessment ONLY (D-006 / B-06)
    if route == "understanding":
        current_u = state.understanding_assessments[project_id]
        u_links = sorted({*current_u.supporting_link_ids, *link_ids})
        if all_required_covered and valid_answer_ev:
            pq_id = asked.matched_pq_id
            tpl_id = turn_record.matched_template_id or (
                state.template_by_pq_id.get(pq_id) if pq_id else None
            )
            flow_fact_covered = any(
                state.fact_roles_by_id.get(f.fact_id) in ("QT-2:flow_start", "QT-2:flow_end")
                or "entry/start behavior" in normalize(f.text).lower()
                or "downstream handling" in normalize(f.text).lower()
                for f in asked.expected_facts
                if f.fact_id in covered_ids
            )
            # Never infer Understanding L2 merely from question text ("walk me through")
            # or from a QT-2 template that was reworded down to Level 1.
            qt2_not_downgraded = (
                tpl_id == "QT-2"
                and not asked.topic_changed
                and not (
                    asked.source == "suggested_modified"
                    and asked.mapped_level is not None
                    and asked.mapped_level < 2
                )
            )
            inferred_u_level = (
                2
                if (qt2_not_downgraded or flow_fact_covered)
                else 1
            )
            state.understanding_assessments[project_id] = current_u.model_copy(
                update={
                    "demonstrated_level": max(current_u.demonstrated_level, inferred_u_level),
                    "null_reason": None,
                    "supporting_link_ids": u_links,
                    "rationale": "Project understanding updated strictly separately from personal ownership (D-006/B-06).",
                }
            )
        elif (
            turn_record.fallback_used
            or turn_record.answer_status == "empty"
            or asked.insufficient_evidence
            or treat_as_insufficient_answer
            or not valid_answer_ev
            or bool(partial_ids)
            or bool(covered_ids)
        ):
            if current_u.demonstrated_level == 0:
                state.understanding_assessments[project_id] = current_u.model_copy(
                    update={"null_reason": "insufficient_evidence"}
                )
        elif checklist_grounded and current_u.demonstrated_level == 0:
            state.understanding_assessments[project_id] = current_u.model_copy(
                update={"null_reason": "not_demonstrated"}
            )
        return

    # 3. Design trade-offs (L3 why) -> DesignReasoningAssessment ONLY (B-06)
    if route == "design_reasoning":
        current_dr = state.design_reasoning_assessments[project_id]
        dr_links = sorted({*current_dr.supporting_link_ids, *link_ids})
        pq_id = asked.matched_pq_id
        tpl_id = turn_record.matched_template_id or (
            state.template_by_pq_id.get(pq_id) if pq_id else None
        )
        qt3_grounded = (
            tpl_id == "QT-3"
            and not asked.topic_changed
            and not (
                asked.source == "suggested_modified"
                and asked.mapped_level is not None
                and asked.mapped_level < 3
            )
        )
        adhoc_l3_substantiated = (
            asked.mapped_level is not None
            and asked.mapped_level >= 3
            and (
                any(
                    state.fact_roles_by_id.get(f.fact_id) in ("QT-3:design_rationale", "QT-3:design_tradeoff")
                    for f in asked.expected_facts
                    if f.fact_id in covered_ids
                )
                or any(
                    any(
                        cue in normalize(f.text).lower()
                        for cue in ("trade-off", "tradeoff", "rationale", "alternative", "why ")
                    )
                    for f in asked.expected_facts
                    if f.fact_id in covered_ids
                )
                or any(
                    cue in normalize(asked.asked_text).lower()
                    for cue in ("trade-off", "tradeoff", "alternative", "why ")
                )
            )
        )
        l3_substantiated = qt3_grounded or adhoc_l3_substantiated
        if all_required_covered and valid_answer_ev and l3_substantiated:
            state.design_reasoning_assessments[project_id] = current_dr.model_copy(
                update={
                    "level_3_why_status": "demonstrated",
                    "demonstrated_level": max(current_dr.demonstrated_level, 3),
                    "null_reason": None,
                    "supporting_link_ids": dr_links,
                    "rationale": "Design trade-off reasoning demonstrated (B-06 separated from ownership unless candidate choice verified).",
                }
            )
        elif (
            turn_record.fallback_used
            or turn_record.answer_status == "empty"
            or asked.insufficient_evidence
            or treat_as_insufficient_answer
            or not valid_answer_ev
            or not l3_substantiated
            or bool(partial_ids)
            or bool(covered_ids)
        ):
            if current_dr.demonstrated_level == 0:
                state.design_reasoning_assessments[project_id] = current_dr.model_copy(
                    update={"null_reason": "insufficient_evidence"}
                )
        elif checklist_grounded and current_dr.demonstrated_level == 0:
            state.design_reasoning_assessments[project_id] = current_dr.model_copy(
                update={
                    "level_3_why_status": "not_demonstrated",
                    "null_reason": "not_demonstrated",
                }
            )
        return

    # 4. Contribution/process criteria (D1)
    if route != "ownership":
        return

    matched_claim, target_cat, target_scope, part_mode, claim_err = resolve_ownership_turn_target(
        state,
        turn_record,
    )
    if claim_err is not None:
        # Never force ambiguous/interviewer_own/topic-drifted turns onto an arbitrary claim.
        _mark_turn_unassigned(state, turn_record, claim_err)
        return

    claim_id: str | None = matched_claim.claim_id if matched_claim is not None else None

    proc, attr = _get_or_create_scope_assessments(
        state,
        project_id=project_id,
        contribution_category=target_cat,
        contribution_scope=target_scope,
        participation_mode=part_mode,
        claim_id=claim_id,
    )
    key = scope_key(project_id, target_cat, target_scope)

    # Always preserve answer/repo links on AttributionConfidenceAssessment without elevating state.
    answer_link_ids = sorted(
        {
            *attr.derived_or_self_only_link_ids,
            *(l.link_id for l in links if l.independence_status in ("self_reported_only", "derived_or_duplicated", "identity_metadata_only")),
        }
    )
    repo_link_ids = sorted(
        {
            *attr.implementation_only_link_ids,
            *(l.link_id for l in links if l.independence_status == "unverified" and l.structural_valid),
        }
    )
    state.attribution_assessments[key] = attr.model_copy(
        update={
            "derived_or_self_only_link_ids": answer_link_ids,
            "implementation_only_link_ids": repo_link_ids,
        }
    )

    if turn_record.fallback_used or turn_record.answer_status == "empty" or asked.insufficient_evidence or treat_as_insufficient_answer:
        if proc.demonstrated_process_level == 0:
            state.contribution_assessments[key] = proc.model_copy(
                update={
                    "null_reason": "insufficient_evidence",
                    "rationale": (
                        "Turn lacked usable checklist/answer or triggered fallback; preserved "
                        "as insufficient_evidence (never not_demonstrated or D2 cap)."
                    ),
                }
            )
        return

    if not asked.expected_facts:
        return

    pq_id = asked.matched_pq_id
    tpl_id = turn_record.matched_template_id or (
        state.template_by_pq_id.get(pq_id) if pq_id else None
    )

    updates: dict[str, LevelCriterionRecord] = {
        "what": proc.level_1_what,
        "how": proc.level_2_how,
        "why": proc.level_3_why,
        "historical_evolution": proc.level_4_historical_evolution,
    }
    any_updated = False
    any_classified = False
    for fact in asked.expected_facts:
        criteria = _classify_fact_d1_criteria(
            fact,
            fact_role=state.fact_roles_by_id.get(fact.fact_id),
            template_id=tpl_id,
        )
        if not criteria:
            continue
        any_classified = True
        for criterion in criteria:
            cur = updates[criterion]
            if fact.fact_id in covered_ids and valid_answer_ev:
                updates[criterion] = cur.model_copy(
                    update={
                        "status": "demonstrated",
                        "null_reason": None,
                        "supporting_link_ids": sorted({*cur.supporting_link_ids, *link_ids}),
                        "rationale": f"Covered turn {turn_record.turn_index} fact on structured {criterion} criterion.",
                    }
                )
                any_updated = True
            elif (
                fact.fact_id in partial_ids
                and valid_answer_ev
                and cur.status in ("not_assessed", "insufficient_evidence", "not_demonstrated")
            ):
                updates[criterion] = cur.model_copy(
                    update={
                        "status": "partially_demonstrated",
                        "null_reason": "insufficient_evidence",
                        "supporting_link_ids": sorted({*cur.supporting_link_ids, *link_ids}),
                        "rationale": f"Partially covered turn {turn_record.turn_index} fact on {criterion} criterion.",
                    }
                )
                any_updated = True
            elif checklist_grounded and cur.status == "not_assessed":
                if not valid_answer_ev and links:
                    updates[criterion] = cur.model_copy(
                        update={
                            "status": "insufficient_evidence",
                            "null_reason": "insufficient_evidence",
                            "rationale": f"Turn {turn_record.turn_index} lacked structurally valid candidate evidence.",
                        }
                    )
                else:
                    updates[criterion] = cur.model_copy(
                        update={
                            "status": "not_demonstrated",
                            "null_reason": "not_demonstrated",
                            "rationale": f"Grounded turn {turn_record.turn_index} did not demonstrate {criterion} criterion.",
                        }
                    )
                any_updated = True

    if not any_classified:
        _mark_turn_unassigned(state, turn_record, "unmapped_d1_criterion_expected_facts")
        return

    highest_demo = 0
    for crit_rec in updates.values():
        if crit_rec.status == "demonstrated" and crit_rec.level > highest_demo:
            highest_demo = crit_rec.level

    if any_updated or highest_demo > 0:
        new_uncapped = max(proc.uncapped_level, highest_demo)
        # D2 auto-capping remains strictly inactive while UQ-1 is [OPEN].
        new_null: InternalNullReason | None = None
        if new_uncapped == 0:
            if any(c.status == "not_demonstrated" for c in updates.values()):
                new_null = "not_demonstrated"
            elif any(c.status in ("partially_demonstrated", "insufficient_evidence") for c in updates.values()):
                new_null = "insufficient_evidence"
            else:
                new_null = "not_assessed"
        state.contribution_assessments[key] = proc.model_copy(
            update={
                "level_1_what": updates["what"],
                "level_2_how": updates["how"],
                "level_3_why": updates["why"],
                "level_4_historical_evolution": updates["historical_evolution"],
                "uncapped_level": new_uncapped,
                "demonstrated_process_level": new_uncapped,
                "null_reason": new_null,
                "rationale": (
                    "Updated per-(project, category, scope) D1 criterion records from verified "
                    "candidate coverage without using PlannedQuestion.level or MT-06 mapped_level."
                ),
            }
        )


def _aggregate_non_ownership_skill(
    state: JudgmentSessionState,
    *,
    area: Literal["understanding", "design_reasoning"],
    per_project: Sequence[ProjectUnderstandingAssessment] | Sequence[DesignReasoningAssessment],
) -> CandidateSkillAssessment:
    """Aggregate candidate-level understanding or design_reasoning without leaking into ownership."""
    demonstrated = [
        item
        for item in per_project
        if item.demonstrated_level > 0 and item.supporting_link_ids
    ]
    internal_level: InternalLevel = max(
        (item.demonstrated_level for item in demonstrated),
        default=0,
    )
    if internal_level == 0:
        nulls = {item.null_reason for item in per_project if item.null_reason is not None}
        if "not_demonstrated" in nulls:
            null_reason: InternalNullReason = "not_demonstrated"
            rationale = (
                f"Candidate was asked grounded {area} questions and did not demonstrate "
                "level 1 across assessed projects (B-07 not_demonstrated)."
            )
        elif "insufficient_evidence" in nulls:
            null_reason = "insufficient_evidence"
            rationale = (
                f"Assessed {area} turns lacked usable evidence or hit fallback across "
                "projects (B-07 insufficient_evidence)."
            )
        else:
            null_reason = "not_assessed"
            rationale = (
                f"No {area} turns demonstrated level 1+ or were probed across projects "
                "(B-07 not_assessed)."
            )
        assessed_ids = sorted(
            item.project_id
            for item in per_project
            if item.null_reason in ("not_demonstrated", "insufficient_evidence")
        )
        link_ids = sorted({lid for item in per_project for lid in item.supporting_link_ids})
        ext_level: SkillLevel | None = None
    else:
        assessed_ids = sorted(item.project_id for item in demonstrated)
        link_pairs = {
            (item.project_id, lid)
            for item in demonstrated
            for lid in item.supporting_link_ids
        }
        link_ids = sorted({lid for _pid, lid in link_pairs})
        ext_level = internal_level  # type: ignore[assignment]
        rationale = (
            f"Candidate demonstrated {area} level {internal_level} across project(s) "
            f"{', '.join(assessed_ids)} with validated supporting links (B-06 separated from ownership)."
        )

    link_set = set(link_ids)
    ev_ids = sorted(
        {
            link.evidence_id
            for link in state.evidence_links
            if link.link_id in link_set
            and link.evidence_id is not None
            and (internal_level == 0 or (link.project_id, link.link_id) in link_pairs)
        }
    )
    return CandidateSkillAssessment(
        area=area,
        internal_level=internal_level,
        external_level=ext_level,
        null_reason=None if internal_level > 0 else null_reason,
        assessed_project_ids=assessed_ids,
        supporting_link_ids=link_ids,
        evidence_ids=ev_ids,
        rationale=rationale,
    )


def aggregate_candidate_understanding(
    state: JudgmentSessionState,
) -> CandidateSkillAssessment:
    """Compute candidate-level understanding across projects (D-006 / B-06 separated)."""
    items = [
        state.understanding_assessments[k]
        for k in sorted(state.understanding_assessments.keys())
    ]
    return _aggregate_non_ownership_skill(state, area="understanding", per_project=items)


def aggregate_candidate_design_reasoning(
    state: JudgmentSessionState,
) -> CandidateSkillAssessment:
    """Compute candidate-level design_reasoning (L3 trade-offs / L4 hypothetical adaptation, B-02)."""
    items = [
        state.design_reasoning_assessments[k]
        for k in sorted(state.design_reasoning_assessments.keys())
    ]
    return _aggregate_non_ownership_skill(state, area="design_reasoning", per_project=items)


def build_candidate_area_assessments(
    *,
    candidate_understanding: CandidateSkillAssessment,
    candidate_design_reasoning: CandidateSkillAssessment,
) -> list[AreaAssessment]:
    """Build deterministic ``AreaAssessment`` records keeping ownership [OPEN] at level 0."""
    return [
        AreaAssessment(
            area="ownership",
            project_id=None,
            internal_level=0,
            evidence_ids=[],
            ceiling=None,
            uncertainty="unresolved_open_policy",
        ),
        AreaAssessment(
            area="understanding",
            project_id=None,
            internal_level=candidate_understanding.internal_level,
            evidence_ids=list(candidate_understanding.evidence_ids),
            ceiling=None,
            uncertainty=candidate_understanding.null_reason,
        ),
        AreaAssessment(
            area="design_reasoning",
            project_id=None,
            internal_level=candidate_design_reasoning.internal_level,
            evidence_ids=list(candidate_design_reasoning.evidence_ids),
            ceiling=None,
            uncertainty=candidate_design_reasoning.null_reason,
        ),
    ]


__all__ = [
    "B09_ILLUSTRATIVE_CATEGORIES",
    "DEFAULT_SCOPE_CATEGORY",
    "aggregate_candidate_design_reasoning",
    "aggregate_candidate_understanding",
    "build_candidate_area_assessments",
    "build_deterministic_contribution_scope",
    "classify_contribution_category",
    "classify_participation_mode",
    "default_attribution_assessment",
    "default_contribution_process_assessment",
    "derive_project_relevance_context",
    "initialize_claims_and_contexts",
    "record_clarification_event",
    "resolve_ownership_turn_target",
    "scope_key",
    "update_dimensions_from_turn",
]
