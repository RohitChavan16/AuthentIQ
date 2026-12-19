"""Structural evidence provenance, reuse/derivation tracking, and conservative links (Stage 2).

Implements:
- Provenance origin & canonical ``artifact_fingerprint`` tracking (``B-08``, ``B-13``, ``B-17``)
- Exact duplication / self-reported / Git-identity-only detection without false independence
- Referential/structural anchor validation via ``state_evidence.validators``
- Conservative ``EvidenceClaimLink`` separation (structural vs semantic vs attribution)
- Strictly inactive ``ContradictionValidationRecord`` schema (``D6`` gate disabled)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ai_interviewer.models import (
    AnswerAnchor,
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    GitFacts,
    JobDescriptionAnchor,
    ResumeAnchor,
)
from ai_interviewer.planner.templates import is_prose_doc_path
from ai_interviewer.repo_intel.git_inspector import read_main_blob
from ai_interviewer.state_evidence.validators import (
    ValidationContext,
    is_commit_id,
    normalize,
    validate_anchor,
)
from ai_interviewer.utils.hashing import content_hash_id

from ai_interviewer.judgment.models import (
    AssessmentDimension,
    AttributionSufficiencyStatus,
    ContradictionStatus,
    ContradictionValidationRecord,
    EpistemicCapability,
    EvidenceClaimLink,
    EvidenceProvenanceRecord,
    EvidenceSourceOrigin,
    IndependenceStatus,
    JudgmentSessionState,
    SemanticRelationStatus,
    SemanticRelevanceStatus,
)

_TEST_PATH_HINTS = ("test_", "_test.", "/tests/", "tests/", "/spec/", "spec.")
MAX_GIT_METADATA_COMMITS_PER_REPO = 25


def canonical_artifact_fingerprint(
    anchor: EvidenceAnchor | None,
    *,
    fallback_key: str = "",
) -> str:
    """Return a deterministic canonical fingerprint for the underlying artifact (B-17)."""
    if isinstance(anchor, CodeAnchor):
        payload: dict[str, object] = {
            "kind": "code",
            "repo": anchor.repo,
            "path": anchor.path,
            "start_line": anchor.start_line,
            "end_line": anchor.end_line,
        }
    elif isinstance(anchor, CommitAnchor):
        payload = {
            "kind": "commit",
            "repo": anchor.repo,
            "commit": anchor.commit,
        }
    elif isinstance(anchor, BuildAnchor):
        payload = {
            "kind": "build",
            "repo": anchor.repo,
            "quote": normalize(anchor.quote or ""),
        }
    elif isinstance(anchor, AnswerAnchor):
        payload = {
            "kind": "answer",
            "turn": anchor.turn,
            "quote": normalize(anchor.quote),
        }
    elif isinstance(anchor, ResumeAnchor):
        payload = {
            "kind": "resume",
            "quote": normalize(anchor.quote),
        }
    elif isinstance(anchor, JobDescriptionAnchor):
        payload = {
            "kind": "job_description",
            "quote": normalize(anchor.quote),
        }
    else:
        payload = {
            "kind": "fallback",
            "key": normalize(fallback_key) or "unknown_artifact",
        }
    return "art_" + content_hash_id(payload)


def classify_source_origin(
    anchor: EvidenceAnchor | None,
    *,
    path_hint: str | None = None,
    is_clarification: bool = False,
) -> EvidenceSourceOrigin:
    """Map an anchor/artifact descriptor to its structural ``EvidenceSourceOrigin`` (B-08)."""
    if isinstance(anchor, CodeAnchor):
        effective_path = (path_hint or anchor.path).replace("\\", "/")
        lower = effective_path.lower()
        if is_prose_doc_path(effective_path):
            return "repo_readme_or_prose"
        if any(hint in lower for hint in _TEST_PATH_HINTS):
            return "repo_test_code"
        return "repo_source_code"
    if isinstance(anchor, CommitAnchor):
        return "repo_git_commit"
    if isinstance(anchor, BuildAnchor):
        return "repo_build_run_log"
    if isinstance(anchor, AnswerAnchor):
        return "candidate_clarification" if is_clarification else "candidate_answer"
    if isinstance(anchor, ResumeAnchor):
        return "candidate_resume"
    if isinstance(anchor, JobDescriptionAnchor):
        return "job_description"
    return "non_repo_artifact"


def default_capabilities_for_origin(origin: EvidenceSourceOrigin) -> list[EpistemicCapability]:
    """Return epistemic capabilities an origin can inform (never auto-proving authorship)."""
    if origin in ("repo_source_code", "repo_test_code"):
        return ["component_existence", "component_behavior"]
    if origin == "repo_build_run_log":
        return ["component_behavior"]
    if origin == "repo_git_commit":
        return ["component_existence"]
    if origin in ("candidate_answer", "candidate_clarification"):
        return ["candidate_understanding"]
    if origin in ("candidate_resume", "repo_readme_or_prose", "repo_design_doc", "non_repo_artifact"):
        return ["component_existence"]
    if origin == "repo_git_metadata":
        return []
    return ["component_existence"]


def structural_validate_anchor(
    anchor: EvidenceAnchor | None,
    validation_context: ValidationContext | None,
    *,
    in_brief: bool = False,
) -> tuple[bool, str | None]:
    """Validate structural/referential existence only; never claims semantic support."""
    if anchor is None:
        return False, "no_evidence_anchor"
    if validation_context is None:
        return False, "validation_context_unavailable"
    result = validate_anchor(anchor, validation_context, in_brief=in_brief)
    return result.valid, result.reason


def _anchor_normalized_text(
    anchor: EvidenceAnchor | None,
    validation_context: ValidationContext | None = None,
) -> str:
    """Extract normalized textual content from quote-bearing or main-branch CodeAnchors."""
    if isinstance(anchor, (ResumeAnchor, AnswerAnchor, JobDescriptionAnchor)):
        return normalize(anchor.quote)
    if isinstance(anchor, BuildAnchor) and anchor.quote:
        return normalize(anchor.quote)
    if isinstance(anchor, CodeAnchor) and validation_context is not None:
        if not validation_context.has_repo(anchor.repo):
            return ""
        repo_path = validation_context._repo_paths.get(anchor.repo)  # noqa: SLF001
        if repo_path is None:
            return ""
        try:
            raw = read_main_blob(repo_path, anchor.path, max_bytes=32768)
        except Exception:  # noqa: BLE001 - safe fallback when blob unreadable/oversized
            return ""
        if not raw:
            return ""
        text = raw.decode("utf-8", "replace")
        lines = text.splitlines()
        if anchor.start_line < 1 or anchor.start_line > len(lines):
            return ""
        end_idx = min(len(lines), anchor.end_line)
        snippet = "\n".join(lines[anchor.start_line - 1 : end_idx])
        return normalize(snippet)
    return ""


def _content_matches(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) >= 12:
        return a in b or b in a
    return False


def _resolve_structural_independence(
    *,
    state: JudgmentSessionState,
    source_origin: EvidenceSourceOrigin,
    normalized_quote: str,
    resume_texts: Sequence[str] = (),
    readme_texts: Sequence[str] = (),
) -> tuple[IndependenceStatus, str | None]:
    """Classify self-report, exact derivation/duplication, or git-identity metadata.

    Stage 2 invariant: structural provenance NEVER automatically promotes an artifact to
    ``"independent"``; distinct non-self repository/external origins remain ``"unverified"``
    for qualitative independence/sufficiency until Stage 3 criteria are approved.
    """
    norm_resumes = [normalize(text) for text in resume_texts if normalize(text)]
    norm_readmes = [normalize(text) for text in readme_texts if normalize(text)]

    if source_origin == "repo_git_metadata":
        return "identity_metadata_only", None

    if source_origin in ("candidate_answer", "candidate_clarification"):
        if normalized_quote and any(_content_matches(normalized_quote, r) for r in norm_resumes):
            derived_from = _find_provenance_id_for_origin(
                state,
                origin="candidate_resume",
                normalized_text=normalized_quote,
            )
            return "derived_or_duplicated", derived_from
        return "self_reported_only", None

    if source_origin == "candidate_resume":
        if normalized_quote and any(_content_matches(normalized_quote, r) for r in norm_readmes):
            derived_from = _find_provenance_id_for_origin(
                state,
                origin="repo_readme_or_prose",
                normalized_text=normalized_quote,
            )
            if derived_from is not None:
                return "derived_or_duplicated", derived_from
        return "self_reported_only", None

    if source_origin == "repo_readme_or_prose":
        if normalized_quote and any(_content_matches(normalized_quote, r) for r in norm_resumes):
            derived_from = _find_provenance_id_for_origin(
                state,
                origin="candidate_resume",
                normalized_text=normalized_quote,
            )
            return "derived_or_duplicated", derived_from
        return "derived_or_duplicated", None

    # Repo code/tests/commits/builds/design docs/non-repo artifacts: distinct origin tracked,
    # independence intentionally stays unverified at Stage 2.
    return "unverified", None


def _find_provenance_id_for_origin(
    state: JudgmentSessionState,
    *,
    origin: EvidenceSourceOrigin,
    normalized_text: str,
) -> str | None:
    """Resolve exact unique provenance source by normalized content (never arbitrary fingerprint)."""
    if not normalized_text:
        return None
    exact_matches: list[str] = []
    containment_matches: list[str] = []
    for pid in sorted(state.provenance_records.keys()):
        rec = state.provenance_records[pid]
        if rec.source_origin != origin or not rec.normalized_content:
            continue
        if rec.normalized_content == normalized_text:
            exact_matches.append(rec.provenance_id)
        elif _content_matches(normalized_text, rec.normalized_content):
            containment_matches.append(rec.provenance_id)
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) == 0 and len(containment_matches) == 1:
        return containment_matches[0]
    return None


def register_evidence_provenance(
    state: JudgmentSessionState,
    *,
    anchor: EvidenceAnchor | None,
    evidence_id: str | None,
    origin_entity: str,
    validation_context: ValidationContext | None,
    in_brief: bool = False,
    claim_id: str | None = None,
    source_origin_override: EvidenceSourceOrigin | None = None,
    readme_texts: Sequence[str] = (),
    resume_texts: Sequence[str] = (),
    is_clarification: bool = False,
    fallback_key: str = "",
) -> EvidenceProvenanceRecord:
    """Create or update a canonical ``EvidenceProvenanceRecord`` without inflating reuse (B-17)."""
    source_origin = source_origin_override or classify_source_origin(
        anchor,
        is_clarification=is_clarification,
    )
    fingerprint = canonical_artifact_fingerprint(
        anchor,
        fallback_key=fallback_key or f"{source_origin}:{origin_entity}",
    )
    existing = _find_by_fingerprint(state, fingerprint, source_origin)
    if existing is not None:
        reused = list(existing.reused_across_claim_ids)
        if claim_id and claim_id not in reused:
            reused = sorted([*reused, claim_id])
        updated = existing.model_copy(
            update={
                "evidence_id": existing.evidence_id or evidence_id,
                "reused_across_claim_ids": reused,
            }
        )
        state.provenance_records[existing.provenance_id] = updated
        return updated

    if source_origin_override is not None and anchor is None:
        structural_valid, structural_reason = False, "no_anchor_for_override_origin"
    else:
        structural_valid, structural_reason = structural_validate_anchor(
            anchor,
            validation_context,
            in_brief=in_brief,
        )

    normalized_quote = _anchor_normalized_text(anchor, validation_context)
    independence_status, derived_from = _resolve_structural_independence(
        state=state,
        source_origin=source_origin,
        normalized_quote=normalized_quote,
        resume_texts=resume_texts,
        readme_texts=readme_texts,
    )
    provenance_id = "prov_" + content_hash_id(
        {
            "fingerprint": fingerprint,
            "source_origin": source_origin,
            "origin_entity": normalize(origin_entity) or "artifact",
        }
    )
    reused_ids = [claim_id] if claim_id else []
    record = EvidenceProvenanceRecord(
        provenance_id=provenance_id,
        evidence_id=evidence_id,
        artifact_fingerprint=fingerprint,
        source_origin=source_origin,
        origin_entity=origin_entity.strip() or source_origin,
        normalized_content=normalized_quote or None,
        structural_valid=structural_valid,
        structural_reason=structural_reason,
        derived_from_provenance_id=derived_from,
        reused_across_claim_ids=reused_ids,
        independence_status=independence_status,
        epistemic_capabilities=default_capabilities_for_origin(source_origin),
    )
    state.provenance_records[provenance_id] = record
    return record


def _find_by_fingerprint(
    state: JudgmentSessionState,
    fingerprint: str,
    source_origin: EvidenceSourceOrigin,
) -> EvidenceProvenanceRecord | None:
    for pid in sorted(state.provenance_records.keys()):
        rec = state.provenance_records[pid]
        if rec.artifact_fingerprint == fingerprint and rec.source_origin == source_origin:
            return rec
    return None


def _derive_attribution_sufficiency(
    independence_status: IndependenceStatus,
    contradiction_status: ContradictionStatus,
) -> AttributionSufficiencyStatus:
    """Keep attribution sufficiency strictly conservative in Stage 2 (UQ-5 open)."""
    if contradiction_status == "unresolved_conflict":
        return "unresolved_conflict"
    if independence_status == "derived_or_duplicated":
        return "derived_only"
    if independence_status == "self_reported_only":
        return "self_reported_only"
    return "insufficient_or_open"


def build_evidence_claim_link(
    provenance: EvidenceProvenanceRecord,
    *,
    evidence_id: str | None = None,
    claim_id: str | None = None,
    project_id: str | None = None,
    contribution_category: str | None = None,
    contribution_scope: str | None = None,
    proposition_id: str | None = None,
    req_id: str | None = None,
    dimension: AssessmentDimension,
    epistemic_capability: EpistemicCapability,
    semantic_relevance: SemanticRelevanceStatus = "unverified",
    semantic_relation: SemanticRelationStatus = "unverified",
    contradiction_status: ContradictionStatus = "none",
    validation_method: str,
    rationale: str,
) -> EvidenceClaimLink:
    """Construct a per-relationship ``EvidenceClaimLink`` keeping statuses strictly separate."""
    if contradiction_status == "d6_confirmed_inactive":
        # Stage 2 safety invariant: never mark a contradiction as D6-confirmed.
        contradiction_status = "none"

    if not provenance.structural_valid:
        effective_relation: SemanticRelationStatus = "unverified"
    else:
        effective_relation = semantic_relation

    link_id = "link_" + content_hash_id(
        {
            "provenance_id": provenance.provenance_id,
            "evidence_id": evidence_id or "",
            "claim_id": claim_id or "",
            "project_id": project_id or "",
            "contribution_category": contribution_category or "",
            "contribution_scope": contribution_scope or "",
            "proposition_id": proposition_id or "",
            "req_id": req_id or "",
            "dimension": dimension,
            "epistemic_capability": epistemic_capability,
        }
    )
    return EvidenceClaimLink(
        link_id=link_id,
        provenance_id=provenance.provenance_id,
        evidence_id=evidence_id,
        claim_id=claim_id,
        project_id=project_id,
        contribution_category=contribution_category,
        contribution_scope=contribution_scope,
        proposition_id=proposition_id,
        req_id=req_id,
        dimension=dimension,
        epistemic_capability=epistemic_capability,
        structural_valid=provenance.structural_valid,
        semantic_relevance=semantic_relevance,
        semantic_relation=effective_relation,
        contradiction_status=contradiction_status,
        independence_status=provenance.independence_status,
        attribution_sufficiency=_derive_attribution_sufficiency(
            provenance.independence_status,
            contradiction_status,
        ),
        validation_method=validation_method,
        rationale=rationale,
    )


def append_unique_link(state: JudgmentSessionState, link: EvidenceClaimLink) -> EvidenceClaimLink:
    """Append *link* to ``state.evidence_links`` deterministically if not already recorded."""
    for existing in state.evidence_links:
        if existing.link_id == link.link_id:
            return existing
    state.evidence_links.append(link)
    return link


def create_inactive_contradiction_record(
    *,
    project_id: str | None,
    specific_claim_id: str,
    proposition_id: str,
    claim_anchor: AnswerAnchor | ResumeAnchor,
    conflicting_evidence_id: str | None = None,
    conflicting_provenance_id: str | None = None,
    conflicting_anchor: EvidenceAnchor | None = None,
    provenance_and_scope_valid: bool = False,
    clarification_event_id: str | None = None,
    rationale: str,
) -> ContradictionValidationRecord:
    """Build a D6 contradiction record with confirmation strictly disabled in Stage 2."""
    record_id = "contra_" + content_hash_id(
        {
            "project_id": project_id or "",
            "specific_claim_id": specific_claim_id,
            "proposition_id": proposition_id,
            "conflicting_evidence_id": conflicting_evidence_id or "",
            "conflicting_provenance_id": conflicting_provenance_id or "",
        }
    )
    return ContradictionValidationRecord(
        record_id=record_id,
        project_id=project_id,
        specific_claim_id=specific_claim_id,
        proposition_id=proposition_id,
        claim_anchor=claim_anchor,
        conflicting_evidence_id=conflicting_evidence_id,
        conflicting_provenance_id=conflicting_provenance_id,
        conflicting_anchor=conflicting_anchor,
        provenance_and_scope_valid=bool(provenance_and_scope_valid),
        semantic_link_validated=False,
        clarification_event_id=clarification_event_id,
        rationale=rationale,
        confirmed=False,
    )


def register_repo_git_metadata_provenance(
    state: JudgmentSessionState,
    *,
    repo_name: str,
    git_facts: GitFacts | object | None,
    validation_context: ValidationContext | None,
    claim_id: str | None = None,
    max_commits: int = MAX_GIT_METADATA_COMMITS_PER_REPO,
) -> tuple[EvidenceProvenanceRecord, ...]:
    """Register structural ``repo_git_metadata`` provenance conservatively without elevating attribution.

    - Absent or unavailable Git metadata (``git_facts is None`` or ``not available`` or
      ``commit_count <= 0``) is a safe no-op returning ``()``.
    - Malformed values (non-finite floats, out-of-range ratios, non-hex commit SHAs, or
      commits absent from ``main`` under *validation_context*) never produce valid
      provenance records.
    - All created records are strictly tagged ``identity_metadata_only`` with zero epistemic
      capabilities and no PII (commit author names/emails are never stored).
    """
    if not isinstance(repo_name, str) or not repo_name.strip():
        return ()
    if git_facts is None or not isinstance(git_facts, GitFacts):
        return ()
    if not git_facts.available or git_facts.commit_count <= 0:
        return ()
    if (
        isinstance(git_facts.bulk_commit_ratio, bool)
        or not math.isfinite(git_facts.bulk_commit_ratio)
        or not (0.0 <= git_facts.bulk_commit_ratio <= 1.0)
    ):
        return ()
    author_match = git_facts.author_match
    if author_match is not None:
        if (
            isinstance(author_match, bool)
            or not math.isfinite(author_match)
            or not (0.0 <= author_match <= 1.0)
        ):
            return ()

    if validation_context is None:
        return ()

    unique_shas: list[str] = []
    seen_shas: set[str] = set()
    for path_key in sorted(git_facts.path_commits.keys()):
        raw_commits = git_facts.path_commits[path_key]
        for raw_sha in raw_commits:
            if not isinstance(raw_sha, str):
                continue
            if not is_commit_id(raw_sha) or raw_sha in seen_shas:
                continue
            seen_shas.add(raw_sha)
            unique_shas.append(raw_sha)

    author_match_tag = "none" if author_match is None else f"{author_match:.3f}"
    registered: list[EvidenceProvenanceRecord] = []
    for sha in sorted(unique_shas)[: max(1, max_commits)]:
        anchor = CommitAnchor(repo=repo_name, commit=sha)
        valid, _reason = structural_validate_anchor(anchor, validation_context, in_brief=True)
        if not valid:
            continue
        origin_entity = (
            f"git_meta:{repo_name}:{sha}:commits={git_facts.commit_count}"
            f":authors={git_facts.distinct_author_count}"
            f":bulk={git_facts.bulk_commit_ratio:.3f}"
            f":author_match={author_match_tag}"
        )
        rec = register_evidence_provenance(
            state,
            anchor=anchor,
            evidence_id=None,
            origin_entity=origin_entity,
            validation_context=validation_context,
            in_brief=True,
            claim_id=claim_id,
            source_origin_override="repo_git_metadata",
            fallback_key=origin_entity,
        )
        registered.append(rec)
    return tuple(registered)


__all__ = [
    "MAX_GIT_METADATA_COMMITS_PER_REPO",
    "append_unique_link",
    "build_evidence_claim_link",
    "canonical_artifact_fingerprint",
    "classify_source_origin",
    "create_inactive_contradiction_record",
    "default_capabilities_for_origin",
    "register_evidence_provenance",
    "register_repo_git_metadata_provenance",
    "structural_validate_anchor",
]
