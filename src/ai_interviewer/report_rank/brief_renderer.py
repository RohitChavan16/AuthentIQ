"""T-3.4: Deterministic template-driven Brief rendering from validated evidence (D-012).

Follows:
- ``docs/02_REQUIREMENTS_AND_CONSTRAINTS.md`` (PREP-1..PREP-6, CON-9, TRU-5, TRU-7)
- ``docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`` §4 & §5
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §2.1 & §4
- ``docs/07_DECISION_RECORDS.md`` D-004, D-008, D-012, D-017, D-019
- ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §2 & §4
- ``starter-kit/docs/REPORT_FORMAT.md`` & ``starter-kit/harness/validate.py``

Key guarantees:
- All brief prose (``summary``, ``projects[].overview``, ``projects[].relevance``,
  ``projects[].statements[].text``, and ``plan[].focus``) is rendered deterministically
  from fixed templates and verified ledger/profile/JD structures—never raw README prose,
  unverified resume assertions, or free-form LLM generation (D-012).
- Every claim marked ``verified`` or ``contradicted`` and every rendered statement MUST
  pass strict ``EvidenceLedger`` / ``validate_evidence_item(..., in_brief=True)`` checks
  with repository evidence belonging to that project's matched ``repo``.
- Unmatched (``repo: null``), ambiguous, deadline-truncated, or validation-failed items
  degrade conservatively without fabricating provenance or converting absence into
  contradiction (D-004).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from ai_interviewer.claims.matcher import MatchedProjectRecord
from ai_interviewer.claims.verifier import ClaimsVerificationResult, ProjectVerificationResult
from ai_interviewer.harness_adapter.mapper import (
    map_claim_state,
    map_evidence_items_to_external,
    sanitize_single_line,
    validate_brief_payload,
)
from ai_interviewer.job.extractor import JDExtractionResult
from ai_interviewer.job.relevance import ProjectRelevanceRecord, RelevanceRankingResult
from ai_interviewer.models import (
    AreaName,
    BuildAnchor,
    BuildStatus,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    EvidenceItem,
    InterviewMode,
    JobRequirement,
    ResumeAnchor,
    ResumeClaim,
)
from ai_interviewer.repo_intel.build_inspector import BuildInspectionResult
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import (
    ValidationContext,
    validate_anchor,
    validate_evidence_item,
)
from ai_interviewer.utils.hashing import content_hash_id

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BRIEF_PRODUCER_ID = "T-3.4/brief_renderer"
BRIEF_STATEMENT_RULE_CODE = "D12-BRIEF-CODE-FACT"
BRIEF_STATEMENT_RULE_COMMIT = "D12-BRIEF-COMMIT-FACT"
BRIEF_STATEMENT_RULE_BUILD = "D12-BRIEF-BUILD-FACT"

_SAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9_./:-]+")
_PROSE_EXTENSIONS = (".md", ".markdown", ".rst", ".txt", ".adoc")
_MANIFEST_NAMES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "package.json",
        "go.mod",
        "cargo.toml",
        "pom.xml",
        "build.gradle",
        "gemfile",
        "dockerfile",
        "makefile",
        "cmakelists.txt",
    }
)


# ---------------------------------------------------------------------------
# Structured Rendering Audit Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BriefRenderResult:
    """Validated Brief dictionary paired with rendering diagnostics."""

    brief: dict[str, Any]
    verified_claim_count: int
    contradicted_claim_count: int
    unverifiable_claim_count: int
    statement_count: int
    rejected_evidence_ids: tuple[str, ...]
    degraded: bool
    warnings: tuple[str, ...]


# ---------------------------------------------------------------------------
# Internal Sanitization and Evidence Helpers
# ---------------------------------------------------------------------------


def _is_prose_doc_path(rel_path: str) -> bool:
    lower = rel_path.lower()
    name = Path(lower).name
    if name in _MANIFEST_NAMES or (name.startswith("requirements") and lower.endswith(".txt")):
        return False
    return lower.endswith(_PROSE_EXTENSIONS)


def _safe_identifier(value: str, *, max_len: int = 48) -> str:
    """Restrict template-interpolated identifier tokens to safe punctuation."""
    cleaned = _SAFE_IDENT_RE.sub("_", value).strip("_")
    if not cleaned:
        return "component"
    return cleaned[:max_len]


def _ensure_unique_name(raw_name: str, used_names: set[str], repo: str | None, idx: int) -> str:
    """Guarantee project name is non-empty and strictly unique within Brief."""
    base = sanitize_single_line(raw_name) if raw_name.strip() else f"Project {idx + 1}"
    candidate = base
    if candidate in used_names and repo:
        candidate = f"{base} ({repo})"
    suffix = 2
    while candidate in used_names:
        candidate = f"{base} ({suffix})"
        suffix += 1
    used_names.add(candidate)
    return candidate


def _validate_and_append_statement_evidence(
    *,
    project_id: str,
    stmt_tag: str,
    source_type: Literal["code", "commit", "build"],
    strength: Literal["strong", "moderate", "weak"],
    rule_id: str,
    area: AreaName,
    anchors: Sequence[EvidenceAnchor],
    ledger: EvidenceLedger,
    validation_context: ValidationContext,
    rejected_ids: list[str],
) -> EvidenceItem | None:
    """Validate candidate statement anchors strictly via ``ValidationContext`` & ``EvidenceLedger``."""
    if not anchors:
        return None
    has_repo_anchor = any(
        isinstance(a, (CodeAnchor, CommitAnchor, BuildAnchor)) for a in anchors
    )
    if not has_repo_anchor:
        return None

    ev_id = (
        f"ev_{content_hash_id({'producer': BRIEF_PRODUCER_ID, 'project': project_id, 'tag': stmt_tag, 'anchors': [a.model_dump(mode='json') for a in anchors]})}"
    )
    existing = ledger.get(ev_id)
    if existing is not None:
        if validate_evidence_item(existing, validation_context, in_brief=True).valid:
            return existing
        rejected_ids.append(ev_id)
        return None

    item = EvidenceItem(
        evidence_id=ev_id,
        source_type=source_type,
        polarity="neutral",
        strength=strength,
        strength_rule_id=rule_id,
        target=(project_id, stmt_tag),
        area=area,
        level=1,
        anchors=list(anchors),
        produced_by=BRIEF_PRODUCER_ID,
        turn_index=None,
    )
    # Pre-check cleanly before calling ledger.append so expected validation misses do not
    # emit stderr noise on strict stdio server tests; use ledger.append when valid.
    check = validate_evidence_item(item, validation_context, in_brief=True)
    if not check.valid:
        rejected_ids.append(ev_id)
        return None
    if not ledger.append(item, validation_context, in_brief=True):
        rejected_ids.append(ev_id)
        return None
    return item


def _collect_validated_claim_evidence(
    *,
    claim: ResumeClaim,
    repo_name: str | None,
    ledger: EvidenceLedger,
    validation_context: ValidationContext,
    rejected_ids: list[str],
) -> tuple[Literal["verified", "contradicted", "unverifiable"], list[EvidenceItem]]:
    """Verify claim status against real validated ledger evidence (never trusting labels alone)."""
    external_status = map_claim_state(claim.state)
    accepted_items: list[EvidenceItem] = []

    if external_status in ("verified", "contradicted"):
        if not repo_name:
            # Unmatched or ambiguous project CANNOT emit verified/contradicted claims
            external_status = "unverifiable"
        else:
            for ev_id in claim.evidence_ids:
                item = ledger.get(ev_id)
                if item is None:
                    rejected_ids.append(ev_id)
                    continue
                if not validate_evidence_item(item, validation_context, in_brief=True).valid:
                    rejected_ids.append(ev_id)
                    continue
                # Every repo anchor must belong to this project's matched repo and non-prose path for code
                valid_for_repo = False
                bad_anchor = False
                for anchor in item.anchors:
                    if isinstance(anchor, CodeAnchor):
                        if anchor.repo != repo_name or _is_prose_doc_path(anchor.path):
                            bad_anchor = True
                            break
                        valid_for_repo = True
                    elif isinstance(anchor, (CommitAnchor, BuildAnchor)):
                        if anchor.repo != repo_name:
                            bad_anchor = True
                            break
                        valid_for_repo = True
                if bad_anchor or not valid_for_repo:
                    rejected_ids.append(ev_id)
                    continue
                accepted_items.append(item)

            if not accepted_items:
                external_status = "unverifiable"

    if external_status == "unverifiable":
        # Anchor to exact resume quote when valid against ValidationContext (sample_run parity);
        # otherwise omit ungrounded evidence safely without failing schema validation.
        resume_anchor = ResumeAnchor(quote=claim.quote)
        if validate_anchor(resume_anchor, validation_context, in_brief=True).valid:
            ev_id = (
                f"ev_{content_hash_id({'claim': claim.claim_id, 'type': 'resume', 'quote': claim.quote})}"
            )
            ev_item = ledger.get(ev_id)
            if ev_item is None:
                cand_item = EvidenceItem(
                    evidence_id=ev_id,
                    source_type="resume",
                    polarity="neutral",
                    strength="weak",
                    strength_rule_id="D12-UNVERIFIABLE-RESUME-SPAN",
                    target=(claim.project_id, claim.claim_id),
                    area="understanding",
                    level=1,
                    anchors=[resume_anchor],
                    produced_by=BRIEF_PRODUCER_ID,
                    turn_index=None,
                )
                if validate_evidence_item(cand_item, validation_context, in_brief=True).valid:
                    if ledger.append(cand_item, validation_context, in_brief=True):
                        ev_item = cand_item
            if ev_item is not None and validate_evidence_item(ev_item, validation_context, in_brief=True).valid:
                return "unverifiable", [ev_item]
        return "unverifiable", []

    return external_status, accepted_items


def _build_verified_statements(
    *,
    project_id: str,
    repo_name: str | None,
    profile: ProjectProfile | None,
    build_result: BuildInspectionResult | None,
    build_status: BuildStatus,
    ledger: EvidenceLedger,
    validation_context: ValidationContext,
    rejected_ids: list[str],
) -> list[dict[str, Any]]:
    """Generate deterministic D-012 project statements strictly backed by validated repo evidence."""
    if not repo_name or not validation_context.has_repo(repo_name):
        return []

    statements: list[dict[str, Any]] = []

    # Locate validated CommitAnchor on main if git available
    valid_commit_anchor: CommitAnchor | None = None
    if profile is not None and profile.repository.git.available and profile.repository.git.commit_count >= 1:
        for rel_path in sorted(profile.repository.git.path_commits):
            commits = profile.repository.git.path_commits[rel_path]
            if not commits:
                continue
            cand = CommitAnchor(repo=repo_name, commit=commits[0])
            if validate_anchor(cand, validation_context, in_brief=True).valid:
                valid_commit_anchor = cand
                break

    # 1. Commit history statement (matching sample_run style, strictly factual per D-008)
    if profile is not None and valid_commit_anchor is not None:
        git_facts = profile.repository.git
        ev = _validate_and_append_statement_evidence(
            project_id=project_id,
            stmt_tag="commit_history",
            source_type="commit",
            strength="weak",
            rule_id=BRIEF_STATEMENT_RULE_COMMIT,
            area="ownership",
            anchors=[valid_commit_anchor],
            ledger=ledger,
            validation_context=validation_context,
            rejected_ids=rejected_ids,
        )
        if ev is not None:
            statements.append(
                {
                    "text": (
                        f"Branch main of {repo_name} records {git_facts.commit_count} commit(s) across "
                        f"{git_facts.distinct_author_count} author identity/identities "
                        f"(latest verified commit {valid_commit_anchor.commit[:10]})."
                    ),
                    "evidence": map_evidence_items_to_external([ev]),
                }
            )

    # 2. Code structure & language statement (preferring non-prose source files, falling back to valid file on main)
    if profile is not None:
        ranked_paths = [rf.path for rf in sorted(profile.ranked_files, key=lambda r: (r.rank, r.path))]
        ordered_paths = [p for p in ranked_paths if not _is_prose_doc_path(p)] + [
            p for p in ranked_paths if _is_prose_doc_path(p)
        ]
        if not ordered_paths and profile.symbols:
            ordered_paths = [s.path for s in profile.symbols if s.repo_name == repo_name]

        cited_code_anchor: CodeAnchor | None = None
        for rel_path in ordered_paths:
            line_count, _err = validation_context.line_count(repo_name, rel_path)
            if line_count is None or line_count < 1:
                continue
            cand = CodeAnchor(
                repo=repo_name,
                path=rel_path,
                start_line=1,
                end_line=min(line_count, 20),
            )
            if validate_anchor(cand, validation_context, in_brief=True).valid:
                cited_code_anchor = cand
                break

        if cited_code_anchor is not None:
            anchors: list[EvidenceAnchor] = [cited_code_anchor]
            if valid_commit_anchor is not None:
                anchors.append(valid_commit_anchor)
            ev = _validate_and_append_statement_evidence(
                project_id=project_id,
                stmt_tag="code_structure",
                source_type="code",
                strength="moderate",
                rule_id=BRIEF_STATEMENT_RULE_CODE,
                area="understanding",
                anchors=anchors,
                ledger=ledger,
                validation_context=validation_context,
                rejected_ids=rejected_ids,
            )
            if ev is not None:
                langs = sorted(
                    ((lang, cnt) for lang, cnt in profile.repository.languages.items() if cnt > 0),
                    key=lambda kv: (-kv[1], kv[0]),
                )
                lang_text = (
                    ", ".join(f"{lang} ({cnt})" for lang, cnt in langs[:4])
                    if langs
                    else "no parsed code languages"
                )
                statements.append(
                    {
                        "text": (
                            f"Repository {repo_name} has {profile.repository.file_count} file(s) on main "
                            f"({lang_text}) and {len(profile.symbols)} indexed symbol(s) "
                            f"(cited anchor: {cited_code_anchor.path})."
                        ),
                        "evidence": map_evidence_items_to_external([ev]),
                    }
                )

        # 3. Verified architectural/code decisions (up to 2 non-prose validated DecisionCandidates)
        decision_count = 0
        for dec in profile.decisions:
            if decision_count >= 2:
                break
            if not dec.verified or dec.code_anchor is None or dec.code_anchor.repo != repo_name:
                continue
            if _is_prose_doc_path(dec.code_anchor.path):
                continue
            ev = _validate_and_append_statement_evidence(
                project_id=project_id,
                stmt_tag=f"decision_{dec.decision_id}",
                source_type="code",
                strength="moderate",
                rule_id=BRIEF_STATEMENT_RULE_CODE,
                area="design_reasoning",
                anchors=[dec.code_anchor],
                ledger=ledger,
                validation_context=validation_context,
                rejected_ids=rejected_ids,
            )
            if ev is not None:
                safe_ident = _safe_identifier(dec.identifier_desc)
                statements.append(
                    {
                        "text": (
                            f"Verified {dec.decision_kind} component {safe_ident} in "
                            f"{dec.code_anchor.path} (lines {dec.code_anchor.start_line}-"
                            f"{dec.code_anchor.end_line})."
                        ),
                        "evidence": map_evidence_items_to_external([ev]),
                    }
                )
                decision_count += 1

    # 4. Build & run status statement (strictly preserving supplied failure/success/run_exit_code)
    build_facts = (
        build_result.build_facts
        if build_result is not None
        else (profile.repository.build if profile is not None else None)
    )
    if build_facts is not None or build_status in ("success", "failure"):
        norm_build_texts = validation_context.normalized_build_texts(repo_name)
        quote: str | None = None
        if build_result is not None and build_result.traceback_lines:
            for tb in build_result.traceback_lines:
                cand_q = tb.strip()
                if cand_q and validate_anchor(BuildAnchor(repo=repo_name, quote=cand_q), validation_context, in_brief=True).valid:
                    quote = cand_q
                    break
        if quote is None and norm_build_texts:
            snippet = norm_build_texts[0][:180].strip()
            if snippet and validate_anchor(BuildAnchor(repo=repo_name, quote=snippet), validation_context, in_brief=True).valid:
                quote = snippet

        build_anchor = BuildAnchor(repo=repo_name, quote=quote)
        ev = _validate_and_append_statement_evidence(
            project_id=project_id,
            stmt_tag="build_status",
            source_type="build",
            strength="moderate",
            rule_id=BRIEF_STATEMENT_RULE_BUILD,
            area="understanding",
            anchors=[build_anchor],
            ledger=ledger,
            validation_context=validation_context,
            rejected_ids=rejected_ids,
        )
        if ev is not None:
            if build_facts is not None and build_status == "success" and build_facts.run_exit_code not in (None, 0):
                stmt_text = (
                    f"Build succeeded for {repo_name} (build exit code {build_facts.build_exit_code}), "
                    f"while run command exited with code {build_facts.run_exit_code}."
                )
            elif build_facts is not None:
                stmt_text = (
                    f"Build result for {repo_name} is {build_status} "
                    f"(build exit code {build_facts.build_exit_code})."
                )
            else:
                stmt_text = f"Build result for {repo_name} is {build_status}."
            statements.append(
                {
                    "text": stmt_text,
                    "evidence": map_evidence_items_to_external([ev]),
                }
            )

    return statements


# ---------------------------------------------------------------------------
# D-012 Overview, Relevance, Summary & Four-Area Plan Templates
# ---------------------------------------------------------------------------


def _render_project_overview(
    *,
    name: str,
    repo_name: str | None,
    match_status: str,
    profile: ProjectProfile | None,
    verified_cnt: int,
    contra_cnt: int,
    unverif_cnt: int,
    deadline_truncated: bool,
) -> str:
    if repo_name is None:
        return (
            f"Project {name!r} ({match_status}): no unique supplied repository was matched; "
            f"{unverif_cnt} resume claim(s) remain unverifiable."
        )
    if profile is None or profile.limited_analysis or deadline_truncated:
        file_note = (
            f"{profile.repository.file_count} file(s) inspected"
            if profile is not None
            else "repository metadata unavailable"
        )
        return (
            f"Project {name!r} matched to repository {repo_name!r} ({file_note}, limited/partial analysis); "
            f"claims: {verified_cnt} verified, {contra_cnt} contradicted, {unverif_cnt} unverifiable."
        )
    langs = ", ".join(
        f"{lang} ({cnt})"
        for lang, cnt in sorted(profile.repository.languages.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt > 0
    ) or "unclassified files"
    return (
        f"Project {name!r} matched to repository {repo_name!r} ({profile.repository.file_count} files on main, "
        f"{langs}, {len(profile.symbols)} indexed symbol(s)); "
        f"claims: {verified_cnt} verified, {contra_cnt} contradicted, {unverif_cnt} unverifiable."
    )


def _render_four_area_plan(
    *,
    ordered_projects: Sequence[MatchedProjectRecord],
    project_briefs: Sequence[dict[str, Any]],
    profiles_by_repo: Mapping[str, ProjectProfile],
    ranking: RelevanceRankingResult | None,
    extraction: JDExtractionResult | None,
) -> list[dict[str, str]]:
    """Render deterministic D-012 4-area interview plan from verified facts and JD targets."""
    matched_names = [p["name"] for p in project_briefs if p["repo"] is not None]
    primary_brief = next((p for p in project_briefs if p["repo"] is not None), None)

    # 1. Ownership area (process/history focus, strictly avoiding authorship assumptions)
    if primary_brief is not None:
        primary_repo = primary_brief["repo"]
        profile = profiles_by_repo.get(primary_repo) if primary_repo else None
        contra_claims = [c for c in primary_brief["claims"] if c["status"] == "contradicted"]
        if profile is not None and profile.repository.git.available:
            commit_cnt = profile.repository.git.commit_count
            git_note = (
                f"{commit_cnt} commit(s) recorded on main"
                if commit_cnt > 1
                else "single-commit/shallow history on main"
            )
        else:
            git_note = "unavailable git commit history"
        extra = (
            f" Clarify {len(contra_claims)} contradicted resume claim(s) via concrete walkthrough."
            if contra_claims
            else ""
        )
        ownership_focus = (
            f"Probe implementation process, debugging history, and commit evolution on {primary_brief['name']} "
            f"(repo {primary_repo}, {git_note}).{extra}"
        )
    elif project_briefs:
        ownership_focus = (
            f"No project matched a unique supplied repository ({len(project_briefs)} unmatched/ambiguous); "
            "probe implementation authorship and development history directly in conversation."
        )
    else:
        ownership_focus = (
            "No resume projects or repositories available; ask candidate to describe recent code "
            "they implemented and maintained."
        )

    # 2. Understanding area (core behavior & execution flow on validated code anchors)
    if primary_brief is not None:
        primary_repo = primary_brief["repo"]
        profile = profiles_by_repo.get(primary_repo) if primary_repo else None
        code_paths: list[str] = []
        if profile is not None:
            for rf in sorted(profile.ranked_files, key=lambda r: (r.rank, r.path)):
                if not _is_prose_doc_path(rf.path):
                    code_paths.append(_safe_identifier(rf.path))
                if len(code_paths) >= 2:
                    break
        target_str = (
            f" focusing on {', '.join(code_paths)}"
            if code_paths
            else ""
        )
        understanding_focus = (
            f"Verify end-to-end execution flow and component responsibilities on {primary_brief['name']} "
            f"(repo {primary_repo}{target_str})."
        )
    else:
        understanding_focus = (
            "Verify candidate understanding of architecture, inputs, outputs, and error cases "
            "on their stated software work."
        )

    # 3. Design reasoning area (architecture trade-offs & adaptation)
    if primary_brief is not None:
        primary_repo = primary_brief["repo"]
        profile = profiles_by_repo.get(primary_repo) if primary_repo else None
        dec_kinds = sorted(
            {
                d.decision_kind
                for d in (profile.decisions if profile is not None else ())
                if d.verified and d.code_anchor is not None and not _is_prose_doc_path(d.code_anchor.path)
            }
        )
        pattern_note = (
            f" covering verified patterns ({', '.join(dec_kinds[:3])})"
            if dec_kinds
            else ""
        )
        design_focus = (
            f"Explore design trade-offs, failure modes, and constraint adaptation on {primary_brief['name']}{pattern_note}."
        )
    else:
        design_focus = (
            "Explore design trade-offs, data modeling choices, and adaptation under new constraints."
        )

    # 4. Job fit area (concrete extracted JD requirements without invented tiers per D-019)
    reqs: tuple[JobRequirement, ...] = ()
    if ranking is not None and ranking.requirements:
        reqs = ranking.requirements
    elif extraction is not None and extraction.requirements:
        reqs = extraction.requirements

    if reqs:
        topics = [sanitize_single_line(r.text.split(":", 1)[0])[:40] for r in reqs[:4]]
        scope_note = (
            f" across {', '.join(matched_names[:2])}"
            if matched_names
            else " against candidate experience"
        )
        job_fit_focus = (
            f"Assess concrete job-description requirements ({', '.join(topics)}){scope_note}, "
            "probing uncovered requirements without assuming missing skills indicate inability."
        )
    else:
        job_fit_focus = (
            "No concrete assessable JD requirements extracted; ask candidate how their technical "
            "experience aligns with core engineering responsibilities."
        )

    return [
        {"area": "ownership", "focus": sanitize_single_line(ownership_focus)},
        {"area": "understanding", "focus": sanitize_single_line(understanding_focus)},
        {"area": "design_reasoning", "focus": sanitize_single_line(design_focus)},
        {"area": "job_fit", "focus": sanitize_single_line(job_fit_focus)},
    ]


def _render_summary(
    *,
    mode: InterviewMode,
    project_briefs: Sequence[dict[str, Any]],
    total_repos_supplied: int,
    verified_cnt: int,
    contra_cnt: int,
    unverif_cnt: int,
    req_count: int,
    deadline_exceeded: bool,
    warnings: Sequence[str],
) -> str:
    matched_cnt = sum(1 for p in project_briefs if p["repo"] is not None)
    failed_builds = [p["repo"] for p in project_briefs if p["repo"] and p["build_status"] == "failure"]

    parts = [
        f"Prepared interview brief ({mode} mode): {len(project_briefs)} resume project(s) "
        f"({matched_cnt} matched across {total_repos_supplied} supplied repository/repositories); "
        f"claims: {verified_cnt} verified, {contra_cnt} contradicted, {unverif_cnt} unverifiable; "
        f"{req_count} concrete JD requirement(s) extracted."
    ]
    if failed_builds:
        parts.append(f"Build failure recorded for: {', '.join(failed_builds)}.")
    if deadline_exceeded:
        parts.append(
            "Soft preparation deadline reached: remaining optional enrichment was skipped and "
            "unverified items remain conservatively marked unverifiable."
        )
    elif warnings:
        parts.append(f"Preparation caveats recorded ({len(warnings)} notice(s); missing evidence stays unverifiable).")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Public Brief Renderer Entry Point
# ---------------------------------------------------------------------------


def render_brief(
    *,
    mode: InterviewMode,
    matched_records: Sequence[MatchedProjectRecord],
    ledger: EvidenceLedger,
    validation_context: ValidationContext,
    verification: ClaimsVerificationResult | None = None,
    extraction: JDExtractionResult | None = None,
    ranking: RelevanceRankingResult | None = None,
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile] = (),
    build_results: Sequence[BuildInspectionResult] | Mapping[str, BuildInspectionResult] = (),
    build_statuses_by_repo: Mapping[str, BuildStatus] | None = None,
    total_repos_supplied: int | None = None,
    deadline_exceeded: bool = False,
    preparation_warnings: Sequence[str] = (),
) -> BriefRenderResult:
    """Render and validate a complete starter-kit compliant ``Brief`` dict (T-3.4, D-012).

    Preserves T-3.3 relevance order when ``ranking`` is provided, enforces repository
    and project-name uniqueness, validates every claim/statement evidence item via
    ``EvidenceLedger`` and ``ValidationContext`` (``in_brief=True``), and validates
    the resulting payload against ``validate_brief_payload``.
    """
    profiles_by_repo: dict[str, ProjectProfile] = (
        dict(profiles)
        if isinstance(profiles, Mapping)
        else {p.repo_name: p for p in profiles}
    )
    build_by_repo: dict[str, BuildInspectionResult] = (
        dict(build_results)
        if isinstance(build_results, Mapping)
        else {b.repo: b for b in build_results}
    )
    supplied_build_status: dict[str, BuildStatus] = (
        dict(build_statuses_by_repo) if build_statuses_by_repo is not None else {}
    )
    for rname, bres in build_by_repo.items():
        supplied_build_status.setdefault(rname, bres.build_facts.status)
    for rname, prof in profiles_by_repo.items():
        supplied_build_status.setdefault(rname, prof.repository.build.status)

    ordered_records: tuple[MatchedProjectRecord, ...] = (
        ranking.ordered_projects if ranking is not None else tuple(matched_records)
    )
    verif_by_project: dict[str, ProjectVerificationResult] = (
        {pv.project.project_id: pv for pv in verification.projects}
        if verification is not None
        else {}
    )
    rel_by_project: dict[str, ProjectRelevanceRecord] = (
        dict(ranking.records_by_project) if ranking is not None else {}
    )

    used_names: set[str] = set()
    used_repos: set[str] = set()
    rejected_ids: list[str] = []
    warnings: list[str] = list(preparation_warnings)

    total_verified = 0
    total_contradicted = 0
    total_unverifiable = 0
    total_statements = 0
    project_briefs: list[dict[str, Any]] = []

    for idx, rec in enumerate(ordered_records):
        proj = rec.project
        candidate_repo = proj.repo_name
        # Enforce brief invariants: unresolved/ambiguous/duplicate/unknown repo becomes None
        if (
            proj.match_status != "matched"
            or not candidate_repo
            or not validation_context.has_repo(candidate_repo)
            or candidate_repo in used_repos
        ):
            brief_repo: str | None = None
            brief_build_status: BuildStatus = "unknown"
        else:
            brief_repo = candidate_repo
            used_repos.add(brief_repo)
            brief_build_status = supplied_build_status.get(brief_repo, proj.build_status)

        unique_name = _ensure_unique_name(proj.name, used_names, brief_repo, idx)
        profile = profiles_by_repo.get(brief_repo) if brief_repo else None
        build_res = build_by_repo.get(brief_repo) if brief_repo else None

        # Claims (from T-3.2 verification when available; otherwise safe unverifiable bullet spans)
        proj_verif = verif_by_project.get(proj.project_id)
        claims_out: list[dict[str, Any]] = []
        p_ver = 0
        p_con = 0
        p_unv = 0

        if proj_verif is not None:
            for clm in proj_verif.claims:
                status, accepted_ev = _collect_validated_claim_evidence(
                    claim=clm,
                    repo_name=brief_repo,
                    ledger=ledger,
                    validation_context=validation_context,
                    rejected_ids=rejected_ids,
                )
                if status == "verified":
                    p_ver += 1
                elif status == "contradicted":
                    p_con += 1
                else:
                    p_unv += 1
                claims_out.append(
                    {
                        "claim": clm.quote,
                        "status": status,
                        "evidence": map_evidence_items_to_external(accepted_ev),
                    }
                )
        else:
            # Conservative degraded fallback when T-3.2 skipped or deadline interrupted
            for b_idx, bullet in enumerate(rec.extracted.bullets):
                b_quote = bullet.quote.strip() or bullet.text.strip()
                if not b_quote:
                    continue
                synthetic_claim = ResumeClaim(
                    claim_id=f"clm_{content_hash_id({'project': proj.project_id, 'idx': b_idx, 'q': b_quote})}",
                    project_id=proj.project_id,
                    quote=b_quote,
                    claim_type="feature",
                    state="unclear",
                    evidence_ids=[],
                    reason_code="verification_unavailable",
                )
                status, accepted_ev = _collect_validated_claim_evidence(
                    claim=synthetic_claim,
                    repo_name=brief_repo,
                    ledger=ledger,
                    validation_context=validation_context,
                    rejected_ids=rejected_ids,
                )
                p_unv += 1
                claims_out.append(
                    {
                        "claim": b_quote,
                        "status": status,
                        "evidence": map_evidence_items_to_external(accepted_ev),
                    }
                )

        total_verified += p_ver
        total_contradicted += p_con
        total_unverifiable += p_unv

        statements_out = _build_verified_statements(
            project_id=proj.project_id,
            repo_name=brief_repo,
            profile=profile,
            build_result=build_res,
            build_status=brief_build_status,
            ledger=ledger,
            validation_context=validation_context,
            rejected_ids=rejected_ids,
        )
        total_statements += len(statements_out)

        rel_rec = rel_by_project.get(proj.project_id)
        if rel_rec is not None:
            relevance_text = rel_rec.to_brief_relevance_text()
        elif brief_repo is None:
            relevance_text = (
                "Unmatched or ambiguous repository: cannot verify overlap with "
                "job description requirements."
            )
        else:
            relevance_text = (
                f"Matched repository {brief_repo!r}; job description relevance "
                "assessment unavailable or incomplete."
            )

        overview_text = _render_project_overview(
            name=unique_name,
            repo_name=brief_repo,
            match_status=proj.match_status,
            profile=profile,
            verified_cnt=p_ver,
            contra_cnt=p_con,
            unverif_cnt=p_unv,
            deadline_truncated=deadline_exceeded or (proj_verif.truncated if proj_verif else False),
        )

        project_briefs.append(
            {
                "name": unique_name,
                "repo": brief_repo,
                "overview": overview_text,
                "relevance": relevance_text,
                "build_status": brief_build_status,
                "claims": claims_out,
                "statements": statements_out,
            }
        )

    plan_out = _render_four_area_plan(
        ordered_projects=ordered_records,
        project_briefs=project_briefs,
        profiles_by_repo=profiles_by_repo,
        ranking=ranking,
        extraction=extraction,
    )

    req_count = (
        len(extraction.requirements)
        if extraction is not None
        else (len(ranking.requirements) if ranking is not None else 0)
    )
    repo_count = (
        total_repos_supplied
        if total_repos_supplied is not None
        else len(validation_context.repo_names)
    )
    if rejected_ids:
        warnings.append(f"rejected_unresolvable_evidence:{len(rejected_ids)}")

    summary_text = _render_summary(
        mode=mode,
        project_briefs=project_briefs,
        total_repos_supplied=repo_count,
        verified_cnt=total_verified,
        contra_cnt=total_contradicted,
        unverif_cnt=total_unverifiable,
        req_count=req_count,
        deadline_exceeded=deadline_exceeded,
        warnings=warnings,
    )

    validated = validate_brief_payload(
        {
            "summary": summary_text,
            "projects": project_briefs,
            "plan": plan_out,
        }
    )

    return BriefRenderResult(
        brief=validated,
        verified_claim_count=total_verified,
        contradicted_claim_count=total_contradicted,
        unverifiable_claim_count=total_unverifiable,
        statement_count=total_statements,
        rejected_evidence_ids=tuple(rejected_ids),
        degraded=deadline_exceeded or bool(warnings),
        warnings=tuple(warnings),
    )


__all__ = [
    "BRIEF_PRODUCER_ID",
    "BriefRenderResult",
    "render_brief",
]
