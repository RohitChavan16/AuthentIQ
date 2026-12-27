"""Coverage matrix and deterministic anchored question pool builder (T-4.1, D-009).

Builds the ``(project, area, level)`` coverage matrix and precomputes up to 10
repository-/history-/resume-/JD-anchored ``PlannedQuestion`` candidates during
``start()`` without invoking any LLM or leaking raw untrusted text.

Follows:
- ``docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`` §4 & §8
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §4.2 & §6 (QT-1..QT-10)
- ``docs/07_DECISION_RECORDS.md`` D-004, D-006, D-007, D-009, D-017, D-019
- ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §2–§4 (V-12, Option B)
- ``docs/10_DIFFERENTIATING_FEATURE.md`` (Option B core; Option A deferred)
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from ai_interviewer.claims.matcher import MatchedProjectRecord, ProjectMatchResult
from ai_interviewer.claims.verifier import ClaimsVerificationResult, ProjectVerificationResult
from ai_interviewer.job.extractor import JDExtractionResult
from ai_interviewer.job.relevance import ProjectRelevanceRecord, RelevanceRankingResult
from ai_interviewer.models import (
    AreaName,
    CodeAnchor,
    CodeSymbol,
    CommitAnchor,
    EvidenceAnchor,
    JobDescriptionAnchor,
    JobRequirement,
    NonEmptyText,
    PlannedQuestion,
    ResumeAnchor,
    ResumeClaim,
    SkillLevel,
    _StrictModel,
)
from ai_interviewer.planner.templates import (
    ALLOWED_SKILL_TOKENS,
    CONSTRAINT_CHANGE_BY_CATEGORY,
    EDGE_KIND_BY_CATEGORY,
    PATTERN_OR_TECH_BY_DECISION_KIND,
    PURPOSE_KIND_BY_DECISION_CATEGORY,
    RenderedTemplateQuestion,
    TemplateId,
    is_prose_doc_path,
    make_expected_fact,
    render_qt1,
    render_qt2,
    render_qt3,
    render_qt4,
    render_qt5,
    render_qt6,
    render_qt7,
    render_qt7_resume_fallback,
    render_qt8,
    render_qt9,
    sanitize_project_slot,
    validate_path_slot,
    validate_short_hash_slot,
    validate_skill_token_slot,
    validate_symbol_slot,
)
from ai_interviewer.repo_intel.profiler import DecisionCandidate, ProjectProfile
from ai_interviewer.state_evidence.grounding import validate_planned_fact_grounding
from ai_interviewer.state_evidence.state import MAX_INTERVIEW_TURNS
from ai_interviewer.state_evidence.validators import ValidationContext, validate_anchor

ASSESSMENT_AREAS: tuple[AreaName, ...] = (
    "ownership",
    "understanding",
    "design_reasoning",
    "job_fit",
)
ASSESSMENT_LEVELS: tuple[SkillLevel, ...] = (1, 2, 3, 4)

CoverageCellStatus = Literal[
    "uncovered",
    "probed",
    "covered",
    "ceiling",
    "exhausted",
    "ineligible",
]
GroundingMode = Literal["repo_grounded", "resume_only_fallback", "ineligible"]
QuestionGroundingMode = Literal["repo_grounded", "resume_only_fallback"]

# Documented area/level support in QT-1..QT-8
_SUPPORTED_TEMPLATES_BY_CELL: dict[tuple[AreaName, SkillLevel], tuple[TemplateId, ...]] = {
    ("understanding", 1): ("QT-1",),
    ("understanding", 2): ("QT-2",),
    ("design_reasoning", 3): ("QT-3",),
    ("design_reasoning", 4): ("QT-4",),
    ("ownership", 1): ("QT-5", "QT-6"),
    ("ownership", 2): ("QT-7",),
    ("job_fit", 2): ("QT-8",),
}

_TOKEN_RE = re.compile(r"[a-z0-9_.+#-]+")


class CoverageCell(_StrictModel):
    """Single ``(project, area, level)`` cell in the planner coverage matrix."""

    project_id: NonEmptyText | None = None
    project_name: NonEmptyText | None = None
    repo_name: NonEmptyText | None = None
    match_status: Literal["matched", "ambiguous", "unmatched", "none"]
    area: AreaName
    level: SkillLevel
    assessable: bool
    grounding_mode: GroundingMode = "ineligible"
    ineligible_reason: str | None = None
    candidate_pq_ids: list[NonEmptyText] = Field(default_factory=list)
    retained_pq_ids: list[NonEmptyText] = Field(default_factory=list)
    fallback_pq_ids: list[NonEmptyText] = Field(default_factory=list)
    provenance_anchors: list[EvidenceAnchor] = Field(default_factory=list)
    status: CoverageCellStatus
    attempt_count: int = Field(default=0, ge=0)
    failure_count: int = Field(default=0, ge=0)
    ceiling_reached: bool = False


class CoverageMatrix(_StrictModel):
    """Deterministic ``(project, area, level)`` coverage matrix across candidate projects."""

    cells: list[CoverageCell] = Field(default_factory=list)
    project_order: list[NonEmptyText] = Field(default_factory=list)

    def get_cell(
        self,
        project_id: str | None,
        area: AreaName,
        level: SkillLevel,
    ) -> CoverageCell | None:
        """Return matching cell for ``(project_id, area, level)``, or None."""
        for cell in self.cells:
            if cell.project_id == project_id and cell.area == area and cell.level == level:
                return cell
        return None

    def assessable_cells(self) -> tuple[CoverageCell, ...]:
        """Return all repository-assessable cells in deterministic matrix order."""
        return tuple(
            cell
            for cell in self.cells
            if cell.assessable and cell.grounding_mode == "repo_grounded"
        )

    def fallback_cells(self) -> tuple[CoverageCell, ...]:
        """Return all zero-repo resume-only fallback cells in deterministic order."""
        return tuple(
            cell
            for cell in self.cells
            if cell.grounding_mode == "resume_only_fallback"
        )

    def cells_for_project(self, project_id: str | None) -> tuple[CoverageCell, ...]:
        """Return all cells belonging to *project_id* in area/level order."""
        return tuple(cell for cell in self.cells if cell.project_id == project_id)

    def cells_for_area(self, area: AreaName) -> tuple[CoverageCell, ...]:
        """Return all cells belonging to *area* in project/level order."""
        return tuple(cell for cell in self.cells if cell.area == area)


@dataclass(frozen=True)
class SkippedQuestionRecord:
    """Audit record explaining why a template or candidate question was omitted."""

    project_id: str | None
    area: AreaName
    level: SkillLevel
    template_id: TemplateId | None
    reason: str


@dataclass(frozen=True)
class QuestionPoolResult:
    """Precomputed coverage matrix and bounded anchored question pool (max 10 primary)."""

    coverage_matrix: CoverageMatrix
    questions: tuple[PlannedQuestion, ...]
    standby_probes: tuple[PlannedQuestion, ...]
    all_candidates: tuple[PlannedQuestion, ...]
    template_ids_by_pq_id: dict[str, TemplateId]
    grounding_modes_by_pq_id: dict[str, QuestionGroundingMode]
    fallback_pq_ids: frozenset[str]
    skipped_candidates: tuple[SkippedQuestionRecord, ...]
    candidate_count_considered: int
    retained_count: int
    skipped_count: int
    zero_repo_fallback_used: bool
    elapsed_seconds: float
    per_project_elapsed_seconds: dict[str, float]
    warnings: tuple[str, ...]

    def is_repo_grounded(self, pq_id: str) -> bool:
        """Return True iff *pq_id* is repository-grounded (never True for resume-only fallbacks)."""
        return self.grounding_modes_by_pq_id.get(pq_id) == "repo_grounded"


# ---------------------------------------------------------------------------
# Internal Validation & Deterministic Selection Helpers
# ---------------------------------------------------------------------------


def _anchor_key(anchor: EvidenceAnchor) -> str:
    payload = anchor.model_dump(mode="json")
    return "|".join(f"{k}={payload[k]!r}" for k in sorted(payload))


def _deduplicate_anchors(anchors: Sequence[EvidenceAnchor]) -> list[EvidenceAnchor]:
    out: list[EvidenceAnchor] = []
    seen: set[str] = set()
    for anchor in anchors:
        key = _anchor_key(anchor)
        if key not in seen:
            seen.add(key)
            out.append(anchor)
    return out


def _validate_anchor_in_pool(
    anchor: EvidenceAnchor,
    validation_context: ValidationContext | None,
) -> bool:
    if validation_context is None:
        return False
    if isinstance(anchor, CodeAnchor) and is_prose_doc_path(anchor.path):
        return False
    return validate_anchor(anchor, validation_context, in_brief=True).valid


def _sorted_valid_symbols(
    profile: ProjectProfile,
    validation_context: ValidationContext | None,
) -> list[tuple[CodeSymbol, CodeAnchor]]:
    """Return validated non-prose ``CodeSymbol``s sorted by deterministic structural rank."""
    ranked_file_order = {rf.path: rf.rank for rf in profile.ranked_files}
    valid: list[tuple[CodeSymbol, CodeAnchor]] = []
    for sym in sorted(
        profile.symbols,
        key=lambda s: (
            -round(s.rank_score, 10),
            ranked_file_order.get(s.path, 10**6),
            s.path,
            s.start_line,
            s.name,
            s.symbol_id,
        ),
    ):
        try:
            validate_symbol_slot(sym.name)
            validate_path_slot(sym.path)
        except ValueError:
            continue
        anchor = CodeAnchor(
            repo=profile.repo_name,
            path=sym.path,
            start_line=sym.start_line,
            end_line=sym.end_line,
        )
        if _validate_anchor_in_pool(anchor, validation_context):
            valid.append((sym, anchor))
    return valid


def _sorted_valid_decisions(
    profile: ProjectProfile,
    validation_context: ValidationContext | None,
) -> list[tuple[DecisionCandidate, CodeAnchor]]:
    """Return verified non-prose ``DecisionCandidate``s in deterministic order."""
    ranked_file_order = {rf.path: rf.rank for rf in profile.ranked_files}
    category_priority = {
        "storage_db": 0,
        "concurrency_async": 1,
        "api_routes": 2,
        "entry_point": 3,
        "architecture_pattern": 4,
        "test_infrastructure": 5,
        "dependency_import": 6,
        "other": 7,
    }
    valid: list[tuple[DecisionCandidate, CodeAnchor]] = []
    for dec in sorted(
        profile.decisions,
        key=lambda d: (
            category_priority.get(d.category, 8),
            ranked_file_order.get(d.code_anchor.path, 10**6) if d.code_anchor else 10**6,
            d.code_anchor.path if d.code_anchor else "",
            d.code_anchor.start_line if d.code_anchor else 0,
            d.decision_id,
        ),
    ):
        if not dec.verified or dec.code_anchor is None:
            continue
        try:
            validate_path_slot(dec.code_anchor.path)
        except ValueError:
            continue
        if _validate_anchor_in_pool(dec.code_anchor, validation_context):
            valid.append((dec, dec.code_anchor))
    return valid


def _sorted_non_prose_files(
    profile: ProjectProfile,
    validation_context: ValidationContext | None,
) -> list[tuple[str, CodeAnchor]]:
    """Return validated non-prose repository files in deterministic ranked order."""
    out: list[tuple[str, CodeAnchor]] = []
    seen: set[str] = set()
    for rf in sorted(profile.ranked_files, key=lambda item: (item.rank, item.path)):
        if rf.path in seen:
            continue
        try:
            validate_path_slot(rf.path)
        except ValueError:
            continue
        if validation_context is None:
            continue
        count, _err = validation_context.line_count(profile.repo_name, rf.path)
        if count is None or count < 1:
            continue
        anchor = CodeAnchor(
            repo=profile.repo_name,
            path=rf.path,
            start_line=1,
            end_line=min(count, 30),
        )
        if _validate_anchor_in_pool(anchor, validation_context):
            seen.add(rf.path)
            out.append((rf.path, anchor))
    return out


def _select_component_name_for_anchor(
    anchor: CodeAnchor,
    symbols: Sequence[tuple[CodeSymbol, CodeAnchor]],
) -> str:
    """Find best validated symbol covering *anchor*, falling back to safe path stem."""
    best: CodeSymbol | None = None
    for sym, _sym_anchor in symbols:
        if sym.path != anchor.path:
            continue
        if sym.start_line <= anchor.end_line and sym.end_line >= anchor.start_line:
            if best is None or (sym.end_line - sym.start_line) < (best.end_line - best.start_line):
                best = sym
    if best is not None:
        return best.name
    for sym, _sym_anchor in symbols:
        if sym.path == anchor.path:
            return sym.name
    stem = anchor.path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    try:
        return validate_symbol_slot(stem)
    except ValueError:
        return "module_entry"


def _unambiguous_qt7_claim_id(
    tech_tok: str,
    r_anchor: ResumeAnchor,
    proj_verif: ProjectVerificationResult | None,
) -> str | None:
    """Return a single ``claim_id`` only when ``QT-7`` unambiguously maps to one project claim."""
    if proj_verif is None or not proj_verif.claims:
        return None
    tok_low = tech_tok.lower()
    matching_claims: list[ResumeClaim] = []
    seen_ids: set[str] = set()
    anchor_norm = " ".join(r_anchor.quote.lower().split())

    for clm in sorted(proj_verif.claims, key=lambda c: c.claim_id):
        quote_low = clm.quote.lower()
        toks = {t.strip(".,!?;:") for t in _TOKEN_RE.findall(quote_low)}
        tok_in_claim = tok_low in toks or (
            any(ch in tok_low for ch in (".", "+", "#")) and tok_low in quote_low
        )
        if tok_in_claim and clm.claim_id not in seen_ids:
            seen_ids.add(clm.claim_id)
            matching_claims.append(clm)

    if len(matching_claims) != 1:
        return None

    only_claim = matching_claims[0]
    records_by_id = {rec.claim.claim_id: rec for rec in proj_verif.claim_records}
    rec = records_by_id.get(only_claim.claim_id)
    if rec is not None and anchor_norm:
        parent_norm = " ".join(rec.parent_bullet_quote.lower().split())
        clm_norm = " ".join(only_claim.quote.lower().split())
        if clm_norm not in anchor_norm and anchor_norm not in clm_norm and parent_norm != anchor_norm:
            return None
    return only_claim.claim_id


def _extract_valid_tech_tokens_from_project(
    record: MatchedProjectRecord,
    proj_verif: ProjectVerificationResult | None,
) -> list[tuple[str, ResumeAnchor]]:
    """Return validated ``(tech_token, ResumeAnchor)`` pairs sorted deterministically."""
    pairs: list[tuple[str, ResumeAnchor]] = []
    seen_tokens: set[str] = set()

    # Collect valid ResumeAnchors from bullets and verified claims
    valid_bullet_anchors: list[tuple[str, ResumeAnchor]] = []
    for bullet in record.extracted.bullets:
        if bullet.anchor_valid:
            anchor = bullet.to_resume_anchor()
            if anchor is not None:
                valid_bullet_anchors.append((bullet.text.lower(), anchor))

    if not valid_bullet_anchors:
        return []

    def _matching_anchor_for(tok_lower: str) -> ResumeAnchor:
        for b_lower, b_anchor in valid_bullet_anchors:
            if tok_lower in b_lower:
                return b_anchor
        return valid_bullet_anchors[0][1]

    # 1. Explicit extracted technologies validated against ALLOWED_SKILL_TOKENS
    for tech in sorted(record.extracted.technologies, key=lambda t: t.lower()):
        try:
            clean_tok = validate_skill_token_slot(tech, field_name="technology")
        except ValueError:
            continue
        key = clean_tok.lower()
        if key not in seen_tokens:
            seen_tokens.add(key)
            pairs.append((clean_tok, _matching_anchor_for(key)))

    # 2. Verified/unverifiable resume claim tokens intersecting ALLOWED_SKILL_TOKENS
    claims: Sequence[ResumeClaim] = proj_verif.claims if proj_verif is not None else ()
    for clm in sorted(claims, key=lambda c: c.claim_id):
        for raw_tok in _TOKEN_RE.findall(clm.quote.lower()):
            if raw_tok in ALLOWED_SKILL_TOKENS and raw_tok not in seen_tokens:
                try:
                    clean_tok = validate_skill_token_slot(raw_tok, field_name="technology")
                except ValueError:
                    continue
                seen_tokens.add(clean_tok.lower())
                pairs.append((clean_tok, _matching_anchor_for(clean_tok.lower())))

    # 3. Direct bullet scan for approved technical tokens
    for b_lower, b_anchor in valid_bullet_anchors:
        for raw_tok in sorted(set(_TOKEN_RE.findall(b_lower))):
            if raw_tok in ALLOWED_SKILL_TOKENS and raw_tok not in seen_tokens:
                try:
                    clean_tok = validate_skill_token_slot(raw_tok, field_name="technology")
                except ValueError:
                    continue
                seen_tokens.add(clean_tok.lower())
                pairs.append((clean_tok, b_anchor))

    return pairs


_TOKEN_LANGUAGE_ALIASES: dict[str, str] = {
    "c": "c",
    "c++": "cpp",
    "c++17": "cpp",
    "cpp": "cpp",
    "go": "go",
    "golang": "go",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "node": "javascript",
    "node.js": "javascript",
    "nodejs": "javascript",
    "python": "python",
    "rust": "rust",
    "typescript": "typescript",
    "ts": "typescript",
}

_TOKEN_PATH_AND_SYMBOL_INDICATORS: dict[str, tuple[str, ...]] = {
    "argparse": ("argparse", "cli", "parser", "command"),
    "async": ("async", "await", "asyncio", "worker", "thread"),
    "asyncio": ("asyncio", "async", "await"),
    "auth": ("auth", "token", "jwt", "session", "login"),
    "canvas": ("canvas", "render", "draw", "ctx"),
    "cli": ("cli", "argparse", "main", "command"),
    "concurrency": ("thread", "mutex", "lock", "async", "worker", "concurrent"),
    "css": ("css", "style", "stylesheet"),
    "csv": ("csv",),
    "data_quality": ("validate", "validation", "sanitize", "schema", "malformed", "duplicate"),
    "data_structures": ("hash", "table", "tree", "lru", "clock", "fifo", "index", "cache"),
    "database": ("db", "sqlite", "postgres", "sql", "store", "storage"),
    "debugging": ("test", "assert", "sanitizer", "valgrind", "gdb"),
    "docker": ("dockerfile", "docker", "compose"),
    "dom": ("dom", "html", "document", "queryselector", "render"),
    "etl": ("etl", "ingest", "parse", "transform", "export", "csv"),
    "express": ("express", "router", "route", "app"),
    "fastapi": ("fastapi", "router", "app"),
    "flask": ("flask", "blueprint", "route"),
    "git": ("git",),
    "graphql": ("graphql", "schema", "resolver"),
    "grpc": ("grpc", "proto", "protobuf"),
    "html": ("html", "index.html", "dom"),
    "http": ("http", "server", "route", "api"),
    "http.server": ("http", "server", "make_server"),
    "icalendar": ("ics", "ical", "calendar", "event"),
    "ics": ("ics", "ical", "calendar"),
    "jest": ("jest", "test", "spec"),
    "json": ("json",),
    "jwt": ("jwt", "token", "auth"),
    "kubernetes": ("k8s", "kubernetes", "helm", "kubectl"),
    "linux": ("makefile", "cmake", "posix", "linux", "sh"),
    "make": ("makefile", "make"),
    "postgres": ("postgres", "postgresql", "psycopg", "asyncpg"),
    "postgresql": ("postgresql", "postgres", "psycopg", "asyncpg"),
    "protobuf": ("proto", "protobuf"),
    "pytest": ("pytest", "test", "conftest"),
    "raft": ("raft", "consensus", "election", "log"),
    "react": ("react", "jsx", "tsx", "component"),
    "redis": ("redis", "aioredis"),
    "rest": ("rest", "api", "http", "server", "route", "endpoint"),
    "sql": ("sql", "sqlite", "sqlite3", "postgres", "db", "query", "schema"),
    "sqlite": ("sqlite", "sqlite3", "db"),
    "sqlite3": ("sqlite3", "sqlite", "db"),
    "storage": ("store", "storage", "db", "wal", "persist", "file"),
    "testing": ("test", "tests", "unittest", "pytest", "junit", "assert", "spec"),
    "threading": ("thread", "threading", "lock", "mutex"),
    "tkinter": ("tkinter", "tk", "gui"),
    "unittest": ("unittest", "test", "tests"),
    "wal": ("wal", "write_ahead", "log", "replay", "recover"),
}

_TOKEN_DECISION_CATEGORIES: dict[str, tuple[str, ...]] = {
    "async": ("concurrency_async",),
    "asyncio": ("concurrency_async",),
    "cli": ("entry_point",),
    "argparse": ("entry_point",),
    "concurrency": ("concurrency_async",),
    "database": ("storage_db",),
    "http": ("api_routes",),
    "http.server": ("api_routes",),
    "postgres": ("storage_db",),
    "postgresql": ("storage_db",),
    "rest": ("api_routes",),
    "sql": ("storage_db",),
    "sqlite": ("storage_db",),
    "sqlite3": ("storage_db",),
    "storage": ("storage_db",),
    "testing": ("test_infrastructure",),
    "threading": ("concurrency_async",),
    "unittest": ("test_infrastructure",),
    "pytest": ("test_infrastructure",),
    "wal": ("storage_db",),
}


def _find_matching_code_anchor_for_token(
    token: str,
    symbols: Sequence[tuple[CodeSymbol, CodeAnchor]],
    decisions: Sequence[tuple[DecisionCandidate, CodeAnchor]],
    files: Sequence[tuple[str, CodeAnchor]],
    profile: ProjectProfile | None,
) -> CodeAnchor | None:
    """Find a validated repository ``CodeAnchor`` genuinely matching *token*, or ``None``.

    Never falls back to arbitrary ``files[0]`` or ``symbols[0]`` when no verified
    file path, symbol, decision, or matching source-language file exists.
    """
    low = token.lower()
    indicators = _TOKEN_PATH_AND_SYMBOL_INDICATORS.get(low, (low,))

    # 1. Non-prose file path match (word/segment or substring on explicit indicator)
    for path, anchor in files:
        path_low = path.lower()
        path_tokens = set(_TOKEN_RE.findall(path_low))
        if any(ind in path_tokens or (len(ind) >= 3 and ind in path_low) for ind in indicators):
            return anchor

    # 2. Validated AST symbol name/path match
    for sym, anchor in symbols:
        sym_low = sym.name.lower()
        sym_path_low = sym.path.lower()
        sym_tokens = set(_TOKEN_RE.findall(sym_low)) | set(_TOKEN_RE.findall(sym_path_low))
        if any(
            ind in sym_tokens or (len(ind) >= 3 and (ind in sym_low or ind in sym_path_low))
            for ind in indicators
        ):
            return anchor

    # 3. Verified architectural DecisionCandidate match (category or token match)
    target_categories = _TOKEN_DECISION_CATEGORIES.get(low, ())
    for dec, anchor in decisions:
        if dec.category in target_categories:
            return anchor
        dec_text = f"{dec.decision_kind} {dec.identifier_desc}".lower()
        dec_tokens = set(_TOKEN_RE.findall(dec_text))
        if any(ind in dec_tokens for ind in indicators):
            return anchor

    # 4. Exact source language match against ranked non-prose files of that language
    target_lang = _TOKEN_LANGUAGE_ALIASES.get(low)
    if target_lang is not None and profile is not None:
        if profile.repository.languages.get(target_lang, 0) > 0:
            file_anchors = {p: a for p, a in files}
            for rf in sorted(profile.ranked_files, key=lambda r: (r.rank, r.path)):
                if rf.language.lower() == target_lang and rf.path in file_anchors:
                    return file_anchors[rf.path]

    return None


def _select_qt5_history_target(
    profile: ProjectProfile,
    ranked_files: Sequence[tuple[str, CodeAnchor]],
    validation_context: ValidationContext | None,
) -> tuple[str, str, CommitAnchor | None, CodeAnchor | None, str | None]:
    """Select validated ``(path, commit_hash, CommitAnchor, CodeAnchor, skip_reason)`` for QT-5.

    Strictly follows Option B:
    - Skips when git is unavailable or ``commit_count < 2`` (single-commit history).
    - Requires a non-prose regular file touched in >= 2 commits on ``main`` (so a genuine
      prior state exists), avoiding purely initial commits when a follow-up commit exists.
    - Prefers non-bulk follow-up commits over total-repo bulk commits when available.
    - Never infers authorship from author metadata or commit count.
    """
    git = profile.repository.git
    if not git.available or git.commit_count <= 0:
        return "", "", None, None, "missing_git_history"
    if git.commit_count < 2:
        return "", "", None, None, "single_commit_history"
    if not git.path_commits:
        return "", "", None, None, "no_meaningful_historical_change"

    commit_touch_counts: Counter[str] = Counter()
    for p, hashes in git.path_commits.items():
        if is_prose_doc_path(p):
            continue
        for h in set(hashes):
            commit_touch_counts[h] += 1

    total_code_paths = max(1, sum(1 for p in git.path_commits if not is_prose_doc_path(p)))
    file_anchor_by_path = {p: a for p, a in ranked_files}
    candidate_paths: list[str] = [p for p, _ in ranked_files]
    for p in sorted(git.path_commits.keys()):
        if p not in file_anchor_by_path and not is_prose_doc_path(p):
            candidate_paths.append(p)

    for rel_path in candidate_paths:
        hashes = git.path_commits.get(rel_path, [])
        if len(hashes) < 2:
            continue
        try:
            validate_path_slot(rel_path)
        except ValueError:
            continue

        code_anchor = file_anchor_by_path.get(rel_path)
        if code_anchor is None and validation_context is not None:
            cnt, _ = validation_context.line_count(profile.repo_name, rel_path)
            if cnt is not None and cnt >= 1:
                cand = CodeAnchor(
                    repo=profile.repo_name,
                    path=rel_path,
                    start_line=1,
                    end_line=min(cnt, 30),
                )
                if _validate_anchor_in_pool(cand, validation_context):
                    code_anchor = cand
        if code_anchor is None:
            continue

        # Exclude oldest commit (`hashes[-1]`) where file originated; prefer non-bulk commits
        followup_hashes = list(enumerate(hashes[:-1]))
        ordered_hashes = sorted(
            followup_hashes,
            key=lambda item: (
                1 if commit_touch_counts.get(item[1], 0) >= total_code_paths and total_code_paths > 1 else 0,
                item[0],
            ),
        )
        for _idx, chash in ordered_hashes:
            try:
                validate_short_hash_slot(chash)
            except ValueError:
                continue
            c_anchor = CommitAnchor(repo=profile.repo_name, commit=chash.lower())
            if _validate_anchor_in_pool(c_anchor, validation_context):
                return rel_path, chash.lower(), c_anchor, code_anchor, None

    return "", "", None, None, "no_meaningful_historical_change"


def _select_qt6_commit_anchor(
    profile: ProjectProfile,
    ranked_files: Sequence[tuple[str, CodeAnchor]],
    validation_context: ValidationContext | None,
) -> tuple[CommitAnchor | None, CodeAnchor | None, str | None]:
    """Select earliest validated ``CommitAnchor`` on ``main`` for QT-6, or skip reason."""
    git = profile.repository.git
    if not git.available or git.commit_count <= 0:
        return None, None, "missing_git_history"
    if not git.path_commits:
        return None, None, "no_meaningful_historical_change"

    ordered_paths = [p for p, _ in ranked_files] + [
        p for p in sorted(git.path_commits.keys()) if p not in {x for x, _ in ranked_files}
    ]
    seen_hashes: set[str] = set()
    candidate_hashes: list[tuple[str, str]] = []
    # Prefer earliest commits (`hashes[-1]`) from non-prose files first
    for rel_path in ordered_paths:
        if is_prose_doc_path(rel_path):
            continue
        hashes = git.path_commits.get(rel_path, [])
        if hashes:
            h = hashes[-1].lower()
            if h not in seen_hashes:
                seen_hashes.add(h)
                candidate_hashes.append((h, rel_path))
    # Fallback to any remaining hashes if earliest didn't validate
    for rel_path in ordered_paths:
        if is_prose_doc_path(rel_path):
            continue
        for raw_h in git.path_commits.get(rel_path, []):
            h = raw_h.lower()
            if h not in seen_hashes:
                seen_hashes.add(h)
                candidate_hashes.append((h, rel_path))

    file_anchor_by_path = {p: a for p, a in ranked_files}
    for chash, rel_path in candidate_hashes:
        try:
            validate_short_hash_slot(chash)
        except ValueError:
            continue
        c_anchor = CommitAnchor(repo=profile.repo_name, commit=chash)
        if _validate_anchor_in_pool(c_anchor, validation_context):
            return c_anchor, file_anchor_by_path.get(rel_path), None

    return None, None, "unvalidated_commit_history"


# ---------------------------------------------------------------------------
# Per-Project Candidate Generation
# ---------------------------------------------------------------------------


@dataclass
class _CandidateBundle:
    rendered: RenderedTemplateQuestion
    template_id: TemplateId
    project_id: str | None
    project_rank_index: int
    requirement_id: str | None = None
    is_fallback: bool = False


def _generate_project_candidates(
    *,
    record: MatchedProjectRecord,
    project_rank_index: int,
    profile: ProjectProfile | None,
    proj_verif: ProjectVerificationResult | None,
    rel_record: ProjectRelevanceRecord | None,
    requirements: Sequence[JobRequirement],
    validation_context: ValidationContext | None,
    zero_matched_repos: bool,
) -> tuple[list[_CandidateBundle], dict[tuple[AreaName, SkillLevel], str], list[SkippedQuestionRecord]]:
    """Generate all valid, anchor-verified candidates for one resume project."""
    project = record.project
    project_id = project.project_id
    repo_name = project.repo_name
    project_label = sanitize_project_slot(
        project.name,
        fallback_label=repo_name or project_id,
    )

    candidates: list[_CandidateBundle] = []
    cell_skip_reasons: dict[tuple[AreaName, SkillLevel], str] = {}
    skipped: list[SkippedQuestionRecord] = []

    is_matched = (
        project.match_status == "matched"
        and repo_name is not None
        and profile is not None
        and validation_context is not None
        and validation_context.has_repo(repo_name)
    )

    if not is_matched:
        for area in ASSESSMENT_AREAS:
            for level in ASSESSMENT_LEVELS:
                if (area, level) not in _SUPPORTED_TEMPLATES_BY_CELL:
                    cell_skip_reasons[(area, level)] = "no_template_for_area_level"
                else:
                    cell_skip_reasons[(area, level)] = "unmatched_or_ambiguous_repository"

        # Resume-only QT-7 fallback is permitted ONLY when the candidate has zero matched repos.
        if zero_matched_repos:
            tech_pairs = _extract_valid_tech_tokens_from_project(record, proj_verif)
            if tech_pairs and validation_context is not None:
                for tech_tok, r_anchor in tech_pairs[:2]:
                    if not _validate_anchor_in_pool(r_anchor, validation_context):
                        continue
                    fact = make_expected_fact(
                        pq_seed=f"{project_id}:QT-7:resume_only:{tech_tok}",
                        fact_tag="resume_tech_scope",
                        text=f"Explain where and how {tech_tok} was used in {project_label} as stated on the resume.",
                        anchors=[r_anchor],
                        required=True,
                        category="integration",
                    )
                    qt7_fb_targets = [project_id, "grounding:resume_only_fallback"]
                    fb_claim_id = _unambiguous_qt7_claim_id(tech_tok, r_anchor, proj_verif)
                    if fb_claim_id is not None:
                        qt7_fb_targets.append(fb_claim_id)
                    rendered = render_qt7_resume_fallback(
                        project_id=project_id,
                        project_label=project_label,
                        technology=tech_tok,
                        anchors=[r_anchor],
                        expected_facts=[fact],
                        targets=qt7_fb_targets,
                    )
                    candidates.append(
                        _CandidateBundle(
                            rendered=rendered,
                            template_id="QT-7",
                            project_id=project_id,
                            project_rank_index=project_rank_index,
                            is_fallback=True,
                        )
                    )
            else:
                cell_skip_reasons[("ownership", 2)] = "no_verified_resume_tech_claim"
                skipped.append(
                    SkippedQuestionRecord(
                        project_id=project_id,
                        area="ownership",
                        level=2,
                        template_id="QT-7",
                        reason="no_verified_resume_tech_claim",
                    )
                )
        else:
            skipped.append(
                SkippedQuestionRecord(
                    project_id=project_id,
                    area="ownership",
                    level=2,
                    template_id="QT-7",
                    reason="unmatched_or_ambiguous_repository",
                )
            )

        return candidates, cell_skip_reasons, skipped

    assert profile is not None
    assert repo_name is not None

    symbols = _sorted_valid_symbols(profile, validation_context)
    decisions = _sorted_valid_decisions(profile, validation_context)
    files = _sorted_non_prose_files(profile, validation_context)

    for area in ASSESSMENT_AREAS:
        for level in ASSESSMENT_LEVELS:
            if (area, level) not in _SUPPORTED_TEMPLATES_BY_CELL:
                cell_skip_reasons[(area, level)] = "no_template_for_area_level"

    # 1. QT-1: understanding level 1 (explain)
    if symbols:
        sym1, anchor1 = symbols[0]
        fact1 = make_expected_fact(
            pq_seed=f"{project_id}:QT-1:{sym1.symbol_id}",
            fact_tag="component_responsibility",
            text=f"Explain the role and problem solved by {sym1.name} in {sym1.path} (lines {sym1.start_line}-{sym1.end_line}).",
            anchors=[anchor1],
            required=True,
            category="implementation",
        )
        facts_qt1 = [fact1]
        if len(files) >= 1 and files[0][0] != sym1.path:
            f_path, f_anchor = files[0]
            facts_qt1.append(
                make_expected_fact(
                    pq_seed=f"{project_id}:QT-1:context:{f_path}",
                    fact_tag="module_context",
                    text=f"Connect {sym1.name} to core execution in {f_path} (lines {f_anchor.start_line}-{f_anchor.end_line}).",
                    anchors=[f_anchor],
                    required=False,
                    category="integration",
                )
            )
        rendered_qt1 = render_qt1(
            project_id=project_id,
            project_label=project_label,
            component_id=sym1.name,
            path=sym1.path,
            anchors=_deduplicate_anchors([f.anchors[0] for f in facts_qt1]),  # type: ignore[arg-type]
            expected_facts=facts_qt1,
            targets=[sym1.symbol_id],
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt1,
                template_id="QT-1",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
    elif files:
        f_path, f_anchor = files[0]
        comp = _select_component_name_for_anchor(f_anchor, symbols)
        fact1 = make_expected_fact(
            pq_seed=f"{project_id}:QT-1:file:{f_path}",
            fact_tag="module_responsibility",
            text=f"Explain the responsibility of {f_path} (lines {f_anchor.start_line}-{f_anchor.end_line}) in {project_label}.",
            anchors=[f_anchor],
            required=True,
        )
        rendered_qt1 = render_qt1(
            project_id=project_id,
            project_label=project_label,
            component_id=comp,
            path=f_path,
            anchors=[f_anchor],
            expected_facts=[fact1],
            targets=[f_path],
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt1,
                template_id="QT-1",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
    else:
        cell_skip_reasons[("understanding", 1)] = "no_verified_code_evidence"
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="understanding",
                level=1,
                template_id="QT-1",
                reason="no_verified_code_evidence",
            )
        )

    # 2. QT-2: understanding level 2 (only when a resolved symbol relationship exists)
    valid_symbol_by_id = {sym.symbol_id: (sym, anc) for sym, anc in symbols}
    eligible_interactions = []
    if profile.relationship_index is not None:
        for rel in profile.relationship_index.resolved_interactions():
            if (
                rel.source_symbol_id is None
                or rel.target_symbol_id is None
                or rel.source_symbol_id == rel.target_symbol_id
            ):
                continue
            src_pair = valid_symbol_by_id.get(rel.source_symbol_id)
            tgt_pair = valid_symbol_by_id.get(rel.target_symbol_id)
            if src_pair is None or tgt_pair is None:
                continue
            if not _validate_anchor_in_pool(rel.anchor, validation_context):
                continue
            if src_pair[0].name == tgt_pair[0].name:
                continue
            eligible_interactions.append((rel, src_pair[0], src_pair[1], tgt_pair[0], tgt_pair[1]))

    if eligible_interactions:
        eligible_interactions.sort(
            key=lambda item: (
                -(item[1].rank_score + item[3].rank_score),
                0
                if item[0].relationship_type
                in ("direct_function_call", "method_call", "constructor_instantiation")
                else 1,
                item[0].source_path,
                item[0].line,
                item[0].relationship_id,
            )
        )
        best_rel, s_sym, s_anc, e_sym, e_anc = eligible_interactions[0]
        fact_s = make_expected_fact(
            pq_seed=f"{project_id}:QT-2:{best_rel.relationship_id}",
            fact_tag="flow_start",
            text=f"Explain how {s_sym.name} in {s_anc.path} (lines {s_anc.start_line}-{s_anc.end_line}) interacts with {e_sym.name} via {best_rel.relationship_type.replace('_', ' ')}.",
            anchors=[s_anc, best_rel.anchor],
            required=True,
            category="control_flow",
        )
        fact_e = make_expected_fact(
            pq_seed=f"{project_id}:QT-2:{best_rel.relationship_id}",
            fact_tag="flow_end",
            text=f"Explain the role of {e_sym.name} in {e_anc.path} (lines {e_anc.start_line}-{e_anc.end_line}).",
            anchors=[e_anc],
            required=True,
            category="implementation",
        )
        rendered_qt2 = render_qt2(
            project_id=project_id,
            project_label=project_label,
            start_id=s_sym.name,
            end_id=e_sym.name,
            path=s_anc.path,
            anchors=_deduplicate_anchors([s_anc, best_rel.anchor, e_anc]),  # type: ignore[arg-type]
            expected_facts=[fact_s, fact_e],
            targets=[s_sym.symbol_id, e_sym.symbol_id],
            relationship_type=best_rel.relationship_type,
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt2,
                template_id="QT-2",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
    else:
        skip_reason = (
            "no_resolved_symbol_relationship"
            if len(symbols) >= 2
            else "insufficient_distinct_components"
        )
        cell_skip_reasons[("understanding", 2)] = skip_reason
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="understanding",
                level=2,
                template_id="QT-2",
                reason=skip_reason,
            )
        )
        # Safe single-symbol fallback: emit an additional QT-1 on the second symbol if distinct.
        if len(symbols) >= 2:
            sym2, anchor2 = symbols[1]
            fact2 = make_expected_fact(
                pq_seed=f"{project_id}:QT-1:fallback:{sym2.symbol_id}",
                fact_tag="component_responsibility",
                text=f"Explain the role and problem solved by {sym2.name} in {sym2.path} (lines {sym2.start_line}-{sym2.end_line}).",
                anchors=[anchor2],
                required=True,
            )
            rendered_qt1_fb = render_qt1(
                project_id=project_id,
                project_label=project_label,
                component_id=sym2.name,
                path=sym2.path,
                anchors=[anchor2],
                expected_facts=[fact2],
                targets=[sym2.symbol_id],
            )
            candidates.append(
                _CandidateBundle(
                    rendered=rendered_qt1_fb,
                    template_id="QT-1",
                    project_id=project_id,
                    project_rank_index=project_rank_index,
                )
            )

    # 3. QT-3: design_reasoning level 3 (why trade-off, strictly from verified DecisionCandidates)
    if decisions:
        for dec, d_anc in decisions[:2]:
            pattern_or_tech = PATTERN_OR_TECH_BY_DECISION_KIND.get(
                dec.decision_kind,
                PATTERN_OR_TECH_BY_DECISION_KIND["other"],
            )
            purpose_kind = PURPOSE_KIND_BY_DECISION_CATEGORY.get(
                dec.category,
                PURPOSE_KIND_BY_DECISION_CATEGORY["other"],
            )
            fact_choice = make_expected_fact(
                pq_seed=f"{project_id}:QT-3:{dec.decision_id}",
                fact_tag="design_rationale",
                text=f"Explain why {pattern_or_tech} was chosen for {purpose_kind} in {d_anc.path} (lines {d_anc.start_line}-{d_anc.end_line}).",
                anchors=[d_anc],
                required=True,
                category="design_reasoning",
            )
            fact_tradeoff = make_expected_fact(
                pq_seed=f"{project_id}:QT-3:{dec.decision_id}",
                fact_tag="design_tradeoff",
                text=f"Identify a concrete trade-off or constraint of the design at {d_anc.path} (lines {d_anc.start_line}-{d_anc.end_line}).",
                anchors=[d_anc],
                required=True,
                category="design_reasoning",
            )
            rendered_qt3 = render_qt3(
                project_id=project_id,
                project_label=project_label,
                pattern_or_tech=pattern_or_tech,
                purpose_kind=purpose_kind,
                path=d_anc.path,
                anchors=[d_anc],
                expected_facts=[fact_choice, fact_tradeoff],
                targets=[dec.decision_id],
            )
            candidates.append(
                _CandidateBundle(
                    rendered=rendered_qt3,
                    template_id="QT-3",
                    project_id=project_id,
                    project_rank_index=project_rank_index,
                )
            )
    else:
        cell_skip_reasons[("design_reasoning", 3)] = "no_verified_decision_evidence"
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="design_reasoning",
                level=3,
                template_id="QT-3",
                reason="no_verified_decision_evidence",
            )
        )

    # 4. QT-4: design_reasoning level 4 (adapt to new constraint)
    if decisions:
        dec, d_anc = decisions[0]
        comp = _select_component_name_for_anchor(d_anc, symbols)
        constraint_change = CONSTRAINT_CHANGE_BY_CATEGORY.get(
            dec.category,
            CONSTRAINT_CHANGE_BY_CATEGORY["other"],
        )
        qt4_anchor = d_anc
        qt4_target = dec.decision_id
    elif symbols:
        sym1, s_anc = symbols[0]
        comp = sym1.name
        constraint_change = CONSTRAINT_CHANGE_BY_CATEGORY["other"]
        qt4_anchor = s_anc
        qt4_target = sym1.symbol_id
    elif files:
        _p, f_anc = files[0]
        comp = _select_component_name_for_anchor(f_anc, symbols)
        constraint_change = CONSTRAINT_CHANGE_BY_CATEGORY["other"]
        qt4_anchor = f_anc
        qt4_target = _p
    else:
        qt4_anchor = None
        comp = ""
        constraint_change = ""
        qt4_target = ""

    if qt4_anchor is not None:
        fact_impact = make_expected_fact(
            pq_seed=f"{project_id}:QT-4:{qt4_target}",
            fact_tag="constraint_impact",
            text=f"Identify what behavior or state in {comp} ({qt4_anchor.path}, lines {qt4_anchor.start_line}-{qt4_anchor.end_line}) is impacted when {constraint_change}.",
            anchors=[qt4_anchor],
            required=True,
            category="control_flow",
        )
        fact_change = make_expected_fact(
            pq_seed=f"{project_id}:QT-4:{qt4_target}",
            fact_tag="code_adaptation",
            text=f"Specify a concrete code adaptation in {qt4_anchor.path}.",
            anchors=[qt4_anchor],
            required=True,
            category="implementation",
        )
        fact_adapt_tradeoff = make_expected_fact(
            pq_seed=f"{project_id}:QT-4:{qt4_target}",
            fact_tag="adaptation_tradeoff",
            text=f"Explain the trade-off of adapting {qt4_anchor.path} for {constraint_change}.",
            anchors=[qt4_anchor],
            required=False,
            category="design_reasoning",
        )
        rendered_qt4 = render_qt4(
            project_id=project_id,
            project_label=project_label,
            constraint_change=constraint_change,
            component_id=comp,
            anchors=[qt4_anchor],
            expected_facts=[fact_impact, fact_change, fact_adapt_tradeoff],
            targets=[qt4_target],
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt4,
                template_id="QT-4",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
    else:
        cell_skip_reasons[("design_reasoning", 4)] = "no_verified_code_evidence"
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="design_reasoning",
                level=4,
                template_id="QT-4",
                reason="no_verified_code_evidence",
            )
        )

    # 5. QT-5 & QT-6: ownership level 1 (Option B history probes)
    qt5_path, qt5_hash, qt5_commit_anchor, qt5_code_anchor, qt5_skip = _select_qt5_history_target(
        profile, files, validation_context
    )
    if qt5_skip is None and qt5_commit_anchor is not None and qt5_code_anchor is not None:
        short_hash = validate_short_hash_slot(qt5_hash)
        fact_prob = make_expected_fact(
            pq_seed=f"{project_id}:QT-5:{qt5_path}:{short_hash}",
            fact_tag="commit_problem",
            text=f"Describe the problem addressed in {qt5_path} at commit {short_hash}.",
            anchors=[qt5_commit_anchor, qt5_code_anchor],
            required=True,
            category="implementation",
        )
        fact_diff = make_expected_fact(
            pq_seed=f"{project_id}:QT-5:{qt5_path}:{short_hash}",
            fact_tag="prior_behavior",
            text=f"Explain how {qt5_path} differed prior to commit {short_hash}.",
            anchors=[qt5_commit_anchor, qt5_code_anchor],
            required=True,
            category="implementation",
        )
        rendered_qt5 = render_qt5(
            project_id=project_id,
            project_label=project_label,
            path=qt5_path,
            commit_hash=qt5_hash,
            anchors=[qt5_commit_anchor, qt5_code_anchor],
            expected_facts=[fact_prob, fact_diff],
            targets=[short_hash, qt5_path],
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt5,
                template_id="QT-5",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
    else:
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="ownership",
                level=1,
                template_id="QT-5",
                reason=qt5_skip,
            )
        )

    qt6_commit, qt6_code, qt6_skip = _select_qt6_commit_anchor(profile, files, validation_context)
    if qt6_commit is not None:
        qt6_anchors: list[EvidenceAnchor] = [qt6_commit]
        if qt6_code is not None:
            qt6_anchors.append(qt6_code)
        short_init = validate_short_hash_slot(qt6_commit.commit)
        fact_init = make_expected_fact(
            pq_seed=f"{project_id}:QT-6:{short_init}",
            fact_tag="initial_scope",
            text=f"Describe what the initial version of {project_label} around commit {short_init} supported.",
            anchors=qt6_anchors,
            required=True,
            category="implementation",
        )
        fact_bug = make_expected_fact(
            pq_seed=f"{project_id}:QT-6:{short_init}",
            fact_tag="initial_failure_debug",
            text=f"Describe an early bug or implementation obstacle encountered while building {project_label}.",
            anchors=[qt6_commit],
            required=True,
            category="error_handling",
        )
        rendered_qt6 = render_qt6(
            project_id=project_id,
            project_label=project_label,
            anchors=qt6_anchors,
            expected_facts=[fact_init, fact_bug],
            targets=[short_init],
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt6,
                template_id="QT-6",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
    else:
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="ownership",
                level=1,
                template_id="QT-6",
                reason=qt6_skip or "missing_git_history",
            )
        )

    if qt5_skip is not None and qt6_commit is None:
        cell_skip_reasons[("ownership", 1)] = qt5_skip

    # 6. QT-7: ownership level 2 (resume technology claim vs code)
    tech_pairs = _extract_valid_tech_tokens_from_project(record, proj_verif)
    qt7_added = 0
    for tech_tok, r_anchor in tech_pairs:
        if not _validate_anchor_in_pool(r_anchor, validation_context):
            continue
        c_anchor = _find_matching_code_anchor_for_token(tech_tok, symbols, decisions, files, profile)
        if c_anchor is None:
            continue
        fact_where = make_expected_fact(
            pq_seed=f"{project_id}:QT-7:{tech_tok}:{c_anchor.path}",
            fact_tag="claim_location",
            text=f"Identify where {tech_tok} is implemented in {repo_name} (anchored at {c_anchor.path} lines {c_anchor.start_line}-{c_anchor.end_line}).",
            anchors=[r_anchor, c_anchor],
            required=True,
            category="integration",
        )
        fact_setup = make_expected_fact(
            pq_seed=f"{project_id}:QT-7:{tech_tok}:{c_anchor.path}",
            fact_tag="claim_setup",
            text=f"Explain how {tech_tok} was configured or integrated within {repo_name}.",
            anchors=[c_anchor],
            required=True,
            category="integration",
        )
        qt7_targets = [project_id, tech_tok]
        qt7_claim_id = _unambiguous_qt7_claim_id(tech_tok, r_anchor, proj_verif)
        if qt7_claim_id is not None:
            qt7_targets.append(qt7_claim_id)
        rendered_qt7 = render_qt7(
            project_id=project_id,
            project_label=project_label,
            technology=tech_tok,
            anchors=[r_anchor, c_anchor],
            expected_facts=[fact_where, fact_setup],
            targets=qt7_targets,
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt7,
                template_id="QT-7",
                project_id=project_id,
                project_rank_index=project_rank_index,
            )
        )
        qt7_added += 1
        if qt7_added >= 2:
            break

    if qt7_added == 0:
        reason_qt7 = (
            "no_verified_code_evidence"
            if (not files and not symbols)
            else (
                "no_matching_code_evidence_for_token"
                if tech_pairs
                else "no_verified_resume_tech_claim"
            )
        )
        cell_skip_reasons[("ownership", 2)] = reason_qt7
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="ownership",
                level=2,
                template_id="QT-7",
                reason=reason_qt7,
            )
        )

    # 7. QT-8: job_fit level 2 (concrete JD requirement + code)
    matched_req_ids: set[str] = set()
    if rel_record is not None:
        matched_req_ids = {m.req_id for m in rel_record.requirement_matches if m.matched}

    ordered_reqs = sorted(
        requirements,
        key=lambda r: (0 if r.req_id in matched_req_ids else 1, r.req_id),
    )
    qt8_added = 0
    seen_skill_for_proj: set[str] = set()
    for req in ordered_reqs:
        if not req.assessable or not req.skills:
            continue
        jd_anchor = JobDescriptionAnchor(quote=req.jd_quote)
        if not _validate_anchor_in_pool(jd_anchor, validation_context):
            continue
        chosen_skill: str | None = None
        for sk in req.skills:
            try:
                cand_sk = validate_skill_token_slot(sk, field_name="skill_token")
            except ValueError:
                continue
            if cand_sk.lower() not in seen_skill_for_proj:
                chosen_skill = cand_sk
                break
        if chosen_skill is None:
            continue
        c_anchor = _find_matching_code_anchor_for_token(chosen_skill, symbols, decisions, files, profile)
        if c_anchor is None:
            continue
        seen_skill_for_proj.add(chosen_skill.lower())

        fact_apply = make_expected_fact(
            pq_seed=f"{project_id}:QT-8:{req.req_id}:{chosen_skill}",
            fact_tag="skill_application",
            text=f"Identify where {chosen_skill} is applied in {repo_name} (anchored at {c_anchor.path} lines {c_anchor.start_line}-{c_anchor.end_line}).",
            anchors=[jd_anchor, c_anchor],
            required=True,
            category="integration",
        )
        fact_improve = make_expected_fact(
            pq_seed=f"{project_id}:QT-8:{req.req_id}:{chosen_skill}",
            fact_tag="skill_improvement",
            text=f"Describe a concrete improvement related to {chosen_skill} in {c_anchor.path}.",
            anchors=[c_anchor],
            required=True,
            category="design_reasoning",
        )
        rendered_qt8 = render_qt8(
            project_id=project_id,
            project_label=project_label,
            skill_token=chosen_skill,
            anchors=[jd_anchor, c_anchor],
            expected_facts=[fact_apply, fact_improve],
            targets=[req.req_id],
        )
        candidates.append(
            _CandidateBundle(
                rendered=rendered_qt8,
                template_id="QT-8",
                project_id=project_id,
                project_rank_index=project_rank_index,
                requirement_id=req.req_id,
            )
        )
        qt8_added += 1
        if qt8_added >= 3:
            break

    if qt8_added == 0:
        reason_qt8 = (
            "no_verified_code_evidence"
            if (not files and not symbols)
            else (
                "no_matching_code_evidence_for_token"
                if requirements
                else "no_matching_jd_requirement"
            )
        )
        cell_skip_reasons[("job_fit", 2)] = reason_qt8
        skipped.append(
            SkippedQuestionRecord(
                project_id=project_id,
                area="job_fit",
                level=2,
                template_id="QT-8",
                reason=reason_qt8,
            )
        )

    return candidates, cell_skip_reasons, skipped


# ---------------------------------------------------------------------------
# Budget Allocation (<= 10) & Standby QT-9 Probe Precomputation
# ---------------------------------------------------------------------------


def _fact_signature(pq: PlannedQuestion) -> tuple[str | None, AreaName, int, tuple[str, ...]]:
    anchor_keys = tuple(sorted({_anchor_key(a) for f in pq.expected_facts for a in f.anchors}))
    return (pq.project_id, pq.area, pq.level, anchor_keys)


def _allocate_budgeted_pool(
    all_bundles: Sequence[_CandidateBundle],
    max_questions: int = MAX_INTERVIEW_TURNS,
) -> tuple[list[_CandidateBundle], list[_CandidateBundle]]:
    """Allocate up to ``max_questions`` (10) in documented ``05`` §8 need order."""
    # Deduplicate first by pq_id and by exact expected-fact anchor signature (unless distinct req_id)
    unique_bundles: list[_CandidateBundle] = []
    seen_pq_ids: set[str] = set()
    seen_fact_sigs: set[tuple[str | None, AreaName, int, tuple[str, ...], str | None]] = set()
    duplicate_skipped: list[_CandidateBundle] = []

    for b in all_bundles:
        pq = b.rendered.question
        sig = (*_fact_signature(pq), b.requirement_id)
        if pq.pq_id in seen_pq_ids or sig in seen_fact_sigs:
            duplicate_skipped.append(b)
            continue
        seen_pq_ids.add(pq.pq_id)
        seen_fact_sigs.add(sig)
        unique_bundles.append(b)

    selected: list[_CandidateBundle] = []
    selected_ids: set[str] = set()
    covered_reqs: set[str] = set()

    def _pick_matching(predicate) -> bool:
        for b in unique_bundles:
            if b.rendered.question.pq_id in selected_ids:
                continue
            if predicate(b):
                selected.append(b)
                selected_ids.add(b.rendered.question.pq_id)
                if b.requirement_id is not None:
                    covered_reqs.add(b.requirement_id)
                return True
        return False

    project_ranks = sorted({b.project_rank_index for b in unique_bundles})

    # Phase A: Top-relevance project core 4-area & 4-level baseline (docs/05 §8 need order)
    if project_ranks:
        top_idx = project_ranks[0]
        _pick_matching(lambda b: not b.is_fallback and b.project_rank_index == top_idx and b.template_id == "QT-1")
        if len(selected) < max_questions:
            _pick_matching(lambda b: not b.is_fallback and b.project_rank_index == top_idx and b.template_id == "QT-2")
        if len(selected) < max_questions:
            if not _pick_matching(lambda b: not b.is_fallback and b.project_rank_index == top_idx and b.template_id == "QT-5"):
                _pick_matching(lambda b: not b.is_fallback and b.project_rank_index == top_idx and b.template_id == "QT-6")
        if len(selected) < max_questions:
            _pick_matching(lambda b: not b.is_fallback and b.project_rank_index == top_idx and b.template_id == "QT-3")
        if len(selected) < max_questions:
            # Prefer top project for QT-8 first; fall back to any matched project if top has no QT-8
            if not _pick_matching(
                lambda b: not b.is_fallback
                and b.project_rank_index == top_idx
                and b.template_id == "QT-8"
                and (b.requirement_id is None or b.requirement_id not in covered_reqs)
            ):
                _pick_matching(
                    lambda b: not b.is_fallback
                    and b.template_id == "QT-8"
                    and (b.requirement_id is None or b.requirement_id not in covered_reqs)
                )
        if len(selected) < max_questions:
            _pick_matching(lambda b: not b.is_fallback and b.project_rank_index == top_idx and b.template_id == "QT-4")

    # Phase B: Multi-project breadth across secondary matched projects (understanding + ownership first)
    for idx in project_ranks[1:]:
        if len(selected) >= max_questions:
            break
        _pick_matching(lambda b, i=idx: not b.is_fallback and b.project_rank_index == i and b.template_id == "QT-1")
    for idx in project_ranks[1:]:
        if len(selected) >= max_questions:
            break
        if not _pick_matching(lambda b, i=idx: not b.is_fallback and b.project_rank_index == i and b.template_id == "QT-5"):
            _pick_matching(lambda b, i=idx: not b.is_fallback and b.project_rank_index == i and b.template_id == "QT-6")

    # Phase C: One QT-7 per project (round-robin) + one uncovered QT-8 on secondary project + enrichment
    for idx in project_ranks:
        if len(selected) >= max_questions:
            break
        _pick_matching(lambda b, i=idx: not b.is_fallback and b.project_rank_index == i and b.template_id == "QT-7")

    if len(selected) < max_questions:
        _pick_matching(
            lambda b: not b.is_fallback
            and b.template_id == "QT-8"
            and (b.requirement_id is None or b.requirement_id not in covered_reqs)
        )

    enrichment_passes = (
        lambda b: not b.is_fallback and b.template_id == "QT-3",
        lambda b: not b.is_fallback and b.template_id == "QT-8" and (b.requirement_id is None or b.requirement_id not in covered_reqs),
        lambda b: not b.is_fallback and b.template_id == "QT-7",
        lambda b: not b.is_fallback and b.template_id == "QT-6",
        lambda b: not b.is_fallback and b.template_id == "QT-2",
        lambda b: not b.is_fallback and b.template_id == "QT-4",
        lambda b: not b.is_fallback and b.template_id == "QT-5",
        lambda b: not b.is_fallback and b.template_id == "QT-8",
        lambda b: b.is_fallback and b.template_id == "QT-7",
    )
    for pred in enrichment_passes:
        if len(selected) >= max_questions:
            break
        while len(selected) < max_questions and _pick_matching(pred):
            continue

    budget_skipped = [
        b for b in unique_bundles if b.rendered.question.pq_id not in selected_ids
    ] + duplicate_skipped
    return selected[:max_questions], budget_skipped


def _build_standby_qt9_probes(
    retained: Sequence[_CandidateBundle],
    matched_by_id: Mapping[str, MatchedProjectRecord],
    profiles_by_repo: Mapping[str, ProjectProfile],
    validation_context: ValidationContext | None,
) -> tuple[list[PlannedQuestion], dict[str, TemplateId]]:
    """Build one standby code-anchored ``QT-9`` probe per retained code-backed question."""
    probes: list[PlannedQuestion] = []
    probe_templates: dict[str, TemplateId] = {}
    seen_probe_ids: set[str] = set()

    for bundle in retained:
        pq = bundle.rendered.question
        if pq.project_id is None:
            continue
        code_anchors = [a for a in pq.anchors if isinstance(a, CodeAnchor)]
        if not code_anchors:
            continue
        rec = matched_by_id.get(pq.project_id)
        if rec is None or rec.project.repo_name is None:
            continue
        profile = profiles_by_repo.get(rec.project.repo_name)
        if profile is None:
            continue

        c_anc = code_anchors[0]
        if not _validate_anchor_in_pool(c_anc, validation_context):
            continue
        symbols = _sorted_valid_symbols(profile, validation_context)
        decisions = _sorted_valid_decisions(profile, validation_context)
        comp = _select_component_name_for_anchor(c_anc, symbols)

        matched_dec = next((d for d, anc in decisions if anc.path == c_anc.path), None)
        edge_kind = (
            EDGE_KIND_BY_CATEGORY.get(matched_dec.category, EDGE_KIND_BY_CATEGORY["other"])
            if matched_dec is not None
            else EDGE_KIND_BY_CATEGORY["other"]
        )
        proj_label = sanitize_project_slot(
            rec.project.name,
            fallback_label=rec.project.repo_name,
        )
        fact = make_expected_fact(
            pq_seed=f"{pq.pq_id}:QT-9:{comp}",
            fact_tag="edge_behavior",
            text=f"Explain how {comp} in {c_anc.path} (lines {c_anc.start_line}-{c_anc.end_line}) handles {edge_kind}.",
            anchors=[c_anc],
            required=True,
        )
        rendered = render_qt9(
            project_id=pq.project_id,
            project_label=proj_label,
            area=pq.area,
            level=pq.level,
            component_id=comp,
            edge_kind=edge_kind,
            anchors=[c_anc],
            expected_facts=[fact],
            followup_of=pq.pq_id,
            targets=pq.targets,
        )
        if rendered.question.pq_id not in seen_probe_ids:
            seen_probe_ids.add(rendered.question.pq_id)
            probes.append(rendered.question)
            probe_templates[rendered.question.pq_id] = "QT-9"

    return probes, probe_templates


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def build_question_pool(
    *,
    matched: ProjectMatchResult | None,
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile] = (),
    verification: ClaimsVerificationResult | None = None,
    extraction: JDExtractionResult | None = None,
    ranking: RelevanceRankingResult | None = None,
    validation_context: ValidationContext | None = None,
    max_questions: int = MAX_INTERVIEW_TURNS,
) -> QuestionPoolResult:
    """Build the ``(project, area, level)`` coverage matrix and bounded question pool (T-4.1)."""
    started = time.monotonic()
    effective_max = max(0, min(MAX_INTERVIEW_TURNS, int(max_questions)))

    profiles_by_repo: dict[str, ProjectProfile] = (
        dict(profiles)
        if isinstance(profiles, Mapping)
        else {p.repo_name: p for p in profiles}
    )
    verif_by_project: dict[str, ProjectVerificationResult] = (
        {pv.project.project_id: pv for pv in verification.projects}
        if verification is not None
        else {}
    )
    rel_by_project: dict[str, ProjectRelevanceRecord] = (
        dict(ranking.records_by_project) if ranking is not None else {}
    )
    requirements: tuple[JobRequirement, ...] = (
        extraction.requirements
        if extraction is not None and extraction.requirements
        else (ranking.requirements if ranking is not None else ())
    )

    ordered_records: tuple[MatchedProjectRecord, ...]
    if ranking is not None and ranking.ordered_projects:
        ordered_records = ranking.ordered_projects
    elif matched is not None:
        ordered_records = matched.projects
    else:
        ordered_records = ()

    matched_repo_count = sum(
        1
        for rec in ordered_records
        if rec.project.match_status == "matched"
        and rec.project.repo_name is not None
        and rec.project.repo_name in profiles_by_repo
        and validation_context is not None
        and validation_context.has_repo(rec.project.repo_name)
    )
    zero_matched_repos = matched_repo_count == 0

    warnings: list[str] = []
    if validation_context is None:
        warnings.append("missing_validation_context")

    all_bundles: list[_CandidateBundle] = []
    skip_reasons_by_project: dict[str, dict[tuple[AreaName, SkillLevel], str]] = {}
    skipped_records: list[SkippedQuestionRecord] = []
    per_project_elapsed: dict[str, float] = {}

    for rank_idx, rec in enumerate(ordered_records):
        p_start = time.monotonic()
        proj = rec.project
        profile = profiles_by_repo.get(proj.repo_name) if proj.repo_name else None
        p_bundles, p_cell_skips, p_skipped = _generate_project_candidates(
            record=rec,
            project_rank_index=rank_idx,
            profile=profile,
            proj_verif=verif_by_project.get(proj.project_id),
            rel_record=rel_by_project.get(proj.project_id),
            requirements=requirements,
            validation_context=validation_context,
            zero_matched_repos=zero_matched_repos,
        )
        all_bundles.extend(p_bundles)
        skip_reasons_by_project[proj.project_id] = p_cell_skips
        skipped_records.extend(p_skipped)
        per_project_elapsed[proj.project_id] = round(max(0.0, time.monotonic() - p_start), 6)

    retained_bundles, budget_skipped = _allocate_budgeted_pool(
        all_bundles,
        max_questions=effective_max,
    )
    for b in budget_skipped:
        pq = b.rendered.question
        skipped_records.append(
            SkippedQuestionRecord(
                project_id=pq.project_id,
                area=pq.area,
                level=pq.level,
                template_id=b.template_id,
                reason="budget_limit_or_duplicate",
            )
        )

    retained_pq_ids = {b.rendered.question.pq_id for b in retained_bundles}
    matched_by_id = {rec.project.project_id: rec for rec in ordered_records}

    # Build deterministic (project, area, level) coverage matrix
    cells: list[CoverageCell] = []
    project_order: list[str] = []
    for rec in ordered_records:
        proj = rec.project
        project_order.append(proj.project_id)
        p_skips = skip_reasons_by_project.get(proj.project_id, {})
        has_valid_repo = (
            proj.match_status == "matched"
            and proj.repo_name is not None
            and validation_context is not None
            and validation_context.has_repo(proj.repo_name)
        )
        cell_repo = proj.repo_name if has_valid_repo else None

        for area in ASSESSMENT_AREAS:
            for level in ASSESSMENT_LEVELS:
                matching_bundles = [
                    b
                    for b in all_bundles
                    if b.project_id == proj.project_id
                    and b.rendered.question.area == area
                    and b.rendered.question.level == level
                ]
                repo_bundles = [b for b in matching_bundles if not b.is_fallback]
                fallback_bundles = [b for b in matching_bundles if b.is_fallback]

                cand_ids = [b.rendered.question.pq_id for b in repo_bundles]
                ret_ids = [
                    b.rendered.question.pq_id
                    for b in repo_bundles
                    if b.rendered.question.pq_id in retained_pq_ids
                ]
                fb_ids = [b.rendered.question.pq_id for b in fallback_bundles]
                prov_anchors = _deduplicate_anchors(
                    [anc for b in matching_bundles for anc in b.rendered.question.anchors]
                )
                if repo_bundles:
                    grounding_mode: GroundingMode = "repo_grounded"
                    assessable = True
                    ineligible_reason = None
                elif fallback_bundles:
                    grounding_mode = "resume_only_fallback"
                    assessable = False
                    ineligible_reason = "resume_only_fallback_only"
                else:
                    grounding_mode = "ineligible"
                    assessable = False
                    ineligible_reason = p_skips.get(
                        (area, level), "insufficient_verified_evidence"
                    )
                cells.append(
                    CoverageCell(
                        project_id=proj.project_id,
                        project_name=proj.name,
                        repo_name=cell_repo,
                        match_status=proj.match_status,
                        area=area,
                        level=level,
                        assessable=assessable,
                        grounding_mode=grounding_mode,
                        ineligible_reason=ineligible_reason,
                        candidate_pq_ids=cand_ids,
                        retained_pq_ids=ret_ids,
                        fallback_pq_ids=fb_ids,
                        provenance_anchors=prov_anchors,
                        status="uncovered" if assessable else "ineligible",
                    )
                )

    standby_probes, probe_templates = _build_standby_qt9_probes(
        retained_bundles,
        matched_by_id,
        profiles_by_repo,
        validation_context,
    )

    template_ids_by_pq_id: dict[str, TemplateId] = {
        b.rendered.question.pq_id: b.template_id for b in all_bundles
    }
    template_ids_by_pq_id.update(probe_templates)

    grounding_modes_by_pq_id: dict[str, QuestionGroundingMode] = {
        b.rendered.question.pq_id: (
            "resume_only_fallback" if b.is_fallback else "repo_grounded"
        )
        for b in all_bundles
    }
    for probe in standby_probes:
        grounding_modes_by_pq_id[probe.pq_id] = "repo_grounded"

    fallback_pq_ids = frozenset(
        pq_id
        for pq_id, mode in grounding_modes_by_pq_id.items()
        if mode == "resume_only_fallback"
    )

    def _ground_pq(pq: PlannedQuestion) -> PlannedQuestion:
        if validation_context is None:
            return pq
        matched_rec = matched_by_id.get(pq.project_id) if pq.project_id else None
        expected_repo = matched_rec.project.repo_name if matched_rec is not None else None
        is_fb = pq.pq_id in fallback_pq_ids
        grounded_facts = [
            validate_planned_fact_grounding(
                fact,
                validation_context=validation_context,
                expected_project_id=pq.project_id,
                expected_repo_name=expected_repo,
                is_resume_only_fallback=is_fb,
                is_deterministic_template=not is_fb,
            )
            for fact in pq.expected_facts
        ]
        return pq.model_copy(update={"expected_facts": grounded_facts})

    standby_probes = [_ground_pq(p) for p in standby_probes]
    questions = tuple(_ground_pq(b.rendered.question) for b in retained_bundles)
    all_candidates = tuple(_ground_pq(b.rendered.question) for b in all_bundles)
    elapsed = round(max(0.0, time.monotonic() - started), 6)

    return QuestionPoolResult(
        coverage_matrix=CoverageMatrix(cells=cells, project_order=project_order),
        questions=questions,
        standby_probes=tuple(standby_probes),
        all_candidates=all_candidates,
        template_ids_by_pq_id=template_ids_by_pq_id,
        grounding_modes_by_pq_id=grounding_modes_by_pq_id,
        fallback_pq_ids=fallback_pq_ids,
        skipped_candidates=tuple(skipped_records),
        candidate_count_considered=len(all_bundles),
        retained_count=len(questions),
        skipped_count=len(skipped_records),
        zero_repo_fallback_used=zero_matched_repos and any(b.is_fallback for b in retained_bundles),
        elapsed_seconds=elapsed,
        per_project_elapsed_seconds=per_project_elapsed,
        warnings=tuple(warnings),
    )


__all__ = [
    "ASSESSMENT_AREAS",
    "ASSESSMENT_LEVELS",
    "CoverageCell",
    "CoverageCellStatus",
    "CoverageMatrix",
    "GroundingMode",
    "QuestionGroundingMode",
    "QuestionPoolResult",
    "SkippedQuestionRecord",
    "build_question_pool",
]
