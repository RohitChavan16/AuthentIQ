"""T-3.3: Deterministic JD-based project relevance ranking (``job.relevance``).

Implements Phase 3 project relevance scoring and ordering per:
- ``docs/02_REQUIREMENTS_AND_CONSTRAINTS.md`` (PREP-4)
- ``docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`` §4 (``job``)
- ``docs/07_DECISION_RECORDS.md`` D-004, D-017, D-019
- ``starter-kit/docs/REPORT_FORMAT.md`` (Brief project ordering & all-project verification)

Proposed T-3.3 Implementation Policy (explicitly documented, uncalibrated):
- Requirements are weighted equally (``1.0 / len(requirements)`` each) without invented
  must-have / nice-to-have tiers per ``D-019``.
- Relevance measures verified evidence coverage strictly from ``ProjectProfile``
  decisions/AST symbols/non-prose source files on ``main``, validated ``BuildFacts``,
  validated ``GitFacts`` (for version-control requirements only), and optional
  T-3.2 supporting ``CodeAnchor``/``BuildAnchor`` ``EvidenceItem``s.
- Readme prose, resume claims, candidate attributes, unverified assertions, repository
  names alone, and language-mismatch diagnostics NEVER score or penalize projects.
- Absent evidence yields ``0.0`` match for that requirement (never a negative penalty).
- Ranking sets brief order only: ALL projects (including rank > 1, zero-match, and
  unmatched/ambiguous projects) still pass through claim verification (``PREP-4``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from ai_interviewer.claims.matcher import MatchedProjectRecord, ProjectMatchResult
from ai_interviewer.claims.verifier import (
    DEFAULT_MAX_EXCERPTS_PER_CLAIM,
    DEFAULT_MAX_MT02_CALLS_PER_PROJECT,
    DEFAULT_MAX_MT03_CALLS_PER_PROJECT,
    ClaimsVerificationResult,
    verify_all_projects_claims,
)
from ai_interviewer.ingest import IngestionResult
from ai_interviewer.ingest.loader import LoadedText
from ai_interviewer.job.extractor import JDExtractionResult, extract_jd_requirements
from ai_interviewer.llm_gateway.gateway import LLMGateway
from ai_interviewer.models import (
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    EvidenceItem,
    JobRequirement,
)
from ai_interviewer.repo_intel.build_inspector import BuildInspectionResult
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext, normalize, validate_anchor

# ---------------------------------------------------------------------------
# Constants & Canonical Skill Concept Evidence Map
# ---------------------------------------------------------------------------

RELEVANCE_POLICY_NOTE = (
    "Proposed T-3.3 equal-weight coverage formula (uncalibrated; zero requirement tiers per D-019)"
)

_TOKEN_RE = re.compile(r"[a-z0-9+#]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")

_MANIFEST_FILENAMES: frozenset[str] = frozenset(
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

_GENERIC_EXCLUSION_TOKENS: frozenset[str] = frozenset(
    {
        "able",
        "added",
        "all",
        "an",
        "and",
        "any",
        "app",
        "application",
        "as",
        "at",
        "basic",
        "basics",
        "be",
        "been",
        "build",
        "built",
        "by",
        "can",
        "clear",
        "code",
        "common",
        "complete",
        "create",
        "data",
        "designed",
        "developed",
        "easy",
        "example",
        "experience",
        "explain",
        "file",
        "files",
        "find",
        "fix",
        "for",
        "framework",
        "from",
        "good",
        "have",
        "help",
        "how",
        "implemented",
        "in",
        "into",
        "is",
        "it",
        "know",
        "knows",
        "language",
        "less",
        "like",
        "main",
        "more",
        "must",
        "new",
        "nice",
        "not",
        "of",
        "on",
        "one",
        "or",
        "other",
        "our",
        "own",
        "part",
        "problems",
        "problem",
        "program",
        "project",
        "projects",
        "read",
        "run",
        "service",
        "services",
        "simple",
        "small",
        "software",
        "such",
        "system",
        "take",
        "team",
        "than",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "tool",
        "tools",
        "understand",
        "use",
        "used",
        "using",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "work",
        "would",
        "write",
        "written",
        "wrote",
        "you",
        "your",
    }
)

# Maps canonical skill/concept IDs to verified code/build/git evidence indicators
_SKILL_TO_FACT_INDICATORS: dict[str, frozenset[str]] = {
    "python": frozenset({"python", "pyproject", "fastapi", "flask", "django"}),
    "java": frozenset({"java", "junit", "maven", "gradle", "pom", "spring"}),
    "javascript": frozenset({"javascript", "js", "jsx", "ecmascript", "dom", "fetch", "promise", "async"}),
    "typescript": frozenset({"typescript", "ts", "tsx"}),
    "node.js": frozenset({"node", "nodejs", "express", "http", "npm", "package.json"}),
    "c++": frozenset({"c++", "cpp", "cc", "cxx", "hpp", "cmake", "makefile", "sanitizers", "gcc", "clang"}),
    "go": frozenset({"go", "golang", "go.mod", "goroutine"}),
    "rust": frozenset({"rust", "cargo", "cargo.toml", "rs"}),
    "sql": frozenset({"sql", "sqlite", "sqlite3", "postgres", "postgresql", "psycopg", "asyncpg", "sqlalchemy", "select", "insert", "join", "cursor", "schema"}),
    "postgresql": frozenset({"postgres", "postgresql", "psycopg", "psycopg2", "asyncpg"}),
    "sqlite": frozenset({"sqlite", "sqlite3"}),
    "rest": frozenset({"rest", "http", "http.server", "basehttprequesthandler", "fastapi", "flask", "express", "router", "route", "endpoint", "status_code", "do_get", "do_post"}),
    "docker": frozenset({"docker", "dockerfile", "docker-compose", "compose"}),
    "kubernetes": frozenset({"kubernetes", "k8s", "helm", "kustomize", "kubectl"}),
    "redis": frozenset({"redis", "aioredis"}),
    "git": frozenset({"git", "git_history_verified"}),
    "testing": frozenset({"test", "tests", "pytest", "unittest", "junit", "vitest", "jest", "assert", "testcase", "build_status_success"}),
    "linux": frozenset({"linux", "cmake", "makefile", "make", "sh", "bash", "posix", "fork", "exec", "fsync"}),
    "html": frozenset({"html", "dom", "document", "queryselector", "canvas"}),
    "css": frozenset({"css", "stylesheet", "style"}),
    "etl": frozenset({"etl", "extract", "transform", "load", "csv", "json", "pipeline", "parse", "ingest"}),
    "data_quality": frozenset({"validate", "validation", "malformed", "missing", "duplicate", "duplicates", "sanitize", "schema", "error"}),
    "data_structures": frozenset({"hash", "hashmap", "hashtable", "tree", "btree", "bst", "trie", "index", "heap", "lru", "cache", "bucket", "node", "compaction"}),
    "storage": frozenset({"storage", "wal", "write_ahead", "fsync", "persist", "store", "db", "page", "pagesim", "segment", "compaction", "binary"}),
    "debugging": frozenset({"sanitizer", "asan", "ubsan", "valgrind", "gdb", "backtrace", "assert", "build_status_success"}),
    "oop": frozenset({"class", "interface", "abstract", "inherit", "encapsulate"}),
    "design_reasoning": frozenset({"architecture_pattern", "persistence", "concurrency", "error_handling", "validation", "security", "api_surface", "state_management"}),
    "programming": frozenset({"multi_file_code", "entry_point"}),
}


# ---------------------------------------------------------------------------
# Public Audit & Breakdown Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedProjectFact:
    """Single validated repository or build fact usable for relevance matching."""

    fact_id: str
    source_type: Literal["code", "build", "commit"]
    indicators: frozenset[str]
    description: str
    anchor: EvidenceAnchor


@dataclass(frozen=True)
class RequirementMatchDetail:
    """Explainable per-requirement match record referencing verified repo facts & anchors."""

    req_id: str
    requirement: str
    jd_quote: str
    matched: bool
    coverage: float
    matched_fact_descriptions: tuple[str, ...]
    anchors: tuple[EvidenceAnchor, ...]


@dataclass(frozen=True)
class ProjectRelevanceRecord:
    """Complete deterministic relevance scoring and breakdown for one resume project."""

    project_id: str
    project_name: str
    repo_name: str | None
    match_status: str
    relevance_score: float
    relevance_rank: int
    matched_requirement_count: int
    total_requirement_count: int
    verified_fact_count: int
    has_code_facts: bool
    has_build_facts: bool
    status_note: str
    requirement_matches: tuple[RequirementMatchDetail, ...]
    policy_note: str = RELEVANCE_POLICY_NOTE

    def to_brief_relevance_text(self) -> str:
        """Render a concise plain-language summary compatible with Brief ``relevance``."""
        if self.repo_name is None or self.match_status != "matched":
            return (
                "Unmatched or ambiguous repository: cannot verify overlap with "
                "job description requirements."
            )
        if self.total_requirement_count == 0:
            return (
                f"Matched repository {self.repo_name!r}; no concrete assessable "
                "requirements were extracted from the job description."
            )
        if self.verified_fact_count == 0:
            return (
                f"Matched repository {self.repo_name!r} has insufficient verified code or "
                "build facts to assess job description overlap."
            )
        if self.matched_requirement_count == 0:
            return (
                f"Matched repository {self.repo_name!r} has 0/"
                f"{self.total_requirement_count} concrete job requirements evidenced in "
                "verified code or build facts."
            )
        matched_names = [
            m.requirement.split(":", 1)[0].strip()
            for m in self.requirement_matches
            if m.matched
        ][:4]
        joined = ", ".join(matched_names)
        return (
            f"Verified code/build evidence in {self.repo_name!r} matches "
            f"{self.matched_requirement_count}/{self.total_requirement_count} concrete JD "
            f"requirements ({joined})."
        )


@dataclass(frozen=True)
class RelevanceRankingResult:
    """Ranked output across all candidate projects (`PREP-4` compliant)."""

    ordered_projects: tuple[MatchedProjectRecord, ...]
    relevance_records: tuple[ProjectRelevanceRecord, ...]
    records_by_project: dict[str, ProjectRelevanceRecord]
    requirements: tuple[JobRequirement, ...]
    policy_note: str = RELEVANCE_POLICY_NOTE


@dataclass(frozen=True)
class JDPreparationResult:
    """Combined T-3.3 JD extraction, project relevance ordering, and T-3.2 verification."""

    extraction: JDExtractionResult
    ranking: RelevanceRankingResult
    verification: ClaimsVerificationResult


# ---------------------------------------------------------------------------
# Internal Tokenization & Validation Helpers
# ---------------------------------------------------------------------------


def _is_prose_doc_path(rel_path: str) -> bool:
    """Exclude README / markdown / prose files so documentation never counts as verified proof."""
    lower = rel_path.lower()
    name = Path(lower).name
    if name in _MANIFEST_FILENAMES or (name.startswith("requirements") and lower.endswith(".txt")):
        return False
    return lower.endswith((".md", ".markdown", ".rst", ".txt", ".adoc"))


def _tokenize_identifiers(text: str) -> frozenset[str]:
    """Extract lowercase technical tokens splitting camelCase/snake_case cleanly."""
    expanded = _CAMEL_RE.sub(r"\1 \2", text)
    raw = _TOKEN_RE.findall(expanded.lower())
    out: set[str] = set()
    for tok in raw:
        if len(tok) < 2 and tok not in {"c", "r"}:
            continue
        if tok in _GENERIC_EXCLUSION_TOKENS:
            continue
        out.add(tok)
    if "c++" in text.lower() or "cpp" in text.lower():
        out.add("c++")
        out.add("cpp")
    if "node.js" in text.lower():
        out.add("node.js")
        out.add("nodejs")
    return frozenset(out)


def _anchor_valid(anchor: EvidenceAnchor, validation_context: ValidationContext | None) -> bool:
    """Validate anchor strictly via ``ValidationContext``; fail closed when context is missing."""
    if validation_context is None:
        return False
    if isinstance(anchor, CodeAnchor) and _is_prose_doc_path(anchor.path):
        return False
    return validate_anchor(anchor, validation_context, in_brief=True).valid


def _first_valid_code_anchor_for_paths(
    repo_name: str,
    paths: Sequence[str],
    validation_context: ValidationContext | None,
) -> CodeAnchor | None:
    """Return the first valid line-1 ``CodeAnchor`` across non-prose paths."""
    for rel_path in paths:
        if _is_prose_doc_path(rel_path):
            continue
        anchor = CodeAnchor(repo=repo_name, path=rel_path, start_line=1, end_line=1)
        if _anchor_valid(anchor, validation_context):
            return anchor
    return None


# ---------------------------------------------------------------------------
# Verified Facts Collection (Code + Build + Git, Zero Readme/Resume Leaks)
# ---------------------------------------------------------------------------


def collect_verified_project_facts(
    matched_record: MatchedProjectRecord,
    profile: ProjectProfile | None,
    *,
    build_result: BuildInspectionResult | None = None,
    validation_context: ValidationContext | None = None,
    verified_evidence_items: Sequence[EvidenceItem] = (),
) -> tuple[tuple[VerifiedProjectFact, ...], bool, bool, str]:
    """Collect verified code, build, and git facts for one matched project.

    Returns ``(facts, has_code_facts, has_build_facts, status_note)``.
    Never includes README descriptions, resume claims, or repo names alone.
    """
    project = matched_record.project
    repo_name = project.repo_name
    if project.match_status != "matched" or not repo_name:
        return (), False, False, "unmatched_or_ambiguous_repository"
    if validation_context is None:
        return (), False, False, "missing_validation_context"

    facts: list[VerifiedProjectFact] = []
    has_code = False
    has_build = False

    # Build facts (can exist even when code symbols/profile are missing or partial)
    build_facts = (
        build_result.build_facts
        if build_result is not None
        else (profile.repository.build if profile is not None else None)
    )
    if build_facts is not None:
        norm_build_texts = (
            validation_context.normalized_build_texts(repo_name)
            if validation_context is not None and validation_context.has_repo(repo_name)
            else ()
        )
        quote: str | None = None
        if norm_build_texts:
            snippet = norm_build_texts[0][:180].strip()
            if snippet:
                quote = snippet
        build_anchor = BuildAnchor(repo=repo_name, quote=quote)
        if _anchor_valid(build_anchor, validation_context):
            # Only positive execution outcomes verify build/testing skills; failures NEVER subtract points
            indicators: set[str] = set()
            if build_facts.status == "success":
                indicators.add("build_status_success")
                indicators.add("build")
                if build_facts.run_exit_code in (None, 0):
                    indicators.update({"test", "tests", "testing"})
                for src in norm_build_texts:
                    for runner_tok in ("pytest", "unittest", "junit", "npm", "vitest", "jest", "make", "cmake"):
                        if runner_tok in src.lower():
                            indicators.add(runner_tok)
            if build_facts.error_refs or build_facts.status in ("success", "failure"):
                # Note presence of validated build inspection record
                has_build = True
            if indicators:
                facts.append(
                    VerifiedProjectFact(
                        fact_id=f"build:{repo_name}",
                        source_type="build",
                        indicators=frozenset(indicators),
                        description=f"build:{build_facts.status}",
                        anchor=build_anchor,
                    )
                )

    if profile is not None and profile.repo_name == repo_name:
        non_prose_ranked = [
            rf for rf in sorted(profile.ranked_files, key=lambda r: (r.rank, r.path))
            if not _is_prose_doc_path(rf.path)
        ]
        # 1. Verified architectural decisions (T-2.4 DecisionCandidate with valid CodeAnchor)
        for dec in profile.decisions:
            if not dec.verified or dec.code_anchor is None or dec.code_anchor.repo != repo_name:
                continue
            if not _anchor_valid(dec.code_anchor, validation_context):
                continue
            has_code = True
            tokens = _tokenize_identifiers(
                f"{dec.decision_kind} {dec.identifier_desc} {dec.summary} {dec.code_anchor.path}"
            ) | {dec.decision_kind.lower()}
            facts.append(
                VerifiedProjectFact(
                    fact_id=dec.decision_id,
                    source_type="code",
                    indicators=tokens,
                    description=f"decision:{dec.decision_kind}:{dec.identifier_desc}",
                    anchor=dec.code_anchor,
                )
            )

        # 2. Verified non-prose CodeSymbols on main
        for sym in profile.symbols:
            if sym.repo_name != repo_name or _is_prose_doc_path(sym.path):
                continue
            sym_anchor = CodeAnchor(
                repo=repo_name,
                path=sym.path,
                start_line=sym.start_line,
                end_line=sym.end_line,
            )
            if not _anchor_valid(sym_anchor, validation_context):
                continue
            has_code = True
            tokens = _tokenize_identifiers(f"{sym.name} {sym.kind} {sym.path}")
            if tokens:
                facts.append(
                    VerifiedProjectFact(
                        fact_id=sym.symbol_id,
                        source_type="code",
                        indicators=tokens,
                        description=f"symbol:{sym.kind}:{sym.name}@{sym.path}",
                        anchor=sym_anchor,
                    )
                )

        # 3. Verified non-prose file structure, manifests, and language counts on main
        if non_prose_ranked:
            non_prose_paths = [rf.path for rf in non_prose_ranked]
            first_code_anchor = _first_valid_code_anchor_for_paths(
                repo_name, non_prose_paths, validation_context
            )
            if first_code_anchor is not None:
                has_code = True
                lang_indicators: set[str] = set()
                for lang, count in profile.repository.languages.items():
                    if count <= 0:
                        continue
                    lower_lang = lang.lower()
                    if lower_lang in ("markdown", "text"):
                        continue
                    lang_indicators.add(lower_lang)
                    if lower_lang == "c++":
                        lang_indicators.add("cpp")
                # Multi-file organization indicator ("organised in more than one file")
                code_file_count = sum(
                    1
                    for rf in non_prose_ranked
                    if rf.language.lower() not in ("markdown", "text", "json", "toml", "yaml")
                )
                if code_file_count >= 2:
                    lang_indicators.update({"multi_file_code", "entry_point"})
                if any(rf.is_entry_point for rf in non_prose_ranked):
                    lang_indicators.add("entry_point")

                if lang_indicators:
                    facts.append(
                        VerifiedProjectFact(
                            fact_id=f"lang_struct:{repo_name}",
                            source_type="code",
                            indicators=frozenset(lang_indicators),
                            description=f"code_structure:{first_code_anchor.path}",
                            anchor=first_code_anchor,
                        )
                    )

            for rf in non_prose_ranked[:30]:
                rf_anchor = _first_valid_code_anchor_for_paths(
                    repo_name, [rf.path], validation_context
                )
                if rf_anchor is None:
                    continue
                has_code = True
                path_tokens = set(_tokenize_identifiers(rf.path))
                rf_lower = rf.path.lower()
                if rf_lower.startswith("tests/") or "/tests/" in rf_lower or Path(rf_lower).name.startswith("test_"):
                    path_tokens.update({"test", "tests", "testing"})
                if Path(rf_lower).name == "dockerfile" or "dockerfile" in rf_lower:
                    path_tokens.update({"docker", "dockerfile"})
                if Path(rf_lower).name in ("makefile", "cmakelists.txt"):
                    path_tokens.update({"makefile", "make", "cmake", "linux"})
                if rf.language and rf.language.lower() not in ("markdown", "text"):
                    path_tokens.add(rf.language.lower())
                if path_tokens:
                    facts.append(
                        VerifiedProjectFact(
                            fact_id=f"file:{rf.path}",
                            source_type="code",
                            indicators=frozenset(path_tokens),
                            description=f"file:{rf.path}",
                            anchor=rf_anchor,
                        )
                    )

        # 4. Verified Git history facts strictly for Git/version-control requirements
        git_facts = profile.repository.git
        if git_facts.available and git_facts.commit_count >= 1:
            candidate_shas = [
                sha
                for rel in sorted(git_facts.path_commits)
                for sha in git_facts.path_commits[rel][:1]
            ]
            valid_commit_anchor: CommitAnchor | None = None
            for sha in candidate_shas:
                c_anchor = CommitAnchor(repo=repo_name, commit=sha)
                if _anchor_valid(c_anchor, validation_context):
                    valid_commit_anchor = c_anchor
                    break
            if valid_commit_anchor is not None:
                facts.append(
                    VerifiedProjectFact(
                        fact_id=f"git:{repo_name}",
                        source_type="commit",
                        indicators=frozenset({"git", "git_history_verified"}),
                        description=f"git_commits:{git_facts.commit_count}",
                        anchor=valid_commit_anchor,
                    )
                )

    # 5. Optional validated T-3.2 supporting EvidenceItems (code or build only; never commit-only or resume-only)
    for item in verified_evidence_items:
        if item.source_type not in ("code", "build") or item.polarity != "supports":
            continue
        if not item.target or item.target[0] != project.project_id:
            continue
        item_repo_anchors = [
            a
            for a in item.anchors
            if isinstance(a, (CodeAnchor, BuildAnchor))
            and a.repo == repo_name
            and _anchor_valid(a, validation_context)
        ]
        if not item_repo_anchors:
            continue
        anchor0 = item_repo_anchors[0]
        if isinstance(anchor0, CodeAnchor):
            has_code = True
            ind = _tokenize_identifiers(anchor0.path)
            desc = f"verified_evidence:{anchor0.path}:{anchor0.start_line}-{anchor0.end_line}"
        else:
            has_build = True
            ind = _tokenize_identifiers(anchor0.quote or "") | {"build"}
            desc = "verified_evidence:build"
        if ind:
            facts.append(
                VerifiedProjectFact(
                    fact_id=f"ev:{item.evidence_id}",
                    source_type=item.source_type,  # type: ignore[arg-type]
                    indicators=ind,
                    description=desc,
                    anchor=anchor0,
                )
            )

    if not facts and not has_code and not has_build:
        return (), False, False, "no_verified_facts"
    return tuple(facts), has_code, has_build, "assessed"


# ---------------------------------------------------------------------------
# Requirement <-> Verified Fact Overlap Evaluation
# ---------------------------------------------------------------------------


def _requirement_skill_targets(req: JobRequirement) -> tuple[str, ...]:
    """Identify distinct technical targets for *req* without inflating soft words."""
    # Prefer skills explicitly appearing in headline prefix before ':' when present
    # (e.g. "SQL: PostgreSQL or SQLite" -> ["sql"]; "HTML and CSS: ..." -> ["html", "css"])
    if ":" in req.text:
        head = req.text.split(":", 1)[0].lower()
        head_targets = [
            s for s in req.skills
            if s.lower() in head or s.lower().replace(".", "") in head.replace(".", "")
        ]
        if head_targets:
            return tuple(dict.fromkeys(head_targets))
    if req.skills:
        return tuple(dict.fromkeys(req.skills))
    toks = tuple(sorted(_tokenize_identifiers(req.text)))
    return toks[:5]


def _fact_matches_skill(fact: VerifiedProjectFact, skill: str) -> bool:
    """Return True iff verified *fact* provides grounded evidence for *skill*."""
    s_lower = skill.lower()
    expected = _SKILL_TO_FACT_INDICATORS.get(s_lower)
    if expected is not None:
        if fact.indicators & expected:
            return True
    # Direct normalized token check (for niche technologies not in _SKILL_TO_FACT_INDICATORS)
    return s_lower in fact.indicators


def _evaluate_requirement_against_facts(
    req: JobRequirement,
    facts: Sequence[VerifiedProjectFact],
) -> RequirementMatchDetail:
    """Compute explainable unweighted requirement coverage against verified facts."""
    targets = _requirement_skill_targets(req)
    if not targets or not facts:
        return RequirementMatchDetail(
            req_id=req.req_id,
            requirement=req.text,
            jd_quote=req.jd_quote,
            matched=False,
            coverage=0.0,
            matched_fact_descriptions=(),
            anchors=(),
        )

    matched_targets: list[str] = []
    matched_facts: list[VerifiedProjectFact] = []
    seen_fact_ids: set[str] = set()

    for target in targets:
        # Never match git commit history to non-git technical requirements
        eligible_facts = [
            f
            for f in facts
            if f.source_type != "commit" or target.lower() in ("git", "version")
        ]
        hits = [f for f in eligible_facts if _fact_matches_skill(f, target)]
        if hits:
            matched_targets.append(target)
            for hit in hits:
                if hit.fact_id not in seen_fact_ids:
                    seen_fact_ids.add(hit.fact_id)
                    matched_facts.append(hit)

    coverage = round(len(matched_targets) / len(targets), 6) if matched_targets else 0.0
    matched = coverage > 0.0
    descriptions = tuple(f.description for f in matched_facts[:5])
    anchors = tuple(f.anchor for f in matched_facts[:5])
    return RequirementMatchDetail(
        req_id=req.req_id,
        requirement=req.text,
        jd_quote=req.jd_quote,
        matched=matched,
        coverage=coverage,
        matched_fact_descriptions=descriptions,
        anchors=anchors,
    )


# ---------------------------------------------------------------------------
# Public Relevance Ranking & PREP-4 Integration Entry Points
# ---------------------------------------------------------------------------


def rank_projects_by_relevance(
    matched_projects: ProjectMatchResult | Sequence[MatchedProjectRecord],
    requirements: JDExtractionResult | Sequence[JobRequirement],
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile],
    *,
    build_results: Sequence[BuildInspectionResult] | Mapping[str, BuildInspectionResult] | None = None,
    validation_context: ValidationContext | None = None,
    verified_evidence_items: Sequence[EvidenceItem] | EvidenceLedger = (),
) -> RelevanceRankingResult:
    """Deterministically score and rank all projects most-relevant-first (``PREP-4``).

    Every project is preserved in ``ordered_projects`` regardless of relevance score or
    match status so downstream T-3.2 claim verification runs across all projects.
    """
    records = (
        matched_projects.projects
        if isinstance(matched_projects, ProjectMatchResult)
        else tuple(matched_projects)
    )
    req_list = (
        tuple(r for r in requirements.requirements if r.assessable)
        if isinstance(requirements, JDExtractionResult)
        else tuple(r for r in requirements if r.assessable)
    )
    profiles_by_repo: dict[str, ProjectProfile] = (
        dict(profiles)
        if isinstance(profiles, Mapping)
        else {p.repo_name: p for p in profiles}
    )
    if build_results is None:
        build_by_repo: dict[str, BuildInspectionResult] = {}
    elif isinstance(build_results, Mapping):
        build_by_repo = dict(build_results)
    else:
        build_by_repo = {b.repo: b for b in build_results}

    ev_items = (
        verified_evidence_items.items()
        if isinstance(verified_evidence_items, EvidenceLedger)
        else tuple(verified_evidence_items)
    )

    # Compute raw score + breakdown per project independently of input list ordering
    scored_entries: list[tuple[MatchedProjectRecord, ProjectRelevanceRecord]] = []
    total_reqs = len(req_list)

    for rec in records:
        proj = rec.project
        repo_name = proj.repo_name
        profile = profiles_by_repo.get(repo_name) if repo_name else None
        build_res = build_by_repo.get(repo_name) if repo_name else None

        facts, has_code, has_build, status_note = collect_verified_project_facts(
            rec,
            profile,
            build_result=build_res,
            validation_context=validation_context,
            verified_evidence_items=ev_items,
        )

        if status_note == "missing_validation_context":
            req_matches = ()
            score = 0.0
            matched_cnt = 0
            note = "missing_validation_context"
        elif total_reqs == 0:
            req_matches = ()
            score = 0.0
            matched_cnt = 0
            note = "no_assessable_jd_requirements" if status_note == "assessed" else status_note
        else:
            details = tuple(_evaluate_requirement_against_facts(r, facts) for r in req_list)
            req_matches = details
            matched_cnt = sum(1 for d in details if d.matched)
            score = round(sum(d.coverage for d in details) / total_reqs, 6)
            note = (
                "matched_requirements"
                if matched_cnt > 0
                else ("no_matching_requirements" if status_note == "assessed" else status_note)
            )

        rel_record = ProjectRelevanceRecord(
            project_id=proj.project_id,
            project_name=proj.name,
            repo_name=repo_name,
            match_status=proj.match_status,
            relevance_score=score,
            relevance_rank=0,
            matched_requirement_count=matched_cnt,
            total_requirement_count=total_reqs,
            verified_fact_count=len(facts),
            has_code_facts=has_code,
            has_build_facts=has_build,
            status_note=note,
            requirement_matches=req_matches,
        )
        scored_entries.append((rec, rel_record))

    # Deterministic descending sort invariant to input order and raw evidence volume
    scored_entries.sort(
        key=lambda item: (
            -item[1].relevance_score,
            -item[1].matched_requirement_count,
            0 if item[1].match_status == "matched" else 1,
            item[1].project_id,
            item[1].project_name,
        )
    )

    ordered_matched: list[MatchedProjectRecord] = []
    ordered_relevance: list[ProjectRelevanceRecord] = []
    by_project: dict[str, ProjectRelevanceRecord] = {}

    for rank_idx, (rec, rel_rec) in enumerate(scored_entries, start=1):
        updated_project = rec.project.model_copy(
            update={
                "relevance_score": rel_rec.relevance_score,
                "relevance_rank": rank_idx,
            }
        )
        updated_matched = rec.model_copy(update={"project": updated_project})
        final_rel = ProjectRelevanceRecord(
            project_id=rel_rec.project_id,
            project_name=rel_rec.project_name,
            repo_name=rel_rec.repo_name,
            match_status=rel_rec.match_status,
            relevance_score=rel_rec.relevance_score,
            relevance_rank=rank_idx,
            matched_requirement_count=rel_rec.matched_requirement_count,
            total_requirement_count=rel_rec.total_requirement_count,
            verified_fact_count=rel_rec.verified_fact_count,
            has_code_facts=rel_rec.has_code_facts,
            has_build_facts=rel_rec.has_build_facts,
            status_note=rel_rec.status_note,
            requirement_matches=rel_rec.requirement_matches,
        )
        ordered_matched.append(updated_matched)
        ordered_relevance.append(final_rel)
        by_project[final_rel.project_id] = final_rel

    return RelevanceRankingResult(
        ordered_projects=tuple(ordered_matched),
        relevance_records=tuple(ordered_relevance),
        records_by_project=by_project,
        requirements=req_list,
    )


def prepare_projects_with_jd_relevance(
    jd_input: IngestionResult | LoadedText | str,
    matched_projects: ProjectMatchResult | Sequence[MatchedProjectRecord],
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile],
    validation_context: ValidationContext,
    gateway: LLMGateway | None = None,
    *,
    ledger: EvidenceLedger | None = None,
    repo_paths: Mapping[str, str | Path] | None = None,
    build_results: Sequence[BuildInspectionResult] | Mapping[str, BuildInspectionResult] | None = None,
    max_mt02_calls_per_project: int = DEFAULT_MAX_MT02_CALLS_PER_PROJECT,
    max_mt03_calls_per_project: int = DEFAULT_MAX_MT03_CALLS_PER_PROJECT,
    max_excerpts_per_claim: int = DEFAULT_MAX_EXCERPTS_PER_CLAIM,
    timeout_seconds: float | None = None,
    deadline_monotonic: float | None = None,
) -> JDPreparationResult:
    """Execute T-3.3 extraction + relevance ordering followed by T-3.2 verification of ALL projects.

    Satisfies ``PREP-4``: orders all matched/unmatched projects most-relevant-first
    and verifies every project regardless of its rank or match count.
    """
    extraction = extract_jd_requirements(
        jd_input,
        gateway=gateway,
        validation_context=validation_context,
        timeout_seconds=timeout_seconds,
    )
    ranking = rank_projects_by_relevance(
        matched_projects,
        extraction,
        profiles,
        build_results=build_results,
        validation_context=validation_context,
    )
    verification = verify_all_projects_claims(
        ranking.ordered_projects,
        profiles,
        validation_context,
        gateway=gateway,
        ledger=ledger,
        repo_paths=repo_paths,
        build_results=build_results,
        max_mt02_calls_per_project=max_mt02_calls_per_project,
        max_mt03_calls_per_project=max_mt03_calls_per_project,
        max_excerpts_per_claim=max_excerpts_per_claim,
        timeout_seconds=timeout_seconds,
        deadline_monotonic=deadline_monotonic,
    )
    return JDPreparationResult(
        extraction=extraction,
        ranking=ranking,
        verification=verification,
    )


__all__ = [
    "JDPreparationResult",
    "ProjectRelevanceRecord",
    "RELEVANCE_POLICY_NOTE",
    "RelevanceRankingResult",
    "RequirementMatchDetail",
    "VerifiedProjectFact",
    "collect_verified_project_facts",
    "prepare_projects_with_jd_relevance",
    "rank_projects_by_relevance",
]
