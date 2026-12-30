"""T-3.2: Resume claim atomisation and deterministic repository evidence verification.

Follows:
- ``docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`` §3.4 & §4
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §2.1, §4.1–§4.2 & §5 (MT-02, MT-03)
- ``docs/07_DECISION_RECORDS.md`` D-002, D-004, D-005, D-007, D-017, D-020
- ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §4

Key invariants:
- Absence is NOT contradiction (D-004): missing evidence or MT-03 ``not_found`` stays
  internal ``"unclear"`` (external ``"unverifiable"``).
- Unmatched or ambiguous projects keep all claims internal ``"unclear"``
  (external ``"unverifiable"``) with empty ``evidence_ids``.
- ``"verified"`` and ``"contradicted"`` claims MUST carry both validated repository
  evidence (``CodeAnchor`` / ``CommitAnchor`` / ``BuildAnchor``) and a validated
  ``ResumeAnchor`` accepted by ``EvidenceLedger.append(..., in_brief=True)``.
- Model-supplied file paths, line ranges, commit hashes, quotes, or unknown
  ``excerpt_id`` values are never trusted without exact provenance and validator checks.
- Candidate resume text, source comments, READMEs, commit history, and build outputs
  are strictly untrusted data; candidate code is never executed (D-007, D-017).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping, Sequence

from ai_interviewer.claims.matcher import (
    ExtractedProjectRecord,
    MatchedProjectRecord,
    ProjectMatchResult,
    ResumeBulletSpan,
)
from ai_interviewer.llm_gateway.gateway import LLMGateway, prompt_fits_context_budget
from ai_interviewer.llm_gateway.tasks import (
    AtomizedClaim,
    MT02Input,
    MT02Output,
    MT03Input,
    MT03Output,
    RankedExcerpt,
    get_task,
)
from ai_interviewer.models import (
    AreaName,
    BuildAnchor,
    ClaimState,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    EvidenceItem,
    Project,
    ResumeAnchor,
    ResumeClaim,
    SkillLevel,
)
from ai_interviewer.repo_intel.build_inspector import BuildInspectionResult
from ai_interviewer.repo_intel.git_inspector import (
    BlobTooLargeError,
    GitBlobReadError,
    read_main_blob,
)
from ai_interviewer.repo_intel.profiler import DecisionCandidate, ProjectProfile
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext, normalize, validate_anchor
from ai_interviewer.utils.hashing import content_hash_id

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_EXCERPTS_PER_CLAIM = 12
DEFAULT_MAX_EXCERPTS_BOUND = 20  # MT03Input hard max_length=20
DEFAULT_MAX_LINES_PER_EXCERPT = 40
DEFAULT_MAX_CHARS_PER_EXCERPT = 1600
DEFAULT_MAX_MT02_CALLS_PER_PROJECT = 30
DEFAULT_MAX_MT03_CALLS_PER_PROJECT = 60
DEFAULT_MAX_FILE_BYTES_READ = 256 * 1024

PRODUCER_ID = "T-3.2/claims.verifier"
STRENGTH_RULE_CODE = "D08-CLAIM-CODE-MODERATE"
STRENGTH_RULE_BUILD = "D08-CLAIM-BUILD-MODERATE"
STRENGTH_RULE_COMMIT = "D08-CLAIM-COMMIT-WEAK"
DEFAULT_CLAIM_AREA: AreaName = "ownership"
DEFAULT_CLAIM_LEVEL: SkillLevel = 2

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "over",
        "per",
        "that",
        "the",
        "this",
        "to",
        "under",
        "using",
        "via",
        "was",
        "were",
        "with",
        "built",
        "created",
        "designed",
        "developed",
        "implemented",
        "used",
    }
)

# Normalized technology/retrieval aliases (for candidate excerpt lookup ONLY, never auto-verifying)
_RETRIEVAL_ALIASES: dict[str, tuple[str, ...]] = {
    "postgres": ("postgresql", "psycopg", "psycopg2", "asyncpg", "pg"),
    "postgresql": ("postgres", "psycopg", "psycopg2", "asyncpg"),
    "k8s": ("kubernetes", "kubectl", "helm", "kustomize", "deployment"),
    "kubernetes": ("k8s", "kubectl", "helm", "kustomize"),
    "jwt": ("pyjwt", "jose", "jsonwebtoken", "bearer", "token"),
    "redis": ("aioredis", "redis"),
    "fastapi": ("fastapi", "starlette", "uvicorn", "router"),
    "flask": ("flask", "blueprint", "werkzeug"),
    "django": ("django", "urlpatterns", "models"),
    "pytest": ("pytest", "conftest", "test"),
    "tests": ("test", "tests", "pytest", "unittest", "vitest", "jest"),
    "test": ("tests", "pytest", "unittest", "vitest", "jest", "spec"),
    "docker": ("dockerfile", "compose", "container"),
    "sqlite": ("sqlite3", "sqlite"),
    "sqlalchemy": ("sqlalchemy", "sessionmaker", "orm"),
    "grpc": ("grpc", "protobuf", "proto"),
    "graphql": ("graphql", "ariadne", "strawberry", "apollo"),
    "websocket": ("websockets", "websocket", "ws"),
    "websockets": ("websocket", "ws"),
    "auth": ("auth", "oauth", "jwt", "login", "session", "token"),
    "cli": ("argparse", "click", "typer", "cli", "subcommand"),
}

# Language vocabulary for surfacing primary repo stack excerpts when language mismatch applies
_LANGUAGE_TOKENS: dict[str, str] = {
    "python": "Python",
    "typescript": "TypeScript",
    "javascript": "JavaScript",
    "golang": "Go",
    "go": "Go",
    "rust": "Rust",
    "java": "Java",
    "kotlin": "Kotlin",
    "ruby": "Ruby",
    "php": "PHP",
    "csharp": "C#",
    "cpp": "C++",
    "c++": "C++",
    "scala": "Scala",
    "swift": "Swift",
    "elixir": "Elixir",
}

_BUILD_TRIGGER_TOKENS: frozenset[str] = frozenset(
    {
        "build",
        "builds",
        "ci",
        "cd",
        "compile",
        "compiles",
        "compiled",
        "coverage",
        "failing",
        "fails",
        "latency",
        "lint",
        "pass",
        "passes",
        "passing",
        "performance",
        "pytest",
        "suite",
        "test",
        "tested",
        "tests",
        "throughput",
        "unittest",
        "vitest",
        "jest",
    }
)

_BUILD_EXPLICIT_SCORE_TOKENS: frozenset[str] = frozenset(
    {
        "build",
        "builds",
        "ci",
        "cd",
        "compile",
        "compiles",
        "compiled",
        "coverage",
        "failing",
        "fails",
        "lint",
        "pass",
        "passes",
        "passing",
        "pytest",
        "suite",
        "test",
        "tested",
        "tests",
        "unittest",
        "vitest",
        "jest",
    }
)

_COMMIT_TRIGGER_TOKENS: frozenset[str] = frozenset(
    {
        "commit",
        "commits",
        "git",
        "history",
        "migrated",
        "maintained",
        "refactored",
        "rebuilt",
    }
)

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
    }
)


# ---------------------------------------------------------------------------
# Public structured result models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimExcerptProvenance:
    """Trusted internal provenance linking an MT-03 excerpt ID to a validated anchor target."""

    excerpt_id: str
    repo_name: str
    source_type: Literal["code", "commit", "build", "repo_text"]
    anchor: CodeAnchor | CommitAnchor | BuildAnchor
    selection_reason: str
    score: float


@dataclass(frozen=True)
class AtomizedBulletClaim:
    """Result of atomising one resume bullet span into traceable claims."""

    claim_type: Literal["feature", "technology", "metric", "role", "outcome"]
    claim_quote: str
    resume_anchor_quote: str
    resume_anchor_valid: bool
    atomized_via: Literal["mt02", "fallback"]
    note: str | None = None


@dataclass(frozen=True)
class VerifiedClaimRecord:
    """Full audit record for one atomised and evaluated resume claim."""

    claim: ResumeClaim
    parent_bullet_text: str
    parent_bullet_quote: str
    atomized_via: Literal["mt02", "fallback"]
    mt03_label: Literal["supports", "contradicts", "not_found", "not_run", "error"]
    selected_excerpt_id: str | None
    evidence_items: tuple[EvidenceItem, ...]
    anchor_valid: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProjectVerificationResult:
    """Verification output for one extracted/matched project."""

    project: Project
    repo_name: str | None
    match_status: str
    claims: tuple[ResumeClaim, ...]
    claim_records: tuple[VerifiedClaimRecord, ...]
    evidence_items: tuple[EvidenceItem, ...]
    mt02_calls_made: int
    mt02_fallback_count: int
    mt03_calls_made: int
    mt03_fallback_count: int
    truncated: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimsVerificationResult:
    """Top-level result of T-3.2 verification across all candidate projects."""

    projects: tuple[ProjectVerificationResult, ...]
    claims_by_project: dict[str, tuple[ResumeClaim, ...]]
    ledger: EvidenceLedger
    total_mt02_calls: int
    total_mt03_calls: int
    errors: tuple[str, ...] = ()


@dataclass
class _CandidateExcerpt:
    """Internal paired excerpt payload and trusted provenance prior to deduplication."""

    excerpt: RankedExcerpt
    provenance: ClaimExcerptProvenance


# ---------------------------------------------------------------------------
# Internal sanitization and tokenization helpers
# ---------------------------------------------------------------------------


def _sanitize_untrusted_text(text: str) -> str:
    """Strip unsafe ASCII control characters while preserving whitespace layout."""
    cleaned = _CONTROL_CHAR_RE.sub("", text)
    return cleaned.strip()


def _tokenize_technical(text: str) -> tuple[str, ...]:
    """Extract deterministic lowercase tokens splitting camelCase and punctuation."""
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text)
    raw = _TOKEN_RE.findall(expanded.lower())
    seen: dict[str, None] = {}
    for tok in raw:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        seen.setdefault(tok, None)
    return tuple(seen.keys())


def _expanded_claim_tokens(tokens: Sequence[str]) -> set[str]:
    """Expand claim tokens with deterministic retrieval-only aliases."""
    expanded: set[str] = set(tokens)
    for tok in tokens:
        aliases = _RETRIEVAL_ALIASES.get(tok)
        if aliases:
            expanded.update(aliases)
    return expanded


def _split_lines_exact(blob: bytes) -> list[str]:
    """Split committed git blob into lines matching ``ValidationContext._compute_line_count``."""
    raw_lines = blob.split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()
    return [line.decode("utf-8", "replace") for line in raw_lines]


def _is_atom_grounded_in_bullet(atom_quote: str, bullet_quote: str) -> bool:
    """Verify MT-02 sub-claim quote does not introduce fabricated/injected tokens."""
    norm_atom = normalize(atom_quote)
    norm_bullet = normalize(bullet_quote)
    if not norm_atom or not norm_bullet:
        return False
    if norm_atom in norm_bullet:
        return True
    atom_tokens = set(_tokenize_technical(atom_quote))
    bullet_tokens = set(_tokenize_technical(bullet_quote))
    if not atom_tokens:
        return False
    return atom_tokens.issubset(bullet_tokens)


def _deterministic_claim_id(
    project_id: str,
    bullet_idx: int,
    claim_idx: int,
    claim_type: str,
    quote: str,
) -> str:
    """Build deterministic content-hashed claim identifier."""
    digest = content_hash_id(
        {
            "project_id": project_id,
            "bullet_idx": bullet_idx,
            "claim_idx": claim_idx,
            "claim_type": claim_type,
            "quote": normalize(quote),
        }
    )
    return f"clm_{digest}"


def _deterministic_evidence_id(
    claim_id: str,
    excerpt_id: str,
    polarity: str,
    anchors: Sequence[EvidenceAnchor],
) -> str:
    """Build deterministic content-hashed evidence identifier unique per claim & anchor set."""
    digest = content_hash_id(
        {
            "claim_id": claim_id,
            "excerpt_id": excerpt_id,
            "polarity": polarity,
            "anchors": [anchor.model_dump(mode="json") for anchor in anchors],
        }
    )
    return f"ev_{digest}"


# ---------------------------------------------------------------------------
# MT-02 Bullet Atomisation with Deterministic Fallback
# ---------------------------------------------------------------------------


def atomize_bullet_claims(
    bullet: ResumeBulletSpan,
    validation_context: ValidationContext,
    gateway: LLMGateway | None = None,
    *,
    allow_mt02_call: bool = True,
    timeout_seconds: float | None = None,
) -> tuple[tuple[AtomizedBulletClaim, ...], bool, bool, str | None]:
    """Atomise a single ``ResumeBulletSpan`` into grounded claims via MT-02 or fallback.

    Returns ``(claims, mt02_called, fallback_used, error_note)``.
    When ``MT-02`` is unavailable, fails, times out, returns empty output, or emits
    ungrounded/injected quotes not traceable to ``bullet``, falls back deterministically
    to a single ``"feature"`` claim for the bullet.
    """
    parent_quote = bullet.quote.strip()
    bullet_text = _sanitize_untrusted_text(bullet.text or bullet.quote)
    if not bullet_text and not parent_quote:
        return (), False, False, "empty_bullet"

    fallback_quote = parent_quote or bullet_text
    parent_validation = (
        validate_anchor(ResumeAnchor(quote=fallback_quote), validation_context, in_brief=True)
        if bullet.anchor_valid and fallback_quote
        else None
    )
    parent_valid = bool(parent_validation and parent_validation.valid)

    def _make_fallback(note: str | None) -> tuple[AtomizedBulletClaim, ...]:
        return (
            AtomizedBulletClaim(
                claim_type="feature",
                claim_quote=fallback_quote,
                resume_anchor_quote=fallback_quote,
                resume_anchor_valid=parent_valid,
                atomized_via="fallback",
                note=note,
            ),
        )

    if gateway is None or not allow_mt02_call:
        reason = "mt02_disabled" if gateway is None else "mt02_budget_exhausted"
        return _make_fallback(reason), False, True, None

    try:
        response = gateway.invoke(
            "MT-02",
            MT02Input(bullet_text=bullet_text),
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - safe deterministic degradation
        logger.warning("MT-02 invocation raised unexpectedly: %s", exc)
        return _make_fallback(f"mt02_exception:{type(exc).__name__}"), True, True, str(exc)

    output = response.output
    if response.fallback_used or not isinstance(output, MT02Output) or not output.claims:
        err = response.error_reason or "mt02_fallback"
        return _make_fallback(err), True, True, response.error_reason

    atoms: list[AtomizedBulletClaim] = []
    seen_keys: set[tuple[str, str]] = set()
    for raw_atom in output.claims:
        if not isinstance(raw_atom, AtomizedClaim):
            return _make_fallback("mt02_malformed_item"), True, True, "mt02_malformed_item"

        atom_quote = _sanitize_untrusted_text(raw_atom.quote)
        if not atom_quote:
            return _make_fallback("mt02_empty_claim"), True, True, "mt02_empty_claim"

        if not _is_atom_grounded_in_bullet(atom_quote, fallback_quote):
            return (
                _make_fallback("mt02_ungrounded_claim_rejected"),
                True,
                True,
                "mt02_ungrounded_claim_rejected",
            )

        dedup_key = (raw_atom.claim_type, normalize(atom_quote))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        # Prefer exact sub-quote ResumeAnchor when directly present in normalized resume;
        # otherwise anchor to the exact validated parent bullet span.
        sub_check = validate_anchor(ResumeAnchor(quote=atom_quote), validation_context, in_brief=True)
        if parent_valid and sub_check.valid:
            anchor_quote = atom_quote
            anchor_valid = True
        else:
            anchor_quote = fallback_quote
            anchor_valid = parent_valid

        atoms.append(
            AtomizedBulletClaim(
                claim_type=raw_atom.claim_type,
                claim_quote=atom_quote,
                resume_anchor_quote=anchor_quote,
                resume_anchor_valid=anchor_valid,
                atomized_via="mt02",
            )
        )

    if not atoms:
        return _make_fallback("mt02_empty_after_validation"), True, True, "mt02_empty_after_validation"

    return tuple(atoms), True, False, None


# ---------------------------------------------------------------------------
# Deterministic Repository Evidence Retrieval (Code, Decisions, Build, Commit)
# ---------------------------------------------------------------------------


def _format_code_excerpt(
    *,
    repo_name: str,
    rel_path: str,
    start_line: int,
    end_line: int,
    lines: Sequence[str],
    note: str,
) -> str:
    """Format committed main-branch lines safely as untrusted excerpt text."""
    header = (
        f"[UNTRUSTED REPOSITORY FILE] repo={repo_name} path={rel_path} "
        f"lines={start_line}-{end_line} reason={note}"
    )
    body_lines = [
        f"{idx}: {_sanitize_untrusted_text(lines[idx - 1])}"
        for idx in range(start_line, end_line + 1)
    ]
    joined = "\n".join([header, *body_lines])
    if len(joined) > DEFAULT_MAX_CHARS_PER_EXCERPT:
        joined = joined[: DEFAULT_MAX_CHARS_PER_EXCERPT - 3] + "..."
    return joined


def _claimed_missing_languages(
    claim_text: str,
    repo_languages: Mapping[str, int],
) -> tuple[str, ...]:
    """Identify explicit programming languages named in *claim_text* absent from repo."""
    if not repo_languages:
        return ()
    present_lower = {lang.lower() for lang in repo_languages if repo_languages[lang] > 0}
    raw_tokens = set(_TOKEN_RE.findall(claim_text.lower()))
    if "c++" in claim_text.lower():
        raw_tokens.add("c++")
    missing: list[str] = []
    for token, canonical in sorted(_LANGUAGE_TOKENS.items()):
        if token in raw_tokens and canonical.lower() not in present_lower:
            if canonical not in missing:
                missing.append(canonical)
    return tuple(missing)


def _find_matching_window(
    lines: Sequence[str],
    expanded_tokens: set[str],
    *,
    max_lines: int = DEFAULT_MAX_LINES_PER_EXCERPT,
) -> tuple[int, int, set[str]]:
    """Find best 1-based line window matching tokens inside file lines."""
    total = len(lines)
    if total == 0:
        return 1, 0, set()

    hit_lines: list[tuple[int, set[str]]] = []
    for idx, line in enumerate(lines, start=1):
        line_tokens = set(_tokenize_technical(line))
        overlap = line_tokens & expanded_tokens
        if overlap:
            hit_lines.append((idx, overlap))

    if not hit_lines:
        return 1, min(total, max_lines), set()

    best_center = hit_lines[0][0]
    best_overlap = len(hit_lines[0][1])
    for idx, overlap in hit_lines[1:]:
        if len(overlap) > best_overlap:
            best_overlap = len(overlap)
            best_center = idx

    half = max_lines // 2
    start = max(1, best_center - half)
    end = min(total, start + max_lines - 1)
    start = max(1, end - max_lines + 1)
    matched: set[str] = set()
    for idx, overlap in hit_lines:
        if start <= idx <= end:
            matched.update(overlap)
    return start, end, matched


def _score_text_overlap(text: str, claim_tokens: Sequence[str], expanded_tokens: set[str]) -> float:
    """Compute bounded deterministic lexical relevance score between claim and text."""
    if not claim_tokens or not text:
        return 0.0
    text_tokens = set(_tokenize_technical(text))
    if not text_tokens:
        return 0.0
    exact_hits = len(set(claim_tokens) & text_tokens)
    alias_hits = len(expanded_tokens & text_tokens)
    if alias_hits == 0:
        return 0.0
    return (2.0 * exact_hits + float(alias_hits)) / max(1.0, float(len(claim_tokens)))


def _add_candidate(
    candidates: list[_CandidateExcerpt],
    seen_anchor_keys: set[tuple[str, ...]],
    *,
    repo_name: str,
    source_type: Literal["code", "commit", "build", "repo_text"],
    anchor: CodeAnchor | CommitAnchor | BuildAnchor,
    content: str,
    selection_reason: str,
    score: float,
) -> None:
    """Append deduplicated candidate excerpt with deterministic content-hashed ID."""
    if isinstance(anchor, CodeAnchor):
        anchor_key = ("code", anchor.repo, anchor.path, str(anchor.start_line), str(anchor.end_line))
    elif isinstance(anchor, CommitAnchor):
        anchor_key = ("commit", anchor.repo, anchor.commit)
    else:
        anchor_key = ("build", anchor.repo, normalize(anchor.quote or ""))

    if anchor_key in seen_anchor_keys:
        return
    seen_anchor_keys.add(anchor_key)

    excerpt_id = f"ex_{content_hash_id({'repo': repo_name, 'anchor': anchor.model_dump(mode='json'), 'reason': selection_reason})}"
    provenance = ClaimExcerptProvenance(
        excerpt_id=excerpt_id,
        repo_name=repo_name,
        source_type=source_type,
        anchor=anchor,
        selection_reason=selection_reason,
        score=round(score, 6),
    )
    excerpt = RankedExcerpt(
        excerpt_id=excerpt_id,
        source_type=source_type,
        content=content,
    )
    candidates.append(_CandidateExcerpt(excerpt=excerpt, provenance=provenance))


def _is_prose_doc_path(rel_path: str) -> bool:
    """Return True for prose documentation files excluded from implementation verification."""
    lower = rel_path.lower()
    name = Path(lower).name
    if name in _MANIFEST_FILENAMES or (name.startswith("requirements") and lower.endswith(".txt")):
        return False
    return lower.endswith((".md", ".markdown", ".rst", ".txt", ".adoc"))


def retrieve_claim_excerpts(
    claim_text: str,
    claim_type: Literal["feature", "technology", "metric", "role", "outcome"],
    matched_record: MatchedProjectRecord,
    profile: ProjectProfile,
    validation_context: ValidationContext,
    *,
    repo_path: Path | None = None,
    build_result: BuildInspectionResult | None = None,
    blob_cache: dict[tuple[str, str], list[str] | None] | None = None,
    max_excerpts: int = DEFAULT_MAX_EXCERPTS_PER_CLAIM,
) -> tuple[list[RankedExcerpt], dict[str, ClaimExcerptProvenance]]:
    """Retrieve deterministic candidate repository excerpts and trusted anchor provenance.

    Returns ``(excerpts, provenance_by_excerpt_id)``. Excerpts are gathered strictly
    from the matched repository's profiled symbols, architectural decisions, committed
    ``main`` blobs, ``GitFacts``, and ``BuildFacts``/build logs. If no repository artifact
    matches the claim tokens (and no language-mismatch or build trigger applies), returns
    ``([], {})`` so absent features stay ``not_found`` / ``unclear``.
    """
    repo_name = profile.repo_name
    if not repo_name:
        return [], {}

    cap = max(1, min(max_excerpts, DEFAULT_MAX_EXCERPTS_BOUND))
    claim_tokens = _tokenize_technical(claim_text)
    expanded_tokens = _expanded_claim_tokens(claim_tokens)
    cache = blob_cache if blob_cache is not None else {}

    def _get_file_lines(rel_path: str) -> list[str] | None:
        key = (repo_name, rel_path)
        if key in cache:
            return cache[key]
        if repo_path is None or not repo_path.is_dir():
            cache[key] = None
            return None
        try:
            blob = read_main_blob(repo_path, rel_path, max_bytes=DEFAULT_MAX_FILE_BYTES_READ)
        except (BlobTooLargeError, GitBlobReadError):
            cache[key] = None
            return None
        if blob is None or b"\x00" in blob[:2048]:
            cache[key] = None
            return None
        lines = _split_lines_exact(blob)
        cache[key] = lines
        return lines

    candidates: list[_CandidateExcerpt] = []
    seen_anchor_keys: set[tuple[str, ...]] = set()

    # 1. Verified architectural decisions from T-2.4 ProjectProfile
    for dec in profile.decisions:
        if dec.code_anchor is None or dec.code_anchor.repo != repo_name:
            continue
        dec_text = f"{dec.decision_kind} {dec.identifier_desc} {dec.summary} {dec.code_anchor.path}"
        overlap = _score_text_overlap(dec_text, claim_tokens, expanded_tokens)
        if overlap <= 0.0:
            continue
        lines = _get_file_lines(dec.code_anchor.path)
        if lines and dec.code_anchor.end_line <= len(lines):
            content = _format_code_excerpt(
                repo_name=repo_name,
                rel_path=dec.code_anchor.path,
                start_line=dec.code_anchor.start_line,
                end_line=dec.code_anchor.end_line,
                lines=lines,
                note=f"decision:{dec.decision_kind}",
            )
        else:
            content = (
                f"[UNTRUSTED REPO DECISION] repo={repo_name} path={dec.code_anchor.path} "
                f"lines={dec.code_anchor.start_line}-{dec.code_anchor.end_line}\n"
                f"summary: {_sanitize_untrusted_text(dec.summary)}"
            )
        _add_candidate(
            candidates,
            seen_anchor_keys,
            repo_name=repo_name,
            source_type="code",
            anchor=dec.code_anchor,
            content=content,
            selection_reason=f"decision_overlap:{dec.decision_kind}",
            score=overlap + (0.4 if dec.verified else 0.1),
        )

    # 2. Code symbols from AST parsing (T-2.1)
    for sym in profile.symbols:
        if sym.repo_name != repo_name or sym.start_line < 1 or sym.end_line < sym.start_line:
            continue
        sym_text = f"{sym.name} {sym.kind} {sym.path}"
        overlap = _score_text_overlap(sym_text, claim_tokens, expanded_tokens)
        if overlap <= 0.0:
            continue
        lines = _get_file_lines(sym.path)
        end_line = min(sym.end_line, sym.start_line + DEFAULT_MAX_LINES_PER_EXCERPT - 1)
        if lines is not None:
            if sym.start_line > len(lines):
                continue
            end_line = min(end_line, len(lines))
            content = _format_code_excerpt(
                repo_name=repo_name,
                rel_path=sym.path,
                start_line=sym.start_line,
                end_line=end_line,
                lines=lines,
                note=f"symbol:{sym.name}",
            )
        else:
            content = (
                f"[UNTRUSTED REPO SYMBOL] repo={repo_name} path={sym.path} "
                f"lines={sym.start_line}-{end_line} kind={sym.kind} name={sym.name}"
            )
        _add_candidate(
            candidates,
            seen_anchor_keys,
            repo_name=repo_name,
            source_type="code",
            anchor=CodeAnchor(
                repo=repo_name,
                path=sym.path,
                start_line=sym.start_line,
                end_line=end_line,
            ),
            content=content,
            selection_reason=f"symbol_match:{sym.name}",
            score=overlap + min(0.5, max(0.0, sym.rank_score)),
        )

    # 3. Ranked files & committed main blobs (scans top-ranked files + path hits)
    ranked_paths: list[tuple[str, float]] = [
        (rf.path, rf.score) for rf in sorted(profile.ranked_files, key=lambda r: (r.rank, r.path))
    ]
    known_paths = {p for p, _ in ranked_paths}
    for rel_path in sorted(profile.repository.git.path_commits.keys()):
        if rel_path not in known_paths:
            ranked_paths.append((rel_path, 0.0))
            known_paths.add(rel_path)

    for rel_path, file_rank_score in ranked_paths[:40]:
        if _is_prose_doc_path(rel_path):
            continue
        path_overlap = _score_text_overlap(rel_path, claim_tokens, expanded_tokens)
        lines = _get_file_lines(rel_path)
        if lines is None or not lines:
            continue
        start_line, end_line, matched_line_tokens = _find_matching_window(lines, expanded_tokens)
        content_overlap = len(matched_line_tokens) / max(1.0, float(len(claim_tokens)))
        total_overlap = path_overlap + content_overlap
        if total_overlap <= 0.0:
            continue
        is_manifest = Path(rel_path).name.lower() in _MANIFEST_FILENAMES
        # Give manifest files (pyproject.toml, package.json, Dockerfile) slight boost for tech claims
        manifest_boost = 0.25 if (is_manifest and claim_type == "technology") else 0.0
        content = _format_code_excerpt(
            repo_name=repo_name,
            rel_path=rel_path,
            start_line=start_line,
            end_line=end_line,
            lines=lines,
            note=f"lexical_file_match:{rel_path}",
        )
        _add_candidate(
            candidates,
            seen_anchor_keys,
            repo_name=repo_name,
            source_type="code",
            anchor=CodeAnchor(
                repo=repo_name,
                path=rel_path,
                start_line=start_line,
                end_line=end_line,
            ),
            content=content,
            selection_reason=f"file_lexical:{rel_path}",
            score=total_overlap + manifest_boost + min(0.3, file_rank_score),
        )

    # 4. Language mismatch diagnostic retrieval (D-020): surface repo's actual language & files
    # when the claim names a language absent from Repository.languages.
    missing_langs = _claimed_missing_languages(claim_text, profile.repository.languages)
    if missing_langs or (matched_record.language_mismatch and claim_type == "technology"):
        lang_summary = ", ".join(
            f"{lang} ({cnt} files)"
            for lang, cnt in sorted(profile.repository.languages.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        for rel_path, file_rank_score in ranked_paths[:6]:
            if _is_prose_doc_path(rel_path):
                continue
            lines = _get_file_lines(rel_path)
            if lines is None or not lines:
                continue
            end_line = min(len(lines), 25)
            excerpt_body = _format_code_excerpt(
                repo_name=repo_name,
                rel_path=rel_path,
                start_line=1,
                end_line=end_line,
                lines=lines,
                note=f"actual_repo_languages=[{lang_summary}];claimed_missing={list(missing_langs)}",
            )
            _add_candidate(
                candidates,
                seen_anchor_keys,
                repo_name=repo_name,
                source_type="code",
                anchor=CodeAnchor(repo=repo_name, path=rel_path, start_line=1, end_line=end_line),
                content=excerpt_body,
                selection_reason="language_mismatch_stack_evidence",
                score=0.85 + min(0.2, file_rank_score),
            )
            break

    # 5. Build and test-execution evidence (BuildFacts + ValidationContext build logs)
    claim_tok_set = set(_TOKEN_RE.findall(claim_text.lower()))
    explicit_build_hit = bool(claim_tok_set & _BUILD_EXPLICIT_SCORE_TOKENS)
    build_triggered = bool(claim_tok_set & _BUILD_TRIGGER_TOKENS) or claim_type == "metric"
    if build_triggered:
        build_facts = profile.repository.build
        norm_build_sources = validation_context.normalized_build_texts(repo_name)
        quote_for_anchor: str | None = None
        if build_result and build_result.traceback_lines:
            for tb_line in build_result.traceback_lines:
                norm_tb = normalize(tb_line)
                if norm_tb and any(norm_tb in src for src in norm_build_sources):
                    quote_for_anchor = norm_tb
                    break
        if quote_for_anchor is None and norm_build_sources:
            # Pick first concise non-empty normalized build line/excerpt available
            first_src = norm_build_sources[0]
            snippet = first_src[:180].strip()
            if snippet:
                quote_for_anchor = snippet

        build_summary_parts = [
            f"[UNTRUSTED BUILD LOG] repo={repo_name} status={build_facts.status}",
            f"build_exit_code={build_facts.build_exit_code} run_exit_code={build_facts.run_exit_code}",
        ]
        if quote_for_anchor:
            build_summary_parts.append(f"excerpt: {_sanitize_untrusted_text(quote_for_anchor)}")
        build_anchor = BuildAnchor(repo=repo_name, quote=quote_for_anchor)
        build_score = (
            0.9
            if (explicit_build_hit and build_facts.status in ("success", "failure"))
            else 0.4
        )
        _add_candidate(
            candidates,
            seen_anchor_keys,
            repo_name=repo_name,
            source_type="build",
            anchor=build_anchor,
            content="\n".join(build_summary_parts),
            selection_reason=f"build_status:{build_facts.status}",
            score=build_score,
        )

    # 6. Commit history anchors ONLY when commit/history/role keywords appear (never sufficient alone)
    commit_triggered = bool(claim_tok_set & _COMMIT_TRIGGER_TOKENS) or claim_type == "role"
    if profile.repository.git.available and commit_triggered:
        path_commits = profile.repository.git.path_commits
        matched_paths = [
            cand.provenance.anchor.path
            for cand in candidates
            if isinstance(cand.provenance.anchor, CodeAnchor)
        ]
        if not matched_paths and commit_triggered:
            matched_paths = [p for p, _ in ranked_paths[:3]]
        for rel_path in matched_paths[:3]:
            commits = path_commits.get(rel_path) or ()
            if not commits:
                continue
            sha = commits[0]
            if validation_context.commit_problem(repo_name, sha) is not None:
                continue
            commit_content = (
                f"[UNTRUSTED COMMIT REFERENCE] repo={repo_name} path={rel_path} "
                f"commit={sha} path_commit_count={len(commits)} "
                f"repo_commit_count={profile.repository.git.commit_count}"
            )
            _add_candidate(
                candidates,
                seen_anchor_keys,
                repo_name=repo_name,
                source_type="commit",
                anchor=CommitAnchor(repo=repo_name, commit=sha),
                content=commit_content,
                selection_reason=f"path_commit:{rel_path}",
                score=0.55 if commit_triggered else 0.35,
            )
            if not commit_triggered:
                break

    # Deterministic descending sort by score, then stable provenance ties
    candidates.sort(
        key=lambda c: (
            -c.provenance.score,
            0 if c.provenance.source_type == "code" else 1,
            c.provenance.excerpt_id,
        )
    )
    selected = candidates[:cap]
    excerpts = [c.excerpt for c in selected]
    provenance_map = {c.provenance.excerpt_id: c.provenance for c in selected}
    return excerpts, provenance_map


# ---------------------------------------------------------------------------
# Claim Evidence Evaluation (MT-03) and Ledger Insertion
# ---------------------------------------------------------------------------


def _map_evidence_metadata(
    provenance: ClaimExcerptProvenance,
) -> tuple[
    Literal["code", "commit", "build", "answer", "resume", "job_description"],
    Literal["strong", "moderate", "weak"],
    str,
]:
    """Map excerpt provenance to documented ``docs/08`` §4 strength & source_type."""
    if provenance.source_type == "build":
        return "build", "moderate", STRENGTH_RULE_BUILD
    if provenance.source_type == "commit":
        return "commit", "weak", STRENGTH_RULE_COMMIT
    # Both "code" and "repo_text" originate from committed repo files anchored with CodeAnchor
    return "code", "moderate", STRENGTH_RULE_CODE


def _verify_single_claim(
    *,
    claim_id: str,
    project_id: str,
    atom: AtomizedBulletClaim,
    parent_bullet_text: str,
    parent_bullet_quote: str,
    matched_record: MatchedProjectRecord,
    profile: ProjectProfile | None,
    validation_context: ValidationContext,
    ledger: EvidenceLedger,
    gateway: LLMGateway | None,
    repo_path: Path | None,
    build_result: BuildInspectionResult | None,
    blob_cache: dict[tuple[str, str], list[str] | None],
    allow_mt03_call: bool,
    timeout_seconds: float | None,
    max_excerpts_per_claim: int,
) -> tuple[VerifiedClaimRecord, bool, bool, str | None]:
    """Verify one atomised claim against its matched repository and record ledger evidence.

    Returns ``(VerifiedClaimRecord, mt03_called, mt03_fallback, error_note)``.
    """
    notes: list[str] = []
    if matched_record.language_mismatch:
        notes.append("language_mismatch_diagnostic")
    if matched_record.extracted.truncated_provenance:
        notes.append("truncated_resume_provenance")

    def _unclear(
        reason_code: str,
        *,
        mt03_label: Literal["supports", "contradicts", "not_found", "not_run", "error"] = "not_run",
        selected_excerpt_id: str | None = None,
    ) -> VerifiedClaimRecord:
        claim = ResumeClaim(
            claim_id=claim_id,
            project_id=project_id,
            quote=atom.claim_quote,
            claim_type=atom.claim_type,
            state="unclear",
            evidence_ids=[],
            reason_code=reason_code,
        )
        return VerifiedClaimRecord(
            claim=claim,
            parent_bullet_text=parent_bullet_text,
            parent_bullet_quote=parent_bullet_quote,
            atomized_via=atom.atomized_via,
            mt03_label=mt03_label,
            selected_excerpt_id=selected_excerpt_id,
            evidence_items=(),
            anchor_valid=atom.resume_anchor_valid,
            notes=tuple(notes + ([atom.note] if atom.note else [])),
        )

    project = matched_record.project
    repo_name = project.repo_name

    # Unmatched or ambiguous projects stay unverifiable ("unclear") per docs/05 §3.4
    if project.match_status != "matched" or not repo_name:
        reason = "project_ambiguous" if project.match_status == "ambiguous" else "project_unmatched"
        return _unclear(reason), False, False, None

    if not atom.resume_anchor_valid:
        return _unclear("invalid_resume_provenance"), False, False, None

    if profile is None or not validation_context.has_repo(repo_name):
        return _unclear("repository_unavailable_for_validation"), False, False, None

    excerpts, provenance_by_id = retrieve_claim_excerpts(
        atom.claim_quote,
        atom.claim_type,
        matched_record,
        profile,
        validation_context,
        repo_path=repo_path,
        build_result=build_result,
        blob_cache=blob_cache,
        max_excerpts=max_excerpts_per_claim,
    )

    if not excerpts:
        return _unclear("no_relevant_repo_excerpts", mt03_label="not_found"), False, False, None

    if gateway is None or not allow_mt03_call:
        reason = "mt03_unavailable" if gateway is None else "mt03_budget_exhausted"
        return _unclear(reason, mt03_label="not_run"), False, True, None

    mt03_spec = get_task("MT-03")
    packed_excerpts: list[RankedExcerpt] = []
    for ex in excerpts:
        candidate = [*packed_excerpts, ex]
        if prompt_fits_context_budget(
            gateway,
            mt03_spec,
            MT03Input(claim_text=atom.claim_quote, excerpts=candidate),
        ):
            packed_excerpts.append(ex)
    if not packed_excerpts:
        return _unclear("mt03_context_budget_exceeded", mt03_label="not_found"), False, False, None

    try:
        response = gateway.invoke(
            "MT-03",
            MT03Input(claim_text=atom.claim_quote, excerpts=packed_excerpts),
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - safe degradation to unclear
        logger.warning("MT-03 invocation raised unexpectedly: %s", exc)
        return _unclear("mt03_exception", mt03_label="error"), True, True, str(exc)

    output = response.output
    if response.fallback_used or not isinstance(output, MT03Output):
        return (
            _unclear(response.error_reason or "mt03_fallback", mt03_label="not_found"),
            True,
            True,
            response.error_reason,
        )

    # D-004: absence ("not_found") MUST stay unclear (unverifiable), NEVER contradicted
    if output.label == "not_found":
        return (
            _unclear("mt03_not_found", mt03_label="not_found"),
            True,
            False,
            None,
        )

    # Verify selected excerpt_id strictly against trusted in-memory batch provenance
    if not output.excerpt_id or output.excerpt_id not in provenance_by_id:
        notes.append("mt03_unknown_or_missing_excerpt_id")
        return (
            _unclear(
                "mt03_invalid_excerpt_id",
                mt03_label="error",
                selected_excerpt_id=output.excerpt_id,
            ),
            True,
            True,
            "mt03_invalid_excerpt_id",
        )

    provenance = provenance_by_id[output.excerpt_id]
    # docs/08 §4 & D-008: commit metadata alone cannot establish implementation or authorship
    if provenance.source_type == "commit":
        notes.append("commit_only_insufficient_for_verification")
        return (
            _unclear(
                "commit_only_insufficient",
                mt03_label=output.label,
                selected_excerpt_id=provenance.excerpt_id,
            ),
            True,
            False,
            None,
        )

    resume_anchor = ResumeAnchor(quote=atom.resume_anchor_quote)
    anchors: list[EvidenceAnchor] = [provenance.anchor, resume_anchor]
    source_type, strength, rule_id = _map_evidence_metadata(provenance)
    polarity: Literal["supports", "contradicts"] = output.label

    evidence_id = _deterministic_evidence_id(
        claim_id=claim_id,
        excerpt_id=provenance.excerpt_id,
        polarity=polarity,
        anchors=anchors,
    )
    evidence_item = EvidenceItem(
        evidence_id=evidence_id,
        source_type=source_type,
        polarity=polarity,
        strength=strength,
        strength_rule_id=rule_id,
        target=(project_id, claim_id),
        area=DEFAULT_CLAIM_AREA,
        level=DEFAULT_CLAIM_LEVEL,
        anchors=anchors,
        produced_by=PRODUCER_ID,
        turn_index=None,
    )

    accepted = ledger.append(evidence_item, validation_context, in_brief=True)
    if not accepted:
        notes.append("ledger_rejected_anchor")
        return (
            _unclear(
                "anchor_validation_failed",
                mt03_label=output.label,
                selected_excerpt_id=provenance.excerpt_id,
            ),
            True,
            False,
            "anchor_validation_failed",
        )

    final_state: ClaimState = "verified" if polarity == "supports" else "contradicted"
    reason_code = (
        f"verified_via_{provenance.source_type}"
        if final_state == "verified"
        else f"contradicted_via_{provenance.source_type}"
    )
    claim = ResumeClaim(
        claim_id=claim_id,
        project_id=project_id,
        quote=atom.claim_quote,
        claim_type=atom.claim_type,
        state=final_state,
        evidence_ids=[evidence_id],
        reason_code=reason_code,
    )
    record = VerifiedClaimRecord(
        claim=claim,
        parent_bullet_text=parent_bullet_text,
        parent_bullet_quote=parent_bullet_quote,
        atomized_via=atom.atomized_via,
        mt03_label=output.label,
        selected_excerpt_id=provenance.excerpt_id,
        evidence_items=(evidence_item,),
        anchor_valid=True,
        notes=tuple(notes + ([atom.note] if atom.note else [])),
    )
    return record, True, False, None


# ---------------------------------------------------------------------------
# Conflicting / Duplicate Evidence Helper
# ---------------------------------------------------------------------------


def resolve_claim_evidence_state(
    claim: ResumeClaim,
    ledger_items: Sequence[EvidenceItem],
) -> ClaimState:
    """Resolve safe ``ClaimState`` from validated evidence items without inventing support.

    Used when auditing or merging validated ``EvidenceItem`` records for one claim:
    requires at least one validated implementation or build anchor (``CodeAnchor`` or
    ``BuildAnchor``; ``CommitAnchor`` alone never establishes implementation or
    ownership), keeps missing evidence ``"unclear"`` (D-004), and resolves conflicting
    polarities (both ``supports`` and ``contradicts``) conservatively to ``"unclear"``.
    """
    relevant = [
        item for item in ledger_items if item.evidence_id in claim.evidence_ids
    ]
    if not relevant:
        return "unclear"

    has_impl_or_build_anchor = any(
        isinstance(anchor, (CodeAnchor, BuildAnchor))
        for item in relevant
        for anchor in item.anchors
    )
    if not has_impl_or_build_anchor:
        return "unclear"

    polarities = {item.polarity for item in relevant if item.polarity in ("supports", "contradicts")}
    if polarities == {"supports"}:
        return "verified"
    if polarities == {"contradicts"}:
        return "contradicted"
    return "unclear"


# ---------------------------------------------------------------------------
# Public Orchestration Entry Points
# ---------------------------------------------------------------------------


def verify_project_claims(
    matched_record: MatchedProjectRecord,
    profiles_by_repo: Mapping[str, ProjectProfile],
    validation_context: ValidationContext,
    gateway: LLMGateway | None = None,
    *,
    ledger: EvidenceLedger | None = None,
    repo_paths: Mapping[str, str | Path] | None = None,
    build_results: Mapping[str, BuildInspectionResult] | None = None,
    max_mt02_calls: int = DEFAULT_MAX_MT02_CALLS_PER_PROJECT,
    max_mt03_calls: int = DEFAULT_MAX_MT03_CALLS_PER_PROJECT,
    max_excerpts_per_claim: int = DEFAULT_MAX_EXCERPTS_PER_CLAIM,
    timeout_seconds: float | None = None,
    deadline_monotonic: float | None = None,
) -> ProjectVerificationResult:
    """Atomise bullets and verify claims for a single matched/unmatched project."""
    active_ledger = ledger if ledger is not None else EvidenceLedger()
    extracted: ExtractedProjectRecord = matched_record.extracted
    project = matched_record.project
    repo_name = project.repo_name
    profile = profiles_by_repo.get(repo_name) if repo_name else None
    repo_path = (
        Path(repo_paths[repo_name])
        if repo_paths and repo_name and repo_name in repo_paths
        else None
    )
    build_result = (
        build_results.get(repo_name)
        if build_results and repo_name
        else None
    )

    blob_cache: dict[tuple[str, str], list[str] | None] = {}
    claim_records: list[VerifiedClaimRecord] = []
    project_evidence: list[EvidenceItem] = []
    errors: list[str] = []

    mt02_calls = 0
    mt02_fallbacks = 0
    mt03_calls = 0
    mt03_fallbacks = 0
    truncated = False

    for bullet_idx, bullet in enumerate(extracted.bullets):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            truncated = True
            allow_mt02 = False
        else:
            allow_mt02 = mt02_calls < max_mt02_calls

        atoms, mt02_ran, mt02_fb, mt02_err = atomize_bullet_claims(
            bullet,
            validation_context,
            gateway=gateway,
            allow_mt02_call=allow_mt02,
            timeout_seconds=timeout_seconds,
        )
        if mt02_ran:
            mt02_calls += 1
        if mt02_fb:
            mt02_fallbacks += 1
        if mt02_err:
            errors.append(f"bullet[{bullet_idx}]:{mt02_err}")

        for claim_idx, atom in enumerate(atoms):
            claim_id = _deterministic_claim_id(
                project.project_id,
                bullet_idx,
                claim_idx,
                atom.claim_type,
                atom.claim_quote,
            )
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                truncated = True
                allow_mt03 = False
            else:
                allow_mt03 = mt03_calls < max_mt03_calls

            record, mt03_ran, mt03_fb, mt03_err = _verify_single_claim(
                claim_id=claim_id,
                project_id=project.project_id,
                atom=atom,
                parent_bullet_text=bullet.text,
                parent_bullet_quote=bullet.quote,
                matched_record=matched_record,
                profile=profile,
                validation_context=validation_context,
                ledger=active_ledger,
                gateway=gateway,
                repo_path=repo_path,
                build_result=build_result,
                blob_cache=blob_cache,
                allow_mt03_call=allow_mt03,
                timeout_seconds=timeout_seconds,
                max_excerpts_per_claim=max_excerpts_per_claim,
            )
            if mt03_ran:
                mt03_calls += 1
            if mt03_fb:
                mt03_fallbacks += 1
            if mt03_err:
                errors.append(f"{claim_id}:{mt03_err}")

            # Ensure final claim state stays consistent with ledger-accepted evidence
            reconciled_state = resolve_claim_evidence_state(record.claim, active_ledger.items())
            if reconciled_state != record.claim.state:
                updated_claim = record.claim.model_copy(update={"state": reconciled_state})
                record = VerifiedClaimRecord(
                    claim=updated_claim,
                    parent_bullet_text=record.parent_bullet_text,
                    parent_bullet_quote=record.parent_bullet_quote,
                    atomized_via=record.atomized_via,
                    mt03_label=record.mt03_label,
                    selected_excerpt_id=record.selected_excerpt_id,
                    evidence_items=record.evidence_items,
                    anchor_valid=record.anchor_valid,
                    notes=record.notes,
                )

            claim_records.append(record)
            project_evidence.extend(record.evidence_items)

    return ProjectVerificationResult(
        project=project,
        repo_name=repo_name,
        match_status=project.match_status,
        claims=tuple(r.claim for r in claim_records),
        claim_records=tuple(claim_records),
        evidence_items=tuple(project_evidence),
        mt02_calls_made=mt02_calls,
        mt02_fallback_count=mt02_fallbacks,
        mt03_calls_made=mt03_calls,
        mt03_fallback_count=mt03_fallbacks,
        truncated=truncated or extracted.truncated_provenance,
        errors=tuple(errors),
    )


def verify_all_projects_claims(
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
) -> ClaimsVerificationResult:
    """Run T-3.2 atomisation and verification across all matched/unmatched projects."""
    records = (
        matched_projects.projects
        if isinstance(matched_projects, ProjectMatchResult)
        else tuple(matched_projects)
    )
    profiles_by_repo: dict[str, ProjectProfile] = (
        dict(profiles)
        if isinstance(profiles, Mapping)
        else {profile.repo_name: profile for profile in profiles}
    )
    if build_results is None:
        build_by_repo: dict[str, BuildInspectionResult] = {}
    elif isinstance(build_results, Mapping):
        build_by_repo = dict(build_results)
    else:
        build_by_repo = {res.repo: res for res in build_results}

    active_ledger = ledger if ledger is not None else EvidenceLedger()
    results: list[ProjectVerificationResult] = []
    claims_by_project: dict[str, tuple[ResumeClaim, ...]] = {}
    errors: list[str] = []
    total_mt02 = 0
    total_mt03 = 0

    for matched_record in records:
        res = verify_project_claims(
            matched_record,
            profiles_by_repo,
            validation_context,
            gateway=gateway,
            ledger=active_ledger,
            repo_paths=repo_paths,
            build_results=build_by_repo,
            max_mt02_calls=max_mt02_calls_per_project,
            max_mt03_calls=max_mt03_calls_per_project,
            max_excerpts_per_claim=max_excerpts_per_claim,
            timeout_seconds=timeout_seconds,
            deadline_monotonic=deadline_monotonic,
        )
        results.append(res)
        claims_by_project[res.project.project_id] = res.claims
        total_mt02 += res.mt02_calls_made
        total_mt03 += res.mt03_calls_made
        errors.extend(f"{res.project.project_id}:{err}" for err in res.errors)

    return ClaimsVerificationResult(
        projects=tuple(results),
        claims_by_project=claims_by_project,
        ledger=active_ledger,
        total_mt02_calls=total_mt02,
        total_mt03_calls=total_mt03,
        errors=tuple(errors),
    )


__all__ = [
    "AtomizedBulletClaim",
    "ClaimExcerptProvenance",
    "ClaimsVerificationResult",
    "DEFAULT_MAX_EXCERPTS_PER_CLAIM",
    "DEFAULT_MAX_LINES_PER_EXCERPT",
    "DEFAULT_MAX_MT02_CALLS_PER_PROJECT",
    "DEFAULT_MAX_MT03_CALLS_PER_PROJECT",
    "PRODUCER_ID",
    "ProjectVerificationResult",
    "VerifiedClaimRecord",
    "atomize_bullet_claims",
    "resolve_claim_evidence_state",
    "retrieve_claim_excerpts",
    "verify_all_projects_claims",
    "verify_project_claims",
]
