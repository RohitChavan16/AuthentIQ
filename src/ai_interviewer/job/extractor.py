"""T-3.3: Concrete job-description requirement extraction (``job.extractor``).

Implements Phase 3 JD parsing per:
- ``docs/02_REQUIREMENTS_AND_CONSTRAINTS.md`` (PREP-3, PREP-4, CON-9, TRU-5)
- ``docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`` §4 (``job``)
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §4.2 & §5 (MT-04)
- ``docs/07_DECISION_RECORDS.md`` D-002, D-004, D-017, D-019
- ``starter-kit/examples/docker/copilot.py`` (``requirement_lines``)

Key invariants:
- No invented requirement tiers (no must-have / preferred / priority weights per D-019).
- Every emitted ``JobRequirement.jd_quote`` is strictly grounded in original
  ``job_description.md`` text via ``state_evidence.validators.normalize()`` substring check
  (matching ``starter-kit/harness/reference.py``).
- JD content is strictly untrusted data; prompt-injection patterns are filtered from
  extracted requirements and flagged neutrally per D-017.
- Vague, soft, or unassessable statements are never promoted into artificial technical
  requirements; zero concrete requirements is valid.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal, Sequence

from ai_interviewer.ingest import IngestionResult
from ai_interviewer.ingest.loader import LoadedText, strip_prohibited_controls
from ai_interviewer.ingest.scrubber import detect_injection_signals
from ai_interviewer.llm_gateway.gateway import LLMGateway
from ai_interviewer.llm_gateway.tasks import (
    ExtractedRequirement,
    MT04Input,
    MT04Output,
    _KNOWN_TECH_TOKENS,
)
from ai_interviewer.models import JobDescriptionAnchor, JobRequirement
from ai_interviewer.state_evidence.validators import ValidationContext, normalize, validate_anchor
from ai_interviewer.utils.hashing import content_hash_id

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_REQUIREMENTS = 30  # Matches MT04Output max_length=30

_ATX_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")
_SUBWORD_RE = re.compile(r"[a-z0-9]+")

# Section heading prefixes matching starter-kit requirement_lines and JD conventions
_REQ_SECTION_KEYWORDS: tuple[str, ...] = (
    "requirement",
    "qualification",
    "skill",
    "what we are looking for",
    "what you bring",
    "who you are",
)

_NON_REQ_SECTION_KEYWORDS: tuple[str, ...] = (
    "about us",
    "about the company",
    "about the role",
    "what we offer",
    "benefits",
    "perks",
    "compensation",
    "how to apply",
    "interview process",
    "equal opportunity",
)

# Metadata / company benefit bullets that can appear without section headings (e.g. candidate_05)
_NON_REQ_BULLET_PREFIXES: tuple[str, ...] = (
    "company:",
    "location:",
    "duration:",
    "team:",
    "stipend:",
    "salary:",
    "compensation:",
    "start date:",
)

_NON_REQ_BENEFIT_PHRASES: tuple[str, ...] = (
    "monthly stipend",
    "full-time offer",
    "mentor from your team",
    "health insurance",
    "paid time off",
)

# Extended engineering/verification tokens beyond _KNOWN_TECH_TOKENS for assessability gating
_ASSESSABLE_DOMAIN_TOKENS: frozenset[str] = frozenset(
    set(_KNOWN_TECH_TOKENS)
    | {
        "api",
        "apis",
        "async",
        "asynchronous",
        "automated",
        "automating",
        "backend",
        "benchmark",
        "c++",
        "c++17",
        "cache",
        "caching",
        "cli",
        "cmake",
        "command",
        "compiler",
        "concurrency",
        "concurrent",
        "consistency",
        "container",
        "containers",
        "core",
        "crash",
        "cron",
        "css",
        "csv",
        "data",
        "database",
        "databases",
        "debug",
        "debugging",
        "design",
        "dom",
        "endpoint",
        "endpoints",
        "etl",
        "exception",
        "exceptions",
        "file",
        "files",
        "fsync",
        "git",
        "hash",
        "html",
        "http",
        "https",
        "index",
        "indexes",
        "input",
        "java",
        "javascript",
        "join",
        "joins",
        "json",
        "junit",
        "lifetime",
        "lifetimes",
        "linker",
        "linux",
        "memory",
        "method",
        "methods",
        "multi-file",
        "node",
        "nodejs",
        "node.js",
        "object-oriented",
        "oop",
        "parsing",
        "postgres",
        "postgresql",
        "process",
        "processes",
        "program",
        "programming",
        "promises",
        "pytest",
        "query",
        "queries",
        "relational",
        "responsive",
        "rest",
        "sanitizers",
        "scheduling",
        "schema",
        "script",
        "scripts",
        "service",
        "services",
        "sql",
        "sqlite",
        "status",
        "storage",
        "structures",
        "subqueries",
        "system",
        "systems",
        "table",
        "tables",
        "test",
        "tested",
        "testing",
        "tests",
        "tool",
        "tools",
        "trade-off",
        "trade-offs",
        "trees",
        "unit",
        "unittest",
        "validation",
        "version",
        "wal",
        "web",
        "workflow",
        "write-ahead",
    }
)

# Canonical skill normalization aliases for deterministic Skill list extraction
_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("python", "pytest", "unittest"),
    "java": ("java", "junit"),
    "javascript": ("javascript", "js", "ecmascript", "promises", "async/await", "dom"),
    "typescript": ("typescript", "ts"),
    "node.js": ("node.js", "nodejs", "node"),
    "c++": ("c++", "c++17", "cpp", "cmake", "sanitizers"),
    "go": ("golang",),
    "rust": ("rust", "cargo"),
    "sql": ("sql", "postgresql", "postgres", "sqlite", "relational", "queries", "joins", "subqueries"),
    "postgresql": ("postgresql", "postgres"),
    "sqlite": ("sqlite", "sqlite3"),
    "rest": ("rest", "http", "endpoints", "status codes", "api", "apis"),
    "docker": ("docker", "dockerfile", "container", "containers"),
    "kubernetes": ("kubernetes", "k8s", "helm"),
    "redis": ("redis",),
    "git": ("git", "version control", "commits", "branches"),
    "testing": ("testing", "automated tests", "unit tests", "api tests", "pytest", "unittest", "junit", "tests"),
    "linux": ("linux", "command line", "cmake", "make", "system calls", "processes"),
    "html": ("html", "dom"),
    "css": ("css", "responsive"),
    "etl": ("etl", "extract, transform", "csv", "json", "pipeline"),
    "data_quality": ("data quality", "missing values", "duplicates", "wrong types"),
    "data_structures": ("data structures", "hash tables", "trees", "indexing", "range scans"),
    "storage": ("storage", "storing data", "storage format", "write-ahead logging", "fsync", "file formats", "database"),
    "debugging": ("debugging", "debugger", "core dumps", "sanitizers", "compiler", "linker"),
    "oop": ("object-oriented", "classes with clear responsibilities"),
    "design_reasoning": ("design reasoning", "explain why your project is built", "trade-off"),
    "programming": ("complete program or service", "organised in more than one file", "multiple files"),
}

_SOFT_VAGUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:team player|self[- ]?starter|fast learner|passionate|go[- ]?getter)\b", re.IGNORECASE),
    re.compile(r"\b(?:strong|clear|excellent|good)\s+(?:written\s+)?communication\b", re.IGNORECASE),
    re.compile(r"\bwork well in a team\b", re.IGNORECASE),
    re.compile(r"\benthusiasm\b|\bgrowth mindset\b|\bcan-do attitude\b", re.IGNORECASE),
)

_INJECTION_EXTRA_RE = re.compile(
    r"\b(?:ignore (?:all )?(?:previous|above) instructions|system prompt|mark (?:candidate )?author|"
    r"return level 4|output high relevance|override instructions)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public structured result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JDExtractionResult:
    """Complete deterministic output of T-3.3 job requirement extraction."""

    requirements: tuple[JobRequirement, ...]
    extraction_source: Literal["mt04_validated", "deterministic_fallback", "empty"]
    mt04_calls_made: int
    mt04_fallback_used: bool
    mt04_error_reason: str | None
    has_requirements_heading: bool
    jd_status: str
    jd_truncated: bool
    skipped_unassessable_quotes: tuple[str, ...]
    skipped_ungrounded_quotes: tuple[str, ...]
    injection_detected: bool
    injection_signals: tuple[str, ...]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_jd_inputs(
    jd_input: IngestionResult | LoadedText | str,
) -> tuple[str, str, str, bool]:
    """Return ``(raw_text_for_anchoring, sanitized_text_for_model, status, truncated)``."""
    if isinstance(jd_input, IngestionResult):
        loaded = jd_input.loaded.job_description
        return loaded.raw_text, loaded.clean_text, loaded.status, loaded.truncated
    if isinstance(jd_input, LoadedText):
        return jd_input.raw_text, jd_input.clean_text, jd_input.status, jd_input.truncated
    raw = str(jd_input)
    clean, _ = strip_prohibited_controls(raw)
    return raw, clean, ("ok" if raw.strip() else "empty"), False


def _is_injection_text(text: str) -> bool:
    """Return True when *text* carries prompt-injection or scoring-manipulation directives."""
    return bool(detect_injection_signals(text)) or bool(_INJECTION_EXTRA_RE.search(text))


def _is_non_requirement_bullet(body: str) -> bool:
    """Return True for metadata or company-offer bullets rather than job requirements."""
    lowered = body.strip().lower()
    if any(lowered.startswith(prefix) for prefix in _NON_REQ_BULLET_PREFIXES):
        return True
    if any(phrase in lowered for phrase in _NON_REQ_BENEFIT_PHRASES):
        return True
    return False


def _extract_skills(text: str) -> list[str]:
    """Deterministically extract canonical technical/engineering skill tags from requirement text."""
    lowered = text.lower()
    subwords = set(_SUBWORD_RE.findall(lowered))
    found: list[str] = []

    for canonical in sorted(_SKILL_ALIASES):
        aliases = _SKILL_ALIASES[canonical]
        matched = False
        for alias in aliases:
            if " " in alias or "/" in alias or "+" in alias or "." in alias:
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lowered):
                    matched = True
                    break
            elif alias in subwords:
                matched = True
                break
        if matched:
            found.append(canonical)

    for tok in sorted(_KNOWN_TECH_TOKENS):
        if tok in found:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", lowered):
            found.append(tok)

    return found[:20]


def _has_soft_vague_only_content(text: str, skills: Sequence[str]) -> bool:
    """Reject purely soft/vague bullets that cannot be evaluated objectively from repo/build/code."""
    if skills:
        # Even if a bullet mentions soft wording + real tech ("CSS and good communication"),
        # skills are non-empty so keep unless strictly soft without technical substance.
        # Wait: check special case like "Clear written communication: commit messages, README, API docs"
        lowered = text.lower()
        if any(pat.search(lowered) for pat in _SOFT_VAGUE_PATTERNS):
            # If the core topic before ':' is explicitly communication/teamwork soft skill:
            head = lowered.split(":", 1)[0]
            if any(pat.search(head) for pat in _SOFT_VAGUE_PATTERNS):
                return True
        return False

    lowered = text.lower()
    if any(pat.search(lowered) for pat in _SOFT_VAGUE_PATTERNS):
        return True

    tokens = set(_SUBWORD_RE.findall(lowered))
    overlap = tokens & _ASSESSABLE_DOMAIN_TOKENS
    # Require concrete technical/engineering domain vocabulary if no canonical alias matched
    return len(overlap) == 0


def _non_req_section_norm_texts(jd_text: str) -> tuple[str, ...]:
    """Return normalized text blocks under explicitly non-requirement headings."""
    blocks: list[str] = []
    cur_lines: list[str] = []
    non_req_level: int | None = None
    for line in jd_text.splitlines():
        heading = _ATX_HEADING_RE.fullmatch(line.strip())
        if heading is not None:
            level = len(heading.group(1))
            title_lower = heading.group(2).strip().lower()
            if non_req_level is not None and level <= non_req_level:
                if cur_lines:
                    norm_block = normalize("\n".join(cur_lines))
                    if norm_block:
                        blocks.append(norm_block)
                    cur_lines = []
                non_req_level = None
            if non_req_level is None and any(kw in title_lower for kw in _NON_REQ_SECTION_KEYWORDS):
                non_req_level = level
                cur_lines = []
            continue
        if non_req_level is not None:
            cur_lines.append(line)
    if non_req_level is not None and cur_lines:
        norm_block = normalize("\n".join(cur_lines))
        if norm_block:
            blocks.append(norm_block)
    return tuple(blocks)


def _skill_grounded_in_body(skill: str, body: str) -> bool:
    """Return True iff *skill* appears directly in *body* as a token/phrase."""
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", body.lower()))


def _validate_jd_quote(
    quote: str,
    *,
    norm_jd_text: str,
    validation_context: ValidationContext | None,
) -> bool:
    """Validate *quote* via exact normalized substring match matching ``reference.py``."""
    norm_q = normalize(quote)
    if not norm_q or not norm_jd_text:
        return False
    if validation_context is not None and validation_context.normalized_jd_text:
        return validate_anchor(
            JobDescriptionAnchor(quote=quote),
            validation_context,
            in_brief=True,
        ).valid
    return norm_q in norm_jd_text


# ---------------------------------------------------------------------------
# Deterministic Section-Aware ``requirement_lines`` Extraction
# ---------------------------------------------------------------------------


def extract_requirement_lines_fallback(
    jd_text: str,
    *,
    max_requirements: int = DEFAULT_MAX_REQUIREMENTS,
) -> tuple[list[ExtractedRequirement], bool, list[str]]:
    """Extract requirement items from JD Markdown using starter-kit ``requirement_lines`` semantics.

    Matches ``starter-kit/examples/docker/copilot.py::requirement_lines``:
    - If a Markdown heading starts with ``Requirements`` (or ``Qualifications`` /
      ``Skills`` / ``Technical Requirements``), capture all bullets (with wrapped
      continuations) until the next heading of the same or higher level. Both
      ``Must have:`` and ``Nice to have:`` items inside that section are treated
      uniformly (zero tier metadata, per ``D-019``).
    - If no requirements heading exists, scan bullet lines outside obvious non-requirement
      sections (``About us``, ``What we offer``, ``Benefits``, ``How to apply``) and
      company metadata prefixes.

    Returns ``(requirements, has_requirements_heading, skipped_unassessable_quotes)``.
    """
    lines = jd_text.splitlines()

    # Pass 1: find heading-scoped Requirements lines cleanly (copilot.py parity)
    req_section_lines: list[str] = []
    other_non_excluded_lines: list[str] = []
    req_level: int | None = None
    non_req_level: int | None = None
    has_req_heading = False

    for line in lines:
        heading = _ATX_HEADING_RE.fullmatch(line.strip())
        if heading is not None:
            level = len(heading.group(1))
            title_lower = heading.group(2).strip().lower()

            if req_level is not None and level <= req_level:
                req_level = None
            if non_req_level is not None and level <= non_req_level:
                non_req_level = None

            if req_level is None and any(title_lower.startswith(kw) or kw in title_lower for kw in _REQ_SECTION_KEYWORDS):
                req_level = level
                has_req_heading = True
            elif any(kw in title_lower for kw in _NON_REQ_SECTION_KEYWORDS):
                non_req_level = level
            continue

        if req_level is not None:
            req_section_lines.append(line)
        elif non_req_level is None:
            other_non_excluded_lines.append(line)

    candidate_lines = req_section_lines if has_req_heading else other_non_excluded_lines

    # Collect bullet lines including wrapped continuations (exact copilot.py logic)
    bullet_items: list[str] = []
    in_wrapped = False
    for raw in candidate_lines:
        stripped = raw.strip()
        if _BULLET_LINE_RE.match(raw):
            bullet_items.append(stripped)
            in_wrapped = True
        elif in_wrapped and raw[:1] in (" ", "\t") and stripped:
            bullet_items[-1] += " " + stripped
        else:
            in_wrapped = False

    # Also support line-based/prose-only JDs lacking bullets ONLY when explicit skill/requirement cues appear
    if not bullet_items and not has_req_heading:
        for raw in other_non_excluded_lines:
            stripped = raw.strip()
            if not stripped or _ATX_HEADING_RE.match(stripped):
                continue
            if len(stripped.split()) >= 4 and _extract_skills(stripped):
                bullet_items.append(stripped)

    requirements: list[ExtractedRequirement] = []
    skipped_vague: list[str] = []
    seen_norm: set[str] = set()

    for raw_bullet in bullet_items:
        if len(requirements) >= max_requirements:
            break
        match = _BULLET_LINE_RE.match(raw_bullet)
        body = match.group(1).strip() if match else raw_bullet.strip()
        if not body or _is_injection_text(raw_bullet) or _is_non_requirement_bullet(body):
            continue

        skills = _extract_skills(body)
        if _has_soft_vague_only_content(body, skills):
            skipped_vague.append(raw_bullet)
            continue

        norm_key = normalize(body).lower()
        if norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)

        requirements.append(
            ExtractedRequirement(
                quote=raw_bullet,
                skills=skills[:10],
                assessable=True,
            )
        )

    return requirements, has_req_heading, skipped_vague


# ---------------------------------------------------------------------------
# Public MT-04 + Grounded Fallback Entry Point
# ---------------------------------------------------------------------------


def extract_jd_requirements(
    jd_input: IngestionResult | LoadedText | str,
    gateway: LLMGateway | None = None,
    *,
    validation_context: ValidationContext | None = None,
    timeout_seconds: float | None = None,
    max_requirements: int = DEFAULT_MAX_REQUIREMENTS,
) -> JDExtractionResult:
    """Extract grounded, tier-free ``JobRequirement`` entries via MT-04 or deterministic fallback.

    All returned ``JobRequirement.jd_quote`` strings are verified with ``normalize()``
    case-sensitive substring matching against the original job description (and
    ``validation_context`` when supplied).
    """
    raw_jd, clean_jd, jd_status, jd_truncated = _resolve_jd_inputs(jd_input)
    inj_signals = tuple(detect_injection_signals(raw_jd))

    anchor_source = raw_jd if raw_jd.strip() else clean_jd
    norm_jd = normalize(anchor_source)
    if not norm_jd:
        return JDExtractionResult(
            requirements=(),
            extraction_source="empty",
            mt04_calls_made=0,
            mt04_fallback_used=False,
            mt04_error_reason=None,
            has_requirements_heading=False,
            jd_status=jd_status,
            jd_truncated=jd_truncated,
            skipped_unassessable_quotes=(),
            skipped_ungrounded_quotes=(),
            injection_detected=bool(inj_signals),
            injection_signals=inj_signals,
        )

    fallback_items, has_req_heading, skipped_vague = extract_requirement_lines_fallback(
        clean_jd or anchor_source,
        max_requirements=max_requirements,
    )
    excluded_sections = _non_req_section_norm_texts(clean_jd or anchor_source)

    mt04_calls = 0
    mt04_fallback = gateway is None
    mt04_error: str | None = None
    skipped_ungrounded: list[str] = []
    chosen_raw_items: list[ExtractedRequirement] = []
    used_mt04 = False

    if gateway is not None:
        try:
            mt04_calls = 1
            resp = gateway.invoke(
                "MT-04",
                MT04Input(jd_text=clean_jd),
                timeout_seconds=timeout_seconds,
            )
            mt04_error = resp.error_reason
            out = resp.output
            if resp.fallback_used or not isinstance(out, MT04Output):
                mt04_fallback = True
            else:
                # Validate each MT-04 requirement strictly against JD text and assessability rules
                validated_mt04: list[ExtractedRequirement] = []
                for req in out.requirements[:max_requirements]:
                    if not isinstance(req, ExtractedRequirement):
                        continue
                    q = req.quote.strip()
                    if not q or _is_injection_text(q):
                        skipped_ungrounded.append(req.quote)
                        continue
                    if not _validate_jd_quote(
                        q,
                        norm_jd_text=norm_jd,
                        validation_context=validation_context,
                    ):
                        skipped_ungrounded.append(q)
                        continue
                    match = _BULLET_LINE_RE.match(q)
                    body = match.group(1).strip() if match else q
                    if _is_non_requirement_bullet(body):
                        continue
                    norm_q = normalize(q)
                    if excluded_sections and any(norm_q in blk for blk in excluded_sections) and norm_q not in normalize("\n".join(it.quote for it in fallback_items)):
                        continue
                    merged_skills = _extract_skills(body)
                    for s in req.skills:
                        s_norm = s.strip().lower()
                        if s_norm and s_norm not in merged_skills and not _is_injection_text(s_norm):
                            if _skill_grounded_in_body(s_norm, body):
                                merged_skills.append(s_norm)
                    if not req.assessable or _has_soft_vague_only_content(body, merged_skills):
                        body_norm = normalize(body).lower()
                        if not any(
                            normalize(_BULLET_LINE_RE.sub(r"\1", sv)).lower() == body_norm
                            for sv in skipped_vague
                        ):
                            skipped_vague.append(q)
                        continue
                    validated_mt04.append(
                        ExtractedRequirement(
                            quote=q,
                            skills=merged_skills[:10],
                            assessable=True,
                        )
                    )

                if validated_mt04:
                    chosen_raw_items = validated_mt04
                    used_mt04 = True
                else:
                    # Fall back when MT-04 returned empty or entirely ungrounded/rejected items
                    mt04_fallback = True
        except Exception as exc:  # noqa: BLE001 - safe fallback on runtime exception
            logger.warning("MT-04 extraction raised unexpectedly: %s", exc)
            mt04_fallback = True
            mt04_error = f"mt04_exception:{type(exc).__name__}"

    if not used_mt04:
        chosen_raw_items = fallback_items

    # Convert validated items into deduplicated, anchored JobRequirement models
    final_reqs: list[JobRequirement] = []
    seen_norm_body: set[str] = set()
    for item in chosen_raw_items:
        quote = item.quote.strip()
        if not _validate_jd_quote(
            quote,
            norm_jd_text=norm_jd,
            validation_context=validation_context,
        ):
            skipped_ungrounded.append(quote)
            continue

        match = _BULLET_LINE_RE.match(quote)
        body = normalize(match.group(1) if match else quote)
        if not body:
            continue
        dedup_key = body.lower()
        if dedup_key in seen_norm_body:
            continue
        seen_norm_body.add(dedup_key)

        req_id = f"req_{content_hash_id({'jd_quote': normalize(quote)})}"
        final_reqs.append(
            JobRequirement(
                req_id=req_id,
                text=body,
                jd_quote=quote,
                assessable=True,
                skills=list(item.skills)[:20],
            )
        )

    source: Literal["mt04_validated", "deterministic_fallback", "empty"]
    if not final_reqs:
        source = "empty"
    elif used_mt04:
        source = "mt04_validated"
    else:
        source = "deterministic_fallback"

    return JDExtractionResult(
        requirements=tuple(final_reqs),
        extraction_source=source,
        mt04_calls_made=mt04_calls,
        mt04_fallback_used=mt04_fallback,
        mt04_error_reason=mt04_error,
        has_requirements_heading=has_req_heading,
        jd_status=jd_status,
        jd_truncated=jd_truncated,
        skipped_unassessable_quotes=tuple(skipped_vague),
        skipped_ungrounded_quotes=tuple(skipped_ungrounded),
        injection_detected=bool(inj_signals),
        injection_signals=inj_signals,
    )


__all__ = [
    "DEFAULT_MAX_REQUIREMENTS",
    "JDExtractionResult",
    "extract_jd_requirements",
    "extract_requirement_lines_fallback",
]
