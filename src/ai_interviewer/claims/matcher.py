"""Resume project extraction and deterministic 1-to-1 repository matching (T-3.1, D-020).

Extracts every project listed in a candidate's resume using ``ingest``
segmentation + L1 scrubbing + narrow ``MT-01`` (``resume_projects``) while
preserving exact ``resume.txt`` bullet spans validated against
``ValidationContext``. Matches extracted projects deterministically one-to-one
against Phase 2 ``ProjectProfile`` repositories under approved ``D-020``:

1. Tier 1 URL-first matching (preserving hosting service identity).
2. Tier 2 hierarchical structural matching (``title_anchor = max(name_sim, readme_sim)``
   plus non-generic technology/import/symbol support).
3. Separation of project identity from claim verification (language mismatch
   recorded as a non-blocking diagnostic for T-3.2, never auto-rejected).
4. Exact maximum-weight bipartite assignment with symmetric global stability
   ambiguity detection (provisional uncalibrated ``delta = 0.05``) and
   deterministic tie-breaking.

H-01 remains uncalibrated (``calibrated=False``, ``threshold="TBD"``) until T-6.4.
"""

from __future__ import annotations

import logging
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator

from ai_interviewer.ingest import (
    IngestionResult,
    ResumeSection,
    SectionType,
    SegmentedResume,
    ScrubbedResume,
    detect_injection_signals,
    extract_identity,
    ingest_resume_text,
    scrub_resume,
    strip_prohibited_controls,
)
from ai_interviewer.llm_gateway import LLMGateway, MT01Input, MT01Output, get_task
from ai_interviewer.llm_gateway.gateway import prompt_fits_context_budget
from ai_interviewer.models import (
    BuildStatus,
    HeuristicRecord,
    NonEmptyText,
    Project,
    RepoInput,
    ResumeAnchor,
    _StrictModel,
)
from ai_interviewer.registry import REGISTRY
from ai_interviewer.repo_intel.git_inspector import (
    DEFAULT_GIT_TIMEOUT_SECONDS,
    _run_git,
    read_main_blob,
)
from ai_interviewer.repo_intel.parser import RepoParseResult
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence.validators import (
    ValidationContext,
    normalize,
    validate_anchor,
)
from ai_interviewer.utils.hashing import content_hash_id

_LOGGER = logging.getLogger("ai_interviewer.claims.matcher")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.propagate = False

# Provisional uncalibrated D-020 parameters (H-01 remains calibrated=False, threshold="TBD").
PROVISIONAL_TITLE_ANCHOR_MIN = 0.50
PROVISIONAL_MATCH_SCORE_MIN = 0.45
PROVISIONAL_AMBIGUITY_DELTA = 0.05
PROVISIONAL_ANCHOR_WEIGHT = 0.80
PROVISIONAL_TECH_WEIGHT = 0.20

_EXACT_BACKTRACK_COMPONENT_LIMIT = 10
_MAX_README_SCAN_LINES = 25
_MAX_README_BYTES = 32 * 1024

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(?P<body>\S.*)$")
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_DECORATED_TITLE_RE = re.compile(r"^\s*(?:\*\*|__)(.+?)(?:\*\*|__)\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(?:={3,}|-{3,})\s*$")
_TITLE_SPLIT_RE = re.compile(r"\s+[-|\u2013\u2014]+\s+")
_URL_TOKEN_RE = re.compile(
    r"(?:https?://[^\s<>)\]]+|(?:[a-z0-9-]+\.)+[a-z]{2,}/[^\s<>)\]]*)",
    re.IGNORECASE,
)
_SCRUB_PLACEHOLDER_RE = re.compile(
    r"\[(?:EMAIL|PHONE|PROFILE_URL|INSTITUTION|LOCATION|CANDIDATE_NAME)\]"
)

_NON_PROJECT_UNCLASSIFIED_HEADINGS = frozenset(
    {
        "activities",
        "extracurricular activities",
        "achievements",
        "awards",
        "honors",
        "awards and achievements",
        "awards and honors",
        "certifications",
        "certificates",
        "publications",
        "summary",
        "professional summary",
        "objective",
        "career objective",
        "about",
        "about me",
        "profile",
        "interests",
        "hobbies",
        "volunteer",
        "volunteering",
        "leadership",
        "references",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "app",
        "application",
        "are",
        "based",
        "built",
        "by",
        "for",
        "from",
        "in",
        "is",
        "main",
        "my",
        "of",
        "on",
        "project",
        "service",
        "system",
        "the",
        "to",
        "tool",
        "using",
        "v1",
        "v2",
        "with",
    }
)

_GENERIC_TECH_TOKENS = frozenset(
    {
        "api",
        "apis",
        "app",
        "backend",
        "c",
        "c++",
        "cli",
        "cpp",
        "css",
        "csv",
        "django",
        "docker",
        "express",
        "fastapi",
        "flask",
        "framework",
        "frameworks",
        "frontend",
        "git",
        "go",
        "golang",
        "html",
        "http",
        "https",
        "java",
        "javascript",
        "jest",
        "js",
        "json",
        "kubernetes",
        "libraries",
        "library",
        "linux",
        "markdown",
        "node",
        "node.js",
        "nodejs",
        "py",
        "pytest",
        "python",
        "react",
        "reactjs",
        "rest",
        "restful",
        "rust",
        "sql",
        "system",
        "test",
        "testing",
        "tests",
        "tool",
        "ts",
        "typescript",
        "unittest",
        "web",
        "xml",
        "yaml",
    }
)

_LANGUAGE_ALIASES: dict[str, str] = {
    "c": "c",
    "c++": "cpp",
    "c++11": "cpp",
    "c++14": "cpp",
    "c++17": "cpp",
    "c++20": "cpp",
    "cpp": "cpp",
    "go": "go",
    "golang": "go",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "node": "javascript",
    "node.js": "javascript",
    "nodejs": "javascript",
    "py": "python",
    "python": "python",
    "python3": "python",
    "rust": "rust",
    "ts": "typescript",
    "typescript": "typescript",
}

_TECH_SYNONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "c++17": ("c++", "cpp"),
    "c++20": ("c++", "cpp"),
    "crc-32": ("crc32",),
    "node.js": ("nodejs", "node", "javascript"),
    "postgresql": ("postgres",),
    "sqlite": ("sqlite3",),
}

_KNOWN_RESUME_TECH_TOKENS = frozenset(
    {
        "argparse",
        "asyncio",
        "c",
        "c++",
        "c++17",
        "canvas",
        "cpp",
        "crc-32",
        "crc32",
        "css",
        "csv",
        "django",
        "docker",
        "dom",
        "express",
        "fastapi",
        "flask",
        "git",
        "go",
        "golang",
        "graphql",
        "grpc",
        "html",
        "http.server",
        "icalendar",
        "ics",
        "java",
        "javascript",
        "jest",
        "json",
        "jwt",
        "kubernetes",
        "node.js",
        "nodejs",
        "postgres",
        "postgresql",
        "protobuf",
        "pytest",
        "python",
        "raft",
        "react",
        "redis",
        "rest",
        "rust",
        "sql",
        "sqlite",
        "sqlite3",
        "threading",
        "tkinter",
        "typescript",
        "unittest",
        "wal",
    }
)

_BOILERPLATE_README_TITLES = frozenset(
    {
        "about",
        "about this project",
        "assignment",
        "contents",
        "course project",
        "documentation",
        "docs",
        "final project",
        "final year project",
        "getting started",
        "index",
        "installation",
        "intro",
        "introduction",
        "lab assignment",
        "license",
        "mini project",
        "overview",
        "project",
        "readme",
        "setup",
        "table of contents",
        "usage",
    }
)


# ---------------------------------------------------------------------------
# Public domain records for T-3.1 (wrapping models.Project without altering it)
# ---------------------------------------------------------------------------


class ResumeBulletSpan(_StrictModel):
    """Exact traceable bullet span preserved for downstream ResumeAnchor creation."""

    text: NonEmptyText
    quote: NonEmptyText
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    anchor_valid: bool

    @model_validator(mode="after")
    def _validate_bounds(self) -> ResumeBulletSpan:
        if self.end_char < self.start_char:
            raise ValueError("end_char must be >= start_char")
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self

    def to_resume_anchor(self) -> ResumeAnchor | None:
        """Return a validated ``ResumeAnchor`` only if verified against original resume text."""
        if not self.anchor_valid:
            return None
        return ResumeAnchor(quote=self.quote)


class ExtractedProjectRecord(_StrictModel):
    """One project extracted from resume sections with exact spans and provenance."""

    project_id: NonEmptyText
    raw_title: NonEmptyText
    unique_name: NonEmptyText
    source_span: tuple[int, int]
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    section_type: SectionType
    urls: tuple[str, ...] = ()
    technologies: tuple[NonEmptyText, ...] = ()
    bullets: tuple[ResumeBulletSpan, ...] = ()
    extraction_source: Literal["deterministic_plus_mt01", "deterministic_fallback"]
    truncated_provenance: bool = False
    provenance_notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_bounds(self) -> ExtractedProjectRecord:
        start, end = self.source_span
        if start < 0 or end < start:
            raise ValueError("source_span must satisfy 0 <= start <= end")
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class MatchedProjectRecord(_StrictModel):
    """Matched or unmatched resume project paired with extraction provenance."""

    project: Project
    extracted: ExtractedProjectRecord
    readme_title: str | None = None
    language_mismatch: bool = False
    assignment_gap: float | None = None


class ProjectMatchResult(_StrictModel):
    """Complete T-3.1 output with projects, provenance, diagnostics, and H-01 record."""

    projects: tuple[MatchedProjectRecord, ...] = ()
    model_projects: tuple[Project, ...] = ()
    mt01_fallback_used: bool = False
    mt01_error_reason: str | None = None
    resume_truncated: bool = False
    truncation_reason: str | None = None
    injection_signals: tuple[str, ...] = ()
    h01_heuristic: HeuristicRecord | None = None
    provenance_warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Internal helpers: URL normalization, tokenization, README title, tech tokens
# ---------------------------------------------------------------------------


def normalize_repo_url(raw_url: str) -> tuple[str | None, str | None, str | None]:
    """Normalize a repo URL to ``host/owner/repo`` preserving hosting identity.

    Returns ``(normalized_url, host, repo_slug)`` when syntactically valid as a
    repository URL, or ``(None, host, None)`` when broken/malformed.
    """
    cleaned = raw_url.strip().rstrip(".,;)>]")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None, None, None
    if not re.match(r"^https?://", cleaned, re.IGNORECASE):
        cleaned = "https://" + cleaned
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None, None, None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host or "." not in host:
        return None, None, None

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None, host, None

    owner = parts[0].lower()
    repo_slug = parts[1].lower()
    if repo_slug.endswith(".git"):
        repo_slug = repo_slug[:-4]

    if not re.fullmatch(r"[a-z0-9._-]+", owner) or not re.fullmatch(r"[a-z0-9._-]+", repo_slug):
        return None, host, None
    if len(parts) > 2 and parts[2].lower() not in {"tree", "blob", "src"}:
        return None, host, None

    return f"{host}/{owner}/{repo_slug}", host, repo_slug


def _classify_project_urls(
    urls: Sequence[str],
    repo_by_norm_url: Mapping[str, str],
) -> tuple[str | None, list[str], bool]:
    """Classify project URLs against supplied repos.

    Returns ``(exact_matched_repo_or_None, reasons, has_valid_unrelated_url)``.
    """
    exact_matches: list[str] = []
    valid_unrelated: list[str] = []
    broken_urls: list[str] = []

    for raw in urls:
        norm_url, _host, _slug = normalize_repo_url(raw)
        if norm_url is None:
            broken_urls.append(raw)
            continue
        matched = repo_by_norm_url.get(norm_url)
        if matched is not None:
            if matched not in exact_matches:
                exact_matches.append(matched)
        else:
            valid_unrelated.append(norm_url)

    reasons: list[str] = []
    if len(exact_matches) == 1:
        reasons.append(f"url_exact_match:{exact_matches[0]}")
        return exact_matches[0], reasons, False
    if len(exact_matches) > 1:
        reasons.append(f"url_multiple_repo_matches:{','.join(sorted(exact_matches))}")
        return None, reasons, True
    if valid_unrelated:
        reasons.append(f"url_valid_unrelated:{','.join(valid_unrelated)}")
        return None, reasons, True
    if broken_urls:
        reasons.append("url_broken_or_malformed")
    return None, reasons, False


def _tokenize_base(text: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    expanded = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", expanded)
    return {
        tok
        for tok in re.split(r"[^a-z0-9]+", expanded.lower())
        if tok and tok not in _STOPWORDS
    }


def _slug_joined(text: str) -> str:
    return "".join(part for part in re.split(r"[^a-z0-9]+", text.lower()) if part)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_name_similarity(project_title: str, repo_name: str) -> float:
    """Compute compound/camelCase-aware token Jaccard with exact joined-slug match."""
    p_toks = _tokenize_base(project_title)
    r_toks = _tokenize_base(repo_name)
    if not p_toks or not r_toks:
        return 0.0
    if _slug_joined(project_title) == _slug_joined(repo_name):
        return 1.0
    return _jaccard(p_toks, r_toks)


def compute_readme_title_similarity(project_title: str, readme_title: str) -> float:
    """Compute blended Jaccard + project-token containment on meaningful README title."""
    p_toks = _tokenize_base(project_title)
    r_toks = _tokenize_base(readme_title)
    if not p_toks or not r_toks:
        return 0.0
    if _slug_joined(project_title) == _slug_joined(readme_title):
        return 1.0
    jac = _jaccard(p_toks, r_toks)
    containment = len(p_toks & r_toks) / len(p_toks)
    return 0.5 * jac + 0.5 * containment


def _is_badge_or_boilerplate_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.startswith(("![", "[![", "<!--", "<img", "<a ", "<p ", "<div")):
        return True
    if _SETEXT_UNDERLINE_RE.match(stripped):
        return True
    if _URL_TOKEN_RE.fullmatch(stripped):
        return True
    return False


def _is_boilerplate_heading(heading_text: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", heading_text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return not cleaned or cleaned in _BOILERPLATE_README_TITLES


def extract_meaningful_readme_title(readme_text: str) -> str | None:
    """Extract only a meaningful README title, ignoring badges, boilerplate, and injections.

    Treats README text strictly as untrusted data (D-020). Never returns
    arbitrary body prose or prompt-injection lines.
    """
    if not readme_text:
        return None
    cleaned_text, _ = strip_prohibited_controls(readme_text)
    lines = cleaned_text.splitlines()

    checked = 0
    for idx, raw_line in enumerate(lines):
        if checked >= _MAX_README_SCAN_LINES:
            break
        stripped = raw_line.strip()
        if not stripped:
            continue
        checked += 1

        if _is_badge_or_boilerplate_line(stripped):
            continue
        if detect_injection_signals(stripped):
            continue

        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            candidate = md_match.group(2).strip()
            candidate = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", candidate).strip()
            if (
                candidate
                and not detect_injection_signals(candidate)
                and not _is_boilerplate_heading(candidate)
            ):
                return candidate[:120]
            continue

        if idx + 1 < len(lines) and _SETEXT_UNDERLINE_RE.match(lines[idx + 1].strip()):
            if not _is_boilerplate_heading(stripped):
                return stripped[:120]
            continue

        # Allow a clean standalone title line only when no heading prefix was used,
        # short enough to not be body prose, and not ending like a sentence.
        if (
            len(stripped) <= 60
            and len(stripped.split()) <= 6
            and not stripped.endswith(".")
            and not _is_boilerplate_heading(stripped)
            and any(ch.isalpha() for ch in stripped)
        ):
            return stripped

    return None


def _read_readme_title_from_repo(repo_path: str | Path) -> str | None:
    """Read root README* title on branch ``main`` safely without touching working tree."""
    path_obj = Path(repo_path)
    if not path_obj.is_dir():
        return None
    listed, timed_out, _err = _run_git(
        path_obj,
        ["ls-tree", "-z", "main"],
        timeout_seconds=DEFAULT_GIT_TIMEOUT_SECONDS,
    )
    if timed_out or listed is None or listed.returncode != 0:
        return None

    candidates: list[str] = []
    for entry in listed.stdout.split(b"\0"):
        if not entry:
            continue
        meta, _tab, raw_name = entry.partition(b"\t")
        mode = meta.split(b" ")[0]
        if mode not in (b"100644", b"100755"):
            continue
        try:
            rel_path = raw_name.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if "/" not in rel_path and rel_path.lower().startswith("readme"):
            candidates.append(rel_path)

    if not candidates:
        return None

    def _readme_priority(name: str) -> tuple[int, str]:
        lowered = name.lower()
        if lowered == "readme.md":
            return (0, lowered)
        if lowered == "readme.rst":
            return (1, lowered)
        if lowered == "readme.txt":
            return (2, lowered)
        if lowered == "readme":
            return (3, lowered)
        return (4, lowered)

    candidates.sort(key=_readme_priority)
    for rel_path in candidates:
        try:
            blob = read_main_blob(path_obj, rel_path, max_bytes=_MAX_README_BYTES)
        except Exception:
            continue
        title = extract_meaningful_readme_title(blob.decode("utf-8", "replace"))
        if title:
            return title
    return None


def _extract_project_tech_tokens(text: str) -> tuple[list[str], set[str], set[str]]:
    """Extract normalized tech tokens, specific tokens, and claimed languages."""
    raw_tokens = re.findall(r"[A-Za-z0-9_+.#-]{2,}", text.lower())
    all_tokens: list[str] = []
    seen: set[str] = set()
    claimed_langs: set[str] = set()

    def _add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            all_tokens.append(tok)

    for raw in raw_tokens:
        tok = raw.strip(".,;:()[]{}\"'`")
        if not tok:
            continue
        if tok in _KNOWN_RESUME_TECH_TOKENS or tok in _LANGUAGE_ALIASES:
            _add(tok)
        for syn in _TECH_SYNONYM_EXPANSIONS.get(tok, ()):
            _add(syn)
        if tok in _LANGUAGE_ALIASES:
            claimed_langs.add(_LANGUAGE_ALIASES[tok])

    # Specific non-generic technical/domain tokens from title + body
    word_tokens = {
        part
        for part in re.split(r"[^a-z0-9.+_-]+", text.lower())
        if len(part.strip(".,;:_-")) >= 3
    }
    specific = {
        tok.strip(".,;:_-")
        for tok in (set(all_tokens) | word_tokens)
        if tok.strip(".,;:_-") not in _GENERIC_TECH_TOKENS
        and tok.strip(".,;:_-") not in _STOPWORDS
        and not tok.strip(".,;:_-").isdigit()
    }
    return all_tokens, specific, claimed_langs


def _extract_repo_specific_tokens(
    profile: ProjectProfile,
    parse_result: RepoParseResult | None = None,
) -> set[str]:
    """Collect project-specific (non-generic) symbol, decision, and import tokens."""
    candidates: set[str] = set()
    for sym in profile.symbols[:60]:
        expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", sym.name)
        for part in re.split(r"[^a-z0-9]+", expanded.lower()):
            if len(part) >= 3:
                candidates.add(part)
    for dec in profile.decisions:
        expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", dec.identifier_desc)
        for part in re.split(r"[^a-z0-9_.]+", expanded.lower()):
            cleaned = part.strip("._")
            if len(cleaned) >= 3:
                candidates.add(cleaned)
        for sub in re.split(r"[._]+", dec.identifier_desc.lower()):
            if len(sub) >= 3:
                candidates.add(sub)
    for ranked in profile.ranked_files[:20]:
        for part in re.split(r"[/._-]+", ranked.path.lower()):
            if len(part) >= 3 and part not in {"src", "lib", "test", "tests", "py", "js", "java", "cpp", "hpp"}:
                candidates.add(part)
    if parse_result is not None:
        for imp in parse_result.imports:
            mod = imp.module.lower()
            if mod and len(mod) >= 3:
                candidates.add(mod)
            for part in re.split(r"[./\\:]+", mod):
                if len(part) >= 3 and part not in {"src", "lib", "test", "tests", "hpp", "cpp", "java", "util"}:
                    candidates.add(part)

    return {
        tok
        for tok in candidates
        if tok not in _GENERIC_TECH_TOKENS and tok not in _STOPWORDS and not tok.isdigit()
    }


# ---------------------------------------------------------------------------
# Project Extraction (ingest + MT-01 + ValidationContext span provenance)
# ---------------------------------------------------------------------------


def _line_offsets(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start_char, end_char_excl, line_without_eol)`` per line."""
    lines_with_ends = text.splitlines(keepends=True)
    result: list[tuple[int, int, str]] = []
    cursor = 0
    for raw_line in lines_with_ends:
        end_excl = cursor + len(raw_line)
        body = raw_line.rstrip("\r\n")
        result.append((cursor, end_excl, body))
        cursor = end_excl
    return result


def _is_section_heading_line(line: str, section: ResumeSection) -> bool:
    """Return True if *line* is the section's own top heading or underline."""
    stripped = line.strip()
    if not stripped:
        return False
    if section.raw_heading is None:
        return False
    cleaned = re.sub(r"^[#*_=\-\s]+", "", stripped)
    cleaned = re.sub(r"[#*_=\-:\s]+$", "", cleaned)
    return cleaned.lower() == section.raw_heading.lower()


def _select_project_sections(segmented: SegmentedResume) -> tuple[ResumeSection, ...]:
    """Select sections likely to contain resume projects without grabbing activities/achievements."""
    explicit_projects = segmented.sections_of_type("projects")
    if explicit_projects:
        return explicit_projects

    selected: list[ResumeSection] = []
    for sec in segmented.sections:
        if sec.section_type in ("header", "education", "skills"):
            continue
        if sec.raw_heading and sec.raw_heading.strip().lower() in _NON_PROJECT_UNCLASSIFIED_HEADINGS:
            continue
        # For fallback when no explicit PROJECTS section exists, retain experience/unclassified
        # blocks that look like project entries (contain bullets or URLs or dash-titled items).
        has_url = _URL_TOKEN_RE.search(sec.text) is not None
        has_bullets = any(_BULLET_LINE_RE.match(ln) for ln in sec.text.splitlines())
        if sec.section_type == "unclassified" and (has_url or has_bullets):
            selected.append(sec)
        elif sec.section_type == "experience" and has_url:
            selected.append(sec)
    return tuple(selected)


def _clean_project_title(line: str) -> str:
    """Derive clean project title from a resume project header line."""
    without_urls = _URL_TOKEN_RE.sub("", line)
    without_md = re.sub(r"^#{1,6}\s+", "", without_urls.strip())
    dec = _DECORATED_TITLE_RE.match(without_md)
    if dec:
        without_md = dec.group(1).strip()
    without_num = re.sub(r"^\d+[.)]\s+", "", without_md)
    head = _TITLE_SPLIT_RE.split(without_num)[0].strip(" \t-:|(")
    if not head:
        head = without_num.strip(" \t-:|(")
    return head or line.strip()


def _extract_urls_from_line(line: str) -> list[str]:
    found: list[str] = []
    for match in _URL_TOKEN_RE.findall(line):
        cleaned = match.rstrip(".,;)>]")
        if "@" in cleaned and not cleaned.lower().startswith(("http://", "https://")):
            continue
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


def _verify_resume_quote(quote: str, context: ValidationContext) -> bool:
    if not normalize(quote):
        return False
    return validate_anchor(ResumeAnchor(quote=quote), context).valid


def _build_scrubbed_sections_input(
    segmented: SegmentedResume,
    selected_sections: Sequence[ResumeSection],
) -> str:
    """Build L1-scrubbed text restricted to selected project sections for MT-01."""
    if not selected_sections:
        return ""
    identity = extract_identity(segmented)
    sub_segmented = SegmentedResume(
        original_text=segmented.original_text,
        sections=tuple(selected_sections),
        has_recognized_headings=segmented.has_recognized_headings,
        unclassified_headings=segmented.unclassified_headings,
    )
    scrubbed: ScrubbedResume = scrub_resume(sub_segmented, identity)
    return scrubbed.scrubbed_text


def _extract_deterministic_project_blocks(
    segmented: SegmentedResume,
    selected_sections: Sequence[ResumeSection],
    validation_context: ValidationContext,
    raw_lines: list[str],
) -> list[dict[str, Any]]:
    """Deterministically segment project entries and preserve exact bullet spans."""
    blocks: list[dict[str, Any]] = []

    for sec in selected_sections:
        sec_lines = _line_offsets(sec.text)
        current: dict[str, Any] | None = None

        def _flush_current() -> None:
            nonlocal current
            if current is None:
                return
            blocks.append(current)
            current = None

        for rel_idx, (rel_start, rel_end, body) in enumerate(sec_lines):
            abs_line = sec.start_line + rel_idx
            abs_start = sec.start_char + rel_start
            abs_end = sec.start_char + rel_end
            stripped = body.strip()

            if rel_idx == 0 and _is_section_heading_line(body, sec):
                continue
            if rel_idx == 1 and _SETEXT_UNDERLINE_RE.match(stripped):
                continue
            if not stripped:
                continue

            bullet_match = _BULLET_LINE_RE.match(body)
            if bullet_match:
                if current is None:
                    # Bullet without preceding project header: start standalone entry
                    title_guess = _clean_project_title(bullet_match.group("body"))[:80]
                    current = {
                        "raw_title": title_guess,
                        "start_char": abs_start,
                        "end_char": abs_end,
                        "start_line": abs_line,
                        "end_line": abs_line,
                        "section_type": sec.section_type,
                        "urls": _extract_urls_from_line(body),
                        "raw_lines": [body],
                        "bullets": [],
                    }
                else:
                    current["end_char"] = abs_end
                    current["end_line"] = abs_line
                    current["raw_lines"].append(body)
                    for u in _extract_urls_from_line(body):
                        if u not in current["urls"]:
                            current["urls"].append(u)

                bullet_body = bullet_match.group("body").strip()
                quote = stripped
                anchor_ok = _verify_resume_quote(quote, validation_context)
                if not anchor_ok and 1 <= abs_line <= len(raw_lines):
                    raw_fallback_quote = raw_lines[abs_line - 1].strip()
                    if _verify_resume_quote(raw_fallback_quote, validation_context):
                        quote = raw_fallback_quote
                        anchor_ok = True
                current["bullets"].append(
                    {
                        "text": bullet_body,
                        "quote": quote,
                        "start_char": abs_start,
                        "end_char": abs_end,
                        "start_line": abs_line,
                        "end_line": abs_line,
                        "anchor_valid": anchor_ok,
                    }
                )
                continue

            # Wrapped continuation line for the preceding bullet
            if (
                current is not None
                and current["bullets"]
                and body[:1] in (" ", "\t")
                and not _URL_TOKEN_RE.fullmatch(stripped)
                and not _MD_HEADING_RE.match(stripped)
            ):
                prev_b = current["bullets"][-1]
                joined_body = f"{prev_b['text']} {stripped}".strip()
                joined_quote = f"{prev_b['quote']} {stripped}".strip()
                if _verify_resume_quote(joined_quote, validation_context):
                    prev_b["text"] = joined_body
                    prev_b["quote"] = joined_quote
                    prev_b["end_char"] = abs_end
                    prev_b["end_line"] = abs_line
                    prev_b["anchor_valid"] = True
                current["end_char"] = abs_end
                current["end_line"] = abs_line
                current["raw_lines"].append(body)
                continue

            # Standalone URL line directly under current project header (before bullets)
            line_urls = _extract_urls_from_line(stripped)
            if (
                current is not None
                and line_urls
                and len(_URL_TOKEN_RE.sub("", stripped).strip(" -:|()")) == 0
            ):
                for u in line_urls:
                    if u not in current["urls"]:
                        current["urls"].append(u)
                current["end_char"] = abs_end
                current["end_line"] = abs_line
                current["raw_lines"].append(body)
                continue

            # Ignore standalone prompt-injection lines not formatted as project headers
            if detect_injection_signals(stripped) and current is not None and not line_urls:
                current["end_char"] = abs_end
                current["end_line"] = abs_line
                current["raw_lines"].append(body)
                continue

            # New project header line
            _flush_current()
            raw_title = _clean_project_title(stripped)
            current = {
                "raw_title": raw_title,
                "start_char": abs_start,
                "end_char": abs_end,
                "start_line": abs_line,
                "end_line": abs_line,
                "section_type": sec.section_type,
                "urls": line_urls,
                "raw_lines": [body],
                "bullets": [],
            }

        _flush_current()

    return blocks


def _merge_mt01_technologies(
    blocks: list[dict[str, Any]],
    mt01_output: MT01Output | None,
) -> None:
    """Enrich deterministically segmented blocks with clean MT-01 tech tokens."""
    if mt01_output is None or not blocks or not mt01_output.projects:
        return

    for mt_proj in mt01_output.projects:
        mt_title_toks = _tokenize_base(mt_proj.name)
        mt_bullets_norm = {normalize(b) for b in mt_proj.bullets if normalize(b)}
        best_idx: int | None = None
        best_score = 0.0
        for idx, blk in enumerate(blocks):
            blk_title_toks = _tokenize_base(blk["raw_title"])
            title_sim = _jaccard(mt_title_toks, blk_title_toks)
            blk_bullets_norm = {normalize(b["text"]) for b in blk["bullets"]} | {
                normalize(b["quote"]) for b in blk["bullets"]
            }
            bullet_overlap = (
                len(mt_bullets_norm & blk_bullets_norm) / len(mt_bullets_norm)
                if mt_bullets_norm
                else 0.0
            )
            combined = 0.6 * title_sim + 0.4 * bullet_overlap
            if combined > best_score:
                best_score = combined
                best_idx = idx

        if best_idx is not None and best_score >= 0.40:
            extra_techs = blocks[best_idx].setdefault("mt01_technologies", [])
            for tech in mt_proj.technologies:
                cleaned = tech.strip().lower()
                if cleaned and not _SCRUB_PLACEHOLDER_RE.search(tech) and cleaned not in extra_techs:
                    extra_techs.append(cleaned)


def extract_resume_projects(
    resume_input: IngestionResult | tuple[SegmentedResume, ScrubbedResume] | str,
    *,
    gateway: LLMGateway | None = None,
    validation_context: ValidationContext | None = None,
) -> tuple[
    tuple[ExtractedProjectRecord, ...],
    bool,
    str | None,
    bool,
    str | None,
    tuple[str, ...],
    tuple[str, ...],
]:
    """Extract every project from scrubbed/segmented resume while preserving exact spans.

    Returns ``(records, mt01_fallback_used, mt01_error_reason, resume_truncated,
    truncation_reason, injection_signals, provenance_warnings)``.
    """
    resume_truncated = False
    truncation_reason: str | None = None
    provenance_warnings: list[str] = []

    if isinstance(resume_input, IngestionResult):
        raw_text = resume_input.raw_resume_text
        segmented = resume_input.segmented_resume
        scrubbed = resume_input.scrubbed_resume
        resume_truncated = resume_input.loaded.resume.truncated
        truncation_reason = resume_input.loaded.resume.truncation_reason
        if resume_input.loaded.resume.status in ("missing", "empty", "unreadable", "malformed"):
            if resume_input.loaded.resume.error_detail:
                provenance_warnings.append(
                    f"resume_status:{resume_input.loaded.resume.status}:{resume_input.loaded.resume.error_detail}"
                )
            elif resume_input.loaded.resume.empty:
                provenance_warnings.append(f"resume_status:{resume_input.loaded.resume.status}")
    elif isinstance(resume_input, tuple):
        segmented, scrubbed = resume_input
        raw_text = segmented.original_text
    else:
        segmented, _identity, scrubbed = ingest_resume_text(resume_input)
        raw_text = resume_input

    if resume_truncated:
        provenance_warnings.append(f"resume_truncated:{truncation_reason or 'size cap exceeded'}")

    active_ctx = (
        validation_context
        if validation_context is not None
        else ValidationContext(resume_text=raw_text)
    )
    raw_lines = raw_text.splitlines()
    selected_sections = _select_project_sections(segmented)
    blocks = _extract_deterministic_project_blocks(
        segmented,
        selected_sections,
        active_ctx,
        raw_lines,
    )

    scrubbed_sections_text = _build_scrubbed_sections_input(segmented, selected_sections)
    mt01_fallback_used = False
    mt01_error_reason: str | None = None
    mt01_output: MT01Output | None = None

    if scrubbed_sections_text.strip():
        active_gw = gateway if gateway is not None else LLMGateway()
        mt01_spec = get_task("MT-01")
        chunks: list[str] = []
        if prompt_fits_context_budget(
            active_gw,
            mt01_spec,
            MT01Input(scrubbed_resume_sections=scrubbed_sections_text),
        ):
            chunks = [scrubbed_sections_text]
        else:
            # Split across selected project sections (and lines if a single section exceeds budget)
            sec_texts = [
                txt
                for sec in selected_sections
                if (txt := _build_scrubbed_sections_input(segmented, [sec])).strip()
            ]
            current_parts: list[str] = []
            for sec_txt in sec_texts:
                candidate = "\n\n".join([*current_parts, sec_txt]) if current_parts else sec_txt
                if prompt_fits_context_budget(
                    active_gw,
                    mt01_spec,
                    MT01Input(scrubbed_resume_sections=candidate),
                ):
                    current_parts.append(sec_txt)
                    continue
                if current_parts:
                    chunks.append("\n\n".join(current_parts))
                    current_parts = []
                if prompt_fits_context_budget(
                    active_gw,
                    mt01_spec,
                    MT01Input(scrubbed_resume_sections=sec_txt),
                ):
                    current_parts = [sec_txt]
                    continue
                # Line-level packing for an oversized single section
                line_buf: list[str] = []
                for ln in sec_txt.splitlines():
                    if not ln.strip():
                        continue
                    ln_cand = "\n".join([*line_buf, ln]) if line_buf else ln
                    if prompt_fits_context_budget(
                        active_gw,
                        mt01_spec,
                        MT01Input(scrubbed_resume_sections=ln_cand),
                    ):
                        line_buf.append(ln)
                    else:
                        if line_buf:
                            chunks.append("\n".join(line_buf))
                            line_buf = []
                        if prompt_fits_context_budget(
                            active_gw,
                            mt01_spec,
                            MT01Input(scrubbed_resume_sections=ln),
                        ):
                            line_buf = [ln]
                if line_buf:
                    chunks.append("\n".join(line_buf))
            if current_parts:
                chunks.append("\n\n".join(current_parts))

        for chunk_text in chunks:
            try:
                resp = active_gw.invoke("MT-01", MT01Input(scrubbed_resume_sections=chunk_text))
                mt01_fallback_used = mt01_fallback_used or resp.fallback_used
                if resp.error_reason and mt01_error_reason is None:
                    mt01_error_reason = resp.error_reason
                if isinstance(resp.output, MT01Output):
                    mt01_output = resp.output
                    _merge_mt01_technologies(blocks, resp.output)
            except Exception as exc:  # noqa: BLE001 - defensive quarantine guard
                _LOGGER.warning("MT-01 invocation failed, falling back to deterministic extraction: %s", exc)
                mt01_fallback_used = True
                if mt01_error_reason is None:
                    mt01_error_reason = f"mt01_exception:{exc}"

    # Disambiguate duplicate project titles deterministically across all extracted projects.
    title_counts = Counter(blk["raw_title"] for blk in blocks)
    seen_title_occ: dict[str, int] = {}
    records: list[ExtractedProjectRecord] = []
    used_unique_names: set[str] = set()

    for idx, blk in enumerate(blocks):
        raw_title = blk["raw_title"]
        occ = seen_title_occ.get(raw_title, 0) + 1
        seen_title_occ[raw_title] = occ
        if title_counts[raw_title] > 1:
            unique_name = f"{raw_title} (#{occ})"
        else:
            unique_name = raw_title
        while unique_name in used_unique_names:
            occ += 1
            unique_name = f"{raw_title} (#{occ})"
        used_unique_names.add(unique_name)

        joined_text = "\n".join(blk["raw_lines"])
        det_techs, _spec, _langs = _extract_project_tech_tokens(joined_text)
        merged_techs: list[str] = []
        for tok in [*det_techs, *blk.get("mt01_technologies", [])]:
            if tok and tok not in merged_techs:
                merged_techs.append(tok)

        bullet_spans: list[ResumeBulletSpan] = []
        invalid_bullet_count = 0
        for b in blk["bullets"]:
            if not b["anchor_valid"]:
                invalid_bullet_count += 1
            bullet_spans.append(
                ResumeBulletSpan(
                    text=b["text"],
                    quote=b["quote"],
                    start_char=b["start_char"],
                    end_char=b["end_char"],
                    start_line=b["start_line"],
                    end_line=b["end_line"],
                    anchor_valid=b["anchor_valid"],
                )
            )

        notes: list[str] = []
        is_last_block = idx == len(blocks) - 1
        block_truncated = bool(resume_truncated and is_last_block)
        if block_truncated:
            notes.append(f"section_truncated:{truncation_reason or 'resume cap exceeded'}")
        if invalid_bullet_count > 0:
            notes.append(f"unanchored_bullets:{invalid_bullet_count}")
            provenance_warnings.append(
                f"project:{unique_name}:unanchored_bullets:{invalid_bullet_count}"
            )
        if not bullet_spans:
            notes.append("no_bullet_claims")

        project_id = content_hash_id(
            {
                "raw_title": raw_title,
                "start_char": blk["start_char"],
                "end_char": blk["end_char"],
                "occurrence": idx,
            }
        )
        extraction_source: Literal["deterministic_plus_mt01", "deterministic_fallback"] = (
            "deterministic_fallback"
            if (mt01_fallback_used or mt01_output is None)
            else "deterministic_plus_mt01"
        )
        records.append(
            ExtractedProjectRecord(
                project_id=project_id,
                raw_title=raw_title,
                unique_name=unique_name,
                source_span=(blk["start_char"], blk["end_char"]),
                start_line=blk["start_line"],
                end_line=blk["end_line"],
                section_type=blk["section_type"],
                urls=tuple(blk["urls"]),
                technologies=tuple(merged_techs),
                bullets=tuple(bullet_spans),
                extraction_source=extraction_source,
                truncated_provenance=block_truncated,
                provenance_notes=tuple(notes),
            )
        )

    injection_signals = detect_injection_signals(raw_text)
    if not injection_signals and scrubbed.injection_signals:
        injection_signals = scrubbed.injection_signals

    return (
        tuple(records),
        mt01_fallback_used,
        mt01_error_reason,
        resume_truncated,
        truncation_reason,
        injection_signals,
        tuple(provenance_warnings),
    )


# ---------------------------------------------------------------------------
# Exact Maximum-Weight Bipartite Assignment + Symmetric Stability Check
# ---------------------------------------------------------------------------


def _solve_component_exact(
    project_ids: list[str],
    repo_names: list[str],
    weights: list[list[float]],
    eligible: list[list[bool]],
    comp_p: list[int],
    comp_r: list[int],
    *,
    forbidden_edge: tuple[int, int] | None = None,
    require_matched_p: int | None = None,
) -> tuple[float, list[tuple[int, int]]]:
    """Exact max-weight matching over one bipartite connected component."""
    best_w = -1.0
    best_c = -1
    best_key: tuple[tuple[str, str], ...] = ()
    best_pairs: list[tuple[int, int]] = []

    if len(comp_p) <= _EXACT_BACKTRACK_COMPONENT_LIMIT and len(comp_r) <= _EXACT_BACKTRACK_COMPONENT_LIMIT:
        def _bt(idx: int, used_r: set[int], cur_w: float, cur_pairs: list[tuple[int, int]]) -> None:
            nonlocal best_w, best_c, best_key, best_pairs
            if idx == len(comp_p):
                if require_matched_p is not None and not any(p == require_matched_p for p, _ in cur_pairs):
                    return
                cand_key = tuple(sorted((repo_names[r], project_ids[p]) for p, r in cur_pairs))
                better = False
                if cur_w > best_w + 1e-12:
                    better = True
                elif abs(cur_w - best_w) <= 1e-12:
                    if len(cur_pairs) > best_c:
                        better = True
                    elif len(cur_pairs) == best_c and (not best_key or cand_key < best_key):
                        better = True
                if better:
                    best_w = cur_w
                    best_c = len(cur_pairs)
                    best_key = cand_key
                    best_pairs = list(cur_pairs)
                return

            p_idx = comp_p[idx]
            for r_idx in comp_r:
                if r_idx not in used_r and eligible[p_idx][r_idx]:
                    if forbidden_edge == (p_idx, r_idx):
                        continue
                    used_r.add(r_idx)
                    cur_pairs.append((p_idx, r_idx))
                    _bt(idx + 1, used_r, cur_w + weights[p_idx][r_idx], cur_pairs)
                    cur_pairs.pop()
                    used_r.remove(r_idx)

            if p_idx != require_matched_p:
                _bt(idx + 1, used_r, cur_w, cur_pairs)

        _bt(0, set(), 0.0, [])
        return best_w, best_pairs

    # Polynomial O(N^3) Hungarian fallback for unusually large dense components (> 10 nodes)
    return _solve_hungarian_component(
        project_ids,
        repo_names,
        weights,
        eligible,
        comp_p,
        comp_r,
        forbidden_edge=forbidden_edge,
        require_matched_p=require_matched_p,
    )


def _solve_hungarian_component(
    project_ids: list[str],
    repo_names: list[str],
    weights: list[list[float]],
    eligible: list[list[bool]],
    comp_p: list[int],
    comp_r: list[int],
    *,
    forbidden_edge: tuple[int, int] | None = None,
    require_matched_p: int | None = None,
) -> tuple[float, list[tuple[int, int]]]:
    """Deterministic O(N^3) Kuhn-Munkres max-weight bipartite matching with dummy unmatched slots."""
    np_c = len(comp_p)
    nr_c = len(comp_r)
    # Columns: first nr_c are real repos; next np_c are per-project dummy unmatched slots (weight 0).
    n_cols = nr_c + np_c
    n_dim = max(np_c, n_cols)
    big_neg = -1e9

    # Canonical deterministic ordering for rows/cols so Hungarian tie-break is order-invariant.
    sorted_p = sorted(comp_p, key=lambda idx: project_ids[idx])
    sorted_r = sorted(comp_r, key=lambda idx: repo_names[idx])

    gain: list[list[float]] = [[big_neg] * n_dim for _ in range(n_dim)]
    for i, p_idx in enumerate(sorted_p):
        for j, r_idx in enumerate(sorted_r):
            if eligible[p_idx][r_idx] and forbidden_edge != (p_idx, r_idx):
                gain[i][j] = weights[p_idx][r_idx] + 1e-6
        if p_idx != require_matched_p:
            gain[i][nr_c + i] = 0.0
    for i in range(np_c, n_dim):
        for j in range(n_dim):
            gain[i][j] = 0.0

    max_gain = max(max(row) for row in gain)
    cost = [[max_gain - val for val in row] for row in gain]

    u = [0.0] * (n_dim + 1)
    v = [0.0] * (n_dim + 1)
    p_match = [0] * (n_dim + 1)
    way = [0] * (n_dim + 1)

    for i in range(1, n_dim + 1):
        p_match[0] = i
        j0 = 0
        minv = [float("inf")] * (n_dim + 1)
        used = [False] * (n_dim + 1)
        while True:
            used[j0] = True
            i0 = p_match[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_dim + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_dim + 1):
                if used[j]:
                    u[p_match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p_match[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p_match[j0] = p_match[j1]
            j0 = j1
            if j0 == 0:
                break

    col_to_row = [0] * (n_dim + 1)
    for j in range(1, n_dim + 1):
        if p_match[j] > 0:
            col_to_row[p_match[j]] = j

    pairs: list[tuple[int, int]] = []
    total_w = 0.0
    for i, p_idx in enumerate(sorted_p):
        assigned_col = col_to_row[i + 1] - 1
        if 0 <= assigned_col < nr_c:
            r_idx = sorted_r[assigned_col]
            if not eligible[p_idx][r_idx] or forbidden_edge == (p_idx, r_idx):
                return -1.0, []
            pairs.append((p_idx, r_idx))
            total_w += weights[p_idx][r_idx]
        elif p_idx == require_matched_p:
            return -1.0, []

    return total_w, pairs


def _connected_components(
    n_p: int,
    n_r: int,
    eligible: list[list[bool]],
) -> list[tuple[list[int], list[int]]]:
    """Decompose bipartite graph into deterministic connected components."""
    visited_p = [False] * n_p
    visited_r = [False] * n_r
    components: list[tuple[list[int], list[int]]] = []

    for start_p in range(n_p):
        if visited_p[start_p]:
            continue
        comp_p: list[int] = []
        comp_r: list[int] = []
        queue: list[tuple[str, int]] = [("p", start_p)]
        visited_p[start_p] = True
        while queue:
            kind, idx = queue.pop(0)
            if kind == "p":
                comp_p.append(idx)
                for r_idx in range(n_r):
                    if eligible[idx][r_idx] and not visited_r[r_idx]:
                        visited_r[r_idx] = True
                        queue.append(("r", r_idx))
            else:
                comp_r.append(idx)
                for p_idx in range(n_p):
                    if eligible[p_idx][idx] and not visited_p[p_idx]:
                        visited_p[p_idx] = True
                        queue.append(("p", p_idx))
        comp_p.sort()
        comp_r.sort()
        components.append((comp_p, comp_r))

    return components


def _assign_tier2_bipartite(
    project_ids: list[str],
    repo_names: list[str],
    weights: list[list[float]],
    eligible: list[list[bool]],
    *,
    ambiguity_delta: float = PROVISIONAL_AMBIGUITY_DELTA,
) -> dict[str, tuple[Literal["matched", "ambiguous", "unmatched"], str | None, float | None, str | None]]:
    """Solve global max-weight 1-to-1 matching + symmetric stability ambiguity check."""
    n_p = len(project_ids)
    n_r = len(repo_names)
    assignments: dict[
        str, tuple[Literal["matched", "ambiguous", "unmatched"], str | None, float | None, str | None]
    ] = {}

    for comp_p, comp_r in _connected_components(n_p, n_r, eligible):
        if not comp_r:
            for p_idx in comp_p:
                assignments[project_ids[p_idx]] = ("unmatched", None, None, None)
            continue

        opt_w, opt_pairs = _solve_component_exact(
            project_ids, repo_names, weights, eligible, comp_p, comp_r
        )
        opt_map = dict(opt_pairs)

        for p_idx in comp_p:
            pid = project_ids[p_idx]
            has_any_edge = any(eligible[p_idx][r_idx] for r_idx in comp_r)
            if not has_any_edge:
                assignments[pid] = ("unmatched", None, None, None)
                continue

            if p_idx in opt_map:
                r_idx = opt_map[p_idx]
                alt_w, _ = _solve_component_exact(
                    project_ids,
                    repo_names,
                    weights,
                    eligible,
                    comp_p,
                    comp_r,
                    forbidden_edge=(p_idx, r_idx),
                )
                gap = round(opt_w - alt_w, 6)
                if alt_w >= 0.0 and gap <= ambiguity_delta + 1e-12:
                    assignments[pid] = ("ambiguous", None, gap, repo_names[r_idx])
                else:
                    assignments[pid] = ("matched", repo_names[r_idx], gap, repo_names[r_idx])
            else:
                alt_w, alt_pairs = _solve_component_exact(
                    project_ids,
                    repo_names,
                    weights,
                    eligible,
                    comp_p,
                    comp_r,
                    require_matched_p=p_idx,
                )
                if alt_w >= 0.0:
                    gap = round(opt_w - alt_w, 6)
                    if gap <= ambiguity_delta + 1e-12:
                        alt_r = dict(alt_pairs)[p_idx]
                        assignments[pid] = ("ambiguous", None, gap, repo_names[alt_r])
                    else:
                        assignments[pid] = ("unmatched", None, gap, None)
                else:
                    assignments[pid] = ("unmatched", None, None, None)

    return assignments


# ---------------------------------------------------------------------------
# Public Repository Matching & Combined Pipeline
# ---------------------------------------------------------------------------


def _coerce_repo_inputs(repos: Sequence[RepoInput | Mapping[str, Any]]) -> list[RepoInput]:
    parsed: list[RepoInput] = []
    for item in repos:
        if isinstance(item, RepoInput):
            parsed.append(item)
        else:
            parsed.append(RepoInput.model_validate(dict(item)))
    # Sort deterministically by repo name so input permutation never alters results.
    parsed.sort(key=lambda r: (r.name, r.url, r.path))
    return parsed


def _coerce_profiles_map(
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile],
) -> dict[str, ProjectProfile]:
    if isinstance(profiles, Mapping):
        return {name: prof for name, prof in profiles.items()}
    return {prof.repo_name: prof for prof in profiles}


def match_projects_to_repos(
    extracted_projects: Sequence[ExtractedProjectRecord],
    repos: Sequence[RepoInput | Mapping[str, Any]],
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile],
    *,
    parse_results: Mapping[str, RepoParseResult] | None = None,
    readme_titles: Mapping[str, str | None] | None = None,
    ambiguity_delta: float = PROVISIONAL_AMBIGUITY_DELTA,
    mt01_fallback_used: bool = False,
    mt01_error_reason: str | None = None,
    resume_truncated: bool = False,
    truncation_reason: str | None = None,
    injection_signals: Sequence[str] = (),
    provenance_warnings: Sequence[str] = (),
) -> ProjectMatchResult:
    """Match extracted resume projects deterministically 1-to-1 against Phase 2 repos."""
    ordered_repos = _coerce_repo_inputs(repos)
    profile_by_name = _coerce_profiles_map(profiles)
    parse_map = parse_results or {}
    explicit_readmes = readme_titles or {}

    repo_by_norm_url: dict[str, str] = {}
    repo_meta: dict[str, dict[str, Any]] = {}
    for repo in ordered_repos:
        norm_u, _host, _slug = normalize_repo_url(repo.url)
        if norm_u is not None and norm_u not in repo_by_norm_url:
            repo_by_norm_url[norm_u] = repo.name

        prof = profile_by_name.get(repo.name)
        if repo.name in explicit_readmes:
            raw_title = explicit_readmes[repo.name]
            r_title = (
                extract_meaningful_readme_title(f"# {raw_title}")
                if raw_title and not raw_title.lstrip().startswith("#")
                else extract_meaningful_readme_title(raw_title or "")
            )
        else:
            r_title = _read_readme_title_from_repo(repo.path)

        langs = {k.lower() for k in prof.repository.languages} if prof is not None else set()
        spec_tokens = (
            _extract_repo_specific_tokens(prof, parse_map.get(repo.name))
            if prof is not None
            else set()
        )
        build_status: BuildStatus = (
            prof.repository.build.status if prof is not None else "unknown"
        )
        repo_meta[repo.name] = {
            "readme_title": r_title,
            "languages": langs,
            "specific_tokens": spec_tokens,
            "build_status": build_status,
        }

    # Tier 1: Explicit normalized URL matching & duplicate-URL conflict detection
    url_claims: dict[str, list[str]] = {}
    per_project_url_outcome: dict[str, tuple[str | None, list[str], bool]] = {}
    for proj in extracted_projects:
        matched_repo, url_reasons, block_tier2 = _classify_project_urls(
            proj.urls, repo_by_norm_url
        )
        per_project_url_outcome[proj.project_id] = (matched_repo, url_reasons, block_tier2)
        if matched_repo is not None:
            url_claims.setdefault(matched_repo, []).append(proj.project_id)

    tier1_locked_projects: dict[str, str] = {}
    tier1_locked_repos: set[str] = set()
    tier1_ambiguous_projects: dict[str, str] = {}

    for repo_name, claiming_pids in sorted(url_claims.items()):
        if len(claiming_pids) == 1:
            pid = claiming_pids[0]
            tier1_locked_projects[pid] = repo_name
            tier1_locked_repos.add(repo_name)
        else:
            for pid in claiming_pids:
                tier1_ambiguous_projects[pid] = repo_name

    # Tier 2: Eligible unassigned (project, repo) scoring
    tier2_projects = [
        proj
        for proj in extracted_projects
        if proj.project_id not in tier1_locked_projects
        and proj.project_id not in tier1_ambiguous_projects
        and not per_project_url_outcome[proj.project_id][2]
    ]
    tier2_repos = [r for r in ordered_repos if r.name not in tier1_locked_repos]

    t2_pids = [p.project_id for p in tier2_projects]
    t2_rnames = [r.name for r in tier2_repos]
    n_p = len(t2_pids)
    n_r = len(t2_rnames)
    weights: list[list[float]] = [[0.0] * n_r for _ in range(n_p)]
    eligible: list[list[bool]] = [[False] * n_r for _ in range(n_p)]
    pair_details: dict[tuple[str, str], dict[str, Any]] = {}

    for p_idx, proj in enumerate(tier2_projects):
        proj_text = " ".join([proj.raw_title, *(b.text for b in proj.bullets)])
        _, p_spec_tokens, p_langs = _extract_project_tech_tokens(proj_text)
        p_spec_tokens |= {t for t in proj.technologies if t not in _GENERIC_TECH_TOKENS}
        for tok in proj.technologies:
            if tok in _LANGUAGE_ALIASES:
                p_langs.add(_LANGUAGE_ALIASES[tok])

        for r_idx, repo in enumerate(tier2_repos):
            meta = repo_meta[repo.name]
            name_sim = compute_name_similarity(proj.raw_title, repo.name)
            readme_title = meta["readme_title"]
            readme_sim = (
                compute_readme_title_similarity(proj.raw_title, readme_title)
                if readme_title
                else 0.0
            )
            title_anchor = max(name_sim, readme_sim)

            r_spec = meta["specific_tokens"]
            tech_sim = (
                len(p_spec_tokens & r_spec) / max(1, min(len(p_spec_tokens), len(r_spec)))
                if (p_spec_tokens and r_spec)
                else 0.0
            )
            score = round(
                PROVISIONAL_ANCHOR_WEIGHT * title_anchor + PROVISIONAL_TECH_WEIGHT * tech_sim,
                6,
            )

            r_langs: set[str] = meta["languages"]
            lang_mismatch = bool(p_langs and r_langs and not (p_langs & r_langs))
            is_elig = (
                title_anchor >= PROVISIONAL_TITLE_ANCHOR_MIN
                and score >= PROVISIONAL_MATCH_SCORE_MIN
            )
            weights[p_idx][r_idx] = score if is_elig else 0.0
            eligible[p_idx][r_idx] = is_elig
            pair_details[(proj.project_id, repo.name)] = {
                "name_sim": round(name_sim, 4),
                "readme_sim": round(readme_sim, 4),
                "title_anchor": round(title_anchor, 4),
                "tech_sim": round(tech_sim, 4),
                "score": score,
                "lang_mismatch": lang_mismatch,
                "claimed_langs": sorted(p_langs),
                "repo_langs": sorted(r_langs),
                "readme_title": readme_title,
            }

    tier2_assignments = _assign_tier2_bipartite(
        t2_pids,
        t2_rnames,
        weights,
        eligible,
        ambiguity_delta=ambiguity_delta,
    )

    # Assemble final MatchedProjectRecord & Project objects in original resume order
    matched_records: list[MatchedProjectRecord] = []
    model_projects: list[Project] = []
    matched_scores: list[float] = []
    matched_count = 0
    ambiguous_count = 0
    unmatched_count = 0

    for proj in extracted_projects:
        pid = proj.project_id
        _url_repo, url_reasons, block_tier2 = per_project_url_outcome[pid]
        proj_text = " ".join([proj.raw_title, *(b.text for b in proj.bullets)])
        _, _, p_langs = _extract_project_tech_tokens(proj_text)
        for tok in proj.technologies:
            if tok in _LANGUAGE_ALIASES:
                p_langs.add(_LANGUAGE_ALIASES[tok])

        reasons: list[str] = list(url_reasons)
        readme_title_out: str | None = None
        lang_mismatch = False
        assignment_gap: float | None = None
        match_status: Literal["matched", "ambiguous", "unmatched"] = "unmatched"
        assigned_repo: str | None = None
        match_score = 0.0
        build_status: BuildStatus = "unknown"

        if pid in tier1_locked_projects:
            assigned_repo = tier1_locked_projects[pid]
            meta = repo_meta[assigned_repo]
            match_status = "matched"
            match_score = 1.0
            build_status = meta["build_status"]
            readme_title_out = meta["readme_title"]
            r_langs = meta["languages"]
            if p_langs and r_langs and not (p_langs & r_langs):
                lang_mismatch = True
                reasons.append(
                    f"language_mismatch:resume={sorted(p_langs)} vs repo={sorted(r_langs)}"
                )
            matched_count += 1
            matched_scores.append(match_score)
        elif pid in tier1_ambiguous_projects:
            contested = tier1_ambiguous_projects[pid]
            match_status = "ambiguous"
            reasons.append(f"url_duplicate_claim_conflict:{contested}")
            ambiguous_count += 1
        elif block_tier2:
            match_status = "unmatched"
            reasons.append("tier2_blocked_by_valid_unrelated_url")
            unmatched_count += 1
        else:
            t2_status, t2_repo, t2_gap, t2_best_cand = tier2_assignments.get(
                pid, ("unmatched", None, None, None)
            )
            match_status = t2_status
            assignment_gap = t2_gap
            if t2_status == "matched" and t2_repo is not None:
                assigned_repo = t2_repo
                meta = repo_meta[assigned_repo]
                det = pair_details[(pid, assigned_repo)]
                match_score = det["score"]
                build_status = meta["build_status"]
                readme_title_out = det["readme_title"]
                reasons.append(
                    "tier2_structural_match:"
                    f"anchor={det['title_anchor']}(name={det['name_sim']},readme={det['readme_sim']}),"
                    f"tech={det['tech_sim']},provisional_uncalibrated"
                )
                if det["lang_mismatch"]:
                    lang_mismatch = True
                    reasons.append(
                        f"language_mismatch:resume={det['claimed_langs']} vs repo={det['repo_langs']}"
                    )
                matched_count += 1
                matched_scores.append(match_score)
            elif t2_status == "ambiguous":
                if t2_best_cand is not None:
                    det = pair_details.get((pid, t2_best_cand))
                    if det is not None:
                        match_score = det["score"]
                        readme_title_out = det["readme_title"]
                    reasons.append(
                        f"ambiguous_assignment:best={t2_best_cand},gap={t2_gap},delta={ambiguity_delta}_provisional"
                    )
                ambiguous_count += 1
            else:
                # Report strongest rejected score if any repo was evaluated, for auditability
                best_rejected = max(
                    (
                        pair_details[(pid, r.name)]["score"]
                        for r in tier2_repos
                        if (pid, r.name) in pair_details
                    ),
                    default=0.0,
                )
                match_score = best_rejected
                reasons.append("below_provisional_match_threshold")
                unmatched_count += 1

        if proj.truncated_provenance:
            reasons.append("truncated_resume_provenance")

        project_model = Project(
            project_id=pid,
            name=proj.unique_name,
            source_span=proj.source_span,
            technologies=list(proj.technologies),
            repo_name=assigned_repo,
            match_score=match_score,
            match_reasons=reasons,
            match_status=match_status,
            relevance_score=0.0,
            relevance_rank=0,
            build_status=build_status,
        )
        model_projects.append(project_model)
        matched_records.append(
            MatchedProjectRecord(
                project=project_model,
                extracted=proj,
                readme_title=readme_title_out,
                language_mismatch=lang_mismatch,
                assignment_gap=assignment_gap,
            )
        )

    avg_score = round(sum(matched_scores) / len(matched_scores), 4) if matched_scores else 0.0
    h01_record = REGISTRY.build_record(
        "H-01",
        raw_value=avg_score,
        verdict_text=(
            f"{matched_count}/{len(extracted_projects)} project(s) matched "
            f"({ambiguous_count} ambiguous, {unmatched_count} unmatched; provisional uncalibrated rule)"
        ),
    )

    return ProjectMatchResult(
        projects=tuple(matched_records),
        model_projects=tuple(model_projects),
        mt01_fallback_used=mt01_fallback_used,
        mt01_error_reason=mt01_error_reason,
        resume_truncated=resume_truncated,
        truncation_reason=truncation_reason,
        injection_signals=tuple(injection_signals),
        h01_heuristic=h01_record,
        provenance_warnings=tuple(provenance_warnings),
    )


def extract_and_match_projects(
    resume_input: IngestionResult | tuple[SegmentedResume, ScrubbedResume] | str,
    repos: Sequence[RepoInput | Mapping[str, Any]],
    profiles: Sequence[ProjectProfile] | Mapping[str, ProjectProfile],
    *,
    gateway: LLMGateway | None = None,
    validation_context: ValidationContext | None = None,
    parse_results: Mapping[str, RepoParseResult] | None = None,
    readme_titles: Mapping[str, str | None] | None = None,
    ambiguity_delta: float = PROVISIONAL_AMBIGUITY_DELTA,
) -> ProjectMatchResult:
    """Run T-3.1 end-to-end: extract resume projects and match 1-to-1 to Phase 2 repos."""
    (
        extracted,
        mt01_fallback_used,
        mt01_error_reason,
        resume_truncated,
        truncation_reason,
        injection_signals,
        provenance_warnings,
    ) = extract_resume_projects(
        resume_input,
        gateway=gateway,
        validation_context=validation_context,
    )
    return match_projects_to_repos(
        extracted,
        repos,
        profiles,
        parse_results=parse_results,
        readme_titles=readme_titles,
        ambiguity_delta=ambiguity_delta,
        mt01_fallback_used=mt01_fallback_used,
        mt01_error_reason=mt01_error_reason,
        resume_truncated=resume_truncated,
        truncation_reason=truncation_reason,
        injection_signals=injection_signals,
        provenance_warnings=provenance_warnings,
    )


__all__ = [
    "PROVISIONAL_AMBIGUITY_DELTA",
    "PROVISIONAL_ANCHOR_WEIGHT",
    "PROVISIONAL_MATCH_SCORE_MIN",
    "PROVISIONAL_TECH_WEIGHT",
    "PROVISIONAL_TITLE_ANCHOR_MIN",
    "ExtractedProjectRecord",
    "MatchedProjectRecord",
    "ProjectMatchResult",
    "ResumeBulletSpan",
    "compute_name_similarity",
    "compute_readme_title_similarity",
    "extract_and_match_projects",
    "extract_meaningful_readme_title",
    "extract_resume_projects",
    "match_projects_to_repos",
    "normalize_repo_url",
]
