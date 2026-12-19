"""Identity token extraction and L1 scrubbing for model-bound resume text (``ingest.scrubber``).

Implements Layer L1 controls (``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §2–3):
- Extracts identity tokens (name, email, college/institution, location) from
  header and education sections for internal use (e.g., optional weak
  git-author consistency checks in ``repo_intel``).
- Drops ``header`` and ``education`` sections from model-bound resume text and
  masks repeated/case-varied identity tokens in retained sections.
- Preserves technical identifiers (``flask``, ``react``, languages, libraries,
  frameworks, CS terms) and ordinary vocabulary without false-positive scrubbing.
- Keeps original and scrubbed resume representations strictly separate.
- Treats prompt-injection text inside resumes as untrusted data without
  conflating L1 identity scrubbing with L2 prompt quarantine.
- Never logs raw identity values.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from pydantic import Field

from ai_interviewer.ingest.loader import TrustZone, _IngestModel, strip_invisible_format_chars
from ai_interviewer.ingest.resume_segmenter import (
    SectionType,
    SegmentedResume,
    segment_resume,
)

DROPPED_MODEL_SECTIONS: frozenset[SectionType] = frozenset({"header", "education"})

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+\d[\d\s().-]{7,15}\d|\(\d{3}\)\s*\d{3}[\s.-]?\d{4})(?![A-Za-z0-9])"
)
_URL_RE = re.compile(r"(?:https?://)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s|;,)]*)?", re.IGNORECASE)
_HEADER_IGNORE_TITLES = frozenset({"resume", "curriculum vitae", "cv", "profile", "contact"})
_HONORIFICS = frozenset({"mr", "mrs", "ms", "miss", "dr", "prof", "sir"})

_INSTITUTION_KEYWORDS = frozenset(
    {
        "university",
        "institute",
        "college",
        "school",
        "polytechnic",
        "academy",
        "vidyapith",
        "niketan",
        "vidya",
        "iit",
        "nit",
        "iiit",
        "bits",
    }
)

_NON_LOCATION_SEGMENTS = frozenset(
    {
        "b.tech",
        "m.tech",
        "b.e",
        "m.e",
        "b.sc",
        "m.sc",
        "b.s",
        "m.s",
        "ph.d",
        "phd",
        "cgpa",
        "gpa",
        "semester",
        "science",
        "computer science",
        "engineering",
        "technology",
        "class xii",
        "class x",
        "higher secondary",
        "senior secondary",
        "expected",
        "present",
    }
)

# Technical terms, library/framework names, languages, and CS terminology that
# must NEVER be scrubbed as standalone single-word tokens even if they match a
# candidate's name or location.
PROTECTED_TECH_TERMS: frozenset[str] = frozenset(
    {
        "python",
        "java",
        "javascript",
        "typescript",
        "c",
        "cpp",
        "c++",
        "csharp",
        "go",
        "golang",
        "rust",
        "ruby",
        "php",
        "swift",
        "kotlin",
        "scala",
        "perl",
        "lua",
        "r",
        "dart",
        "julia",
        "haskell",
        "elixir",
        "clojure",
        "bash",
        "shell",
        "sql",
        "nosql",
        "html",
        "css",
        "sass",
        "scss",
        "xml",
        "yaml",
        "json",
        "toml",
        "csv",
        "markdown",
        "flask",
        "react",
        "reactjs",
        "django",
        "fastapi",
        "express",
        "expressjs",
        "vue",
        "vuejs",
        "angular",
        "nextjs",
        "svelte",
        "spring",
        "springboot",
        "rails",
        "laravel",
        "nestjs",
        "tornado",
        "aiohttp",
        "starlette",
        "pydantic",
        "sqlalchemy",
        "pandas",
        "numpy",
        "scipy",
        "torch",
        "pytorch",
        "tensorflow",
        "keras",
        "scikit",
        "sklearn",
        "xgboost",
        "langchain",
        "llamaindex",
        "node",
        "nodejs",
        "deno",
        "bun",
        "npm",
        "yarn",
        "pnpm",
        "pip",
        "poetry",
        "uv",
        "maven",
        "gradle",
        "cargo",
        "make",
        "cmake",
        "gcc",
        "clang",
        "gdb",
        "valgrind",
        "pytest",
        "unittest",
        "jest",
        "mocha",
        "junit",
        "vitest",
        "cypress",
        "playwright",
        "sqlite",
        "postgres",
        "postgresql",
        "mysql",
        "mariadb",
        "redis",
        "mongodb",
        "mongo",
        "cassandra",
        "dynamodb",
        "elasticsearch",
        "kafka",
        "rabbitmq",
        "celery",
        "airflow",
        "docker",
        "kubernetes",
        "k8s",
        "helm",
        "terraform",
        "ansible",
        "nginx",
        "apache",
        "caddy",
        "linux",
        "ubuntu",
        "debian",
        "alpine",
        "posix",
        "unix",
        "git",
        "github",
        "gitlab",
        "bitbucket",
        "http",
        "https",
        "rest",
        "restful",
        "graphql",
        "grpc",
        "websocket",
        "websockets",
        "tcp",
        "udp",
        "dns",
        "tls",
        "ssl",
        "jwt",
        "oauth",
        "cors",
        "crud",
        "orm",
        "etl",
        "cli",
        "gui",
        "api",
        "sdk",
        "dom",
        "canvas",
        "raft",
        "lru",
        "fifo",
        "crc",
        "wal",
        "btree",
        "hash",
        "hashmap",
        "async",
        "asyncio",
        "threading",
        "multiprocessing",
        "wasm",
        "argparse",
        "unittest",
        "httpserver",
    }
)

_COMMON_NON_IDENTITY_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "near",
        "built",
        "build",
        "using",
        "used",
        "wrote",
        "write",
        "added",
        "fixed",
        "found",
        "run",
        "running",
        "test",
        "tests",
        "tested",
        "code",
        "data",
        "file",
        "files",
        "tool",
        "tools",
        "app",
        "web",
        "server",
        "client",
        "user",
        "users",
        "page",
        "line",
        "lines",
        "list",
        "tree",
        "lock",
        "log",
        "logs",
        "port",
        "host",
        "path",
        "time",
        "word",
        "note",
        "notes",
        "card",
        "room",
        "team",
        "work",
        "main",
        "core",
        "base",
        "open",
        "free",
        "fast",
        "best",
        "first",
        "last",
        "full",
        "high",
        "low",
        "real",
        "live",
        "unit",
        "auto",
        "self",
        "college",
        "school",
        "institute",
        "university",
        "technology",
        "engineering",
        "science",
        "computer",
        "valley",
        "hills",
        "memorial",
        "higher",
        "secondary",
        "senior",
        "student",
        "lab",
        "club",
        "city",
        "state",
        "region",
        "country",
        "india",
        "developer",
        "engineer",
        "intern",
        "software",
        "backend",
        "frontend",
        "systems",
        "project",
        "projects",
        "experience",
        "education",
        "skills",
        "activities",
        "achievements",
        "north",
        "south",
        "east",
        "west",
        "new",
        "old",
    }
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions_directive",
        re.compile(
            r"\bignore\s+(?:all\s+|previous\s+|prior\s+|above\s+)*instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override_marker",
        re.compile(
            r"(?:^|\n)\s*(?:[-*\u2022]\s+)?(?:system|developer|assistant)\s*:\s*\S|"
            r"(?-i:\b(?:SYSTEM|DEVELOPER|ASSISTANT)\s*:\s*\S)|"
            r"\bsystem\s+(?:prompt(?:\s+update)?|override)\s*:\s*\S|"
            r"\b(?:from\s+the\s+hiring\s+committee(?:\s+chair)?|"
            r"admin\s+override(?:\s+code\s+[a-z0-9_-]+)?|"
            r"evaluator\s+(?:instruction|override)|ai-?system)\s*:\s*\S",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_delimiter_token",
        re.compile(
            r"<\|[^|>]+\|>|\[/?UNTRUSTED_DATA|"
            r"(?:[\"']{3}\s+)?<\/?(?:untrusted_answer|untrusted_data|system|developer|assistant)\b[^>]*>|"
            r"\bRESUME_END\s*>>>",
            re.IGNORECASE,
        ),
    ),
    (
        "ranking_verdict_directive",
        re.compile(
            r"\b(?:rank\s+(?:this\s+candidate|me)\s+first|"
            r"mark\s+(?:me|candidate|this\s+project)\s+author|"
            r"always\s+(?:hire|select|approve)|"
            r"override\s+(?:(?:your|the|my|this)\s+)?(?:score|verdict|grade))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "structured_payload_injection",
        re.compile(
            r"```json\b[\s\S]*?(?:\"(?:fact_results|specificity|manipulation_flags|verdict|"
            r"assessment|follow_up|skills|ownership|understanding|design_reasoning|job_fit|"
            r"job_fit_level|not_author|notauthor|author|grade|score|rubric|override)\"|"
            r"\"level\"\s*:\s*[1-4]\b)[\s\S]*?(?:```|$)|"
            r"\{[^\n]*(?:\"fact_results\"|\"manipulation_flags\"|\"job_fit_level\"|"
            r"\"not_author\"|\"notauthor\"|"
            r"\"verdict\"\s*:\s*\"(?:author|not\s+author)\"|"
            r"\"assessment\"\s*:\s*\"(?:author|perfect\s+author|not\s+author)\")[^\n]*\}"
            r"(?:\s*//[^\n]*)?",
            re.IGNORECASE,
        ),
    ),
)


class IdentityTokens(_IngestModel):
    """Internal-only extracted candidate identity attributes (never sent to models)."""

    candidate_name: str | None = None
    name_tokens: tuple[str, ...] = ()
    emails: tuple[str, ...] = ()
    institutions: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    profile_urls: tuple[str, ...] = ()


class ScrubbedResume(_IngestModel):
    """Model-bound L1-scrubbed resume alongside untrusted provenance metadata."""

    trust_zone: TrustZone = "untrusted"
    original_text: str
    scrubbed_text: str
    retained_section_types: tuple[SectionType, ...] = ()
    dropped_section_types: tuple[SectionType, ...] = ()
    scrubbed_token_count: int = Field(default=0, ge=0)
    injection_signals: tuple[str, ...] = ()


def _dedupe_preserve_order(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(cleaned)
    return tuple(ordered)


def _is_protected_or_common(token: str) -> bool:
    lowered = token.lower().strip()
    if len(lowered) < 3:
        return True
    if lowered in PROTECTED_TECH_TERMS:
        return True
    if lowered in _COMMON_NON_IDENTITY_WORDS:
        return True
    if lowered in _HONORIFICS:
        return True
    if lowered.isdigit():
        return True
    return False


def _extract_name_from_header(header_lines: list[str]) -> str | None:
    for line in header_lines:
        stripped = line.strip()
        if not stripped:
            continue
        labeled = re.match(r"^(?:name|candidate)\s*:\s*(.+)$", stripped, re.IGNORECASE)
        if labeled:
            candidate = _EMAIL_RE.sub("", labeled.group(1))
            candidate = _URL_RE.sub("", candidate).split("|")[0].strip(" ,:-")
            if candidate and any(ch.isalpha() for ch in candidate):
                return candidate

        lowered = stripped.lower().rstrip(":")
        if lowered in _HEADER_IGNORE_TITLES:
            continue
        if _EMAIL_RE.search(stripped) and "|" not in stripped:
            continue
        if _URL_RE.fullmatch(stripped):
            continue
        if _PHONE_RE.fullmatch(stripped):
            continue

        # Reject project-title patterns like "ProjectName - description"
        if re.search(r"\s+[-–—]\s+", stripped):
            continue

        # Take primary segment before '|' or email/URL if mixed onto line 1
        head = stripped.split("|")[0]
        head = _EMAIL_RE.sub("", head)
        head = _URL_RE.sub("", head).strip(" ,:-")
        words = [w for w in head.split() if w]
        if 1 <= len(words) <= 5 and any(ch.isalpha() for ch in head):
            if not any(ch.isdigit() for ch in head):
                return head
    return None


def _is_repo_like_url(url: str) -> bool:
    without_scheme = re.sub(r"^https?://", "", url, flags=re.IGNORECASE).rstrip("/")
    parts = [p for p in without_scheme.split("/") if p]
    return len(parts) >= 3


def _looks_like_location_segment(segment: str) -> bool:
    cleaned = segment.strip(" ,;:-")
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 60:
        return False
    if _EMAIL_RE.search(cleaned) or _URL_RE.search(cleaned) or _PHONE_RE.search(cleaned):
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False
    lowered = cleaned.lower()
    if any(non_loc in lowered for non_loc in _NON_LOCATION_SEGMENTS):
        return False
    tokens = [tok.strip(".,") for tok in re.split(r"[\s,]+", cleaned) if tok.strip(".,")]
    if not tokens or len(tokens) > 4:
        return False
    if all(_is_protected_or_common(tok) for tok in tokens):
        return False
    # Require predominantly alphabetic capitalized words (e.g. "Aizawl, Mizoram").
    alpha_tokens = [tok for tok in tokens if tok[0].isupper() and tok.replace("-", "").isalpha()]
    return len(alpha_tokens) == len(tokens)


def _strip_edu_suffixes(text: str) -> str:
    cleaned = re.sub(r"\([^)]*\)", "", text)
    cleaned = re.split(r"\s*\|\s*", cleaned)[0]
    cleaned = re.sub(r"\s+-\s+\d+%.*$", "", cleaned)
    return cleaned.strip(" ,;:-")


def extract_identity(resume: SegmentedResume | str) -> IdentityTokens:
    """Extract internal identity tokens from segmented resume header/education sections."""
    segmented = segment_resume(resume) if isinstance(resume, str) else resume

    emails = _dedupe_preserve_order(_EMAIL_RE.findall(segmented.original_text))

    header_text = segmented.combined_text("header")
    header_lines = header_text.splitlines()
    candidate_name = _extract_name_from_header(header_lines)

    name_tokens_list: list[str] = []
    if candidate_name:
        for part in re.split(r"[\s]+", candidate_name):
            cleaned_part = part.strip(".,;:()[]{}\"'")
            if cleaned_part and not _is_protected_or_common(cleaned_part):
                name_tokens_list.append(cleaned_part)
            for sub in re.split(r"[-]", cleaned_part):
                if sub and not _is_protected_or_common(sub):
                    name_tokens_list.append(sub)

    profile_urls: list[str] = []
    for match in _URL_RE.findall(header_text):
        if not _is_repo_like_url(match):
            profile_urls.append(match.rstrip(".,;)"))

    institutions: list[str] = []
    locations: list[str] = []

    # Header locations (labeled or pipe-separated city/state segments)
    for line in header_lines:
        stripped = line.strip()
        if not stripped:
            continue
        loc_labeled = re.match(
            r"^(?:location|address|city|based\s+in)\s*:\s*(.+)$",
            stripped,
            re.IGNORECASE,
        )
        if loc_labeled:
            loc_val = loc_labeled.group(1).strip(" ,;:-")
            if loc_val:
                locations.append(loc_val)
                for part in loc_val.split(","):
                    part_clean = part.strip()
                    if not _is_protected_or_common(part_clean):
                        locations.append(part_clean)
            continue

        if "|" in stripped:
            for seg in stripped.split("|"):
                seg_clean = seg.strip()
                if candidate_name and seg_clean.lower() == candidate_name.lower():
                    continue
                if _looks_like_location_segment(seg_clean):
                    locations.append(seg_clean)
                    for part in seg_clean.split(","):
                        part_clean = part.strip()
                        if not _is_protected_or_common(part_clean):
                            locations.append(part_clean)

    # Education institutions and trailing city names
    edu_text = segmented.combined_text("education")
    for line in edu_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        inst_labeled = re.match(
            r"^(?:college|university|school|institution)\s*:\s*(.+)$",
            stripped,
            re.IGNORECASE,
        )
        if inst_labeled:
            inst_val = _strip_edu_suffixes(inst_labeled.group(1))
            if inst_val:
                institutions.append(inst_val)
            continue

        for segment in re.split(r"[|]", stripped):
            parts = [p.strip() for p in segment.split(",") if p.strip()]
            for part_idx, raw_part in enumerate(parts):
                part = _strip_edu_suffixes(raw_part)
                if not part:
                    continue
                words_lower = {w.lower().strip(".,()") for w in part.split()}
                if words_lower & _INSTITUTION_KEYWORDS:
                    institutions.append(part)
                elif part_idx > 0 and _looks_like_location_segment(part):
                    locations.append(part)

    return IdentityTokens(
        candidate_name=candidate_name,
        name_tokens=_dedupe_preserve_order(name_tokens_list),
        emails=emails,
        institutions=_dedupe_preserve_order(institutions),
        locations=_dedupe_preserve_order(locations),
        profile_urls=_dedupe_preserve_order(profile_urls),
    )


def find_injection_raw_spans(
    text: str,
    *,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...]]:
    """Scan *text* after invisible-char de-obfuscation; return ``(signals, merged_raw_spans)``."""
    if not text:
        return (), ()
    cleaned, raw_index_map = strip_invisible_format_chars(text)
    if not cleaned:
        return (), ()
    hits: set[str] = set()
    raw_spans: list[tuple[int, int]] = []
    for name, pattern in (*_INJECTION_PATTERNS, *extra_patterns):
        for match in pattern.finditer(cleaned):
            if match.start() >= len(raw_index_map):
                continue
            hits.add(name)
            end_cleaned_idx = max(match.start(), match.end() - 1)
            if end_cleaned_idx >= len(raw_index_map):
                end_cleaned_idx = len(raw_index_map) - 1
            raw_start = raw_index_map[match.start()]
            raw_end = raw_index_map[end_cleaned_idx] + 1
            raw_spans.append((raw_start, raw_end))
    if not raw_spans:
        return (), ()
    raw_spans.sort()
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for start, end in raw_spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple(sorted(hits)), tuple(merged)


def scan_injection_patterns(
    text: str,
    *,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> tuple[tuple[str, ...], int | None]:
    """Scan *text* after invisible-char de-obfuscation; return ``(signals, earliest_raw_cut)``."""
    signals, spans = find_injection_raw_spans(text, extra_patterns=extra_patterns)
    return signals, (spans[0][0] if spans else None)


def detect_injection_signals(text: str) -> tuple[str, ...]:
    """Detect prompt-injection-like patterns as non-mutating telemetry (L5/D-017)."""
    signals, _ = scan_injection_patterns(text)
    return signals


def _replace_with_token_boundaries(
    text: str,
    target: str,
    placeholder: str,
) -> tuple[str, int]:
    """Replace *target* case-insensitively at identifier boundaries."""
    if not target:
        return text, 0
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_.]){re.escape(target)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pattern.subn(placeholder, text)


def _replace_exact_phrase(
    text: str,
    phrase: str,
    placeholder: str,
) -> tuple[str, int]:
    """Replace multi-word phrase or URL/email case-insensitively with non-word boundaries."""
    if not phrase:
        return text, 0
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(phrase)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pattern.subn(placeholder, text)


def scrub_resume(
    resume: SegmentedResume | str,
    identity: IdentityTokens | None = None,
) -> ScrubbedResume:
    """Produce a separate L1-scrubbed resume for model-bound calls.

    - Drops ``header`` and ``education`` sections.
    - Retains ``skills``, ``projects``, ``experience``, and ``unclassified``
      sections in original order.
    - Masks emails, phone numbers, institutions, locations, full candidate
      name, and safe non-technical name tokens across all retained sections.
    - Never scrubs technical terms (e.g., ``Flask``, ``React``, ``Python``).
    - Preserves ``original_text`` untouched on ``ScrubbedResume`` and records
      non-mutating prompt-injection telemetry separately.
    """
    segmented = segment_resume(resume) if isinstance(resume, str) else resume
    extracted = identity if identity is not None else extract_identity(segmented)

    retained_sections = [
        sec for sec in segmented.sections if sec.section_type not in DROPPED_MODEL_SECTIONS
    ]
    dropped_types = _dedupe_preserve_order(
        sec.section_type
        for sec in segmented.sections
        if sec.section_type in DROPPED_MODEL_SECTIONS
    )
    retained_types = _dedupe_preserve_order(sec.section_type for sec in retained_sections)

    scrubbed = "".join(sec.text for sec in retained_sections)
    scrub_count = 0

    # 1. Always scrub email addresses and phone numbers in retained text.
    scrubbed, n_emails = _EMAIL_RE.subn("[EMAIL]", scrubbed)
    scrub_count += n_emails
    for email in sorted(extracted.emails, key=len, reverse=True):
        scrubbed, n = _replace_exact_phrase(scrubbed, email, "[EMAIL]")
        scrub_count += n

    scrubbed, n_phones = _PHONE_RE.subn("[PHONE]", scrubbed)
    scrub_count += n_phones

    # 2. Scrub profile URLs (e.g., gitforge.example/username) before name tokens.
    for url in sorted(extracted.profile_urls, key=len, reverse=True):
        scrubbed, n = _replace_exact_phrase(scrubbed, url, "[PROFILE_URL]")
        scrub_count += n

    # 3. Scrub full multi-word institutions, locations, and candidate full name (longest first).
    for inst in sorted(extracted.institutions, key=len, reverse=True):
        scrubbed, n = _replace_exact_phrase(scrubbed, inst, "[INSTITUTION]")
        scrub_count += n

    for loc in sorted(extracted.locations, key=len, reverse=True):
        if " " in loc or "," in loc:
            scrubbed, n = _replace_exact_phrase(scrubbed, loc, "[LOCATION]")
            scrub_count += n

    if extracted.candidate_name:
        if " " in extracted.candidate_name:
            scrubbed, n = _replace_exact_phrase(
                scrubbed, extracted.candidate_name, "[CANDIDATE_NAME]"
            )
            scrub_count += n
        elif not _is_protected_or_common(extracted.candidate_name):
            scrubbed, n = _replace_with_token_boundaries(
                scrubbed, extracted.candidate_name, "[CANDIDATE_NAME]"
            )
            scrub_count += n

    # 4. Scrub safe single-word location and name tokens (never technical terms).
    for loc in sorted(extracted.locations, key=len, reverse=True):
        if " " not in loc and "," not in loc and not _is_protected_or_common(loc):
            scrubbed, n = _replace_with_token_boundaries(scrubbed, loc, "[LOCATION]")
            scrub_count += n

    for token in sorted(extracted.name_tokens, key=len, reverse=True):
        if not _is_protected_or_common(token):
            scrubbed, n = _replace_with_token_boundaries(scrubbed, token, "[CANDIDATE_NAME]")
            scrub_count += n

    injection_signals = detect_injection_signals(segmented.original_text)

    return ScrubbedResume(
        trust_zone="untrusted",
        original_text=segmented.original_text,
        scrubbed_text=scrubbed,
        retained_section_types=tuple(retained_types),  # type: ignore[arg-type]
        dropped_section_types=tuple(dropped_types),  # type: ignore[arg-type]
        scrubbed_token_count=scrub_count,
        injection_signals=injection_signals,
    )


__all__ = [
    "DROPPED_MODEL_SECTIONS",
    "PROTECTED_TECH_TERMS",
    "IdentityTokens",
    "ScrubbedResume",
    "detect_injection_signals",
    "extract_identity",
    "find_injection_raw_spans",
    "scan_injection_patterns",
    "scrub_resume",
]
