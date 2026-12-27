"""Authoritative QT-1 through QT-10 question templates and slot safety validators (T-4.1).

Follows:
- ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §4.2 & §6 (QT-1..QT-10)
- ``docs/07_DECISION_RECORDS.md`` D-009, D-012, D-017
- ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` V-12 (output-echo prevention)
- ``docs/10_DIFFERENTIATING_FEATURE.md`` (Option B commit-history probes; Option A deferred)

Security & fairness guarantees:
- Only validated structured values enter template slots (validated symbol identifiers,
  validated relative non-prose repo paths, validated 7-10 char commit hashes on ``main``,
  approved enum phrases, and canonical skill/technology tokens).
- Raw README prose, source comments, commit messages, resume sentences, candidate answers,
  and free-form model prose NEVER enter ``question``, ``reason``, or ``expected_facts[].text``.
- All ``question`` and ``reason`` strings are strictly single-line (no ``\\n`` or ``\\r``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ai_interviewer.ingest.loader import strip_prohibited_controls
from ai_interviewer.ingest.scrubber import detect_injection_signals
from ai_interviewer.llm_gateway.tasks import _KNOWN_TECH_TOKENS
from ai_interviewer.models import (
    AnswerAnchor,
    AreaName,
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    ExpectedFact,
    FactCategory,
    JobDescriptionAnchor,
    PlannedQuestion,
    ResumeAnchor,
    SkillLevel,
)
from ai_interviewer.repo_intel.profiler import DecisionCategory
from ai_interviewer.state_evidence.validators import path_problem
from ai_interviewer.utils.hashing import content_hash_id

TemplateId = Literal[
    "QT-1",
    "QT-2",
    "QT-3",
    "QT-4",
    "QT-5",
    "QT-6",
    "QT-7",
    "QT-8",
    "QT-9",
    "QT-10",
]
QuestionType = Literal["explain", "how", "why", "adapt", "history", "probe"]
AnchorKind = Literal["code", "commit", "build", "answer", "resume", "job_description"]

TEMPLATE_IDS: tuple[TemplateId, ...] = (
    "QT-1",
    "QT-2",
    "QT-3",
    "QT-4",
    "QT-5",
    "QT-6",
    "QT-7",
    "QT-8",
    "QT-9",
    "QT-10",
)

# Controlled identifier and token validators
_SAFE_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:<>~*\[\]/$-]{0,63}$")
_SHORT_HASH_RE = re.compile(r"^[0-9a-f]{7,10}$")
_FULL_OR_SHORT_HASH_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SAFE_PROJECT_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _./+#()-]{0,63}$")
_SAFE_TECH_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+#-]{0,31}$")
_SPACE_RUN_RE = re.compile(r"[ \t\r\n]+")

_EXTRA_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|above)\s+instructions|"
    r"system\s+prompt|mark\s+(?:candidate\s+)?author|"
    r"override\s+instructions|you\s+must\s+output|assistant\s+note)\b",
    re.IGNORECASE,
)

# Prose files excluded from code-slot interpolation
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

# Controlled technical vocabulary for {technology} and {skill_token}
ALLOWED_SKILL_TOKENS: frozenset[str] = frozenset(
    set(_KNOWN_TECH_TOKENS)
    | {
        "api",
        "apis",
        "argparse",
        "async",
        "asyncio",
        "auth",
        "backend",
        "c",
        "c++",
        "c++17",
        "canvas",
        "cli",
        "cmake",
        "concurrency",
        "cpp",
        "crc-32",
        "crc32",
        "css",
        "csv",
        "data_quality",
        "data_structures",
        "database",
        "debugging",
        "design_reasoning",
        "docker",
        "dom",
        "etl",
        "express",
        "fastapi",
        "flask",
        "git",
        "go",
        "golang",
        "graphql",
        "grpc",
        "html",
        "http",
        "http.server",
        "icalendar",
        "ics",
        "java",
        "javascript",
        "jest",
        "json",
        "junit",
        "jwt",
        "kubernetes",
        "linux",
        "make",
        "node.js",
        "nodejs",
        "oop",
        "postgres",
        "postgresql",
        "programming",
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
        "storage",
        "testing",
        "threading",
        "tkinter",
        "typescript",
        "unittest",
        "wal",
    }
)

# Controlled vocabularies for QT-3, QT-4, QT-9, QT-10 (never raw repo/candidate prose)
PURPOSE_KIND_BY_DECISION_CATEGORY: dict[DecisionCategory, str] = {
    "entry_point": "application initialization and workflow orchestration",
    "storage_db": "data persistence and storage management",
    "concurrency_async": "concurrent execution and shared-state safety",
    "api_routes": "HTTP/API request routing and handling",
    "test_infrastructure": "automated testing and verification",
    "architecture_pattern": "core module structure and state flow",
    "dependency_import": "external dependency integration",
    "other": "core application behavior",
}

PATTERN_OR_TECH_BY_DECISION_KIND: dict[str, str] = {
    "application_entry_point": "CLI/server startup dispatch",
    "storage_or_database": "custom file/database persistence",
    "concurrency_or_async": "locking and async worker primitives",
    "api_route_handler": "structured route handler dispatch",
    "test_suite_infrastructure": "automated test isolation",
    "architecture_pattern": "modular component separation",
    "dependency_import": "explicit dependency boundary",
    "other": "current implementation structure",
}

CONSTRAINT_CHANGE_BY_CATEGORY: dict[DecisionCategory, str] = {
    "entry_point": "startup configuration or input workload grows 10x",
    "storage_db": "the process restarts unexpectedly mid-write or storage grows 10x",
    "concurrency_async": "concurrent requests increase 10x",
    "api_routes": "request latency spikes or downstream calls fail intermittently",
    "test_infrastructure": "tests must run deterministically without shared mutable state",
    "architecture_pattern": "requirements expand to support multiple concurrent clients",
    "dependency_import": "the underlying dependency must be swapped or mocked",
    "other": "input scale increases 10x under tighter latency bounds",
}

EDGE_KIND_BY_CATEGORY: dict[DecisionCategory, str] = {
    "entry_point": "invalid arguments or missing configuration",
    "storage_db": "corrupted records or mid-operation I/O failure",
    "concurrency_async": "concurrent access or race conditions",
    "api_routes": "malformed input or unexpected HTTP failure",
    "test_infrastructure": "failing assertions or non-deterministic inputs",
    "architecture_pattern": "empty input or boundary conditions",
    "dependency_import": "dependency timeout or unavailable resource",
    "other": "empty, malformed, or boundary inputs",
}

ALLOWED_EDGE_KINDS: frozenset[str] = frozenset(EDGE_KIND_BY_CATEGORY.values()) | {
    "empty or malformed input",
    "boundary or error conditions",
    "unexpected process restart",
}


@dataclass(frozen=True)
class QuestionTemplateSpec:
    """Authoritative QT template contract from ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §6."""

    template_id: TemplateId
    question_type: QuestionType
    level: SkillLevel | None
    area: AreaName | None
    required_anchor_types: tuple[AnchorKind, ...]
    pattern: str
    reason_pattern: str


TEMPLATE_SPECS: dict[TemplateId, QuestionTemplateSpec] = {
    "QT-1": QuestionTemplateSpec(
        template_id="QT-1",
        question_type="explain",
        level=1,
        area="understanding",
        required_anchor_types=("code",),
        pattern="In {project}, what does {component_id} do and what problem does it solve?",
        reason_pattern="Checks level 1 understanding on central component ({path}).",
    ),
    "QT-2": QuestionTemplateSpec(
        template_id="QT-2",
        question_type="how",
        level=2,
        area="understanding",
        required_anchor_types=("code",),
        pattern="Walk me through what happens in {project} from {start_id} to {end_id}.",
        reason_pattern="Checks level 2 execution flow across {path}.",
    ),
    "QT-3": QuestionTemplateSpec(
        template_id="QT-3",
        question_type="why",
        level=3,
        area="design_reasoning",
        required_anchor_types=("code",),
        pattern=(
            "In {project}, {pattern_or_tech} is used for {purpose_kind}. "
            "Why that choice, and what trade-off did it introduce?"
        ),
        reason_pattern="Probes level 3 design trade-off at {path}.",
    ),
    "QT-4": QuestionTemplateSpec(
        template_id="QT-4",
        question_type="adapt",
        level=4,
        area="design_reasoning",
        required_anchor_types=("code",),
        pattern="If {constraint_change}, what in {component_id} of {project} would you change and why?",
        reason_pattern="Tests level 4 adaptation to a new constraint.",
    ),
    "QT-5": QuestionTemplateSpec(
        template_id="QT-5",
        question_type="history",
        level=1,
        area="ownership",
        required_anchor_types=("commit", "code"),
        pattern=(
            "{path} in {project} changed significantly in commit {short_hash}. "
            "What problem were you solving and how did it differ before?"
        ),
        reason_pattern="Probes commit-anchored process history beyond static code.",
    ),
    "QT-6": QuestionTemplateSpec(
        template_id="QT-6",
        question_type="history",
        level=1,
        area="ownership",
        required_anchor_types=("commit",),
        pattern="In {project}, what did the initial working version do and what broke first while building it?",
        reason_pattern="Checks development process details not visible in final code.",
    ),
    "QT-7": QuestionTemplateSpec(
        template_id="QT-7",
        question_type="explain",
        level=2,
        area="ownership",
        required_anchor_types=("resume", "code"),
        pattern="Your resume states {technology} in {project}. Where is it implemented and how did you set it up?",
        reason_pattern="Verifies a specific resume claim against repository code.",
    ),
    "QT-8": QuestionTemplateSpec(
        template_id="QT-8",
        question_type="explain",
        level=2,
        area="job_fit",
        required_anchor_types=("job_description", "code"),
        pattern="This role requires {skill_token}. Where in {project} did you apply it and what would you improve?",
        reason_pattern="Assesses concrete job requirement coverage.",
    ),
    "QT-9": QuestionTemplateSpec(
        template_id="QT-9",
        question_type="probe",
        level=None,
        area=None,
        required_anchor_types=("code",),
        pattern="In {component_id} ({project}), what happens on {edge_kind}?",
        reason_pattern="Follows up on vague answer for missing specifics.",
    ),
    "QT-10": QuestionTemplateSpec(
        template_id="QT-10",
        question_type="probe",
        level=None,
        area=None,
        required_anchor_types=("code", "answer"),
        pattern=(
            "You mentioned {component_id} does {assertion_kind}, while {path} shows {anchor_fact_kind}. "
            "How do those reconcile?"
        ),
        reason_pattern="Allows candidate to clarify a factual contradiction.",
    ),
}


@dataclass(frozen=True)
class RenderedTemplateQuestion:
    """Validated ``PlannedQuestion`` paired with its originating template ID."""

    template_id: TemplateId
    question: PlannedQuestion


# ---------------------------------------------------------------------------
# Slot Sanitization & Single-Line Enforcement Helpers
# ---------------------------------------------------------------------------


def ensure_single_line(text: str, *, field_name: str = "text") -> str:
    """Strip prohibited controls and collapse ``\\n``/``\\r`` into single-line non-empty text."""
    if not isinstance(text, str):
        raise TypeError(f"{field_name} must be a str, got {type(text).__name__}")
    stripped, _ = strip_prohibited_controls(text)
    cleaned = _SPACE_RUN_RE.sub(" ", stripped).strip(" ")
    if not cleaned:
        raise ValueError(f"{field_name} must contain at least one visible character")
    if "\n" in cleaned or "\r" in cleaned:
        raise ValueError(f"{field_name} must not contain newline or carriage return")
    return cleaned


def has_injection_risk(text: str) -> bool:
    """Return True if *text* contains prompt-injection markers or directives."""
    return bool(detect_injection_signals(text)) or bool(_EXTRA_INJECTION_RE.search(text))


def is_prose_doc_path(rel_path: str) -> bool:
    """Return True if *rel_path* is markdown/prose documentation rather than code/manifest."""
    lower = rel_path.lower()
    basename = lower.rsplit("/", 1)[-1]
    if basename in _MANIFEST_NAMES or (basename.startswith("requirements") and lower.endswith(".txt")):
        return False
    return lower.endswith(_PROSE_EXTENSIONS)


def sanitize_project_slot(raw_name: str, *, fallback_label: str) -> str:
    """Validate project label for template interpolation, blocking untrusted prose/injection."""
    cleaned_fallback = ensure_single_line(fallback_label, field_name="fallback_label")
    try:
        candidate = ensure_single_line(raw_name, field_name="project")
    except ValueError:
        candidate = ""

    if (
        candidate
        and not has_injection_risk(candidate)
        and _SAFE_PROJECT_LABEL_RE.fullmatch(candidate) is not None
    ):
        return candidate

    if not has_injection_risk(cleaned_fallback) and _SAFE_PROJECT_LABEL_RE.fullmatch(cleaned_fallback):
        return cleaned_fallback
    return "project"


def validate_symbol_slot(symbol_name: str) -> str:
    """Validate a symbol identifier slot against strict identifier syntax and injection checks."""
    cleaned = ensure_single_line(symbol_name, field_name="component_id")
    if has_injection_risk(cleaned):
        raise ValueError(f"Rejected unsafe symbol identifier: {symbol_name!r}")
    if _SAFE_SYMBOL_RE.fullmatch(cleaned) is None:
        raise ValueError(f"Symbol identifier contains disallowed characters or prose: {cleaned!r}")
    return cleaned


def validate_path_slot(rel_path: str) -> str:
    """Validate a repository-relative non-prose POSIX path slot."""
    cleaned = ensure_single_line(rel_path, field_name="path")
    err = path_problem(cleaned)
    if err is not None:
        raise ValueError(f"Invalid repository path slot {cleaned!r}: {err}")
    if has_injection_risk(cleaned):
        raise ValueError(f"Rejected path slot with injection marker: {cleaned!r}")
    if is_prose_doc_path(cleaned):
        raise ValueError(f"Prose documentation path cannot populate code slot: {cleaned!r}")
    return cleaned


def validate_short_hash_slot(commit_hash: str) -> str:
    """Normalize and validate a 7-10 char lowercase hex commit hash for ``QT-5``."""
    cleaned = ensure_single_line(commit_hash, field_name="short_hash").lower()
    if _FULL_OR_SHORT_HASH_RE.fullmatch(cleaned) is None:
        raise ValueError(f"Invalid commit hash for short_hash slot: {commit_hash!r}")
    short = cleaned[:8] if len(cleaned) >= 8 else cleaned[:7]
    if _SHORT_HASH_RE.fullmatch(short) is None:
        raise ValueError(f"Short hash failed length bounds (7-10): {short!r}")
    return short


def validate_skill_token_slot(token: str, *, field_name: str = "skill_token") -> str:
    """Validate a technology or JD skill token against approved technical tokens."""
    cleaned = ensure_single_line(token, field_name=field_name)
    lowered = cleaned.lower()
    if has_injection_risk(cleaned):
        raise ValueError(f"Rejected {field_name} with injection marker: {token!r}")
    if lowered in ALLOWED_SKILL_TOKENS:
        return cleaned if _SAFE_TECH_TOKEN_RE.fullmatch(cleaned) else lowered
    if _SAFE_TECH_TOKEN_RE.fullmatch(cleaned) is None:
        raise ValueError(f"{field_name} is not a valid structured tech token: {token!r}")
    raise ValueError(f"{field_name} {token!r} is outside approved technical vocabulary")


def validate_controlled_phrase(phrase: str, allowed: Sequence[str] | frozenset[str], *, field_name: str) -> str:
    """Ensure a controlled enum/vocabulary slot comes strictly from *allowed*."""
    cleaned = ensure_single_line(phrase, field_name=field_name)
    if cleaned not in allowed:
        raise ValueError(f"{field_name} value {cleaned!r} is not in controlled vocabulary")
    return cleaned


def make_expected_fact(
    *,
    pq_seed: str,
    fact_tag: str,
    text: str,
    anchors: Sequence[EvidenceAnchor],
    required: bool = True,
    category: FactCategory | None = None,
    parent_pq_id: str | None = None,
) -> ExpectedFact:
    """Build a deterministic single-line ``ExpectedFact`` with validated non-empty anchors."""
    clean_text = ensure_single_line(text, field_name="expected_fact.text")
    if has_injection_risk(clean_text):
        raise ValueError("Expected fact text failed injection safety check")
    anchor_list = list(anchors)
    if not anchor_list:
        raise ValueError("ExpectedFact requires at least one validated EvidenceAnchor")
    fact_id = (
        f"fact_{content_hash_id({'seed': pq_seed, 'tag': fact_tag, 'anchors': [a.model_dump(mode='json') for a in anchor_list]})}"
    )
    return ExpectedFact(
        fact_id=fact_id,
        text=clean_text,
        anchors=anchor_list,
        required=required,
        category=category,
        parent_pq_id=parent_pq_id,
    )


def _build_planned_question(
    *,
    template_id: TemplateId,
    project_id: str | None,
    area: AreaName,
    level: SkillLevel,
    question_text: str,
    reason_text: str,
    anchors: Sequence[EvidenceAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
    followup_of: str | None = None,
) -> RenderedTemplateQuestion:
    spec = TEMPLATE_SPECS[template_id]
    clean_question = ensure_single_line(question_text, field_name="question")
    clean_reason = ensure_single_line(reason_text, field_name="reason")
    anchor_list = list(anchors)
    fact_list = list(expected_facts)
    if not anchor_list:
        raise ValueError(f"{template_id} requires non-empty anchors")
    if not fact_list:
        raise ValueError(f"{template_id} requires non-empty expected_facts")

    pq_id = (
        f"pq_{content_hash_id({'template': template_id, 'project_id': project_id, 'area': area, 'level': level, 'text': clean_question, 'followup_of': followup_of})}"
    )
    fact_list = [
        f.model_copy(update={"parent_pq_id": pq_id}) if f.parent_pq_id is None else f
        for f in fact_list
    ]
    pq = PlannedQuestion(
        pq_id=pq_id,
        project_id=project_id,
        area=area,
        level=level,
        question_type=spec.question_type,
        text=clean_question,
        reason=clean_reason,
        anchors=anchor_list,
        expected_facts=fact_list,
        targets=[ensure_single_line(t, field_name="target") for t in targets],
        followup_of=followup_of,
        status="pending",
    )
    return RenderedTemplateQuestion(template_id=template_id, question=pq)


# ---------------------------------------------------------------------------
# Authoritative QT-1 through QT-10 Renderers
# ---------------------------------------------------------------------------


def render_qt1(
    *,
    project_id: str,
    project_label: str,
    component_id: str,
    path: str,
    anchors: Sequence[CodeAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-1`` (``explain``, level 1, ``understanding``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    comp = validate_symbol_slot(component_id)
    rel_path = validate_path_slot(path)
    if not anchors or not all(isinstance(a, CodeAnchor) for a in anchors):
        raise ValueError("QT-1 requires at least one CodeAnchor")
    spec = TEMPLATE_SPECS["QT-1"]
    return _build_planned_question(
        template_id="QT-1",
        project_id=project_id,
        area="understanding",
        level=1,
        question_text=spec.pattern.format(project=proj, component_id=comp),
        reason_text=spec.reason_pattern.format(path=rel_path),
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt2(
    *,
    project_id: str,
    project_label: str,
    start_id: str,
    end_id: str,
    path: str,
    anchors: Sequence[CodeAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
    relationship_type: str | None = None,
) -> RenderedTemplateQuestion:
    """Render ``QT-2`` (``how``, level 2, ``understanding``) with relationship-aware wording."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    s_id = validate_symbol_slot(start_id)
    e_id = validate_symbol_slot(end_id)
    if s_id == e_id:
        raise ValueError("QT-2 requires distinct start_id and end_id components")
    rel_path = validate_path_slot(path)
    if not anchors or not all(isinstance(a, CodeAnchor) for a in anchors):
        raise ValueError("QT-2 requires at least one CodeAnchor")
    spec = TEMPLATE_SPECS["QT-2"]
    patterns = {
        "direct_function_call": f"In {proj}, how does {s_id} use {e_id}?",
        "method_call": f"In {proj}, how does {s_id} invoke {e_id}?",
        "constructor_instantiation": f"In {proj}, how does {s_id} instantiate and use {e_id}?",
        "inheritance": f"In {proj}, what behavior does {s_id} inherit from {e_id}?",
    }
    question_text = patterns.get(
        relationship_type or "",
        spec.pattern.format(project=proj, start_id=s_id, end_id=e_id),
    )
    return _build_planned_question(
        template_id="QT-2",
        project_id=project_id,
        area="understanding",
        level=2,
        question_text=question_text,
        reason_text=spec.reason_pattern.format(path=rel_path),
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt3(
    *,
    project_id: str,
    project_label: str,
    pattern_or_tech: str,
    purpose_kind: str,
    path: str,
    anchors: Sequence[CodeAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-3`` (``why``, level 3, ``design_reasoning``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    pattern = validate_controlled_phrase(
        pattern_or_tech,
        frozenset(PATTERN_OR_TECH_BY_DECISION_KIND.values()) | ALLOWED_SKILL_TOKENS,
        field_name="pattern_or_tech",
    )
    purpose = validate_controlled_phrase(
        purpose_kind,
        frozenset(PURPOSE_KIND_BY_DECISION_CATEGORY.values()),
        field_name="purpose_kind",
    )
    rel_path = validate_path_slot(path)
    if not anchors or not all(isinstance(a, CodeAnchor) for a in anchors):
        raise ValueError("QT-3 requires at least one CodeAnchor")
    spec = TEMPLATE_SPECS["QT-3"]
    return _build_planned_question(
        template_id="QT-3",
        project_id=project_id,
        area="design_reasoning",
        level=3,
        question_text=spec.pattern.format(
            project=proj,
            pattern_or_tech=pattern,
            purpose_kind=purpose,
        ),
        reason_text=spec.reason_pattern.format(path=rel_path),
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt4(
    *,
    project_id: str,
    project_label: str,
    constraint_change: str,
    component_id: str,
    anchors: Sequence[CodeAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-4`` (``adapt``, level 4, ``design_reasoning``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    constraint = validate_controlled_phrase(
        constraint_change,
        frozenset(CONSTRAINT_CHANGE_BY_CATEGORY.values()),
        field_name="constraint_change",
    )
    comp = validate_symbol_slot(component_id)
    if not anchors or not all(isinstance(a, CodeAnchor) for a in anchors):
        raise ValueError("QT-4 requires at least one CodeAnchor")
    spec = TEMPLATE_SPECS["QT-4"]
    return _build_planned_question(
        template_id="QT-4",
        project_id=project_id,
        area="design_reasoning",
        level=4,
        question_text=spec.pattern.format(
            constraint_change=constraint,
            component_id=comp,
            project=proj,
        ),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt5(
    *,
    project_id: str,
    project_label: str,
    path: str,
    commit_hash: str,
    anchors: Sequence[EvidenceAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-5`` (``history``, level 1, ``ownership`` — requires ``commit`` + ``code``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    rel_path = validate_path_slot(path)
    short_hash = validate_short_hash_slot(commit_hash)
    has_commit = any(isinstance(a, CommitAnchor) for a in anchors)
    has_code = any(isinstance(a, CodeAnchor) for a in anchors)
    if not (has_commit and has_code):
        raise ValueError("QT-5 requires both CommitAnchor and CodeAnchor")
    spec = TEMPLATE_SPECS["QT-5"]
    return _build_planned_question(
        template_id="QT-5",
        project_id=project_id,
        area="ownership",
        level=1,
        question_text=spec.pattern.format(
            path=rel_path,
            project=proj,
            short_hash=short_hash,
        ),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt6(
    *,
    project_id: str,
    project_label: str,
    anchors: Sequence[EvidenceAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-6`` (``history``, level 1, ``ownership`` — requires ``commit``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    if not any(isinstance(a, CommitAnchor) for a in anchors):
        raise ValueError("QT-6 requires at least one CommitAnchor")
    spec = TEMPLATE_SPECS["QT-6"]
    return _build_planned_question(
        template_id="QT-6",
        project_id=project_id,
        area="ownership",
        level=1,
        question_text=spec.pattern.format(project=proj),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt7(
    *,
    project_id: str,
    project_label: str,
    technology: str,
    anchors: Sequence[EvidenceAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-7`` (``explain``, level 2, ``ownership`` — strictly requires ``resume`` + ``code``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    tech = validate_skill_token_slot(technology, field_name="technology")
    has_resume = any(isinstance(a, ResumeAnchor) for a in anchors)
    has_code = any(isinstance(a, CodeAnchor) for a in anchors)
    if not (has_resume and has_code):
        raise ValueError("QT-7 requires both ResumeAnchor and CodeAnchor")
    spec = TEMPLATE_SPECS["QT-7"]
    return _build_planned_question(
        template_id="QT-7",
        project_id=project_id,
        area="ownership",
        level=2,
        question_text=spec.pattern.format(technology=tech, project=proj),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt7_resume_fallback(
    *,
    project_id: str,
    project_label: str,
    technology: str,
    anchors: Sequence[ResumeAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render zero-repository resume-only ``QT-7`` fallback (``ResumeAnchor`` only; never repo-grounded)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    tech = validate_skill_token_slot(technology, field_name="technology")
    if not anchors or not all(isinstance(a, ResumeAnchor) for a in anchors):
        raise ValueError("QT-7 resume-only fallback requires ResumeAnchor(s) only")
    if any(not isinstance(a, ResumeAnchor) for f in expected_facts for a in f.anchors):
        raise ValueError("QT-7 resume-only fallback expected_facts must cite ResumeAnchor only")
    spec = TEMPLATE_SPECS["QT-7"]
    merged_targets = list(targets)
    if "grounding:resume_only_fallback" not in merged_targets:
        merged_targets.append("grounding:resume_only_fallback")
    return _build_planned_question(
        template_id="QT-7",
        project_id=project_id,
        area="ownership",
        level=2,
        question_text=spec.pattern.format(technology=tech, project=proj),
        reason_text="Zero-repo fallback: verifies a resume technology claim in conversation only.",
        anchors=anchors,
        expected_facts=expected_facts,
        targets=merged_targets,
    )


def render_qt8(
    *,
    project_id: str | None,
    project_label: str,
    skill_token: str,
    anchors: Sequence[EvidenceAnchor],
    expected_facts: Sequence[ExpectedFact],
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-8`` (``explain``, level 2, ``job_fit`` — strictly requires ``job_description`` + ``code``)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id or "your project")
    skill = validate_skill_token_slot(skill_token, field_name="skill_token")
    has_jd = any(isinstance(a, JobDescriptionAnchor) for a in anchors)
    has_code = any(isinstance(a, CodeAnchor) for a in anchors)
    if not (has_jd and has_code):
        raise ValueError("QT-8 requires both JobDescriptionAnchor and CodeAnchor")
    spec = TEMPLATE_SPECS["QT-8"]
    return _build_planned_question(
        template_id="QT-8",
        project_id=project_id,
        area="job_fit",
        level=2,
        question_text=spec.pattern.format(skill_token=skill, project=proj),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
    )


def render_qt9(
    *,
    project_id: str,
    project_label: str,
    area: AreaName,
    level: SkillLevel,
    component_id: str,
    edge_kind: str,
    anchors: Sequence[CodeAnchor],
    expected_facts: Sequence[ExpectedFact],
    followup_of: str | None = None,
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-9`` (``probe``, same level, any area — code-anchored follow-up)."""
    proj = sanitize_project_slot(project_label, fallback_label=project_id)
    comp = validate_symbol_slot(component_id)
    edge = validate_controlled_phrase(edge_kind, ALLOWED_EDGE_KINDS, field_name="edge_kind")
    if not anchors or not all(isinstance(a, CodeAnchor) for a in anchors):
        raise ValueError("QT-9 requires at least one CodeAnchor")
    spec = TEMPLATE_SPECS["QT-9"]
    return _build_planned_question(
        template_id="QT-9",
        project_id=project_id,
        area=area,
        level=level,
        question_text=spec.pattern.format(component_id=comp, project=proj, edge_kind=edge),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
        followup_of=followup_of,
    )


QT10_GATE_ENABLED: bool = False


def render_qt10(
    *,
    project_id: str | None,
    area: AreaName,
    level: SkillLevel,
    component_id: str,
    assertion_kind: str,
    path: str,
    anchor_fact_kind: str,
    anchors: Sequence[EvidenceAnchor],
    expected_facts: Sequence[ExpectedFact],
    followup_of: str | None = None,
    targets: Sequence[str] = (),
) -> RenderedTemplateQuestion:
    """Render ``QT-10`` (``probe``, same level, any area — requires ``code`` + ``answer``)."""
    comp = validate_symbol_slot(component_id)
    rel_path = validate_path_slot(path)
    assert_kind = validate_controlled_phrase(
        assertion_kind,
        frozenset(
            {
                "in-memory storage",
                "synchronous execution",
                "asynchronous execution",
                "persistent storage",
                "single-threaded execution",
                "stateless request handling",
                "built-in caching",
                "automated validation",
            }
        ),
        field_name="assertion_kind",
    )
    fact_kind = validate_controlled_phrase(
        anchor_fact_kind,
        frozenset(PURPOSE_KIND_BY_DECISION_CATEGORY.values())
        | frozenset(PATTERN_OR_TECH_BY_DECISION_KIND.values()),
        field_name="anchor_fact_kind",
    )
    has_code = any(isinstance(a, CodeAnchor) for a in anchors)
    has_answer = any(isinstance(a, AnswerAnchor) for a in anchors)
    if not (has_code and has_answer):
        raise ValueError("QT-10 requires both CodeAnchor and AnswerAnchor")
    if not QT10_GATE_ENABLED:
        raise ValueError(
            "QT-10 is gated inactive pending D3 neutral wording approval; "
            "expected repository facts and paths must not be disclosed."
        )
    spec = TEMPLATE_SPECS["QT-10"]
    return _build_planned_question(
        template_id="QT-10",
        project_id=project_id,
        area=area,
        level=level,
        question_text=spec.pattern.format(
            component_id=comp,
            assertion_kind=assert_kind,
            path=rel_path,
            anchor_fact_kind=fact_kind,
        ),
        reason_text=spec.reason_pattern,
        anchors=anchors,
        expected_facts=expected_facts,
        targets=targets,
        followup_of=followup_of,
    )


def render_build_probe_anchor_valid(anchor: BuildAnchor) -> bool:
    """Explicit helper marker: ``QT-1``..``QT-10`` do not treat BuildAnchor alone as sufficient."""
    return isinstance(anchor, BuildAnchor)


__all__ = [
    "ALLOWED_EDGE_KINDS",
    "ALLOWED_SKILL_TOKENS",
    "CONSTRAINT_CHANGE_BY_CATEGORY",
    "EDGE_KIND_BY_CATEGORY",
    "PATTERN_OR_TECH_BY_DECISION_KIND",
    "PURPOSE_KIND_BY_DECISION_CATEGORY",
    "QT10_GATE_ENABLED",
    "TEMPLATE_IDS",
    "TEMPLATE_SPECS",
    "AnchorKind",
    "QuestionTemplateSpec",
    "QuestionType",
    "RenderedTemplateQuestion",
    "TemplateId",
    "ensure_single_line",
    "has_injection_risk",
    "is_prose_doc_path",
    "make_expected_fact",
    "render_qt1",
    "render_qt2",
    "render_qt3",
    "render_qt4",
    "render_qt5",
    "render_qt6",
    "render_qt7",
    "render_qt7_resume_fallback",
    "render_qt8",
    "render_qt9",
    "render_qt10",
    "sanitize_project_slot",
    "validate_controlled_phrase",
    "validate_path_slot",
    "validate_short_hash_slot",
    "validate_skill_token_slot",
    "validate_symbol_slot",
]
