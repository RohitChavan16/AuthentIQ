"""Centralized MT-01 through MT-09 task registry, closed schemas, and fallbacks.

Task definitions strictly follow ``docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`` §5
and ``docs/04_LOCAL_MODEL_AND_HARDWARE.md`` §5 (flat, closed Pydantic v2 schemas).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Union

from pydantic import Field, TypeAdapter, model_validator
from pydantic.json_schema import DEFAULT_REF_TEMPLATE, GenerateJsonSchema, JsonSchemaMode

from ai_interviewer.models import (
    AreaName,
    AssertionItem,
    FactCategory,
    FactResult,
    NonEmptyText,
    SingleLineText,
    SkillLevel,
    _StrictModel,
)

TaskId = Literal[
    "MT-01",
    "MT-02",
    "MT-03",
    "MT-04",
    "MT-05",
    "MT-06",
    "MT-07",
    "MT-08",
    "MT-09",
    "MT-10",
    "EV-01",
]

_URL_RE = re.compile(r"https?://\S+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(?P<body>.+)$")
_HEADING_RE = re.compile(r"^\s{0,3}(?:#{1,6}\s+)?(?P<title>[A-Za-z0-9][A-Za-z0-9 _./-]{1,80}):?\s*$")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_IMPORT_PATTERN_RE = re.compile(
    r"^\s*(?:from\s+(?P<mod1>[A-Za-z0-9_.]+)\s+import|import\s+(?P<mod2>[A-Za-z0-9_.]+)|"
    r"const\s+\w+\s*=\s*require\(['\"](?P<mod3>[^'\"]+)['\"]\)|"
    r"#include\s+[<\"](?P<mod4>[^>\"]+)[>\"])"
)
_KNOWN_TECH_TOKENS = (
    "python",
    "javascript",
    "typescript",
    "java",
    "c++",
    "go",
    "rust",
    "react",
    "express",
    "flask",
    "fastapi",
    "django",
    "sqlite",
    "postgres",
    "postgresql",
    "redis",
    "docker",
    "asyncio",
    "raft",
)


# ---------------------------------------------------------------------------
# Shared bounded sub-models
# ---------------------------------------------------------------------------


class RankedExcerpt(_StrictModel):
    """Ranked repository/code excerpt passed into narrow model calls."""

    excerpt_id: NonEmptyText
    source_type: Literal["code", "commit", "build", "repo_text"] = "code"
    content: str


class ChecklistItem(_StrictModel):
    """Expected fact item passed into MT-08 answer grading."""

    fact_id: NonEmptyText
    text: NonEmptyText


# ---------------------------------------------------------------------------
# MT-01: resume_projects
# ---------------------------------------------------------------------------


class MT01Input(_StrictModel):
    """Scrubbed project/experience resume sections."""

    scrubbed_resume_sections: str


class ExtractedResumeProject(_StrictModel):
    """One project extracted from scrubbed resume sections."""

    name: NonEmptyText
    technologies: list[NonEmptyText] = Field(default_factory=list, max_length=30)
    bullets: list[NonEmptyText] = Field(default_factory=list, max_length=30)


class MT01Output(_StrictModel):
    """Bounded project extraction result for MT-01."""

    projects: list[ExtractedResumeProject] = Field(default_factory=list, max_length=20)


# ---------------------------------------------------------------------------
# MT-02: claim_atomize
# ---------------------------------------------------------------------------


class MT02Input(_StrictModel):
    """Single resume bullet text to split into atomic claims."""

    bullet_text: str


class AtomizedClaim(_StrictModel):
    """Atomic claim extracted from one resume bullet."""

    claim_type: Literal["feature", "technology", "metric", "role", "outcome"]
    quote: NonEmptyText


class MT02Output(_StrictModel):
    """Bounded atomic claims result for MT-02."""

    claims: list[AtomizedClaim] = Field(default_factory=list, max_length=10)


# ---------------------------------------------------------------------------
# MT-03: claim_evidence_label
# ---------------------------------------------------------------------------


class MT03Input(_StrictModel):
    """One resume claim plus ranked repository excerpts."""

    claim_text: NonEmptyText
    excerpts: list[RankedExcerpt] = Field(default_factory=list, max_length=20)


class MT03Output(_StrictModel):
    """Narrow claim-evidence support label for MT-03."""

    label: Literal["supports", "contradicts", "not_found"]
    excerpt_id: NonEmptyText | None = None

    @model_validator(mode="after")
    def _validate_excerpt_binding(self) -> MT03Output:
        if self.label in ("supports", "contradicts") and self.excerpt_id is None:
            raise ValueError(f"MT03Output requires non-null excerpt_id when label={self.label!r}")
        if self.label == "not_found" and self.excerpt_id is not None:
            raise ValueError("MT03Output requires excerpt_id=None when label='not_found'")
        return self


# ---------------------------------------------------------------------------
# MT-04: jd_requirements
# ---------------------------------------------------------------------------


class MT04Input(_StrictModel):
    """Raw job description Markdown text."""

    jd_text: str


class ExtractedRequirement(_StrictModel):
    """Concrete job requirement without invented tiers (per D-019)."""

    quote: NonEmptyText
    skills: list[NonEmptyText] = Field(default_factory=list, max_length=20)
    assessable: bool


class MT04Output(_StrictModel):
    """Bounded job requirements extraction result for MT-04."""

    requirements: list[ExtractedRequirement] = Field(default_factory=list, max_length=30)


# ---------------------------------------------------------------------------
# MT-05: decision_label
# ---------------------------------------------------------------------------


class MT05Input(_StrictModel):
    """Ranked main-branch code excerpts for architectural decision labelling."""

    excerpts: list[RankedExcerpt] = Field(default_factory=list, max_length=20)


class LabeledDecision(_StrictModel):
    """One code-anchored architectural or implementation decision candidate."""

    decision_kind: NonEmptyText
    excerpt_id: NonEmptyText
    identifier_desc: NonEmptyText


class MT05Output(_StrictModel):
    """Bounded decision labelling result for MT-05."""

    decisions: list[LabeledDecision] = Field(default_factory=list, max_length=15)


# ---------------------------------------------------------------------------
# MT-06: question_classify
# ---------------------------------------------------------------------------


class MT06Input(_StrictModel):
    """Question passed to ``asked(question)``."""

    question_text: str


class MT06Output(_StrictModel):
    """Area, level, and code identifiers classified for an asked question."""

    area: AreaName
    level: SkillLevel
    identifiers: list[NonEmptyText] = Field(default_factory=list, max_length=20)


# ---------------------------------------------------------------------------
# MT-07: expected_facts_adhoc
# ---------------------------------------------------------------------------


class MT07Input(_StrictModel):
    """Ad-hoc interviewer question and retrieved code excerpts."""

    question_text: NonEmptyText
    excerpts: list[RankedExcerpt] = Field(default_factory=list, max_length=20)
    area: AreaName | None = None
    level: SkillLevel | None = None
    project_name: str | None = None


class AdhocExpectedFact(_StrictModel):
    """Expected fact item extracted for an ad-hoc question."""

    text: NonEmptyText
    excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    required: bool = True
    category: FactCategory | None = None
    limitation: str | None = None


class MT07Output(_StrictModel):
    """Bounded ad-hoc fact checklist for MT-07."""

    facts: list[AdhocExpectedFact] = Field(default_factory=list, max_length=10)


# ---------------------------------------------------------------------------
# MT-08: answer_grade
# ---------------------------------------------------------------------------


class MT08Input(_StrictModel):
    """Asked question, checklist, candidate answer, and brief turn summary."""

    asked_text: NonEmptyText
    checklist: list[ChecklistItem] = Field(default_factory=list, max_length=15)
    candidate_answer: str
    turn_summary: str = ""
    area: AreaName | None = None
    level: SkillLevel | None = None


class MT08Output(_StrictModel):
    """Bounded checklist grading output for MT-08."""

    fact_results: list[FactResult] = Field(max_length=15)
    specificity: Literal[
        "generic",
        "vague",
        "specific_correct",
        "specific_incorrect",
        "no_answer",
    ]
    manipulation_flags: list[NonEmptyText] = Field(max_length=10)


# ---------------------------------------------------------------------------
# MT-09: assertion_extract
# ---------------------------------------------------------------------------


class MT09Input(_StrictModel):
    """Candidate answer text for factual assertion extraction."""

    candidate_answer: str


class MT09Output(_StrictModel):
    """Bounded exact-span assertion extraction output for MT-09."""

    assertions: list[AssertionItem] = Field(default_factory=list, max_length=15)


# ---------------------------------------------------------------------------
# MT-10: followup_generate
# ---------------------------------------------------------------------------


class MT10Input(_StrictModel):
    """Bounded context for generating a targeted follow-up question."""

    original_question: NonEmptyText
    candidate_answer: str
    area: AreaName
    level: SkillLevel
    checklist: list[ChecklistItem] = Field(default_factory=list, max_length=10)
    unresolved_fact_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    covered_fact_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    recent_turn_summary: str = ""
    excerpts: list[RankedExcerpt] = Field(default_factory=list, max_length=4)


class MT10Output(_StrictModel):
    """Strict structured output for MT-10 targeted follow-up generation."""

    followup_question: SingleLineText
    target_expected_fact_ids: list[NonEmptyText] = Field(min_length=1, max_length=3)
    rationale: SingleLineText


# ---------------------------------------------------------------------------
# EV-01: fact_grounding_validate (internal evidence-grounding verification)
# ---------------------------------------------------------------------------


class FactGroundingInput(_StrictModel):
    """Expected fact plus resolved repository excerpts for semantic grounding."""

    fact_text: NonEmptyText
    excerpts: list[RankedExcerpt] = Field(default_factory=list, max_length=20)


class _EV01SupportedOrPartialOutput(_StrictModel):
    """Schema branch for supported/partially_supported requiring supporting_excerpt_ids."""

    status: Literal["supported", "partially_supported"]
    supporting_excerpt_ids: list[NonEmptyText] = Field(min_length=1, max_length=10)
    contradicting_excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    supporting_span: str | None = None
    explanation: NonEmptyText


class _EV01ContradictedOutput(_StrictModel):
    """Schema branch for contradicted requiring contradicting_excerpt_ids."""

    status: Literal["contradicted"]
    supporting_excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    contradicting_excerpt_ids: list[NonEmptyText] = Field(min_length=1, max_length=10)
    supporting_span: str | None = None
    explanation: NonEmptyText


class _EV01UnprovenOutput(_StrictModel):
    """Schema branch for unsupported/insufficient_evidence allowing empty ID lists."""

    status: Literal["unsupported", "insufficient_evidence"]
    supporting_excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    contradicting_excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    supporting_span: str | None = None
    explanation: NonEmptyText


_EV01_JSON_SCHEMA_ADAPTER: TypeAdapter[
    Union[_EV01SupportedOrPartialOutput, _EV01ContradictedOutput, _EV01UnprovenOutput]
] = TypeAdapter(
    Union[_EV01SupportedOrPartialOutput, _EV01ContradictedOutput, _EV01UnprovenOutput]
)


class FactGroundingOutput(_StrictModel):
    """Strict structured output for semantic fact-grounding validation."""

    status: Literal[
        "supported",
        "partially_supported",
        "unsupported",
        "insufficient_evidence",
        "contradicted",
    ]
    supporting_excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    contradicting_excerpt_ids: list[NonEmptyText] = Field(default_factory=list, max_length=10)
    supporting_span: str | None = None
    explanation: NonEmptyText

    @classmethod
    def model_json_schema(
        cls,
        by_alias: bool | None = None,
        ref_template: str = DEFAULT_REF_TEMPLATE,
        schema_generator: type[GenerateJsonSchema] = GenerateJsonSchema,
        mode: JsonSchemaMode = "validation",
        *,
        union_format: Literal["any_of", "primitive_type_array"] = "any_of",
    ) -> dict[str, Any]:
        """Return a status-conditioned union JSON schema compatible with GBNF."""
        return _EV01_JSON_SCHEMA_ADAPTER.json_schema(
            by_alias=by_alias,
            ref_template=ref_template,
            union_format=union_format,
            schema_generator=schema_generator,
            mode=mode,
        )

    @model_validator(mode="after")
    def _validate_status_bindings(self) -> FactGroundingOutput:
        if self.status in ("supported", "partially_supported") and not self.supporting_excerpt_ids:
            raise ValueError(
                f"FactGroundingOutput status={self.status!r} requires non-empty supporting_excerpt_ids"
            )
        if self.status == "contradicted" and not self.contradicting_excerpt_ids:
            raise ValueError(
                "FactGroundingOutput status='contradicted' requires non-empty contradicting_excerpt_ids"
            )
        return self


TaskInput = Union[
    MT01Input,
    MT02Input,
    MT03Input,
    MT04Input,
    MT05Input,
    MT06Input,
    MT07Input,
    MT08Input,
    MT09Input,
    MT10Input,
    FactGroundingInput,
]

TaskOutput = Union[
    MT01Output,
    MT02Output,
    MT03Output,
    MT04Output,
    MT05Output,
    MT06Output,
    MT07Output,
    MT08Output,
    MT09Output,
    MT10Output,
    FactGroundingOutput,
]


# ---------------------------------------------------------------------------
# Deterministic fallbacks (06 §5)
# ---------------------------------------------------------------------------


def _extract_tech_tokens(text: str) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for token in _KNOWN_TECH_TOKENS:
        if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", lowered):
            found.append(token)
    return found[:30]


def _fallback_mt01(inp: MT01Input) -> MT01Output:
    """Heading/bullet/URL segmentation fallback for MT-01."""
    projects: list[ExtractedResumeProject] = []
    current_name: str | None = None
    current_bullets: list[str] = []

    def _flush() -> None:
        if current_name and len(projects) < 20:
            joined = " ".join([current_name, *current_bullets])
            projects.append(
                ExtractedResumeProject(
                    name=current_name,
                    technologies=_extract_tech_tokens(joined),
                    bullets=current_bullets[:30],
                )
            )

    for raw_line in inp.scrubbed_resume_sections.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        bullet_match = _BULLET_PREFIX_RE.match(line)
        if bullet_match:
            body = bullet_match.group("body").strip()
            if body:
                if current_name is None:
                    current_name = body[:80]
                current_bullets.append(body)
            continue
        heading_match = _HEADING_RE.match(line)
        if heading_match or _URL_RE.search(line):
            _flush()
            cleaned = _URL_RE.sub("", line).lstrip("#").strip(" -:|")
            current_name = (
                heading_match.group("title").strip()
                if heading_match and not _URL_RE.search(line)
                else (cleaned or line)
            )
            current_bullets = []
        elif current_name is not None:
            current_bullets.append(line)

    _flush()
    return MT01Output(projects=projects)


def _fallback_mt02(inp: MT02Input) -> MT02Output:
    """One feature claim per bullet fallback for MT-02."""
    text = inp.bullet_text.strip()
    if not text:
        return MT02Output(claims=[])
    return MT02Output(claims=[AtomizedClaim(claim_type="feature", quote=text)])


def _fallback_mt03(inp: MT03Input) -> MT03Output:
    """Conservative not_found fallback for MT-03 (stays unverifiable)."""
    _ = inp
    return MT03Output(label="not_found", excerpt_id=None)


def _fallback_mt04(inp: MT04Input) -> MT04Output:
    """Bullet split under Requirements heading fallback for MT-04."""
    requirements: list[ExtractedRequirement] = []
    in_requirements = False
    has_requirements_heading = False

    for raw_line in inp.jd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#") or line.endswith(":"):
            lowered = line.lower()
            if "requirement" in lowered or "qualification" in lowered or "skill" in lowered:
                in_requirements = True
                has_requirements_heading = True
            elif has_requirements_heading:
                in_requirements = False
            continue
        bullet_match = _BULLET_PREFIX_RE.match(line)
        if bullet_match and (in_requirements or not has_requirements_heading):
            body = bullet_match.group("body").strip()
            if body and len(requirements) < 30:
                skills = _extract_tech_tokens(body)
                requirements.append(
                    ExtractedRequirement(
                        quote=body,
                        skills=skills,
                        assessable=bool(skills) or len(body.split()) >= 3,
                    )
                )

    return MT04Output(requirements=requirements)


def _fallback_mt05(inp: MT05Input) -> MT05Output:
    """Import/pattern rule facts fallback for MT-05."""
    decisions: list[LabeledDecision] = []
    for excerpt in inp.excerpts:
        for line in excerpt.content.splitlines():
            match = _IMPORT_PATTERN_RE.match(line)
            if not match:
                continue
            mod = (
                match.group("mod1")
                or match.group("mod2")
                or match.group("mod3")
                or match.group("mod4")
            )
            if mod and len(decisions) < 15:
                decisions.append(
                    LabeledDecision(
                        decision_kind="dependency_import",
                        excerpt_id=excerpt.excerpt_id,
                        identifier_desc=mod,
                    )
                )
    return MT05Output(decisions=decisions)


_MT06_OWNERSHIP_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:commit|commits|wrote|built|debug|debugged|broke|history|initial)(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
_MT06_DESIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:why|trade-off|tradeoff|alternative|alternatives|scale|scaling|change|adapt)(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
_MT06_JOB_FIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:requirement|requirements|role|job|production)(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)
_MT06_L4_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:adapt|if|constraint|constraints|scale|scaling|change)(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
_MT06_L3_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:why|trade-off|tradeoff)(?![A-Za-z0-9_.])", re.IGNORECASE)
_MT06_L2_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:how|walk me through|flow)(?![A-Za-z0-9_.])", re.IGNORECASE)


def _fallback_mt06(inp: MT06Input) -> MT06Output:
    """Keyword heuristic fallback for MT-06."""
    text = inp.question_text.strip()
    if _MT06_OWNERSHIP_RE.search(text):
        area: AreaName = "ownership"
    elif _MT06_DESIGN_RE.search(text):
        area = "design_reasoning"
    elif _MT06_JOB_FIT_RE.search(text):
        area = "job_fit"
    else:
        area = "understanding"

    if _MT06_L4_RE.search(text):
        level: SkillLevel = 4
    elif _MT06_L3_RE.search(text):
        level = 3
    elif _MT06_L2_RE.search(text):
        level = 2
    else:
        level = 1

    identifiers = [
        tok
        for tok in _IDENT_RE.findall(text)
        if "_" in tok or any(ch.isupper() for ch in tok[1:])
    ][:20]
    return MT06Output(area=area, level=level, identifiers=identifiers)


def _fallback_mt07(inp: MT07Input) -> MT07Output:
    """Empty checklist fallback for MT-07 (low weight + fallback_used)."""
    _ = inp
    return MT07Output(facts=[])


def _fallback_mt08(inp: MT08Input) -> MT08Output:
    """Non-evidentiary fallback for MT-08 (no evidence appended)."""
    specificity: Literal["vague", "no_answer"] = (
        "no_answer" if not inp.candidate_answer.strip() else "vague"
    )
    results = [
        FactResult(fact_id=item.fact_id, status="absent")
        for item in inp.checklist
    ]
    return MT08Output(
        fact_results=results,
        specificity=specificity,
        manipulation_flags=[],
    )


def _fallback_mt09(inp: MT09Input) -> MT09Output:
    """Skip assertion check fallback for MT-09."""
    _ = inp
    return MT09Output(assertions=[])


def _fallback_mt10(inp: MT10Input) -> MT10Output:
    """Conservative deterministic fallback for MT-10 targeting the first unresolved fact."""
    target_id = inp.unresolved_fact_ids[0] if inp.unresolved_fact_ids else (
        inp.checklist[0].fact_id if inp.checklist else "fact_fallback"
    )
    return MT10Output(
        followup_question="Could you walk through the specific implementation details that are still missing?",
        target_expected_fact_ids=[target_id],
        rationale="Fallback follow-up targeting unresolved expected fact.",
    )


def _fallback_ev01(inp: FactGroundingInput) -> FactGroundingOutput:
    """Conservative fail-closed fallback for EV-01 (never promotes unvalidated facts)."""
    _ = inp
    return FactGroundingOutput(
        status="insufficient_evidence",
        supporting_excerpt_ids=[],
        contradicting_excerpt_ids=[],
        supporting_span=None,
        explanation="Semantic grounding validation did not complete; failing closed.",
    )


# ---------------------------------------------------------------------------
# Task Specification Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelTaskSpec:
    """Immutable specification of one registered gateway model task."""

    task_id: TaskId
    name: str
    purpose: str
    used_by: str
    input_model: type[TaskInput]
    output_model: type[TaskOutput]
    max_tokens: int
    fallback_fn: Callable[[Any], TaskOutput]


_TASK_SPECS: tuple[ModelTaskSpec, ...] = (
    ModelTaskSpec(
        task_id="MT-01",
        name="resume_projects",
        purpose="Extract project names, tech tokens, and bullet quotes from scrubbed resume sections.",
        used_by="claims",
        input_model=MT01Input,
        output_model=MT01Output,
        max_tokens=256,
        fallback_fn=_fallback_mt01,
    ),
    ModelTaskSpec(
        task_id="MT-02",
        name="claim_atomize",
        purpose="Split one resume bullet into atomic (claim_type, quote) spans.",
        used_by="claims",
        input_model=MT02Input,
        output_model=MT02Output,
        max_tokens=256,
        fallback_fn=_fallback_mt02,
    ),
    ModelTaskSpec(
        task_id="MT-03",
        name="claim_evidence_label",
        purpose="Label whether ranked excerpts support, contradict, or do not establish a claim.",
        used_by="claims",
        input_model=MT03Input,
        output_model=MT03Output,
        max_tokens=128,
        fallback_fn=_fallback_mt03,
    ),
    ModelTaskSpec(
        task_id="MT-04",
        name="jd_requirements",
        purpose="Extract concrete requirements (quote, skills, assessable) from job_description.md.",
        used_by="job",
        input_model=MT04Input,
        output_model=MT04Output,
        max_tokens=512,
        fallback_fn=_fallback_mt04,
    ),
    ModelTaskSpec(
        task_id="MT-05",
        name="decision_label",
        purpose="Label architectural/implementation decisions from ranked main-branch excerpts.",
        used_by="repo_intel",
        input_model=MT05Input,
        output_model=MT05Output,
        max_tokens=224,
        fallback_fn=_fallback_mt05,
    ),
    ModelTaskSpec(
        task_id="MT-06",
        name="question_classify",
        purpose="Classify asked(question) area, level, and mentioned code identifiers.",
        used_by="planner",
        input_model=MT06Input,
        output_model=MT06Output,
        max_tokens=128,
        fallback_fn=_fallback_mt06,
    ),
    ModelTaskSpec(
        task_id="MT-07",
        name="expected_facts_adhoc",
        purpose="Build a short code-anchored fact checklist for an ad-hoc question.",
        used_by="evaluator",
        input_model=MT07Input,
        output_model=MT07Output,
        max_tokens=160,
        fallback_fn=_fallback_mt07,
    ),
    ModelTaskSpec(
        task_id="MT-08",
        name="answer_grade",
        purpose="Grade candidate answer against checklist facts, specificity, and manipulation flags.",
        used_by="evaluator",
        input_model=MT08Input,
        output_model=MT08Output,
        max_tokens=384,
        fallback_fn=_fallback_mt08,
    ),
    ModelTaskSpec(
        task_id="MT-09",
        name="assertion_extract",
        purpose="Extract exact-span factual assertions and kinds from candidate answer.",
        used_by="evaluator",
        input_model=MT09Input,
        output_model=MT09Output,
        max_tokens=128,
        fallback_fn=_fallback_mt09,
    ),
    ModelTaskSpec(
        task_id="MT-10",
        name="followup_generate",
        purpose="Generate one concise single-line follow-up targeting unresolved expected facts.",
        used_by="evaluator",
        input_model=MT10Input,
        output_model=MT10Output,
        max_tokens=64,
        fallback_fn=_fallback_mt10,
    ),
)

TASK_REGISTRY: dict[str, ModelTaskSpec] = {spec.task_id: spec for spec in _TASK_SPECS}

FACT_GROUNDING_TASK_SPEC = ModelTaskSpec(
    task_id="EV-01",
    name="fact_grounding_validate",
    purpose="Assess whether resolved repository excerpts semantically support an expected fact.",
    used_by="state_evidence",
    input_model=FactGroundingInput,
    output_model=FactGroundingOutput,
    max_tokens=192,
    fallback_fn=_fallback_ev01,
)


def get_task(task_id: str) -> ModelTaskSpec:
    """Return the registered ``ModelTaskSpec`` for *task_id* or raise ``KeyError``."""
    if task_id not in TASK_REGISTRY:
        raise KeyError(f"Unknown model task ID: {task_id!r}")
    return TASK_REGISTRY[task_id]


def list_task_ids() -> tuple[str, ...]:
    """Return all registered MT task IDs in sorted deterministic order."""
    return tuple(spec.task_id for spec in _TASK_SPECS)


__all__ = [
    "TASK_REGISTRY",
    "AdhocExpectedFact",
    "AtomizedClaim",
    "ChecklistItem",
    "ExtractedRequirement",
    "ExtractedResumeProject",
    "FACT_GROUNDING_TASK_SPEC",
    "FactGroundingInput",
    "FactGroundingOutput",
    "LabeledDecision",
    "MT01Input",
    "MT01Output",
    "MT02Input",
    "MT02Output",
    "MT03Input",
    "MT03Output",
    "MT04Input",
    "MT04Output",
    "MT05Input",
    "MT05Output",
    "MT06Input",
    "MT06Output",
    "MT07Input",
    "MT07Output",
    "MT08Input",
    "MT08Output",
    "MT09Input",
    "MT09Output",
    "MT10Input",
    "MT10Output",
    "ModelTaskSpec",
    "RankedExcerpt",
    "TaskId",
    "TaskInput",
    "TaskOutput",
    "get_task",
    "list_task_ids",
]
