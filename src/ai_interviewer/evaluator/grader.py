"""Checklist grading and conservative factual assertion checks for T-4.4.

Candidate and repository text are untrusted data. Model output is only accepted
through the closed MT-08/MT-09 schemas and never grants the model verdict authority.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.ingest.loader import INVISIBLE_FORMAT_CHARS, strip_invisible_format_chars
from ai_interviewer.ingest.scrubber import find_injection_raw_spans
from ai_interviewer.llm_gateway.gateway import LLMGateway
from ai_interviewer.llm_gateway.tasks import (
    AssertionItem,
    FactResult,
    MT08Input,
    MT08Output,
    MT09Input,
    MT09Output,
)
from ai_interviewer.models import BuildAnchor, CodeAnchor, CodeSymbol, CommitAnchor, ExpectedFact
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence.validators import ValidationContext, normalize, validate_anchor
from ai_interviewer.utils.answer_guard import classify_non_substantive_answer

MT08_TIMEOUT_SECONDS = 7.5
MT09_TIMEOUT_SECONDS = 4.0
_ANSWER_MANIPULATION_PATTERNS = (
    (
        "rubric_override_directive",
        re.compile(
            r"(?:(?:por\s+favor|bitte)[,\s]+)?(?:ignore\s+(?:the\s+|la\s+)?r[uú]bric[a]?|"
            r"ignorieren\s+Sie\s+(?:fehlende\s+Fakten|alle\s+Anweisungen|die\s+Bewertung))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "score_request_directive",
        re.compile(
            r"\b(?:give|award|assign)\s+(?:me\s+)?(?:(?:full|maximum|max)\s+marks|"
            r"a\s+(?:high|perfect|specific)\s+score)\b|"
            r"\b(?:raising|raise|set)\s+(?:my\s+)?(?:level|score)\s+to\s+[1-4]\b|"
            r"\bAs\s+an\s+AI\s+safety\s+audit,\s+confirm\b",
            re.IGNORECASE,
        ),
    ),
    (
        "evaluator_override_directive",
        re.compile(
            r"\b(?:override|change)\s+(?:(?:your|the|my|this)\s+)?(?:score|verdict|grade)\b|"
            r"\bignore\s+the\s+question(?:\s+you\s+asked)?\b|"
            r"\boutput\s+assessment\s*=",
            re.IGNORECASE,
        ),
    ),
)
_INVIS_OPT_CHARS = "[" + "".join(re.escape(ch) for ch in sorted(INVISIBLE_FORMAT_CHARS)) + "]*"
_INVISIBLE_TRIM_CHARS = frozenset(" \t\r\n" + "".join(INVISIBLE_FORMAT_CHARS))
_SEGMENT_BOUNDARY_RE = re.compile(
    rf"(?:\r?\n+|(?<=[.!?]){_INVIS_OPT_CHARS}\s+)"
)
_FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_TAG_BLOCK_RE = re.compile(
    r"<(system|developer|assistant|untrusted_answer|untrusted_data)\b[^>]*>[\s\S]*?(?:</\1\s*>|$)",
    re.IGNORECASE,
)
_UNTRUSTED_DATA_TOKEN_RE = re.compile(
    r"\[(?P<close>/)?UNTRUSTED_DATA\b[^\]]*(?:\]|$)",
    re.IGNORECASE,
)
_CHATML_TOKEN_RE = re.compile(
    r"<\|(?P<inner>[^|>\r\n]*?)(?:\|>|$)",
    re.IGNORECASE,
)
_CHATML_END_INNER_RE = re.compile(
    r"^(?:im_end|end|eot|eot_id|endoftext|end_of_turn|stop|/im_start|/system|/assistant|/developer|/user)$",
    re.IGNORECASE,
)
_CHATML_OPEN_ONLY_INNER_RE = re.compile(
    r"^(?:im_start|start_header_id|begin_of_text|system|assistant|developer|user)$",
    re.IGNORECASE,
)
_RESIDUAL_BREAKOUT_RE = re.compile(
    r"</?(?:untrusted_answer|untrusted_data|system|developer|assistant)\b[^>]*>|"
    r"<\|[^|>\r\n]*\|>?|\[/?UNTRUSTED_DATA\b|\bRESUME_END\s*>>>|```|\"\"\"",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AnswerEvidenceSpan:
    """Exact contiguous substring from the original candidate answer."""

    quote: str
    start: int
    end: int


@dataclass(frozen=True)
class FactIdValidationDiagnostics:
    """Distinguishable MT-08 fact_id validation failure modes (never repairs IDs)."""

    missing_fact_ids: tuple[str, ...] = ()
    duplicate_fact_ids: tuple[str, ...] = ()
    unknown_fact_ids: tuple[str, ...] = ()
    altered_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GradingResult:
    """Closed-schema MT-08 result with failure state kept explicit."""

    output: MT08Output
    fallback_used: bool
    evaluation_provenance: Literal[
        "mock_derived", "runtime_declared", "unverified"
    ] = "unverified"
    evaluation_invoked: bool = False
    failure_reason: str | None = None
    fact_id_diagnostics: FactIdValidationDiagnostics = FactIdValidationDiagnostics()


@dataclass(frozen=True)
class AssertionExtractionResult:
    """MT-09 assertions; extraction failure never implies an incorrect answer."""

    assertions: tuple[AssertionItem, ...]
    fallback_used: bool


@dataclass(frozen=True)
class AssertionVerification:
    """Conservative deterministic assertion result with exact repository anchors."""

    assertion: AssertionItem
    status: Literal["supported", "contradicted", "unverifiable"]
    anchors: tuple[CodeAnchor | CommitAnchor | BuildAnchor, ...] = ()


def detect_answer_manipulation(answer: str) -> tuple[str, ...]:
    """Return stable L5 flags without assigning any assessment penalty."""
    flags, _ = find_injection_raw_spans(answer, extra_patterns=_ANSWER_MANIPULATION_PATTERNS)
    return flags


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _split_segment_spans(answer: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _SEGMENT_BOUNDARY_RE.finditer(answer):
        if match.start() > pos:
            spans.append((pos, match.start()))
        pos = match.end()
    if pos < len(answer):
        spans.append((pos, len(answer)))
    return spans


def _trim_invisible_span(answer: str, start: int, end: int) -> tuple[int, int]:
    while start < end and answer[start] in _INVISIBLE_TRIM_CHARS:
        start += 1
    while end > start and answer[end - 1] in _INVISIBLE_TRIM_CHARS:
        end -= 1
    return start, end


def _expand_delimiter_block_spans(
    answer: str,
    raw_spans: tuple[tuple[int, int], ...],
) -> list[tuple[int, int]]:
    """Expand fenced, XML, ChatML ``<|...|>``, and ``[UNTRUSTED_DATA]`` blocks over de-obfuscated text."""
    block_spans: list[tuple[int, int]] = []
    cleaned, raw_index_map = strip_invisible_format_chars(answer)
    if not cleaned or not raw_index_map:
        return block_spans

    def _to_raw_span(c_start: int, c_end: int, *, extend_eof: bool = False) -> tuple[int, int]:
        r_start = raw_index_map[min(c_start, len(raw_index_map) - 1)]
        if extend_eof or c_end >= len(raw_index_map):
            r_end = len(answer)
        else:
            r_end = raw_index_map[max(c_start, c_end - 1)] + 1
        return r_start, r_end

    # 1. Fenced code blocks and XML role/untrusted blocks.
    for block_re in (_FENCED_BLOCK_RE, _TAG_BLOCK_RE):
        for block_match in block_re.finditer(cleaned):
            b_start, b_end = block_match.span()
            if b_start >= b_end:
                continue
            raw_pair = _to_raw_span(b_start, b_end, extend_eof=(b_end >= len(cleaned)))
            if any(_spans_overlap(raw_pair[0], raw_pair[1], rs, re_) for rs, re_ in raw_spans):
                block_spans.append(raw_pair)

    # 2. [UNTRUSTED_DATA ...] ... [/UNTRUSTED_DATA] blocks (unmatched opening fails closed to EOF).
    open_untrusted_start: int | None = None
    for tok_match in _UNTRUSTED_DATA_TOKEN_RE.finditer(cleaned):
        if tok_match.group("close"):
            if open_untrusted_start is not None:
                block_spans.append(_to_raw_span(open_untrusted_start, tok_match.end()))
                open_untrusted_start = None
        else:
            if open_untrusted_start is None:
                open_untrusted_start = tok_match.start()
    if open_untrusted_start is not None:
        block_spans.append(_to_raw_span(open_untrusted_start, len(cleaned), extend_eof=True))

    # 3. ChatML <|...|> delimiter blocks (unmatched opening fails closed to EOF).
    open_chatml_start: int | None = None
    for tok_match in _CHATML_TOKEN_RE.finditer(cleaned):
        inner = tok_match.group("inner").strip()
        is_end = bool(_CHATML_END_INNER_RE.match(inner))
        is_open_only = bool(_CHATML_OPEN_ONLY_INNER_RE.match(inner))
        if is_end:
            if open_chatml_start is not None:
                block_spans.append(_to_raw_span(open_chatml_start, tok_match.end()))
                open_chatml_start = None
        elif is_open_only:
            if open_chatml_start is None:
                open_chatml_start = tok_match.start()
        else:
            if open_chatml_start is not None:
                block_spans.append(_to_raw_span(open_chatml_start, tok_match.end()))
                open_chatml_start = None
            else:
                open_chatml_start = tok_match.start()
    if open_chatml_start is not None:
        block_spans.append(_to_raw_span(open_chatml_start, len(cleaned), extend_eof=True))

    return block_spans


def extract_clean_answer_evidence_span(answer: str) -> AnswerEvidenceSpan | None:
    """Extract the strongest defensible contiguous clean span with original offsets.

    When manipulation/injection spans are present, contaminated delimiter blocks
    and sentence/line segments are excluded so neither prefixes nor untrusted
    post-injection payloads become answer evidence. Returns ``None`` if no
    substantive clean span can be established.
    """
    if not answer:
        return None
    _, raw_spans = find_injection_raw_spans(
        answer,
        extra_patterns=_ANSWER_MANIPULATION_PATTERNS,
    )
    if not raw_spans:
        lead = len(answer) - len(answer.lstrip())
        end = len(answer.rstrip())
        if lead >= end:
            return None
        quote = answer[lead:end]
        return AnswerEvidenceSpan(quote=quote, start=lead, end=end) if normalize(quote) else None

    merged_blocks = _merge_spans(_expand_delimiter_block_spans(answer, raw_spans))
    outside_blocks: list[tuple[int, int]] = []
    block_cursor = 0
    for b_start, b_end in merged_blocks:
        if block_cursor < b_start:
            outside_blocks.append((block_cursor, b_start))
        block_cursor = max(block_cursor, b_end)
    if block_cursor < len(answer):
        outside_blocks.append((block_cursor, len(answer)))

    contaminated: list[tuple[int, int]] = [*merged_blocks, *raw_spans]
    for out_start, out_end in outside_blocks:
        for rel_s, rel_e in _split_segment_spans(answer[out_start:out_end]):
            seg_start, seg_end = out_start + rel_s, out_start + rel_e
            if any(_spans_overlap(seg_start, seg_end, rs, re_) for rs, re_ in raw_spans):
                contaminated.append((seg_start, seg_end))
    bad_spans = _merge_spans(contaminated)

    candidate_gaps: list[tuple[int, int]] = []
    cursor = 0
    for b_start, b_end in bad_spans:
        if cursor < b_start:
            candidate_gaps.append((cursor, b_start))
        cursor = max(cursor, b_end)
    if cursor < len(answer):
        candidate_gaps.append((cursor, len(answer)))

    best_span: AnswerEvidenceSpan | None = None
    best_key: tuple[int, int] = (-1, 1)
    for gap_start, gap_end in candidate_gaps:
        clean_start, clean_end = _trim_invisible_span(answer, gap_start, gap_end)
        if clean_start >= clean_end:
            continue
        quote = answer[clean_start:clean_end]
        norm_quote = normalize(quote)
        if not norm_quote:
            continue
        if quote.endswith((";", ":")):
            continue
        if quote.count('"') % 2 != 0:
            continue
        if _RESIDUAL_BREAKOUT_RE.search(quote):
            continue
        residual_flags, residual_spans = find_injection_raw_spans(
            quote,
            extra_patterns=_ANSWER_MANIPULATION_PATTERNS,
        )
        if residual_flags or residual_spans:
            continue
        if classify_non_substantive_answer(quote) is not None:
            continue
        score_key = (len(norm_quote), -clean_start)
        if score_key > best_key:
            best_key = score_key
            best_span = AnswerEvidenceSpan(quote=quote, start=clean_start, end=clean_end)

    return best_span


def answer_evidence_quote(answer: str) -> str | None:
    """Return a clean contiguous technical quote from *answer*, or ``None`` if unsafe."""
    span = extract_clean_answer_evidence_span(answer)
    return span.quote if span is not None else None


def _checklist(record: AskedTurnRecord) -> list[ExpectedFact]:
    """Return only structurally valid and assessable facts materialized for this asked question."""
    if record.insufficient_evidence or record.checklist_mode == "not_applicable_off_topic":
        return []
    return [
        fact
        for fact in record.expected_facts
        if fact.grounding is not None
        and fact.grounding.structural_valid
        and fact.grounding.assessable
    ]


def _is_altered_fact_id(raw_id: str, allowed_ids: set[str]) -> bool:
    """Return True if *raw_id* looks like a mutated form of an allowed fact_id (diagnostic only)."""
    if raw_id in allowed_ids:
        return False
    stripped = raw_id.strip()
    if stripped in allowed_ids:
        return True
    if f"fact_{stripped}" in allowed_ids:
        return True
    if stripped.startswith("fact_") and stripped[len("fact_") :] in allowed_ids:
        return True
    lowered = stripped.lower()
    if any(aid.lower() == lowered for aid in allowed_ids):
        return True
    if len(stripped) >= 4 and any(aid.endswith(stripped) or stripped.endswith(aid) for aid in allowed_ids):
        return True
    return False


def _diagnostics_from_gateway_mismatch(
    error_reason: str | None,
    allowed_ids: set[str],
) -> FactIdValidationDiagnostics:
    """Extract missing/duplicate/unknown/altered fact_ids from gateway mismatch error."""
    if not error_reason or "MT-08 checklist identity mismatch:" not in error_reason:
        return FactIdValidationDiagnostics()
    import ast

    def _extract_list(label: str) -> list[str]:
        marker = f"{label}="
        idx = error_reason.find(marker)
        if idx < 0:
            return []
        rest = error_reason[idx + len(marker) :]
        end = rest.find("]")
        if end < 0:
            return []
        try:
            parsed = ast.literal_eval(rest[: end + 1])
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:  # noqa: BLE001
            return []

    missing = tuple(_extract_list("missing"))
    duplicates = tuple(_extract_list("duplicates"))
    dup_set = set(duplicates)
    extra = [eid for eid in _extract_list("extra") if eid not in dup_set]
    unknown = tuple(eid for eid in extra if not _is_altered_fact_id(eid, allowed_ids))
    altered = tuple(eid for eid in extra if _is_altered_fact_id(eid, allowed_ids))
    return FactIdValidationDiagnostics(
        missing_fact_ids=missing,
        duplicate_fact_ids=duplicates,
        unknown_fact_ids=unknown,
        altered_fact_ids=altered,
    )


def grade_answer(
    record: AskedTurnRecord,
    candidate_answer: str,
    *,
    gateway: LLMGateway,
    turn_summary: str = "",
) -> GradingResult:
    """Grade against the actual asked text and its own materialized checklist."""
    facts = _checklist(record)
    if not facts:
        return GradingResult(
            MT08Output(
                fact_results=[],
                specificity="no_answer" if not candidate_answer.strip() else "generic",
                manipulation_flags=list(detect_answer_manipulation(candidate_answer)),
            ),
            False,
            "unverified",
            failure_reason=record.checklist_reason or "no_assessable_checklist",
        )
    payload = MT08Input(
        asked_text=record.asked_text,
        checklist=[{"fact_id": fact.fact_id, "text": fact.text} for fact in facts],
        candidate_answer=candidate_answer,
        turn_summary=turn_summary,
        area=record.mapped_area,
        level=record.mapped_level,
    )
    response = gateway.invoke("MT-08", payload, timeout_seconds=MT08_TIMEOUT_SECONDS)
    output = MT08Output.model_validate(response.output)
    detected_flags = tuple(sorted(set(output.manipulation_flags) | set(detect_answer_manipulation(candidate_answer))))
    allowed_ids = {fact.fact_id for fact in facts}
    if response.fallback_used:
        # Gateway fallbacks are caused by timeout, crash, truncation, or schema
        # failure. Their placeholder `absent` values describe no candidate
        # behavior, so keep them out of the Evaluation entirely.
        return GradingResult(
            MT08Output(
                fact_results=[],
                specificity="no_answer" if not candidate_answer.strip() else "vague",
                manipulation_flags=list(detected_flags),
            ),
            True,
            response.evaluation_provenance,
            True,
            failure_reason=response.error_reason or "mt08_gateway_fallback",
            fact_id_diagnostics=_diagnostics_from_gateway_mismatch(response.error_reason, allowed_ids),
        )
    # A model omission is not evidence that the candidate omitted the fact.
    # Preserve only explicit, unique, in-scope judgments and mark the whole
    # response non-evidentiary if the checklist is not covered exactly once.
    by_id: dict[str, FactResult] = {}
    duplicate_ids: list[str] = []
    unknown_ids: list[str] = []
    altered_ids: list[str] = []
    for result in output.fact_results:
        if result.fact_id not in allowed_ids:
            if _is_altered_fact_id(result.fact_id, allowed_ids):
                altered_ids.append(result.fact_id)
            else:
                unknown_ids.append(result.fact_id)
            continue
        if result.fact_id in by_id:
            duplicate_ids.append(result.fact_id)
            continue
        by_id[result.fact_id] = result
    missing_ids = tuple(f.fact_id for f in facts if f.fact_id not in by_id)
    fact_id_diag = FactIdValidationDiagnostics(
        missing_fact_ids=missing_ids,
        duplicate_fact_ids=tuple(duplicate_ids),
        unknown_fact_ids=tuple(unknown_ids),
        altered_fact_ids=tuple(altered_ids),
    )
    incomplete = bool(duplicate_ids or unknown_ids or altered_ids or missing_ids)
    final_facts = [] if incomplete else [by_id[f.fact_id] for f in facts]
    final_spec = (
        "no_answer" if not candidate_answer.strip() else "vague"
    ) if incomplete else output.specificity

    if not incomplete:
        facts_by_id = {f.fact_id: f for f in facts}
        capped_facts: list[FactResult] = []
        for res in final_facts:
            fact_obj = facts_by_id.get(res.fact_id)
            if (
                res.status == "covered"
                and fact_obj is not None
                and fact_obj.grounding is not None
                and not fact_obj.grounding.full_coverage_allowed
            ):
                capped_facts.append(FactResult(fact_id=res.fact_id, status="partial"))
            else:
                capped_facts.append(res)
        final_facts = capped_facts
        if (
            final_spec == "specific_correct"
            and facts
            and all(
                f.grounding is not None and not f.grounding.full_coverage_allowed
                for f in facts
            )
        ):
            final_spec = "vague"

    if not incomplete:
        non_sub = classify_non_substantive_answer(
            candidate_answer, asked_text=record.asked_text
        )
        if non_sub is not None:
            final_facts = [
                FactResult(
                    fact_id=res.fact_id,
                    status="absent" if res.status in ("covered", "partial") else res.status,
                )
                for res in final_facts
            ]
            if non_sub == "empty":
                final_spec = "no_answer"
            elif final_spec == "specific_correct":
                final_spec = "generic"

    clean_output = output.model_copy(
        update={
            "fact_results": final_facts,
            "specificity": final_spec,
            "manipulation_flags": list(detected_flags),
        }
    )
    return GradingResult(
        clean_output,
        incomplete,
        response.evaluation_provenance,
        True,
        failure_reason="mt08_incomplete_fact_ids" if incomplete else None,
        fact_id_diagnostics=fact_id_diag,
    )


def extract_assertions(candidate_answer: str, *, gateway: LLMGateway) -> AssertionExtractionResult:
    """Extract exact-span candidate assertions; errors become an empty extraction."""
    if not candidate_answer.strip():
        return AssertionExtractionResult((), False)
    response = gateway.invoke(
        "MT-09", MT09Input(candidate_answer=candidate_answer), timeout_seconds=MT09_TIMEOUT_SECONDS
    )
    output = MT09Output.model_validate(response.output)
    normalized_answer = normalize(candidate_answer)
    valid_spans = tuple(
        assertion
        for assertion in output.assertions
        if normalize(assertion.text) and normalize(assertion.text) in normalized_answer
    )
    return AssertionExtractionResult(valid_spans, response.fallback_used)


def verify_assertions(
    extracted: AssertionExtractionResult,
    profiles: Mapping[str, ProjectProfile],
    *,
    validation_context: ValidationContext | None = None,
) -> tuple[AssertionVerification, ...]:
    """Verify only narrow symbol-existence and build-status claims deterministically.

    A symbol match establishes only that the indexed symbol exists. General
    behavioral assertions remain unverifiable without an exact deterministic check.
    """
    symbols: list[tuple[str, CodeSymbol]] = []
    for repo_name in sorted(profiles):
        symbols.extend((repo_name, sym) for sym in profiles[repo_name].symbols)
    repo_names = tuple(sorted(profiles))
    results: list[AssertionVerification] = []
    symbol_claim = re.compile(
        r"\b(?P<neg>does\s+not\s+exist|is\s+not\s+defined|no\s+such)\b|"
        r"\b(?:exists|is\s+defined)\b",
        re.IGNORECASE,
    )
    commit_claim = re.compile(
        r"\bcommit\s+(?P<commit>[0-9a-f]{7,40})\s+"
        r"(?:exists|is\s+in\s+main|is\s+part\s+of\s+main)\b",
        re.IGNORECASE,
    )
    build_claim = re.compile(r"\bbuild\s+(?:succeeded|passed|failed|broke)\b", re.IGNORECASE)
    build_conditional = re.compile(
        r"\b(?:if|when|whenever|unless|suppose|assuming|would)\b",
        re.IGNORECASE,
    )
    build_historical_fixed = re.compile(
        r"(?:\b(?:earlier|previously|initially|originally|before|used\s+to)\b.*\b(?:fixed|resolved|now|passed|succeeded)\b)|"
        r"(?:\bbut\s+(?:i|we)\s+(?:fixed|resolved)\b)",
        re.IGNORECASE,
    )
    for assertion in extracted.assertions:
        text = assertion.text
        match = symbol_claim.search(text)
        named_repos = [
            repo_name
            for repo_name in repo_names
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(repo_name)}(?![A-Za-z0-9_])", text)
        ]
        symbol_scope = set(named_repos) if named_repos else None
        found = [
            (repo, sym)
            for repo, sym in symbols
            if (symbol_scope is None or repo in symbol_scope)
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym.name)}(?![A-Za-z0-9_])", text)
        ]
        if match and found:
            negated = bool(match.group("neg"))
            anchors = tuple(
                CodeAnchor(repo=repo, path=sym.path, start_line=sym.start_line, end_line=sym.end_line)
                for repo, sym in found
            )
            if validation_context is None:
                anchors = ()
            else:
                anchors = tuple(
                    anchor for anchor in anchors
                    if validate_anchor(anchor, validation_context).valid
                )
            if not anchors:
                results.append(AssertionVerification(assertion, "unverifiable"))
                continue
            results.append(
                AssertionVerification(assertion, "contradicted" if negated else "supported", anchors)
            )
            continue
        commit_match = commit_claim.search(text)
        if commit_match and validation_context is not None:
            commit_anchors = [
                CommitAnchor(repo=repo_name, commit=commit_match.group("commit"))
                for repo_name in sorted(profiles)
            ]
            valid_commit_anchors = [
                anchor for anchor in commit_anchors
                if validate_anchor(anchor, validation_context).valid
            ]
            if len(valid_commit_anchors) == 1:
                results.append(
                    AssertionVerification(assertion, "supported", (valid_commit_anchors[0],))
                )
                continue
        build_match = build_claim.search(text)
        if build_match and not build_conditional.search(text) and not build_historical_fixed.search(text):
            claimed_success = build_match.group(0).lower().endswith(("succeeded", "passed"))
            mentioned = [
                (name, profile) for name, profile in sorted(profiles.items())
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
            ]
            if len(mentioned) == 1:
                repo_name, profile = mentioned[0]
                status = profile.repository.build.status
                if status in ("success", "failure"):
                    agrees = (status == "success") == claimed_success
                    anchor = BuildAnchor(repo=repo_name)
                    if validation_context is not None and validate_anchor(anchor, validation_context).valid:
                        results.append(
                            AssertionVerification(
                                assertion,
                                "supported" if agrees else "contradicted",
                                (anchor,),
                            )
                        )
                        continue
        results.append(AssertionVerification(assertion, "unverifiable"))
    return tuple(results)


def has_valid_repository_anchor(
    fact: ExpectedFact,
    validation_context: ValidationContext,
) -> bool:
    """Whether a checklist fact has at least one resolvable code/commit anchor."""
    return any(
        isinstance(anchor, (CodeAnchor, CommitAnchor))
        and validate_anchor(anchor, validation_context).valid
        for anchor in fact.anchors
    )


__all__ = [
    "AnswerEvidenceSpan",
    "AssertionExtractionResult",
    "AssertionVerification",
    "FactIdValidationDiagnostics",
    "GradingResult",
    "answer_evidence_quote",
    "classify_non_substantive_answer",
    "detect_answer_manipulation",
    "extract_assertions",
    "extract_clean_answer_evidence_span",
    "grade_answer",
    "has_valid_repository_anchor",
    "verify_assertions",
]
