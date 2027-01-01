"""Evidence-grounding validation for ExpectedFact objects.

Distinguishes structural anchor/excerpt validity from semantic evidence support
against trusted ``main``-branch repository content.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import re
import time
from typing import TYPE_CHECKING, Any

from ai_interviewer.models import (
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceAnchor,
    ExpectedFact,
    FactGroundingResult,
    SemanticSupportStatus,
    StructuralValidationStatus,
)
from ai_interviewer.state_evidence.validators import (
    ValidationContext,
    normalize,
    validate_anchor,
)

if TYPE_CHECKING:
    from ai_interviewer.llm_gateway.gateway import LLMGateway
    from ai_interviewer.llm_gateway.runtime import CancellationToken
    from ai_interviewer.llm_gateway.tasks import RankedExcerpt

DEFAULT_GROUNDING_TIMEOUT_SECONDS = 5.5
DEFAULT_TURN_GROUNDING_BUDGET_SECONDS = 6.5
DEFAULT_EV01_MAX_EXCERPT_BYTES = 4096


def _anchor_repo_name(anchor: EvidenceAnchor) -> str | None:
    if isinstance(anchor, (CodeAnchor, CommitAnchor, BuildAnchor)):
        return anchor.repo
    return None


_CLAIM_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*[A-Za-z0-9]|[A-Za-z0-9]+")
_TRIVIAL_UPPER_TOKENS = frozenset({"I", "A", "ID", "OK", "True", "False", "None"})


def _is_sentence_initial(text: str, start: int) -> bool:
    """Return True when *start* is at the beginning of *text* or follows sentence punctuation."""
    prefix = text[:start].rstrip()
    return not prefix or prefix.endswith((".", "!", "?"))


def _find_ungrounded_named_components(
    fact_text: str,
    cited_contents: Sequence[str],
) -> list[str]:
    """Return named proper/technology components in *fact_text* absent from *cited_contents*."""
    cited_blob = "\n".join(cited_contents).lower()
    missing: list[str] = []
    seen: set[str] = set()
    for match in _CLAIM_TOKEN_RE.finditer(fact_text):
        tok = match.group(0)
        if tok in _TRIVIAL_UPPER_TOKENS or len(tok) < 2:
            continue
        upper_count = sum(1 for ch in tok if ch.isupper())
        if upper_count == 0:
            continue
        is_multi_upper_or_camel = (
            upper_count >= 2
            or tok[0].islower()
            or any(ch.isdigit() for ch in tok)
        )
        if _is_sentence_initial(fact_text, match.start()) and not is_multi_upper_or_camel:
            continue
        tok_low = tok.lower()
        if tok_low in seen:
            continue
        if tok_low not in cited_blob:
            seen.add(tok_low)
            missing.append(tok)
    return missing


def _make_non_assessable_result(
    *,
    fact_id: str,
    structural_valid: bool,
    structural_status: StructuralValidationStatus,
    semantic_status: SemanticSupportStatus,
    project_id: str | None,
    repo_name: str | None,
    validation_method: str,
    explanation: str | None = None,
    failure_reason: str | None = None,
    contradiction_detected: bool = False,
    verified_excerpt_ids: Sequence[str] = (),
) -> FactGroundingResult:
    return FactGroundingResult(
        fact_id=fact_id,
        structural_valid=structural_valid,
        structural_status=structural_status,
        semantic_status=semantic_status,
        assessable=False,
        full_coverage_allowed=False,
        verified_excerpt_ids=list(verified_excerpt_ids),
        supporting_span=None,
        explanation=explanation,
        contradiction_detected=contradiction_detected,
        project_id=project_id,
        repo_name=repo_name,
        validation_method=validation_method,  # type: ignore[arg-type]
        failure_reason=failure_reason,
    )


def _resolve_structural_and_content(
    fact: ExpectedFact,
    *,
    validation_context: ValidationContext,
    expected_project_id: str | None,
    expected_repo_name: str | None,
    excerpts: Sequence[RankedExcerpt],
    anchors_by_excerpt_id: Mapping[str, EvidenceAnchor] | None,
    max_excerpt_bytes: int = 16384,
) -> tuple[list[RankedExcerpt], list[str], bool, FactGroundingResult | None]:
    """Validate structural/scope rules and resolve trusted content from *validation_context*.

    Returns ``(resolved_excerpts, resolved_ids, any_truncated, failure_result)``.
    """
    from ai_interviewer.llm_gateway.tasks import RankedExcerpt

    if not fact.anchors and not excerpts:
        return (
            [],
            [],
            False,
            _make_non_assessable_result(
                fact_id=fact.fact_id,
                structural_valid=False,
                structural_status="empty_evidence",
                semantic_status="insufficient_evidence",
                project_id=expected_project_id,
                repo_name=expected_repo_name,
                validation_method="none",
                explanation="No evidence anchors or excerpts supplied.",
                failure_reason="empty_evidence",
            ),
        )

    # Validate every anchor attached directly to the ExpectedFact.
    for anchor in fact.anchors:
        anchor_repo = _anchor_repo_name(anchor)
        if expected_repo_name is not None and anchor_repo is not None and anchor_repo != expected_repo_name:
            return (
                [],
                [],
                False,
                _make_non_assessable_result(
                    fact_id=fact.fact_id,
                    structural_valid=False,
                    structural_status="scope_mismatch",
                    semantic_status="insufficient_evidence",
                    project_id=expected_project_id,
                    repo_name=expected_repo_name,
                    validation_method="none",
                    explanation=(
                        f"Anchor belongs to repository {anchor_repo!r}, "
                        f"expected {expected_repo_name!r}."
                    ),
                    failure_reason="scope_mismatch",
                ),
            )
        vr = validate_anchor(anchor, validation_context, in_brief=False)
        if not vr.valid:
            return (
                [],
                [],
                False,
                _make_non_assessable_result(
                    fact_id=fact.fact_id,
                    structural_valid=False,
                    structural_status="invalid_anchor",
                    semantic_status="insufficient_evidence",
                    project_id=expected_project_id,
                    repo_name=expected_repo_name,
                    validation_method="none",
                    explanation=vr.reason,
                    failure_reason="invalid_anchor",
                ),
            )

    resolved_excerpts: list[RankedExcerpt] = []
    resolved_ids: list[str] = []
    any_truncated = False

    if excerpts:
        for ex in excerpts:
            if anchors_by_excerpt_id is not None:
                anc = anchors_by_excerpt_id.get(ex.excerpt_id)
                if anc is None:
                    return (
                        [],
                        [],
                        False,
                        _make_non_assessable_result(
                            fact_id=fact.fact_id,
                            structural_valid=False,
                            structural_status="missing_excerpt",
                            semantic_status="insufficient_evidence",
                            project_id=expected_project_id,
                            repo_name=expected_repo_name,
                            validation_method="none",
                            explanation=f"Excerpt ID {ex.excerpt_id!r} does not exist in resolved anchors.",
                            failure_reason="missing_excerpt",
                        ),
                    )
                anc_repo = _anchor_repo_name(anc)
                if expected_repo_name is not None and anc_repo is not None and anc_repo != expected_repo_name:
                    return (
                        [],
                        [],
                        False,
                        _make_non_assessable_result(
                            fact_id=fact.fact_id,
                            structural_valid=False,
                            structural_status="scope_mismatch",
                            semantic_status="insufficient_evidence",
                            project_id=expected_project_id,
                            repo_name=expected_repo_name,
                            validation_method="none",
                            explanation=(
                                f"Excerpt {ex.excerpt_id!r} belongs to {anc_repo!r}, "
                                f"expected {expected_repo_name!r}."
                            ),
                            failure_reason="scope_mismatch",
                        ),
                    )
                content, is_trunc, err = validation_context.read_anchor_content(
                    anc, max_bytes=max_excerpt_bytes
                )
                if err is not None or content is None:
                    return (
                        [],
                        [],
                        False,
                        _make_non_assessable_result(
                            fact_id=fact.fact_id,
                            structural_valid=False,
                            structural_status="invalid_anchor",
                            semantic_status="insufficient_evidence",
                            project_id=expected_project_id,
                            repo_name=expected_repo_name,
                            validation_method="none",
                            explanation=err or f"Failed to resolve content for {ex.excerpt_id!r}.",
                            failure_reason="invalid_anchor",
                        ),
                    )
                any_truncated = any_truncated or is_trunc
                trusted_content = content if content.strip() else ex.content
            else:
                trusted_content = ex.content

            if trusted_content.strip():
                resolved_excerpts.append(
                    RankedExcerpt(
                        excerpt_id=ex.excerpt_id,
                        source_type=ex.source_type,
                        content=trusted_content,
                    )
                )
                resolved_ids.append(ex.excerpt_id)
    else:
        for idx, anchor in enumerate(fact.anchors):
            content, is_trunc, err = validation_context.read_anchor_content(
                anchor, max_bytes=max_excerpt_bytes
            )
            if err is not None or content is None:
                return (
                    [],
                    [],
                    False,
                    _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=False,
                        structural_status="invalid_anchor",
                        semantic_status="insufficient_evidence",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="none",
                        explanation=err or "Failed to resolve anchor content.",
                        failure_reason="invalid_anchor",
                    ),
                )
            any_truncated = any_truncated or is_trunc
            if content.strip():
                eid = f"anc_{idx}"
                src_type = (
                    "commit"
                    if isinstance(anchor, CommitAnchor)
                    else ("build" if isinstance(anchor, BuildAnchor) else "code")
                )
                resolved_excerpts.append(
                    RankedExcerpt(
                        excerpt_id=eid,
                        source_type=src_type,
                        content=content,
                    )
                )
                resolved_ids.append(eid)

    if not resolved_excerpts:
        return (
            [],
            [],
            any_truncated,
            _make_non_assessable_result(
                fact_id=fact.fact_id,
                structural_valid=True,
                structural_status="valid",
                semantic_status="insufficient_evidence",
                project_id=expected_project_id,
                repo_name=expected_repo_name,
                validation_method="none",
                explanation="Resolved evidence excerpts are empty.",
                failure_reason="empty_excerpt_content",
            ),
        )

    return resolved_excerpts, resolved_ids, any_truncated, None


class FactGroundingValidator:
    """Reusable structural + semantic evidence-grounding validator for ``ExpectedFact``."""

    def validate_fact(
        self,
        fact: ExpectedFact,
        *,
        validation_context: ValidationContext,
        expected_project_id: str | None = None,
        expected_repo_name: str | None = None,
        excerpts: Sequence[RankedExcerpt] = (),
        anchors_by_excerpt_id: Mapping[str, EvidenceAnchor] | None = None,
        gateway: LLMGateway | None = None,
        timeout_seconds: float = DEFAULT_GROUNDING_TIMEOUT_SECONDS,
        allow_truncated_support: bool = False,
    ) -> ExpectedFact:
        """Validate *fact* structurally and semantically against trusted repository evidence."""
        resolved_excerpts, resolved_ids, any_truncated, failure = _resolve_structural_and_content(
            fact,
            validation_context=validation_context,
            expected_project_id=expected_project_id,
            expected_repo_name=expected_repo_name,
            excerpts=excerpts,
            anchors_by_excerpt_id=anchors_by_excerpt_id,
            max_excerpt_bytes=DEFAULT_EV01_MAX_EXCERPT_BYTES,
        )
        if failure is not None:
            return fact.model_copy(update={"grounding": failure})

        if gateway is None:
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="unvalidated",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="none",
                        explanation="LLM gateway unavailable for semantic grounding validation.",
                        failure_reason="gateway_unavailable",
                        verified_excerpt_ids=resolved_ids,
                    )
                }
            )

        try:
            from ai_interviewer.llm_gateway.tasks import FactGroundingInput, FactGroundingOutput

            resp = gateway.invoke_fact_grounding(
                FactGroundingInput(fact_text=fact.text, excerpts=resolved_excerpts),
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="unvalidated",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="llm_semantic",
                        explanation=f"Semantic grounding validation failed: {type(exc).__name__}",
                        failure_reason=f"grounding_exception:{type(exc).__name__}",
                    )
                }
            )

        if resp.fallback_used or not isinstance(resp.output, FactGroundingOutput):
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="unvalidated",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="llm_semantic",
                        explanation="Semantic grounding validation fell back or timed out; failing closed.",
                        failure_reason=resp.error_reason or "grounding_fallback_or_timeout",
                    )
                }
            )

        out = resp.output
        valid_id_set = set(resolved_ids)
        sup_ids = [eid for eid in out.supporting_excerpt_ids if eid in valid_id_set]
        con_ids = [eid for eid in out.contradicting_excerpt_ids if eid in valid_id_set]

        # Reject model output if explanation carries prompt-injection markers or empty text.
        from ai_interviewer.planner.templates import has_injection_risk

        if has_injection_risk(out.explanation) or not normalize(out.explanation):
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="insufficient_evidence",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="llm_semantic",
                        explanation="Rejected semantic grounding explanation due to safety/validity check.",
                        failure_reason="invalid_grounding_explanation",
                    )
                }
            )

        # Mixed support + contradiction -> preserve contradiction and ambiguity (never supported).
        if out.status == "contradicted" or (sup_ids and con_ids):
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="contradicted",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="llm_semantic",
                        explanation=out.explanation,
                        failure_reason="contradictory_evidence",
                        contradiction_detected=True,
                        verified_excerpt_ids=con_ids or sup_ids,
                    )
                }
            )

        if out.status in ("supported", "partially_supported") and not sup_ids:
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="insufficient_evidence",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="llm_semantic",
                        explanation="Model claimed support without citing any valid excerpt_id.",
                        failure_reason="missing_supporting_excerpt_id",
                    )
                }
            )

        if any_truncated and not allow_truncated_support and out.status == "supported":
            return fact.model_copy(
                update={
                    "grounding": _make_non_assessable_result(
                        fact_id=fact.fact_id,
                        structural_valid=True,
                        structural_status="valid",
                        semantic_status="insufficient_evidence",
                        project_id=expected_project_id,
                        repo_name=expected_repo_name,
                        validation_method="llm_semantic",
                        explanation="Evidence excerpt was truncated; cannot confirm full semantic support.",
                        failure_reason="truncated_excerpt",
                        verified_excerpt_ids=sup_ids,
                    )
                }
            )

        if out.status == "supported":
            cited_by_id = {ex.excerpt_id: ex.content for ex in resolved_excerpts}
            cited_contents = [cited_by_id[eid] for eid in sup_ids if eid in cited_by_id]
            missing_components = _find_ungrounded_named_components(fact.text, cited_contents)
            if missing_components:
                return fact.model_copy(
                    update={
                        "grounding": _make_non_assessable_result(
                            fact_id=fact.fact_id,
                            structural_valid=True,
                            structural_status="valid",
                            semantic_status="insufficient_evidence",
                            project_id=expected_project_id,
                            repo_name=expected_repo_name,
                            validation_method="llm_semantic",
                            explanation=(
                                "Cited excerpt(s) do not establish named claim component(s): "
                                f"{', '.join(missing_components)}."
                            ),
                            failure_reason="ungrounded_claim_component",
                            verified_excerpt_ids=sup_ids,
                        )
                    }
                )

        assessable = out.status in ("supported", "partially_supported")
        full_cov = out.status == "supported"
        result = FactGroundingResult(
            fact_id=fact.fact_id,
            structural_valid=True,
            structural_status="valid",
            semantic_status=out.status,
            assessable=assessable,
            full_coverage_allowed=full_cov,
            verified_excerpt_ids=sup_ids,
            supporting_span=out.supporting_span,
            explanation=out.explanation,
            contradiction_detected=False,
            project_id=expected_project_id,
            repo_name=expected_repo_name,
            validation_method="llm_semantic",
            failure_reason=None if assessable else out.status,
        )
        return fact.model_copy(update={"grounding": result})

    def validate_facts(
        self,
        facts: Sequence[ExpectedFact],
        *,
        validation_context: ValidationContext,
        expected_project_id: str | None = None,
        expected_repo_name: str | None = None,
        excerpts_by_fact_id: Mapping[str, Sequence[RankedExcerpt]] | None = None,
        anchors_by_excerpt_id: Mapping[str, EvidenceAnchor] | None = None,
        gateway: LLMGateway | None = None,
        total_budget_seconds: float = DEFAULT_TURN_GROUNDING_BUDGET_SECONDS,
        per_call_cap_seconds: float = DEFAULT_GROUNDING_TIMEOUT_SECONDS,
        cancellation_token: CancellationToken | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> tuple[list[ExpectedFact], dict[str, Any]]:
        """Validate multiple facts under a single shared aggregate latency budget."""
        started = clock()
        budget = max(0.0, float(total_budget_seconds))
        deadline = started + budget
        results: list[ExpectedFact] = []
        budget_exhausted = False
        cancelled = False
        timed_out_fact_ids: list[str] = []

        for fact in facts:
            if cancellation_token is not None and cancellation_token.is_cancelled:
                cancelled = True
                timed_out_fact_ids.append(fact.fact_id)
                results.append(
                    fact.model_copy(
                        update={
                            "grounding": _make_non_assessable_result(
                                fact_id=fact.fact_id,
                                structural_valid=bool(fact.anchors),
                                structural_status="valid" if fact.anchors else "empty_evidence",
                                semantic_status="unvalidated",
                                project_id=expected_project_id,
                                repo_name=expected_repo_name,
                                validation_method="llm_semantic",
                                explanation="Grounding validation cancelled; failing closed.",
                                failure_reason="grounding_cancelled",
                            )
                        }
                    )
                )
                continue

            remaining = deadline - clock()
            if remaining <= 0.05:
                budget_exhausted = True
                timed_out_fact_ids.append(fact.fact_id)
                results.append(
                    fact.model_copy(
                        update={
                            "grounding": _make_non_assessable_result(
                                fact_id=fact.fact_id,
                                structural_valid=bool(fact.anchors),
                                structural_status="valid" if fact.anchors else "empty_evidence",
                                semantic_status="unvalidated",
                                project_id=expected_project_id,
                                repo_name=expected_repo_name,
                                validation_method="llm_semantic",
                                explanation="Aggregate turn grounding budget exhausted; failing closed.",
                                failure_reason="grounding_budget_exhausted",
                            )
                        }
                    )
                )
                continue

            call_timeout = min(max(0.05, float(per_call_cap_seconds)), remaining)
            fact_excerpts = (
                excerpts_by_fact_id.get(fact.fact_id, ())
                if excerpts_by_fact_id is not None
                else ()
            )
            validated = self.validate_fact(
                fact,
                validation_context=validation_context,
                expected_project_id=expected_project_id,
                expected_repo_name=expected_repo_name,
                excerpts=fact_excerpts,
                anchors_by_excerpt_id=anchors_by_excerpt_id,
                gateway=gateway,
                timeout_seconds=call_timeout,
            )
            if (
                validated.grounding is not None
                and validated.grounding.failure_reason
                and "timeout" in validated.grounding.failure_reason.lower()
            ):
                timed_out_fact_ids.append(fact.fact_id)
            results.append(validated)

        diagnostics = {
            "elapsed_seconds": round(max(0.0, clock() - started), 6),
            "budget_seconds": budget,
            "budget_exhausted": budget_exhausted,
            "cancelled": cancelled,
            "timed_out_fact_ids": timed_out_fact_ids,
            "validated_count": len(results),
        }
        return results, diagnostics


def validate_planned_fact_grounding(
    fact: ExpectedFact,
    *,
    validation_context: ValidationContext,
    expected_project_id: str | None = None,
    expected_repo_name: str | None = None,
    is_resume_only_fallback: bool = False,
    is_deterministic_template: bool = False,
    gateway: LLMGateway | None = None,
    timeout_seconds: float = DEFAULT_GROUNDING_TIMEOUT_SECONDS,
) -> ExpectedFact:
    """Validate planned ``ExpectedFact`` structural, scope, and semantic grounding.

    When *gateway* is supplied, semantic support is verified via ``EV-01``.
    Without a gateway, only verified deterministic question-pool templates
    (``is_deterministic_template=True``) are marked ``supported``; arbitrary
    claims fail closed as ``insufficient_evidence``.
    """
    if is_resume_only_fallback:
        return fact.model_copy(
            update={
                "grounding": _make_non_assessable_result(
                    fact_id=fact.fact_id,
                    structural_valid=True,
                    structural_status="valid",
                    semantic_status="insufficient_evidence",
                    project_id=expected_project_id,
                    repo_name=expected_repo_name,
                    validation_method="deterministic_template",
                    explanation="Resume-only fallback fact has no repository code evidence.",
                    failure_reason="resume_only_fallback",
                )
            }
        )

    if gateway is not None:
        return FactGroundingValidator().validate_fact(
            fact,
            validation_context=validation_context,
            expected_project_id=expected_project_id,
            expected_repo_name=expected_repo_name,
            gateway=gateway,
            timeout_seconds=timeout_seconds,
        )

    resolved_excerpts, resolved_ids, any_truncated, failure = _resolve_structural_and_content(
        fact,
        validation_context=validation_context,
        expected_project_id=expected_project_id,
        expected_repo_name=expected_repo_name,
        excerpts=(),
        anchors_by_excerpt_id=None,
    )
    if failure is not None:
        updated_failure = failure.model_copy(
            update={"validation_method": "deterministic_template"}
        )
        return fact.model_copy(update={"grounding": updated_failure})

    if any_truncated:
        return fact.model_copy(
            update={
                "grounding": _make_non_assessable_result(
                    fact_id=fact.fact_id,
                    structural_valid=True,
                    structural_status="valid",
                    semantic_status="insufficient_evidence",
                    project_id=expected_project_id,
                    repo_name=expected_repo_name,
                    validation_method="deterministic_template",
                    explanation="Template anchor resolved to truncated repository content.",
                    failure_reason="truncated_excerpt",
                    verified_excerpt_ids=resolved_ids,
                )
            }
        )

    if not is_deterministic_template:
        return fact.model_copy(
            update={
                "grounding": _make_non_assessable_result(
                    fact_id=fact.fact_id,
                    structural_valid=True,
                    structural_status="valid",
                    semantic_status="insufficient_evidence",
                    project_id=expected_project_id,
                    repo_name=expected_repo_name,
                    validation_method="deterministic_template",
                    explanation="Semantic grounding cannot be established deterministically without LLM verification.",
                    failure_reason="semantic_validation_required_without_gateway",
                    verified_excerpt_ids=resolved_ids,
                )
            }
        )

    return fact.model_copy(
        update={
            "grounding": FactGroundingResult(
                fact_id=fact.fact_id,
                structural_valid=True,
                structural_status="valid",
                semantic_status="supported",
                assessable=True,
                full_coverage_allowed=True,
                verified_excerpt_ids=resolved_ids,
                supporting_span=f"{len(resolved_excerpts)} verified anchor(s)",
                explanation="Deterministic template fact bound to verified repository anchor(s).",
                contradiction_detected=False,
                project_id=expected_project_id,
                repo_name=expected_repo_name,
                validation_method="deterministic_template",
            )
        }
    )


def build_lexical_fallback_grounding(
    fact: ExpectedFact,
    *,
    project_id: str | None,
    repo_name: str | None,
    reason: str | None = None,
) -> ExpectedFact:
    """Attach non-assessable grounding to a deterministic lexical fallback fact."""
    return fact.model_copy(
        update={
            "grounding": _make_non_assessable_result(
                fact_id=fact.fact_id,
                structural_valid=bool(fact.anchors),
                structural_status="valid" if fact.anchors else "empty_evidence",
                semantic_status="insufficient_evidence",
                project_id=project_id,
                repo_name=repo_name,
                validation_method="lexical_fallback",
                explanation="Deterministic lexical fallback is not semantically grounded.",
                failure_reason=reason or "lexical_fallback_ungrounded",
            )
        }
    )


_DEDUP_STOPWORDS = frozenset({"the", "a", "an", "that", "this", "is", "are", "was", "were"})
_DEDUP_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "without",
        "neither",
        "nor",
        "disabled",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "wasnt",
        "arent",
        "werent",
    }
)
_DEDUP_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_DEDUP_NUMERIC_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_DEDUP_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b")


def _canonical_fact_tokens(text: str) -> tuple[str, ...]:
    tokens = _DEDUP_TOKEN_RE.findall(normalize(text).lower())
    return tuple(tok for tok in tokens if tok not in _DEDUP_STOPWORDS)


def _facts_semantically_duplicate(a: ExpectedFact, b: ExpectedFact) -> bool:
    if normalize(a.text).lower() == normalize(b.text).lower():
        return True
    if a.category is not None and b.category is not None and a.category != b.category:
        return False

    norm_a = normalize(a.text)
    norm_b = normalize(b.text)
    low_a = norm_a.lower()
    low_b = norm_b.lower()

    # Never merge opposite polarity / negation differences.
    raw_a = set(_DEDUP_TOKEN_RE.findall(low_a))
    raw_b = set(_DEDUP_TOKEN_RE.findall(low_b))
    if (raw_a & _DEDUP_NEGATION_TOKENS) != (raw_b & _DEDUP_NEGATION_TOKENS):
        return False

    # Never merge different numeric values/limits.
    if _DEDUP_NUMERIC_RE.findall(low_a) != _DEDUP_NUMERIC_RE.findall(low_b):
        return False

    # Never merge claims referencing different code identifiers/operations.
    idents_a = set(_DEDUP_IDENT_RE.findall(norm_a))
    idents_b = set(_DEDUP_IDENT_RE.findall(norm_b))
    if idents_a != idents_b:
        return False

    ta = _canonical_fact_tokens(norm_a)
    tb = _canonical_fact_tokens(norm_b)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    if len(ta) < 3 or len(tb) < 3:
        return False
    sa, sb = set(ta), set(tb)
    jaccard = len(sa & sb) / len(sa | sb)
    return jaccard >= 0.92


def deduplicate_grounded_facts(facts: Sequence[ExpectedFact]) -> list[ExpectedFact]:
    """Deduplicate exact and near-identical facts while preserving anchors and provenance."""
    deduped: list[ExpectedFact] = []
    for fact in facts:
        match_idx = next(
            (i for i, existing in enumerate(deduped) if _facts_semantically_duplicate(existing, fact)),
            None,
        )
        if match_idx is None:
            deduped.append(fact)
            continue
        existing = deduped[match_idx]
        merged_anchors = list(existing.anchors)
        seen_anchor_dumps = {a.model_dump_json() for a in merged_anchors}
        for anc in fact.anchors:
            dump = anc.model_dump_json()
            if dump not in seen_anchor_dumps:
                seen_anchor_dumps.add(dump)
                merged_anchors.append(anc)
        merged_grounding = existing.grounding
        if merged_grounding is not None and fact.grounding is not None:
            merged_ids = list(
                dict.fromkeys([*merged_grounding.verified_excerpt_ids, *fact.grounding.verified_excerpt_ids])
            )
            merged_grounding = merged_grounding.model_copy(
                update={"verified_excerpt_ids": merged_ids}
            )
        elif merged_grounding is None:
            merged_grounding = fact.grounding
        deduped[match_idx] = existing.model_copy(
            update={
                "anchors": merged_anchors,
                "required": existing.required or fact.required,
                "category": existing.category or fact.category,
                "parent_pq_id": existing.parent_pq_id or fact.parent_pq_id,
                "grounding": merged_grounding,
            }
        )
    return deduped


__all__ = [
    "DEFAULT_GROUNDING_TIMEOUT_SECONDS",
    "DEFAULT_TURN_GROUNDING_BUDGET_SECONDS",
    "FactGroundingValidator",
    "build_lexical_fallback_grounding",
    "deduplicate_grounded_facts",
    "validate_planned_fact_grounding",
]
