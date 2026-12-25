"""T-5.2: Deterministic template-driven Report rendering from T-5.1 JudgmentResult (D-012, D-018).

Projects validated ``JudgmentResult`` outputs into the external ``report.schema.json``
format without duplicating judgment aggregation or activating any ``[OPEN]`` policy gates:
- ``verdict`` and ``projects[].verdict`` remain strictly ``Inconclusive`` (``Author``/
  ``Not Author`` and ``D5`` project/scope aggregation remain ``[OPEN]`` / disabled).
- ``skills.ownership.level`` remains ``null`` (``D5`` / ``B-01`` / ``B-12`` ``[OPEN]``).
- ``skills.understanding`` and ``skills.design_reasoning`` emit ``1..4`` only when
  demonstrated with valid paired repository + conversation evidence (falling back to
  ``null`` otherwise so ``validate.py`` reports 0 pair warnings).
- ``job_fit[]`` preserves one entry per concrete JD requirement with ``level: null``
  (``D7`` / ``D-019`` ``1..4`` numeric rubric ``[OPEN]``) and validated qualitative evidence.
- ``heuristics[]`` exports all registry heuristics deterministically (unmeasured where
  thresholds are ``TBD``).
- ``summary`` states accurately why any skill level is ``null`` (``not_assessed`` /
  ``insufficient_evidence`` / ``not_demonstrated`` / unresolved policy) per ``REPORT_FORMAT.md``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai_interviewer.utils.wire_contracts import (
    map_anchor_to_external,
    map_heuristic_record_to_external,
    validate_report_payload,
)
from ai_interviewer.judgment.models import (
    AssessmentDimension,
    CandidateSkillAssessment,
    DesignReasoningAssessment,
    JobFitRequirementAssessment,
    JudgmentResult,
    ProjectUnderstandingAssessment,
)
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext, validate_anchor

REPORT_PRODUCER_ID = "T-5.2/report_renderer"
_REPO_EVIDENCE_TYPES = frozenset({"code", "commit", "build"})


@dataclass(frozen=True)
class ReportRenderResult:
    """Validated Report payload paired with rendering diagnostics."""

    report: dict[str, Any]
    understanding_level: int | None
    design_reasoning_level: int | None
    understanding_null_reason: str | None
    design_reasoning_null_reason: str | None
    job_fit_count: int
    heuristic_count: int


def _dedup_external_evidence(
    evidence_ids: Sequence[str],
    *,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    extra_anchors: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_anchor(anchor: Any) -> None:
        if validation_context is not None:
            vr = validate_anchor(anchor, validation_context, in_brief=False)
            if not vr.valid:
                return
        ext = map_anchor_to_external(anchor)
        key = json.dumps(ext, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            out.append(ext)

    for anc in extra_anchors:
        _add_anchor(anc)

    for ev_id in sorted(set(evidence_ids)):
        item = ledger.get(ev_id)
        if item is None:
            continue
        for anc in item.anchors:
            _add_anchor(anc)
    return out


def _project_external_skill(
    assessment: CandidateSkillAssessment | None,
    *,
    per_project: Sequence[ProjectUnderstandingAssessment] | Sequence[DesignReasoningAssessment],
    target_dimension: AssessmentDimension,
    judgment: JudgmentResult,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    has_answered_turn: bool,
) -> tuple[dict[str, Any], str | None]:
    """Map skill assessment requiring per-project co-bound repo+answer evidence in the same project."""
    if assessment is None:
        return {"level": None, "evidence": []}, "not_assessed"
    if assessment.external_level is None:
        return {"level": None, "evidence": []}, assessment.null_reason or "not_assessed"
    if not has_answered_turn:
        return {"level": None, "evidence": []}, "not_assessed"

    repo_by_project: dict[str, str | None] = {
        ctx.project_id: ctx.repo_name for ctx in judgment.projects
    }
    links_by_key = {
        (link.project_id, link.link_id): link
        for link in judgment.evidence_links
        if link.project_id is not None
        and link.dimension == target_dimension
        and link.structural_valid
        and link.evidence_id is not None
        and link.semantic_relevance != "unrelated"
        and link.semantic_relation != "unrelated"
        and link.contradiction_status != "unresolved_conflict"
    }

    paired_levels: list[int] = []
    paired_evidence: list[dict[str, Any]] = []
    seen_ev_keys: set[str] = set()

    for proj_rec in per_project:
        if proj_rec.demonstrated_level <= 0 or not proj_rec.supporting_link_ids:
            continue
        pid = proj_rec.project_id
        constrain_repo = pid in repo_by_project
        expected_repo = repo_by_project.get(pid) if constrain_repo else None
        if constrain_repo and expected_repo is None:
            # Unmatched / ambiguous / resume-only projects cannot claim repo-paired skill levels.
            continue

        proj_paired = False
        scope_has_repo: dict[tuple[str, str, str, str], bool] = {}
        scope_has_answer: dict[tuple[str, str, str, str], bool] = {}
        scope_exts: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}

        for lid in sorted(set(proj_rec.supporting_link_ids)):
            link = links_by_key.get((pid, lid))
            if link is None or link.evidence_id is None:
                continue
            item = ledger.get(link.evidence_id)
            if item is None:
                continue
            item_exts: list[dict[str, Any]] = []
            item_has_repo = False
            item_has_answer = False
            for anc in item.anchors:
                if validation_context is not None:
                    vr = validate_anchor(anc, validation_context, in_brief=False)
                    if not vr.valid:
                        continue
                ext = map_anchor_to_external(anc)
                ev_type = ext.get("type")
                if ev_type in _REPO_EVIDENCE_TYPES:
                    if constrain_repo and ext.get("repo") != expected_repo:
                        continue
                    item_has_repo = True
                elif ev_type == "answer":
                    item_has_answer = True
                item_exts.append(ext)

            if not item_exts:
                continue

            s_key = (
                link.project_id or "",
                link.contribution_scope or "",
                link.claim_id or "",
                link.proposition_id or "",
            )
            scope_has_repo[s_key] = scope_has_repo.get(s_key, False) or item_has_repo
            scope_has_answer[s_key] = scope_has_answer.get(s_key, False) or item_has_answer
            scope_exts.setdefault(s_key, []).extend(item_exts)

            # Same-item pair OR explicit cross-item pair within the same compatible link scope.
            if item_has_repo and item_has_answer:
                proj_paired = True

        for s_key, has_repo in scope_has_repo.items():
            if has_repo and scope_has_answer.get(s_key, False):
                proj_paired = True
                for ext in scope_exts.get(s_key, ()):
                    k = json.dumps(ext, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                    if k not in seen_ev_keys:
                        seen_ev_keys.add(k)
                        paired_evidence.append(ext)

        if proj_paired:
            paired_levels.append(proj_rec.demonstrated_level)

    if paired_levels and paired_evidence:
        return {"level": max(paired_levels), "evidence": paired_evidence}, None

    # Mitigation per 15_PHASE_WISE_IMPLEMENTATION_PLAN.md §5.H: avoid pair warnings by
    # falling back conservatively to null when scoped repo+conversation pair cannot be formed.
    return {"level": None, "evidence": []}, "insufficient_evidence"


def _describe_null_skill(area_label: str, reason: str | None) -> str:
    if reason == "not_demonstrated":
        return f"{area_label}: null (asked grounded questions, did not reach level 1 / not_demonstrated)"
    if reason == "insufficient_evidence":
        return f"{area_label}: null (assessed with insufficient paired repository/conversation evidence)"
    return f"{area_label}: null (area was uncovered/not_assessed)"


def _build_report_projects(
    judgment: JudgmentResult,
    brief_projects: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if brief_projects:
        return [
            {
                "name": str(proj["name"]),
                "repo": proj.get("repo"),
                "verdict": "Inconclusive",
                "evidence": [],
            }
            for proj in brief_projects
        ]
    return [
        {
            "name": ctx.project_name,
            "repo": ctx.repo_name,
            "verdict": "Inconclusive",
            "evidence": [],
        }
        for ctx in sorted(judgment.projects, key=lambda item: item.project_id)
    ]


def _build_job_fit_entries(
    assessments: Sequence[JobFitRequirementAssessment],
    *,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for jf in assessments:
        ext_evs = _dedup_external_evidence(
            jf.linked_evidence_ids,
            ledger=ledger,
            validation_context=validation_context,
            extra_anchors=(jf.jd_anchor,),
        )
        entries.append(
            {
                "requirement": jf.requirement_text,
                "level": None,  # [OPEN]: D7/D-019 do not define an external 1..4 per-requirement scale.
                # Additive field permitted by report.schema.json; explicitly
                # separates assessment state from the JD quote in evidence[].
                "assessment_status": jf.assessment_status,
                "evidence": ext_evs,
            }
        )
    return entries


def _build_summary(
    *,
    judgment: JudgmentResult,
    turn_count: int,
    understanding_payload: dict[str, Any],
    understanding_null_reason: str | None,
    design_payload: dict[str, Any],
    design_null_reason: str | None,
    job_fit_count: int,
) -> str:
    rel_counts: dict[str, int] = {}
    for ctx in judgment.projects:
        rel_counts[ctx.relevance_state] = rel_counts.get(ctx.relevance_state, 0) + 1
    if rel_counts:
        rel_text = ", ".join(f"{k}={v}" for k, v in sorted(rel_counts.items()))
    else:
        rel_text = "none"

    u_desc = (
        f"understanding: level {understanding_payload['level']}"
        if understanding_payload["level"] is not None
        else _describe_null_skill("understanding", understanding_null_reason)
    )
    dr_desc = (
        f"design_reasoning: level {design_payload['level']}"
        if design_payload["level"] is not None
        else _describe_null_skill("design_reasoning", design_null_reason)
    )
    evidenced_jf = sum(
        1 for jf in judgment.job_fit_assessments if jf.assessment_status == "evidenced"
    )
    parts = [
        (
            f"Conservative interview report across {turn_count} recorded turn(s) and "
            f"{len(judgment.projects)} project(s) (D4 states: {rel_text})."
        ),
        (
            "Overall and project verdicts remain Inconclusive and skills.ownership.level is null "
            "because candidate ownership aggregation (D5), external ownership level derivation (B-01), "
            "Author promotion criteria (UQ-5), and Not Author contradiction gating (D6) remain open/disabled."
        ),
        f"Technical skill assessments — {u_desc}; {dr_desc}.",
        (
            f"Job fit tracks {job_fit_count} concrete requirement(s) ({evidenced_jf} qualitatively "
            "evidenced under D7); job_fit levels remain null pending an approved 1..4 rubric."
        ),
    ]
    return " ".join(parts)


def render_report(
    *,
    judgment: JudgmentResult,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    has_answered_turn: bool,
    turn_count: int,
    brief_projects: Sequence[Mapping[str, Any]] = (),
    heuristics_override: Sequence[Mapping[str, Any]] | None = None,
) -> ReportRenderResult:
    """Render deterministic ``Report`` strictly conforming to ``report.schema.json``."""
    understanding_payload, u_null = _project_external_skill(
        judgment.candidate_understanding,
        per_project=judgment.understanding_assessments,
        target_dimension="project_understanding",
        judgment=judgment,
        ledger=ledger,
        validation_context=validation_context,
        has_answered_turn=has_answered_turn,
    )
    design_payload, dr_null = _project_external_skill(
        judgment.candidate_design_reasoning,
        per_project=judgment.design_reasoning_assessments,
        target_dimension="design_reasoning",
        judgment=judgment,
        ledger=ledger,
        validation_context=validation_context,
        has_answered_turn=has_answered_turn,
    )
    ownership_payload = {"level": None, "evidence": []}

    projects_payload = _build_report_projects(judgment, brief_projects)
    job_fit_payload = _build_job_fit_entries(
        judgment.job_fit_assessments,
        ledger=ledger,
        validation_context=validation_context,
    )
    if heuristics_override is not None:
        heuristics_payload = [dict(item) for item in heuristics_override]
    else:
        heuristics_payload = [
            map_heuristic_record_to_external(rec) for rec in judgment.heuristics
        ]

    summary = _build_summary(
        judgment=judgment,
        turn_count=turn_count,
        understanding_payload=understanding_payload,
        understanding_null_reason=u_null,
        design_payload=design_payload,
        design_null_reason=dr_null,
        job_fit_count=len(job_fit_payload),
    )

    payload = validate_report_payload(
        {
            "verdict": "Inconclusive",
            "evidence": [],
            "summary": summary,
            "projects": projects_payload,
            "skills": {
                "ownership": ownership_payload,
                "understanding": understanding_payload,
                "design_reasoning": design_payload,
            },
            "job_fit": job_fit_payload,
            "heuristics": heuristics_payload,
        }
    )
    return ReportRenderResult(
        report=payload,
        understanding_level=payload["skills"]["understanding"]["level"],
        design_reasoning_level=payload["skills"]["design_reasoning"]["level"],
        understanding_null_reason=u_null,
        design_reasoning_null_reason=dr_null,
        job_fit_count=len(payload["job_fit"]),
        heuristic_count=len(payload["heuristics"]),
    )


__all__ = [
    "REPORT_PRODUCER_ID",
    "ReportRenderResult",
    "render_report",
]
