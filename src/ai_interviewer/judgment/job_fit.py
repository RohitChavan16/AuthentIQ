"""Requirement-specific D7 job-fit assessment without invented tiers or 1..4 levels (Stage 2).

Follows:
- ``docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`` (D7)
- ``docs/07_DECISION_RECORDS.md`` (D-019: flat requirements without tiers)
- ``docs/engineering/designs/T-5.1_JUDGMENT_ENGINE_DESIGN.md`` (§4.3 Dim. 4, §15.2 Correction D)

Stage 2 invariants:
- No universal 1..4 job-fit level rubric is invented or derived.
- No candidate-level job-fit aggregation or requirement tier weight is invented.
- ``repository_demonstrable`` requirements need BOTH validated relevant repository evidence
  AND a covered candidate explanation; answer/resume alone stays ``insufficient_evidence``.
- ``non_repository`` requirements permit suitable candidate answers and appropriate artifacts;
  missing artifacts alone stay ``insufficient_evidence`` / ``not_assessed``, never negative.
"""

from __future__ import annotations

from collections.abc import Sequence

from ai_interviewer.job.extractor import JDExtractionResult
from ai_interviewer.job.relevance import RelevanceRankingResult
from ai_interviewer.models import (
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    JobDescriptionAnchor,
    JobRequirement,
)
from ai_interviewer.state_evidence.validators import ValidationContext, normalize, validate_anchor

from ai_interviewer.judgment.models import (
    EvidenceClaimLink,
    JobFitPolicyType,
    JobFitRequirementAssessment,
    JudgmentSessionState,
    TurnEvaluationRecord,
)

_NON_REPO_PROCESS_CUES: frozenset[str] = frozenset(
    {
        "communication",
        "collaborate",
        "collaboration",
        "coordinate",
        "coordination",
        "stakeholder",
        "mentorship",
        "mentor",
        "ownership",
        "agile",
        "scrum",
        "kanban",
        "sprint",
        "presentation",
        "presentations",
        "leadership",
        "teamwork",
        "cross-functional",
    }
)


def classify_requirement_policy(req: JobRequirement) -> JobFitPolicyType:
    """Classify a concrete JD requirement as ``repository_demonstrable`` vs ``non_repository``."""
    if req.skills:
        return "repository_demonstrable"
    lowered_tokens = set(normalize(req.text).lower().replace(",", " ").split())
    if lowered_tokens & _NON_REPO_PROCESS_CUES:
        return "non_repository"
    return "repository_demonstrable"


def initialize_job_fit_assessments(
    extraction: JDExtractionResult | None,
    ranking: RelevanceRankingResult | None,
    validation_context: ValidationContext | None,
) -> dict[str, JobFitRequirementAssessment]:
    """Build initial per-requirement ``JobFitRequirementAssessment`` records (all ``not_assessed``)."""
    assessments: dict[str, JobFitRequirementAssessment] = {}
    if extraction is None:
        return assessments

    matched_projects_by_req: dict[str, list[str]] = {}
    if ranking is not None:
        for rec in ranking.relevance_records:
            if rec.match_status != "matched" or rec.repo_name is None:
                continue
            for detail in rec.requirement_matches:
                if detail.matched and detail.anchors:
                    valid_any = (
                        any(
                            validate_anchor(anc, validation_context, in_brief=True).valid
                            for anc in detail.anchors
                        )
                        if validation_context is not None
                        else False
                    )
                    if valid_any:
                        matched_projects_by_req.setdefault(detail.req_id, []).append(rec.project_id)

    for req in sorted(extraction.requirements, key=lambda item: item.req_id):
        jd_anchor = JobDescriptionAnchor(quote=req.jd_quote)
        policy = classify_requirement_policy(req)
        linked_projects = sorted(set(matched_projects_by_req.get(req.req_id, ())))
        assessments[req.req_id] = JobFitRequirementAssessment(
            req_id=req.req_id,
            requirement_text=req.text,
            jd_anchor=jd_anchor,
            skills=list(req.skills),
            evidence_policy=policy,
            assessment_status="not_assessed",
            linked_project_ids=linked_projects,
            linked_claim_ids=[],
            linked_evidence_ids=[],
            linked_link_ids=[],
            repo_evidence_present=bool(linked_projects),
            answer_explanation_present=False,
            non_repo_artifact_present=False,
            external_level_derivation="unresolved_open_policy",
            null_reason="not_assessed",
            rationale=(
                f"Initialized per-requirement D7 tracking ({policy}); external 1..4 derivation "
                "remains [OPEN] and candidate explanation has not yet been assessed."
            ),
        )
    return assessments


def update_job_fit_from_turn(
    state: JudgmentSessionState,
    turn_record: TurnEvaluationRecord,
    links: Sequence[EvidenceClaimLink],
    *,
    matching_req_ids: Sequence[str],
) -> None:
    """Update affected ``JobFitRequirementAssessment``s conservatively from one turn."""
    if turn_record.non_evidentiary:
        return

    asked = turn_record.asked_record
    evaluation = turn_record.evaluation
    if not matching_req_ids:
        return

    assessable_facts = [
        f
        for f in asked.expected_facts
        if f.grounding is not None
        and f.grounding.structural_valid
        and f.grounding.assessable
    ]
    full_cov_ids = {
        f.fact_id
        for f in assessable_facts
        if f.grounding is not None and f.grounding.full_coverage_allowed
    }
    covered_ids = (
        {
            res.fact_id
            for res in evaluation.fact_results
            if res.status == "covered" and res.fact_id in full_cov_ids
        }
        if evaluation is not None and not turn_record.fallback_used
        else set()
    )
    required_ids = {f.fact_id for f in assessable_facts if f.required}
    covered_fact = bool(covered_ids) and (not required_ids or required_ids.issubset(covered_ids))
    partial_fact = (
        evaluation is not None
        and not turn_record.fallback_used
        and bool(assessable_facts)
        and (
            any(res.status == "partial" for res in evaluation.fact_results)
            or (bool(covered_ids) and not covered_fact)
        )
    )
    checklist_grounded = (
        bool(assessable_facts)
        and not asked.insufficient_evidence
        and not turn_record.fallback_used
        and evaluation is not None
    )

    for req_id in sorted(set(matching_req_ids)):
        current = state.job_fit_assessments.get(req_id)
        if current is None:
            continue

        linked_projects = set(current.linked_project_ids)

        linked_ev_ids = set(current.linked_evidence_ids)
        linked_link_ids = set(current.linked_link_ids)
        has_repo_link = current.repo_evidence_present
        answer_projects = set(current.answer_explanation_project_ids)
        asked_project_id = asked.mapped_project_id
        project_inferred_from_anchors = False
        if asked_project_id is None:
            anchor_repos = {
                anchor.repo
                for fact in asked.expected_facts
                for anchor in fact.anchors
                if isinstance(anchor, (CodeAnchor, CommitAnchor, BuildAnchor))
            }
            inferred_projects = {
                project_id
                for project_id in current.linked_project_ids
                if project_id in state.projects
                and state.projects[project_id].match_status == "matched"
                and state.projects[project_id].repo_name in anchor_repos
            }
            # A job-fit question may have no explicit project mapping. If its
            # requirement has exactly one linked project, its grounded checklist
            # anchors can be attributed to that unique requirement project even
            # when the project context lacks a repo_name field.
            if not inferred_projects and anchor_repos and len(current.linked_project_ids) == 1:
                inferred_projects = {current.linked_project_ids[0]}
            if len(inferred_projects) == 1:
                asked_project_id = next(iter(inferred_projects))
                project_inferred_from_anchors = True
        repo_evidence_for_turn = bool(
            asked_project_id and asked_project_id in current.linked_project_ids
        )
        has_non_repo_link = current.non_repo_artifact_present
        has_non_repo_supported = False
        for link in links:
            if link.req_id != req_id:
                continue
            linked_link_ids.add(link.link_id)
            if link.evidence_id:
                linked_ev_ids.add(link.evidence_id)
            prov = state.provenance_records.get(link.provenance_id)
            if not link.structural_valid or prov is None:
                continue
            if prov.source_origin in (
                "repo_source_code",
                "repo_test_code",
                "repo_build_run_log",
                "repo_git_commit",
            ) and link.epistemic_capability in (
                "component_existence",
                "component_behavior",
            ):
                has_repo_link = True
                if link.project_id:
                    linked_projects.add(link.project_id)
                    if asked_project_id and link.project_id == asked_project_id:
                        repo_evidence_for_turn = True
            elif prov.source_origin in ("non_repo_artifact", "repo_design_doc"):
                has_non_repo_link = True
                if link.semantic_relation in (
                    "model_labeled_supports",
                    "deterministically_supported",
                ):
                    has_non_repo_supported = True

        turn_links_for_req = [link for link in links if link.req_id == req_id]
        turn_has_project_answer_link = any(
            link.structural_valid
            and asked_project_id is not None
            and (
                link.project_id == asked_project_id
                or (project_inferred_from_anchors and link.project_id is None)
            )
            for link in turn_links_for_req
        )
        turn_answer_covered = (
            covered_fact
            and turn_record.answer_status == "answered"
            and (
                not turn_links_for_req
                or turn_has_project_answer_link
            )
        )
        if current.evidence_policy == "repository_demonstrable":
            # Repository support and the candidate explanation must resolve to
            # the same project for this turn. Keep the public aggregate flags,
            # but never use evidence from another linked project to satisfy D7.
            turn_answer_covered = turn_answer_covered and repo_evidence_for_turn
            if turn_answer_covered and asked_project_id:
                answer_projects.add(asked_project_id)
            answer_present = bool(answer_projects & linked_projects)
        else:
            answer_present = current.answer_explanation_present or turn_answer_covered

        # Evaluate D7 policy rules without fabricating 1..4 levels.
        if current.evidence_policy == "repository_demonstrable":
            if turn_record.fallback_used or turn_record.answer_status == "empty" or asked.insufficient_evidence:
                if current.assessment_status == "not_assessed":
                    new_status = "insufficient_evidence"
                    new_null = "insufficient_evidence"
                else:
                    new_status = current.assessment_status
                    new_null = current.null_reason
            elif not repo_evidence_for_turn:
                if current.assessment_status == "not_assessed":
                    new_status = "insufficient_evidence"
                    new_null = "insufficient_evidence"
                else:
                    new_status = current.assessment_status
                    new_null = current.null_reason
            elif answer_present:
                new_status = "evidenced"
                new_null = None
            elif partial_fact:
                new_status = "partially_evidenced"
                new_null = "insufficient_evidence"
            elif checklist_grounded:
                new_status = "not_demonstrated"
                new_null = "not_demonstrated"
            else:
                new_status = "insufficient_evidence"
                new_null = "insufficient_evidence"
            rationale = (
                "D7 repository_demonstrable check: requires both validated repository evidence "
                "and covered candidate explanation; external 1..4 level remains [OPEN]."
            )
        else:
            if turn_record.fallback_used or turn_record.answer_status == "empty":
                if current.assessment_status == "not_assessed":
                    new_status = "insufficient_evidence"
                    new_null = "insufficient_evidence"
                else:
                    new_status = current.assessment_status
                    new_null = current.null_reason
            elif answer_present or (has_non_repo_link and has_non_repo_supported):
                new_status = "evidenced"
                new_null = None
            elif partial_fact or (has_non_repo_link and not checklist_grounded):
                new_status = "partially_evidenced"
                new_null = "insufficient_evidence"
            elif checklist_grounded:
                new_status = "not_demonstrated"
                new_null = "not_demonstrated"
            else:
                new_status = "insufficient_evidence"
                new_null = "insufficient_evidence"
            rationale = (
                "D7 non_repository check: assessed from suitable candidate answer and/or "
                "supported non-repo artifacts (existence alone never self-evidences); 1..4 level [OPEN]."
            )

        state.job_fit_assessments[req_id] = current.model_copy(
            update={
                "linked_project_ids": sorted(linked_projects),
                "linked_evidence_ids": sorted(linked_ev_ids),
                "linked_link_ids": sorted(linked_link_ids),
                "repo_evidence_present": has_repo_link,
                "answer_explanation_present": (
                    bool(answer_projects)
                    if current.evidence_policy == "repository_demonstrable"
                    else answer_present
                ),
                "answer_explanation_project_ids": sorted(answer_projects),
                "non_repo_artifact_present": has_non_repo_link,
                "assessment_status": new_status,
                "null_reason": new_null,
                "rationale": rationale,
            }
        )


__all__ = [
    "classify_requirement_policy",
    "initialize_job_fit_assessments",
    "update_job_fit_from_turn",
]
