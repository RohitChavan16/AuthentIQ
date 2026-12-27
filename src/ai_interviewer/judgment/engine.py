"""Deterministic T-5.1 JudgmentEngine orchestrator (Stage 1–2 foundation).

Coordinates:
- Session initialization from T-3.x preparation outputs (claims, D4 relevance, D7 job_fit)
- Asked-turn binding & non-evidentiary protection (P21 / unclassified / empty / fallback)
- In-memory session ``TurnEvaluationRecord`` ingestion & provenance/link tracking
- Conservative ``JudgmentSnapshot`` & ``JudgmentResult`` finalization without
  cross-project aggregation, external level derivation, or ``Not Author`` activation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ai_interviewer.claims.matcher import MatchedProjectRecord
from ai_interviewer.claims.verifier import ClaimsVerificationResult
from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.evaluator.grader import answer_evidence_quote
from ai_interviewer.job.extractor import JDExtractionResult
from ai_interviewer.job.relevance import RelevanceRankingResult
from ai_interviewer.models import AnswerAnchor, EvidenceItem
from ai_interviewer.planner.pool_builder import QuestionPoolResult
from ai_interviewer.planner.templates import ALLOWED_SKILL_TOKENS
from ai_interviewer.registry import HeuristicRegistry
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext, normalize
from ai_interviewer.utils.answer_guard import classify_non_substantive_answer

from ai_interviewer.judgment.evidence_linker import (
    append_unique_link,
    build_evidence_claim_link,
    register_evidence_provenance,
)
from ai_interviewer.judgment.job_fit import (
    initialize_job_fit_assessments,
    update_job_fit_from_turn,
)
from ai_interviewer.judgment.levels import (
    _resolve_turn_route,
    aggregate_candidate_design_reasoning,
    aggregate_candidate_understanding,
    build_candidate_area_assessments,
    initialize_claims_and_contexts,
    resolve_ownership_turn_target,
    update_dimensions_from_turn,
)
from ai_interviewer.judgment.models import (
    AssessmentDimension,
    EpistemicCapability,
    EvidenceClaimLink,
    JudgmentResult,
    JudgmentSessionState,
    JudgmentSnapshot,
    SnapshotNoteEntry,
    TurnEvaluationRecord,
)
from ai_interviewer.judgment.verdicts import (
    CandidateVerdictEvaluator,
    NotAuthorVerdictGate,
    UnresolvedOwnershipAggregator,
    export_judgment_heuristics,
)


_JOB_FIT_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "all",
        "and",
        "any",
        "applied",
        "apply",
        "are",
        "build",
        "building",
        "built",
        "can",
        "clean",
        "code",
        "could",
        "design",
        "did",
        "does",
        "experience",
        "explain",
        "for",
        "from",
        "have",
        "how",
        "improve",
        "into",
        "its",
        "more",
        "must",
        "project",
        "projects",
        "requires",
        "role",
        "should",
        "skill",
        "skills",
        "software",
        "strong",
        "system",
        "systems",
        "tell",
        "that",
        "the",
        "their",
        "this",
        "use",
        "used",
        "using",
        "what",
        "where",
        "which",
        "with",
        "work",
        "working",
        "would",
        "you",
        "your",
    }
)
_REQ_TOKEN_RE = re.compile(r"[a-z0-9+#.-]+")


def _infer_pool_fact_role(template_id: str | None, fact_text: str) -> str | None:
    """Derive canonical ExpectedFact role tag from pool template & text structure."""
    if not template_id:
        return None
    low = normalize(fact_text).lower()
    if template_id == "QT-1":
        return "QT-1:understanding"
    if template_id == "QT-2":
        return "QT-2:flow_end" if "downstream" in low else "QT-2:flow_start"
    if template_id == "QT-3":
        return "QT-3:design_tradeoff" if "trade-off" in low else "QT-3:design_rationale"
    if template_id == "QT-4":
        return "QT-4:hypothetical"
    if template_id == "QT-5":
        return "QT-5:prior_behavior" if "differed prior to commit" in low else "QT-5:commit_problem"
    if template_id == "QT-6":
        return "QT-6:initial_failure_debug" if ("early bug" in low or "obstacle" in low) else "QT-6:initial_scope"
    if template_id == "QT-7":
        if "where and how" in low:
            return "QT-7:resume_only_both"
        return "QT-7:claim_setup" if low.startswith("explain how ") else "QT-7:claim_location"
    if template_id == "QT-8":
        return "QT-8:job_fit"
    return None


class JudgmentEngine:
    """Stateless-method deterministic orchestrator over ``JudgmentSessionState``."""

    def __init__(
        self,
        *,
        aggregator: UnresolvedOwnershipAggregator | None = None,
        verdict_evaluator: CandidateVerdictEvaluator | None = None,
        not_author_gate: NotAuthorVerdictGate | None = None,
    ) -> None:
        self._aggregator = aggregator or UnresolvedOwnershipAggregator()
        self._verdict_evaluator = verdict_evaluator or CandidateVerdictEvaluator()
        self._not_author_gate = not_author_gate or NotAuthorVerdictGate(allow_not_author=False)

    def initialize_session(
        self,
        *,
        matched_records: Sequence[MatchedProjectRecord],
        verification: ClaimsVerificationResult | None,
        extraction: JDExtractionResult | None,
        ranking: RelevanceRankingResult | None,
        profiles: Mapping[str, ProjectProfile],
        ledger: EvidenceLedger,
        validation_context: ValidationContext | None,
        question_pool: QuestionPoolResult | None = None,
        zero_repo_fallback_used: bool = False,
    ) -> JudgmentSessionState:
        """Create a fresh ``JudgmentSessionState`` at the end of ``start()``."""
        state = JudgmentSessionState()
        if question_pool is not None:
            for pq in (*question_pool.questions, *question_pool.all_candidates, *question_pool.standby_probes):
                tid = question_pool.template_ids_by_pq_id.get(pq.pq_id)
                if tid:
                    state.template_by_pq_id[pq.pq_id] = tid
                if pq.targets:
                    state.targets_by_pq_id[pq.pq_id] = list(pq.targets)
                for fact in pq.expected_facts:
                    role = _infer_pool_fact_role(tid, fact.text)
                    if role:
                        state.fact_roles_by_id[fact.fact_id] = role

        initialize_claims_and_contexts(
            state,
            matched_records=matched_records,
            verification=verification,
            ranking=ranking,
            profiles=profiles,
            ledger=ledger,
            validation_context=validation_context,
            zero_repo_fallback_used=zero_repo_fallback_used,
        )
        state.job_fit_assessments = initialize_job_fit_assessments(
            extraction,
            ranking,
            validation_context,
        )
        return state

    def bind_asked_turn(
        self,
        state: JudgmentSessionState,
        asked_record: AskedTurnRecord,
    ) -> None:
        """Record the asked turn record for binding when ``record()`` completes."""
        state.asked_turns[asked_record.turn_index] = asked_record.model_copy(deep=True)

    def _resolve_target_req_ids(
        self,
        state: JudgmentSessionState,
        turn_record: TurnEvaluationRecord,
        *,
        resolved_route: str | None = None,
    ) -> list[str]:
        asked_record = turn_record.asked_record
        effective_route = (
            resolved_route
            if resolved_route is not None
            else _resolve_turn_route(state, turn_record)[0]
        )
        if effective_route != "job_fit":
            return []

        # Priority 1: Explicit req_* IDs from PlannedQuestion.targets (F-03).
        candidate_targets = list(turn_record.matched_targets)
        if not candidate_targets and asked_record.matched_pq_id:
            candidate_targets = list(state.targets_by_pq_id.get(asked_record.matched_pq_id, ()))

        explicit = sorted(
            {
                tgt
                for tgt in candidate_targets
                if tgt in state.job_fit_assessments
            }
        )
        if explicit:
            return explicit

        # Priority 2: Conservative skill / non-stopword domain token matching.
        asked_tokens = {
            tok.strip(".,!?;:\"'()[]{}")
            for tok in _REQ_TOKEN_RE.findall(normalize(asked_record.asked_text).lower())
        }
        asked_tokens.discard("")
        allowed_skill_lower = {s.lower() for s in ALLOWED_SKILL_TOKENS}

        matched_scores: dict[str, int] = {}
        for req_id in sorted(state.job_fit_assessments.keys()):
            req = state.job_fit_assessments[req_id]
            skill_tokens = {s.lower() for s in req.skills if s.strip()}
            domain_tokens = {
                tok.strip(".,!?;:\"'()[]{}")
                for tok in _REQ_TOKEN_RE.findall(normalize(req.requirement_text).lower())
            }
            domain_tokens = {
                tok
                for tok in domain_tokens
                if tok
                and tok not in _JOB_FIT_STOPWORDS
                and (len(tok) >= 3 or tok in allowed_skill_lower)
            }
            skill_hits = len(skill_tokens & asked_tokens)
            domain_hits = len(domain_tokens & asked_tokens)
            if skill_hits > 0:
                matched_scores[req_id] = 10 * skill_hits + domain_hits
            elif domain_hits > 0:
                matched_scores[req_id] = domain_hits

        if not matched_scores:
            return []
        max_score = max(matched_scores.values())
        return sorted(req_id for req_id, sc in matched_scores.items() if sc == max_score)

    def _evidence_item_has_covered_fact(
        self,
        ev_item: EvidenceItem,
        turn_record: TurnEvaluationRecord,
    ) -> bool:
        """Verify per-fact 'covered' status in Evaluation before setting model_labeled_supports."""
        if (
            turn_record.evaluation is None
            or turn_record.fallback_used
            or turn_record.answer_status != "answered"
            or classify_non_substantive_answer(
                turn_record.candidate_answer,
                asked_text=turn_record.asked_record.asked_text,
            )
            is not None
        ):
            return False
        covered_facts = {
            res.fact_id
            for res in turn_record.evaluation.fact_results
            if res.status == "covered"
        }
        if not covered_facts:
            return False
        if ev_item.source_type == "answer" and ev_item.grounding is None:
            return False
        if ev_item.grounding is not None and (
            not ev_item.grounding.structural_valid
            or not ev_item.grounding.assessable
            or not ev_item.grounding.full_coverage_allowed
        ):
            return False
        facts_by_id = {f.fact_id: f for f in turn_record.asked_record.expected_facts}
        kind, target_val = ev_item.target
        if kind == "turn":
            prefix = f"t{turn_record.turn_index}:"
            if target_val.startswith(prefix):
                fact_id = target_val[len(prefix) :]
                fact_obj = facts_by_id.get(fact_id)
                if (
                    fact_obj is None
                    or fact_obj.grounding is None
                    or not fact_obj.grounding.structural_valid
                    or not fact_obj.grounding.assessable
                    or not fact_obj.grounding.full_coverage_allowed
                ):
                    return False
                return fact_id in covered_facts
        return False

    def record_turn_evaluation(
        self,
        state: JudgmentSessionState,
        turn_record: TurnEvaluationRecord,
        *,
        ledger: EvidenceLedger,
        validation_context: ValidationContext | None,
    ) -> tuple[EvidenceClaimLink, ...]:
        """Retain ``turn_record`` in session history, track provenance/links, and update state."""
        stored_turn = turn_record.model_copy(deep=True)
        existing_idx = next(
            (idx for idx, t in enumerate(state.turn_history) if t.turn_index == stored_turn.turn_index),
            None,
        )
        if existing_idx is None:
            state.turn_history.append(stored_turn)
        else:
            state.turn_history[existing_idx] = stored_turn

        if stored_turn.non_evidentiary:
            return ()

        asked = stored_turn.asked_record
        project_id = asked.mapped_project_id
        resume_quotes = [c.raw_text for c in state.original_claims if c.source_origin == "candidate_resume"]
        created_links: list[EvidenceClaimLink] = []

        # Resolve authoritative turn route BEFORE target requirement IDs & link creation.
        route, _route_err = _resolve_turn_route(state, stored_turn)
        effective_area = (
            "design_reasoning"
            if route == "design_hypothetical"
            else (route if route is not None else asked.mapped_area)
        )
        dim: AssessmentDimension = (
            "job_fit"
            if effective_area == "job_fit"
            else (
                "design_reasoning"
                if effective_area == "design_reasoning"
                else (
                    "project_understanding"
                    if effective_area == "understanding"
                    else "contribution_process"
                )
            )
        )
        matched_req_ids = self._resolve_target_req_ids(
            state,
            stored_turn,
            resolved_route=route,
        )
        req_targets_for_links: list[str | None] = (
            list(matched_req_ids) if matched_req_ids else [None]
        )

        # Resolve target claim/scope BEFORE constructing turn-level EvidenceClaimLinks (Stage 3A-2B).
        link_claim_id: str | None = None
        link_prop_id: str | None = None
        link_cat: str | None = None
        link_scope: str | None = None
        if route == "ownership" and project_id and project_id in state.projects:
            resolved_claim, _res_cat, res_scope, _res_mode, res_err = resolve_ownership_turn_target(
                state,
                stored_turn,
            )
            if res_err is None:
                if resolved_claim is not None:
                    link_claim_id = resolved_claim.claim_id
                    link_prop_id = resolved_claim.proposition_id
                    link_cat = resolved_claim.contribution_category
                    link_scope = resolved_claim.contribution_scope
                else:
                    # Project-level scope (e.g. QT-6 or 0-claim project): match scope without inventing claim IDs.
                    link_scope = res_scope

        has_assessable_facts = any(
            f.grounding is not None and f.grounding.structural_valid and f.grounding.assessable
            for f in asked.expected_facts
        )
        for ev_id in stored_turn.evidence_ids:
            ev_item = ledger.get(ev_id)
            if ev_item is None:
                continue
            fact_covered = self._evidence_item_has_covered_fact(ev_item, stored_turn)
            for idx, anc in enumerate(ev_item.anchors):
                prov = register_evidence_provenance(
                    state,
                    anchor=anc,
                    evidence_id=ev_id,
                    origin_entity=f"turn:{stored_turn.turn_index}:{ev_id}:a{idx}",
                    validation_context=validation_context,
                    in_brief=False,
                    claim_id=link_claim_id,
                    resume_texts=resume_quotes,
                )
                cap: EpistemicCapability = (
                    prov.epistemic_capabilities[0]
                    if prov.epistemic_capabilities
                    else "candidate_understanding"
                )
                sem_rel = (
                    "model_labeled_supports"
                    if (prov.structural_valid and fact_covered)
                    else "unverified"
                )
                for req_id in req_targets_for_links:
                    link = append_unique_link(
                        state,
                        build_evidence_claim_link(
                            prov,
                            evidence_id=ev_id,
                            claim_id=link_claim_id,
                            project_id=project_id,
                            contribution_category=link_cat,
                            contribution_scope=link_scope,
                            proposition_id=link_prop_id,
                            req_id=req_id,
                            dimension=dim,
                            epistemic_capability=cap,
                            semantic_relevance="topically_bound" if has_assessable_facts else "unverified",
                            semantic_relation=sem_rel,
                            contradiction_status="none",
                            validation_method="t4_4_turn_evidence_structural",
                            rationale=(
                                "Turn anchor tracked structurally; support requires covered "
                                "fact status and valid anchor without proving personal authorship."
                            ),
                        ),
                    )
                    created_links.append(link)

        # Ensure non-ledger-evidenced answers are tracked for provenance completeness,
        # excluding synthetic placeholder strings from acting as candidate answer evidence.
        non_sub = classify_non_substantive_answer(
            stored_turn.candidate_answer,
            asked_text=asked.asked_text,
        )
        if (
            not stored_turn.evidence_ids
            and stored_turn.answer_status == "answered"
            and non_sub != "placeholder"
        ):
            clean_quote = answer_evidence_quote(stored_turn.candidate_answer)
            quote = clean_quote[:240].strip() if clean_quote else ""
            if quote:
                prov = register_evidence_provenance(
                    state,
                    anchor=AnswerAnchor(turn=stored_turn.turn_index, quote=quote),
                    evidence_id=None,
                    origin_entity=f"turn:{stored_turn.turn_index}:answer_only",
                    validation_context=validation_context,
                    in_brief=False,
                    claim_id=link_claim_id,
                    resume_texts=resume_quotes,
                )
                for req_id in req_targets_for_links:
                    link = append_unique_link(
                        state,
                        build_evidence_claim_link(
                            prov,
                            evidence_id=None,
                            claim_id=link_claim_id,
                            project_id=project_id,
                            contribution_category=link_cat,
                            contribution_scope=link_scope,
                            proposition_id=link_prop_id,
                            req_id=req_id,
                            dimension=dim,
                            epistemic_capability="candidate_understanding",
                            semantic_relevance="topically_bound" if has_assessable_facts else "unverified",
                            semantic_relation="relevant_neutral" if prov.structural_valid else "unverified",
                            contradiction_status="none",
                            validation_method="answer_only_self_report",
                            rationale="Candidate explanation recorded as self_reported_only (not attribution proof).",
                        ),
                    )
                    created_links.append(link)

        # Register MT-09 assertion verification anchors strictly as diagnostic provenance
        # (never semantic contradiction confirmation or personal attribution proof, D6 / L-0027).
        for av_idx, av in enumerate(stored_turn.assertion_verifications):
            for anc_idx, anc in enumerate(av.anchors):
                av_prov = register_evidence_provenance(
                    state,
                    anchor=anc,
                    evidence_id=None,
                    origin_entity=f"turn:{stored_turn.turn_index}:mt09:{av_idx}:a{anc_idx}",
                    validation_context=validation_context,
                    in_brief=False,
                    resume_texts=resume_quotes,
                )
                av_cap: EpistemicCapability = (
                    av_prov.epistemic_capabilities[0]
                    if av_prov.epistemic_capabilities
                    else "component_existence"
                )
                append_unique_link(
                    state,
                    build_evidence_claim_link(
                        av_prov,
                        evidence_id=None,
                        project_id=project_id,
                        req_id=None,
                        dimension=dim,
                        epistemic_capability=av_cap,
                        semantic_relevance="unverified",
                        semantic_relation="unverified",
                        contradiction_status="none",
                        validation_method="mt09_assertion_structural",
                        rationale=(
                            f"MT-09 diagnostic assertion check ({av.status}); tracked structurally "
                            "only without semantic entailment or D6 contradiction confirmation."
                        ),
                    ),
                )

        update_dimensions_from_turn(state, stored_turn, links=created_links)
        if matched_req_ids:
            update_job_fit_from_turn(
                state,
                stored_turn,
                created_links,
                matching_req_ids=matched_req_ids,
            )
        elif effective_area == "job_fit" and not stored_turn.non_evidentiary:
            # Record cleanly as unassigned when no reliable requirement target resolved (F-03).
            if stored_turn.turn_index not in state.unassigned_turn_evaluations:
                state.unassigned_turn_evaluations.append(stored_turn.turn_index)
        return tuple(created_links)

    def snapshot(self, state: JudgmentSessionState) -> JudgmentSnapshot:
        """Return a read-only ``JudgmentSnapshot`` preserving unresolved attribution honestly."""
        ev_by_link_id = {
            link.link_id: link.evidence_id
            for link in state.evidence_links
            if link.evidence_id is not None
        }
        ev_by_claim_id: dict[str, list[str]] = {}
        links_by_claim_id: dict[str, list[str]] = {}
        for link in state.evidence_links:
            if link.claim_id and link.evidence_id:
                ev_by_claim_id.setdefault(link.claim_id, []).append(link.evidence_id)
                links_by_claim_id.setdefault(link.claim_id, []).append(link.link_id)

        def _ev_for_links(link_ids: Sequence[str]) -> list[str]:
            return sorted({ev_by_link_id[lid] for lid in link_ids if lid in ev_by_link_id})

        verified_entries: list[str] = []
        contradicted_entries: list[str] = []
        unclear_entries: list[str] = []
        note_entries: list[SnapshotNoteEntry] = []

        for claim in sorted(state.atomic_claims, key=lambda c: c.claim_id):
            if not claim.active:
                continue
            claim_evs = sorted(set(ev_by_claim_id.get(claim.claim_id, ())))
            claim_links = sorted(set(links_by_claim_id.get(claim.claim_id, ())))
            if claim.upstream_state == "verified":
                txt = f"Verified repo presence for claim in {claim.project_id}: {claim.claim_text}"
                verified_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="verified",
                        text=txt,
                        dimension="claim_verification",
                        project_id=claim.project_id,
                        contribution_scope=claim.contribution_scope,
                        evidence_ids=claim_evs,
                        link_ids=claim_links,
                    )
                )
            elif claim.upstream_state in ("unclear", "contradicted"):
                txt = (
                    f"Unverified/unconfirmed claim in {claim.project_id} "
                    f"({claim.upstream_state}): {claim.claim_text}"
                )
                unclear_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="unclear",
                        text=txt,
                        dimension="claim_verification",
                        project_id=claim.project_id,
                        contribution_scope=claim.contribution_scope,
                        evidence_ids=claim_evs,
                        link_ids=claim_links,
                    )
                )

        for u_key in sorted(state.understanding_assessments.keys()):
            u_rec = state.understanding_assessments[u_key]
            u_evs = _ev_for_links(u_rec.supporting_link_ids)
            if u_rec.demonstrated_level > 0 and u_evs:
                txt = f"Understanding L{u_rec.demonstrated_level} demonstrated for {u_rec.project_id}"
                verified_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="verified",
                        text=txt,
                        dimension="project_understanding",
                        project_id=u_rec.project_id,
                        evidence_ids=u_evs,
                        link_ids=sorted(set(u_rec.supporting_link_ids)),
                    )
                )
            elif u_rec.demonstrated_level == 0 and u_rec.null_reason in (
                "insufficient_evidence",
                "not_demonstrated",
            ):
                txt = f"Understanding {u_rec.null_reason} for {u_rec.project_id}"
                unclear_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="unclear",
                        text=txt,
                        dimension="project_understanding",
                        project_id=u_rec.project_id,
                        evidence_ids=u_evs,
                    )
                )

        for d_key in sorted(state.design_reasoning_assessments.keys()):
            d_rec = state.design_reasoning_assessments[d_key]
            d_evs = _ev_for_links(d_rec.supporting_link_ids)
            if d_rec.demonstrated_level > 0 and d_evs:
                txt = (
                    f"Design reasoning L{d_rec.demonstrated_level} demonstrated for {d_rec.project_id}"
                )
                verified_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="verified",
                        text=txt,
                        dimension="design_reasoning",
                        project_id=d_rec.project_id,
                        evidence_ids=d_evs,
                        link_ids=sorted(set(d_rec.supporting_link_ids)),
                    )
                )
            elif d_rec.demonstrated_level == 0 and d_rec.null_reason in (
                "insufficient_evidence",
                "not_demonstrated",
            ):
                txt = f"Design reasoning {d_rec.null_reason} for {d_rec.project_id}"
                unclear_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="unclear",
                        text=txt,
                        dimension="design_reasoning",
                        project_id=d_rec.project_id,
                        evidence_ids=d_evs,
                    )
                )

        for proc_key in sorted(state.contribution_assessments.keys()):
            proc = state.contribution_assessments[proc_key]
            proc_links = [
                *proc.level_1_what.supporting_link_ids,
                *proc.level_2_how.supporting_link_ids,
                *proc.level_3_why.supporting_link_ids,
                *proc.level_4_historical_evolution.supporting_link_ids,
            ]
            proc_evs = _ev_for_links(proc_links)
            if proc.demonstrated_process_level > 0 and proc_evs:
                txt = (
                    f"Process knowledge L{proc.demonstrated_process_level} demonstrated in "
                    f"{proc.project_id} ({proc.contribution_scope})"
                )
                verified_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="verified",
                        text=txt,
                        dimension="contribution_process",
                        project_id=proc.project_id,
                        contribution_scope=proc.contribution_scope,
                        evidence_ids=proc_evs,
                        link_ids=sorted(set(proc_links)),
                    )
                )

        for req_id in sorted(state.job_fit_assessments.keys()):
            jf = state.job_fit_assessments[req_id]
            if jf.assessment_status == "evidenced" and jf.linked_evidence_ids:
                txt = f"Job-fit requirement {jf.req_id} evidenced: {jf.requirement_text}"
                verified_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="verified",
                        text=txt,
                        dimension="job_fit",
                        project_id=jf.linked_project_ids[0] if jf.linked_project_ids else None,
                        evidence_ids=sorted(set(jf.linked_evidence_ids)),
                        link_ids=sorted(set(jf.linked_link_ids)),
                    )
                )
            elif jf.assessment_status in (
                "partially_evidenced",
                "insufficient_evidence",
                "not_demonstrated",
            ):
                txt = (
                    f"Job-fit requirement {jf.req_id} ({jf.assessment_status}): "
                    f"{jf.requirement_text}"
                )
                unclear_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="unclear",
                        text=txt,
                        dimension="job_fit",
                        project_id=jf.linked_project_ids[0] if jf.linked_project_ids else None,
                        evidence_ids=sorted(set(jf.linked_evidence_ids)),
                    )
                )

        # Stage 2 invariant: D6 contradiction confirmation is strictly inactive.
        for attr in sorted(
            state.attribution_assessments.values(),
            key=lambda item: (item.project_id, item.contribution_category, item.contribution_scope),
        ):
            if attr.state in ("inconclusive", "partially_supported"):
                txt = f"{attr.project_id} ({attr.contribution_scope}): attribution={attr.state}"
                unclear_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="unclear",
                        text=txt,
                        dimension="attribution_confidence",
                        project_id=attr.project_id,
                        evidence_ids=_ev_for_links(
                            [
                                *attr.corroboration_candidate_link_ids,
                                *attr.implementation_only_link_ids,
                                *attr.derived_or_self_only_link_ids,
                            ]
                        ),
                    )
                )
        for clar in sorted(state.clarification_events, key=lambda c: c.event_id):
            if clar.resolution_status == "unresolved_material_conflict":
                txt = f"Unresolved conflict in {clar.project_id} ({clar.proposition_id})"
                unclear_entries.append(txt)
                note_entries.append(
                    SnapshotNoteEntry(
                        bucket="unclear",
                        text=txt,
                        dimension="clarification",
                        project_id=clar.project_id,
                        evidence_ids=[],
                    )
                )

        return JudgmentSnapshot(
            turn_count=len(state.turn_history),
            verified_entries=verified_entries,
            contradicted_entries=contradicted_entries,
            unclear_entries=unclear_entries,
            note_entries=note_entries,
            evidence_links=[link.model_copy(deep=True) for link in state.evidence_links],
            project_contexts=[
                state.projects[k] for k in sorted(state.projects.keys())
            ],
            attribution_summary={
                k: state.attribution_assessments[k].state
                for k in sorted(state.attribution_assessments.keys())
            },
        )

    def finalize_judgment(
        self,
        state: JudgmentSessionState,
        *,
        registry: HeuristicRegistry | None = None,
    ) -> JudgmentResult:
        """Assemble final conservative ``JudgmentResult`` preserving all [OPEN] boundaries."""
        contexts = [state.projects[k] for k in sorted(state.projects.keys())]
        contribs = [
            state.contribution_assessments[k]
            for k in sorted(state.contribution_assessments.keys())
        ]
        attrs = [
            state.attribution_assessments[k]
            for k in sorted(state.attribution_assessments.keys())
        ]
        understanding = [
            state.understanding_assessments[k]
            for k in sorted(state.understanding_assessments.keys())
        ]
        design = [
            state.design_reasoning_assessments[k]
            for k in sorted(state.design_reasoning_assessments.keys())
        ]
        cand_understanding = aggregate_candidate_understanding(state)
        cand_design = aggregate_candidate_design_reasoning(state)
        cand_areas = build_candidate_area_assessments(
            candidate_understanding=cand_understanding,
            candidate_design_reasoning=cand_design,
        )
        job_fit = [
            state.job_fit_assessments[k]
            for k in sorted(state.job_fit_assessments.keys())
        ]
        provs = [
            state.provenance_records[k]
            for k in sorted(state.provenance_records.keys())
        ]

        agg = self._aggregator.aggregate(
            contexts=contexts,
            contribution_assessments=contribs,
            attribution_assessments=attrs,
            job_fit_assessments=job_fit,
        )
        overall_verdict, per_project_verdicts = self._verdict_evaluator.evaluate(
            contexts=contexts,
            contribution_assessments=contribs,
            attribution_assessments=attrs,
            contradiction_records=state.contradiction_records,
            not_author_gate=self._not_author_gate,
        )

        return JudgmentResult(
            projects=contexts,
            original_claims=list(state.original_claims),
            atomic_claims=list(state.atomic_claims),
            clarification_events=list(state.clarification_events),
            provenance_records=provs,
            evidence_links=list(state.evidence_links),
            contradiction_records=list(state.contradiction_records),
            contribution_assessments=contribs,
            attribution_assessments=attrs,
            understanding_assessments=understanding,
            design_reasoning_assessments=design,
            candidate_understanding=cand_understanding,
            candidate_design_reasoning=cand_design,
            candidate_area_assessments=cand_areas,
            job_fit_assessments=job_fit,
            ownership_aggregation=agg,
            verdict=overall_verdict,
            per_project_verdicts=per_project_verdicts,
            not_author_gate_enabled=False,
            heuristics=export_judgment_heuristics(registry),
            open_policy_boundaries=[
                "candidate_project_aggregation_d5",
                "external_ownership_level_derivation_b01",
                "external_job_fit_level_mapping_d7_d019",
                "attribution_sufficiency_uq5_author_promotion",
                "semantic_contradiction_and_not_author_gate_d6_uq2",
                "demonstrated_failure_auto_cap_d2_uq1",
                "qt10_neutral_clarification_d3_uq3_uq10",
                "summary_partial_and_conflict_wording_uq8",
            ],
        )


__all__ = ["JudgmentEngine"]
