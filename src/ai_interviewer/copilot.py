"""Organiser seven-method copilot entry point for ClassSystem and stdio modes."""

from __future__ import annotations

import copy
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    from ai_interviewer.harness_adapter.adapter import AuthentIQAdapter
except ModuleNotFoundError:  # pragma: no cover - supports direct --class file loading
    from pathlib import Path

    _src_root = str(Path(__file__).resolve().parents[1])
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)
    from ai_interviewer.harness_adapter.adapter import AuthentIQAdapter

from ai_interviewer.claims import (
    ClaimsVerificationResult,
    ProjectMatchResult,
    extract_and_match_projects,
    verify_all_projects_claims,
)
from ai_interviewer.evaluator import (
    AskedTurnRecord,
    ChecklistMode,
    ensure_record_checklist,
    handle_asked_question,
)
from ai_interviewer.harness_adapter.mapper import (
    parse_start_input,
    read_text_utf8_replace,
    validate_brief_payload,
    validate_suggestion_payload,
)
from ai_interviewer.ingest import IngestionResult, ingest_inputs
from ai_interviewer.job import (
    JDExtractionResult,
    RelevanceRankingResult,
    extract_jd_requirements,
    rank_projects_by_relevance,
)
from ai_interviewer.llm_gateway import LLMGateway, LLMRuntime, MockLLMRuntime
from ai_interviewer.models import (
    BuildStatus,
    ExpectedFact,
    GitFacts,
    InterviewMode,
    Repository,
)
from ai_interviewer.planner import (
    AdaptiveSelectorState,
    QuestionPoolResult,
    SelectedSuggestion,
    TurnEvaluationContext,
    apply_turn_evaluation,
    build_question_pool,
    render_suggestion_payload,
    select_next_question,
)
from ai_interviewer.registry import HeuristicRegistry
from ai_interviewer.repo_intel.build_inspector import (
    BuildInspectionResult,
    inspect_build_results,
    unknown_build_facts,
)
from ai_interviewer.repo_intel.profiler import ProjectProfile, profile_repository
from ai_interviewer.report_rank.brief_renderer import BriefRenderResult, render_brief
from ai_interviewer.state_evidence import (
    EvidenceLedger,
    InterviewState,
    InterviewStateMachine,
    ValidationContext,
)

# Soft internal preparation deadline inside external 600s START_LIMIT_SECONDS (docs/05 §5)
DEFAULT_SOFT_PREPARATION_DEADLINE_SECONDS = 240.0


@dataclass(frozen=True)
class PreparationSessionState:
    """Internal preparation artifacts retained after ``start()`` for downstream turns."""

    ingestion: IngestionResult | None
    profiles: dict[str, ProjectProfile]
    build_results: dict[str, BuildInspectionResult]
    matched: ProjectMatchResult | None
    verification: ClaimsVerificationResult | None
    extraction: JDExtractionResult | None
    ranking: RelevanceRankingResult | None
    brief_result: BriefRenderResult
    elapsed_seconds: float
    soft_deadline_seconds: float
    deadline_exceeded: bool
    warnings: tuple[str, ...]
    question_pool: QuestionPoolResult | None = None


def _make_shallow_profile(
    repo_name: str,
    build_result: BuildInspectionResult | None,
    *,
    reason: str,
) -> ProjectProfile:
    """Construct a conservative shallow profile when deadline or error prevents full profiling."""
    build_facts = (
        build_result.build_facts
        if build_result is not None
        else unknown_build_facts()
    )
    return ProjectProfile(
        repo_name=repo_name,
        repository=Repository(
            repo_name=repo_name,
            file_count=0,
            parsed_file_count=0,
            languages={},
            limits=["timeout", "limited_analysis"],
            git=GitFacts(available=False),
            build=build_facts,
        ),
        symbols=(),
        decisions=(),
        rejected_candidates=(),
        ranked_files=(),
        truncated=True,
        limited_analysis=True,
        limits_triggered=("timeout", "limited_analysis"),
        errors=(reason,),
    )


class AuthentIQCopilot:
    """Seven-method AuthentIQ system compatible with ``starter-kit/harness``."""

    def __init__(
        self,
        *,
        soft_deadline_seconds: float = DEFAULT_SOFT_PREPARATION_DEADLINE_SECONDS,
        clock: Callable[[], float] | None = None,
        runtime: LLMRuntime | None = None,
        heuristic_registry: HeuristicRegistry | None = None,
    ) -> None:
        self._adapter = AuthentIQAdapter()
        self._soft_deadline_seconds = float(soft_deadline_seconds)
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock
        self._runtime: LLMRuntime | None = runtime
        self._heuristic_registry: HeuristicRegistry | None = heuristic_registry
        self._preparation: PreparationSessionState | None = None
        self._selector_state: AdaptiveSelectorState | None = None
        self._outstanding_suggestion: SelectedSuggestion | None = None
        self._outstanding_payload: dict[str, Any] | None = None
        self._last_turn_outcome: TurnEvaluationContext | None = None
        self._asked_history: list[AskedTurnRecord] = []
        self._current_asked_record: AskedTurnRecord | None = None
        self._adhoc_checklist_cache: dict[
            tuple[str, str, tuple[str, ...]],
            tuple[list[ExpectedFact], ChecklistMode, str | None],
        ] = {}

    @property
    def preparation_state(self) -> PreparationSessionState | None:
        """Return internal T-3.x preparation artifacts retained from the latest ``start()`` call."""
        return self._preparation

    @property
    def selector_state(self) -> AdaptiveSelectorState | None:
        """Return live T-4.2 adaptive selection state initialized by ``start()``."""
        return self._selector_state

    @property
    def outstanding_suggestion(self) -> SelectedSuggestion | None:
        """Return currently outstanding unasked T-4.2 suggestion, if any."""
        return self._outstanding_suggestion

    @property
    def asked_history(self) -> tuple[AskedTurnRecord, ...]:
        """Return T-4.3 asked-question classification & checklist records in turn order."""
        return tuple(self._asked_history)

    @property
    def current_asked_record(self) -> AskedTurnRecord | None:
        """Return active turn's T-4.3 ``AskedTurnRecord`` between ``asked()`` and ``record()``."""
        return self._current_asked_record

    def ensure_current_checklist(self) -> tuple[ExpectedFact, ...]:
        """Materialize and return the active turn's checklist (runs deferred MT-07 at most once)."""
        rec = self._current_asked_record
        if rec is None:
            return ()
        updated, _calls = ensure_record_checklist(
            rec,
            gateway=self._adapter._gateway,  # noqa: SLF001
            validation_context=self._adapter._validation_context,  # noqa: SLF001
            checklist_cache=self._adhoc_checklist_cache,
        )
        self._current_asked_record = updated
        if self._asked_history and self._asked_history[-1].turn_index == updated.turn_index:
            self._asked_history[-1] = updated
        return tuple(updated.expected_facts)

    def apply_turn_evaluation(self, outcome: TurnEvaluationContext) -> None:
        """Apply a validated completed-turn evaluation into T-4.2 selector state (T-4.4 hook)."""
        if self._preparation is None or self._preparation.question_pool is None:
            return
        if self._selector_state is None:
            return
        apply_turn_evaluation(
            self._selector_state,
            self._preparation.question_pool,
            outcome,
        )
        self._last_turn_outcome = outcome

    def start(
        self,
        resume: Mapping[str, Any],
        repos: Sequence[Mapping[str, Any]],
        job_description: Mapping[str, Any],
        build_results: Sequence[Mapping[str, Any]],
        mode: InterviewMode,
    ) -> dict[str, Any]:
        """Prepare the interview within the soft 240s deadline and return a validated ``Brief``."""
        if mode not in ("copilot", "ai_only"):
            raise ValueError(f"Unsupported interview mode: {mode!r}")

        start_monotonic = self._clock()
        deadline_monotonic = start_monotonic + max(0.0, self._soft_deadline_seconds)

        def _deadline_reached() -> bool:
            return self._clock() >= deadline_monotonic

        parsed_input = parse_start_input(
            resume=resume,
            repos=repos,
            job_description=job_description,
            build_results=build_results,
            mode=mode,
        )

        # Reset adapter session state on the caller/worker thread cleanly
        if self._adapter._gateway is not None:  # noqa: SLF001
            self._adapter._gateway.close()  # noqa: SLF001

        state_machine = InterviewStateMachine()
        state_machine.reset()
        state_machine.on_start()

        build_texts: dict[str, list[str]] = {}
        supplied_build_statuses: dict[str, BuildStatus] = {}
        for br in parsed_input.build_results:
            logs = [read_text_utf8_replace(br.build_log_path)]
            if br.run_output_path is not None:
                logs.append(read_text_utf8_replace(br.run_output_path))
            build_texts[br.repo] = logs
            supplied_build_statuses[br.repo] = br.status

        ledger = EvidenceLedger()
        validation_context = ValidationContext(
            repo_paths={repo.name: repo.path for repo in parsed_input.repos},
            resume_text=parsed_input.resume_text,
            jd_text=parsed_input.jd_text,
            build_texts=build_texts,
        )
        runtime_instance = self._runtime if self._runtime is not None else MockLLMRuntime()
        gateway = LLMGateway(runtime=runtime_instance)

        self._adapter._state_machine = state_machine  # noqa: SLF001
        self._adapter._ledger = ledger  # noqa: SLF001
        self._adapter._validation_context = validation_context  # noqa: SLF001
        self._adapter._gateway = gateway  # noqa: SLF001
        self._adapter._input = parsed_input  # noqa: SLF001
        self._adapter._turns = []  # noqa: SLF001
        self._adapter._current_question = None  # noqa: SLF001
        self._preparation = None
        self._selector_state = None
        self._outstanding_suggestion = None
        self._outstanding_payload = None
        self._last_turn_outcome = None
        self._asked_history = []
        self._current_asked_record = None
        self._adhoc_checklist_cache = {}

        warnings: list[str] = []
        deadline_exceeded = _deadline_reached()
        if deadline_exceeded:
            warnings.append("soft_deadline_reached_before_preparation")

        # ------------------------------------------------------------------
        # Stage 1: Ingestion & Build Inspection (T-2.1, T-2.2)
        # ------------------------------------------------------------------
        ingested: IngestionResult | None = None
        build_by_repo: dict[str, BuildInspectionResult] = {}
        build_entries_by_repo = {br.repo: br for br in parsed_input.build_results}

        try:
            ingested = ingest_inputs(
                resume_text_path=resume.get("text_path"),
                resume_pdf_path=resume.get("pdf_path"),
                job_description_path=job_description.get("path"),
                build_results=parsed_input.build_results,
            )
            if ingested.loaded.resume.truncated:
                warnings.append("resume_truncated")
            if ingested.loaded.job_description.truncated:
                warnings.append("jd_truncated")
            if ingested.loaded.resume.status in ("missing", "empty", "unreadable"):
                warnings.append(f"resume_{ingested.loaded.resume.status}")
        except Exception as exc:  # noqa: BLE001 - conservative pipeline resilience
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"ingest_failed:{type(exc).__name__}")

        try:
            for bres in inspect_build_results(parsed_input.build_results):
                build_by_repo[bres.repo] = bres
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"build_inspection_failed:{type(exc).__name__}")

        # ------------------------------------------------------------------
        # Stage 1b: Repository Profiling (T-2.4) with Soft Deadline Guard
        # ------------------------------------------------------------------
        profiles_by_repo: dict[str, ProjectProfile] = {}
        repo_paths_by_name = {repo.name: repo.path for repo in parsed_input.repos}
        identity = ingested.identity if ingested is not None else None

        for repo in parsed_input.repos:
            b_entry = build_entries_by_repo.get(repo.name)
            b_res = build_by_repo.get(repo.name)
            if _deadline_reached():
                deadline_exceeded = True
                warnings.append(f"soft_deadline_repo_skipped:{repo.name}")
                profiles_by_repo[repo.name] = _make_shallow_profile(
                    repo.name, b_res, reason="soft_deadline_reached"
                )
                continue

            try:
                prof = profile_repository(
                    repo,
                    build_result_entry=b_entry,
                    identity=identity,
                    gateway=gateway,
                    deadline_monotonic=deadline_monotonic,
                    validation_context=validation_context,
                )
                profiles_by_repo[repo.name] = prof
                if "timeout" in prof.limits_triggered or _deadline_reached():
                    deadline_exceeded = True
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                warnings.append(f"repo_profile_failed:{repo.name}:{type(exc).__name__}")
                profiles_by_repo[repo.name] = _make_shallow_profile(
                    repo.name, b_res, reason=f"profile_exception:{type(exc).__name__}"
                )

        # ------------------------------------------------------------------
        # Stage 2: Project Extraction & 1-to-1 Repo Matching (T-3.1)
        # ------------------------------------------------------------------
        matched: ProjectMatchResult | None = None
        if _deadline_reached():
            deadline_exceeded = True
            warnings.append("soft_deadline_mt01_skipped")

        try:
            resume_source: IngestionResult | str = (
                ingested if ingested is not None else parsed_input.resume_text
            )
            matched = extract_and_match_projects(
                resume_source,
                parsed_input.repos,
                profiles_by_repo,
                gateway=None if deadline_exceeded else gateway,
                validation_context=validation_context,
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"project_match_failed:{type(exc).__name__}")
            matched = ProjectMatchResult(
                projects=(),
                model_projects=(),
                mt01_fallback_used=True,
                mt01_error_reason=str(exc),
                resume_truncated=False,
                provenance_warnings=(f"match_exception:{type(exc).__name__}",),
            )

        # ------------------------------------------------------------------
        # Stage 3: Claim Atomisation & Verification Across ALL Projects (T-3.2)
        # ------------------------------------------------------------------
        verification: ClaimsVerificationResult | None = None
        if _deadline_reached():
            deadline_exceeded = True
            warnings.append("soft_deadline_claims_truncated")

        try:
            verification = verify_all_projects_claims(
                matched,
                profiles_by_repo,
                validation_context,
                gateway=None if deadline_exceeded else gateway,
                ledger=ledger,
                repo_paths=repo_paths_by_name,
                build_results=build_by_repo,
                deadline_monotonic=deadline_monotonic,
            )
            if _deadline_reached():
                deadline_exceeded = True
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"claim_verification_failed:{type(exc).__name__}")

        # ------------------------------------------------------------------
        # Stage 4: JD Requirement Extraction (T-3.3)
        # ------------------------------------------------------------------
        extraction: JDExtractionResult | None = None
        if _deadline_reached():
            deadline_exceeded = True
            warnings.append("soft_deadline_mt04_skipped")

        try:
            jd_source: Any = ingested if ingested is not None else parsed_input.jd_text
            extraction = extract_jd_requirements(
                jd_source,
                gateway=None if deadline_exceeded else gateway,
                validation_context=validation_context,
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"jd_extraction_failed:{type(exc).__name__}")

        # ------------------------------------------------------------------
        # Stage 5: Deterministic Project Relevance Ranking (T-3.3, PREP-4)
        # ------------------------------------------------------------------
        ranking: RelevanceRankingResult | None = None
        try:
            req_input = extraction if extraction is not None else ()
            ranking = rank_projects_by_relevance(
                matched,
                req_input,
                profiles_by_repo,
                build_results=build_by_repo,
                validation_context=validation_context,
                verified_evidence_items=ledger.items(),
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"relevance_ranking_failed:{type(exc).__name__}")

        # ------------------------------------------------------------------
        # Stage 6: Brief Rendering & Strict Contract Validation (T-3.4)
        # ------------------------------------------------------------------
        if _deadline_reached():
            deadline_exceeded = True

        try:
            brief_result = render_brief(
                mode=mode,
                matched_records=matched.projects,
                ledger=ledger,
                validation_context=validation_context,
                verification=verification,
                extraction=extraction,
                ranking=ranking,
                profiles=profiles_by_repo,
                build_results=build_by_repo,
                build_statuses_by_repo=supplied_build_statuses,
                total_repos_supplied=len(parsed_input.repos),
                deadline_exceeded=deadline_exceeded,
                preparation_warnings=warnings,
            )
        except Exception as exc:  # noqa: BLE001 - safe conservative validated brief fallback
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"brief_render_failed:{type(exc).__name__}")
            fallback_brief = validate_brief_payload(
                {
                    "summary": (
                        f"Degraded interview brief ({mode} mode): Brief rendering encountered "
                        f"{type(exc).__name__}; returning conservative unverified brief."
                    ),
                    "projects": [],
                    "plan": [
                        {"area": "ownership", "focus": "Probe repository ownership and commit history in conversation."},
                        {"area": "understanding", "focus": "Probe end-to-end project behavior and component flow."},
                        {"area": "design_reasoning", "focus": "Probe architecture trade-offs and new constraints."},
                        {"area": "job_fit", "focus": "Probe concrete job-description technical requirements."},
                    ],
                }
            )
            brief_result = BriefRenderResult(
                brief=fallback_brief,
                verified_claim_count=0,
                contradicted_claim_count=0,
                unverifiable_claim_count=0,
                statement_count=0,
                rejected_evidence_ids=(),
                degraded=True,
                warnings=tuple(warnings),
            )

        # ------------------------------------------------------------------
        # Stage 7: Precomputed Coverage Matrix & Question Pool (T-4.1)
        # ------------------------------------------------------------------
        question_pool: QuestionPoolResult | None = None
        try:
            question_pool = build_question_pool(
                matched=matched,
                profiles=profiles_by_repo,
                verification=verification,
                extraction=extraction,
                ranking=ranking,
                validation_context=validation_context,
            )
            if question_pool.warnings:
                warnings.extend(question_pool.warnings)
        except Exception as exc:  # noqa: BLE001 - preserve brief & session resilience
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"question_pool_failed:{type(exc).__name__}")

        elapsed = max(0.0, self._clock() - start_monotonic)
        self._preparation = PreparationSessionState(
            ingestion=ingested,
            profiles=profiles_by_repo,
            build_results=build_by_repo,
            matched=matched,
            verification=verification,
            extraction=extraction,
            ranking=ranking,
            brief_result=brief_result,
            elapsed_seconds=round(elapsed, 6),
            soft_deadline_seconds=self._soft_deadline_seconds,
            deadline_exceeded=deadline_exceeded,
            warnings=tuple(warnings),
            question_pool=question_pool,
        )
        if question_pool is not None:
            brief_projects = brief_result.brief.get("projects", [])
            matched_list = matched.projects if matched is not None else ()
            project_names_by_id: dict[str, str] = {}
            for idx, rec in enumerate(matched_list):
                if idx < len(brief_projects) and isinstance(brief_projects[idx].get("name"), str):
                    project_names_by_id[rec.project.project_id] = brief_projects[idx]["name"]
                else:
                    project_names_by_id[rec.project.project_id] = rec.project.name
            self._selector_state = AdaptiveSelectorState.from_question_pool(
                question_pool,
                project_names_by_id=project_names_by_id,
            )
        return brief_result.brief

    def suggest(self) -> dict[str, Any]:
        """Return the next single-line ``Suggestion`` dict (idempotent before ``asked()``)."""
        sm, _ledger, val_ctx = self._adapter._require_session()  # noqa: SLF001
        if sm.state is InterviewState.SUGGESTED and self._outstanding_payload is not None:
            return copy.deepcopy(self._outstanding_payload)

        sm.on_suggest()
        prep = self._preparation
        pool = prep.question_pool if prep is not None else None
        sel_state = self._selector_state
        if pool is None or sel_state is None or self._adapter._input is None:  # noqa: SLF001
            fallback = validate_suggestion_payload(
                {
                    "question": None,
                    "reason": "Question pool unavailable; no automated suggestion available.",
                }
            )
            self._outstanding_suggestion = None
            self._outstanding_payload = fallback
            return copy.deepcopy(fallback)

        try:
            selected = select_next_question(
                pool=pool,
                state=sel_state,
                mode=self._adapter._input.mode,  # noqa: SLF001
                turn=sm.turn,
                last_outcome=self._last_turn_outcome,
                validation_context=val_ctx,
                registry=self._heuristic_registry,
            )
            payload = render_suggestion_payload(
                selected,
                project_names_by_id=sel_state.project_names_by_id,
                validation_context=val_ctx,
            )
            sel_state.outstanding_pq_id = (
                selected.question.pq_id if selected.question is not None else None
            )
            self._outstanding_suggestion = selected
            self._outstanding_payload = payload
            return copy.deepcopy(payload)
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            fallback = validate_suggestion_payload(
                {
                    "question": None,
                    "reason": "Selector fallback: no automated suggestion available.",
                }
            )
            self._outstanding_suggestion = None
            self._outstanding_payload = fallback
            return copy.deepcopy(fallback)

    def asked(self, question: str) -> dict[str, Any]:
        """Classify *question* via H-02 + MT-06, update coverage/checklist lazily, and return ``{}``."""
        result = self._adapter.asked(question=question)
        sm = self._adapter._state_machine  # noqa: SLF001
        val_ctx = self._adapter._validation_context  # noqa: SLF001
        gateway = self._adapter._gateway  # noqa: SLF001
        prep = self._preparation
        pool = prep.question_pool if prep is not None else None
        matched_records = prep.matched.projects if (prep is not None and prep.matched is not None) else ()
        profiles = prep.profiles if prep is not None else {}

        try:
            outcome = handle_asked_question(
                asked_question=question,
                turn_index=sm.turn if sm is not None else 1,
                outstanding=self._outstanding_suggestion,
                pool=pool,
                selector_state=self._selector_state,
                matched_records=matched_records,
                profiles=profiles,
                validation_context=val_ctx,
                gateway=gateway,
                registry=self._heuristic_registry,
                defer_checklist=True,
                checklist_cache=self._adhoc_checklist_cache,
            )
            self._current_asked_record = outcome.record
            self._asked_history.append(outcome.record)
        except Exception:  # noqa: BLE001 - preserve asked() '{}' protocol guarantee
            traceback.print_exc(file=sys.stderr)
            if self._selector_state is not None:
                self._selector_state.outstanding_pq_id = None
            self._current_asked_record = None

        self._outstanding_suggestion = None
        self._outstanding_payload = None
        self._last_turn_outcome = None
        return result

    def record(self, candidate_answer: str) -> dict[str, Any]:
        """Materialize any deferred checklist, record the candidate's answer, and return ``Feedback``."""
        try:
            self.ensure_current_checklist()
        except Exception:  # noqa: BLE001 - conservative boundary guard before adapter record
            traceback.print_exc(file=sys.stderr)
        feedback = self._adapter.record(candidate_answer=candidate_answer)
        self._current_asked_record = None
        return feedback

    def notes(self) -> dict[str, Any]:
        """Return live ``Notes`` (``verified``, ``contradicted``, ``unclear``)."""
        return self._adapter.notes()

    def report(self) -> dict[str, Any]:
        """Return the final validated ``Report`` dict."""
        return self._adapter.report()

    def rank(
        self,
        job_description: Mapping[str, Any],
        reports: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Rank candidates standalone without a prior ``start()`` call."""
        return self._adapter.rank(job_description=job_description, reports=reports)


__all__ = [
    "AuthentIQCopilot",
    "DEFAULT_SOFT_PREPARATION_DEADLINE_SECONDS",
    "PreparationSessionState",
]
