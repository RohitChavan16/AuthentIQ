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
    import ai_interviewer.harness_adapter.adapter as _adapter_mod
    from ai_interviewer.harness_adapter.adapter import AuthentIQAdapter
except ModuleNotFoundError:  # pragma: no cover - supports direct --class file loading
    from pathlib import Path

    _src_root = str(Path(__file__).resolve().parents[1])
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)
    import ai_interviewer.harness_adapter.adapter as _adapter_mod
    from ai_interviewer.harness_adapter.adapter import AuthentIQAdapter

from ai_interviewer.claims import (
    ClaimsVerificationResult,
    ProjectMatchResult,
    extract_and_match_projects,
    verify_all_projects_claims,
)
from ai_interviewer.evaluator import (
    AssertionExtractionResult,
    AskedTurnRecord,
    ChecklistMode,
    answer_evidence_quote,
    detect_answer_manipulation,
    ensure_record_checklist,
    extract_assertions,
    grade_answer,
    handle_asked_question,
    render_feedback,
    validate_mt10_output,
    verify_assertions,
)
from ai_interviewer.harness_adapter.mapper import (
    parse_start_input,
    read_text_utf8_replace,
    validate_brief_payload,
    validate_suggestion_payload,
)
from ai_interviewer.ingest import IngestionResult, ingest_inputs
from ai_interviewer.judgment import (
    AssertionVerificationRecord,
    JudgmentEngine,
    JudgmentResult,
    JudgmentSessionState,
    JudgmentSnapshot,
    TurnEvaluationRecord,
)
from ai_interviewer.job import (
    JDExtractionResult,
    RelevanceRankingResult,
    extract_jd_requirements,
    rank_projects_by_relevance,
)
from ai_interviewer.llm_gateway import (
    ChecklistItem,
    LLMGateway,
    LLMRuntime,
    MT10Input,
    MT10Output,
    RankedExcerpt,
    RuntimeConfig,
    create_runtime,
    get_gateway_logger,
    runtime_config_from_environment,
)
from ai_interviewer.models import (
    AnswerAnchor,
    BuildStatus,
    CodeAnchor,
    CommitAnchor,
    Evaluation,
    EvidenceItem,
    ExpectedFact,
    FactResult,
    FeedbackContent,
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
    build_bounded_followup_context,
    build_question_pool,
    decide_next_adaptive_action,
    record_asked_in_memory,
    recover_memory_after_failed_evaluation,
    render_suggestion_payload,
    select_next_question,
    update_memory_after_turn,
)
from ai_interviewer.planner.selector import _select_qt9_probe
from ai_interviewer.registry import HeuristicRegistry
from ai_interviewer.repo_intel.build_inspector import (
    BuildInspectionResult,
    inspect_build_results,
    unknown_build_facts,
)
from ai_interviewer.repo_intel.profiler import ProjectProfile, profile_repository
from ai_interviewer.report_rank.brief_renderer import BriefRenderResult, render_brief
from ai_interviewer.report_rank.notes_renderer import render_notes
from ai_interviewer.report_rank.report_renderer import render_report
from ai_interviewer.state_evidence import (
    EvidenceLedger,
    InterviewState,
    InterviewStateMachine,
    ValidationContext,
)
from ai_interviewer.state_evidence.validators import normalize, validate_anchor
from ai_interviewer.utils.hashing import content_hash_id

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


def _build_turn_evidence(
    *,
    record: AskedTurnRecord,
    candidate_answer: str,
    fact_results: Sequence[FactResult],
    fallback_used: bool,
    evaluation_provenance: str = "unverified",
    validation_context: ValidationContext,
) -> list[EvidenceItem]:
    """Build answer evidence only from exact answer text and validated fact anchors."""
    if (
        evaluation_provenance != "runtime_declared"
        or fallback_used
        or not candidate_answer.strip()
        or not normalize(candidate_answer)
    ):
        return []
    evidence_quote = answer_evidence_quote(candidate_answer)
    if evidence_quote is None:
        return []
    area = record.mapped_area or record.mt06_area
    level = record.mapped_level or record.mt06_level
    if area is None or level is None:
        return []
    facts_by_id = {fact.fact_id: fact for fact in record.expected_facts}
    # This renderer creates supportive answer evidence only. A checklist anchor
    # cannot by itself establish a contradiction with the answer.
    eligible = [item for item in fact_results if item.status == "covered"]
    built: list[EvidenceItem] = []
    for result in eligible:
        fact = facts_by_id.get(result.fact_id)
        if fact is None:
            continue
        if (
            fact.grounding is None
            or not fact.grounding.structural_valid
            or not fact.grounding.assessable
            or not fact.grounding.full_coverage_allowed
        ):
            continue
        repo_anchors = [
            anchor
            for anchor in fact.anchors
            if isinstance(anchor, (CodeAnchor, CommitAnchor))
            and validate_anchor(anchor, validation_context).valid
        ]
        if not repo_anchors:
            continue
        polarity = "supports"
        anchors = [AnswerAnchor(turn=record.turn_index, quote=evidence_quote), *repo_anchors]
        evidence_id = "ev_" + content_hash_id(
            {
                "turn": record.turn_index,
                "fact_id": result.fact_id,
                "polarity": polarity,
                "quote": normalize(evidence_quote),
                "anchors": [anchor.model_dump(mode="json") for anchor in repo_anchors],
            }
        )
        built.append(
            EvidenceItem(
                evidence_id=evidence_id,
                source_type="answer",
                polarity=polarity,
                strength="moderate",
                strength_rule_id="D08-T4.4-ANSWER-CODE-SUPPORT",
                target=("turn", f"t{record.turn_index}:{result.fact_id}"),
                area=area,
                level=level,
                anchors=anchors,
                produced_by="T-4.4/evaluator.grader",
                turn_index=record.turn_index,
                grounding=fact.grounding,
            )
        )
    return built


class AuthentIQCopilot:
    """Seven-method AuthentIQ system compatible with ``starter-kit/harness``."""

    def __init__(
        self,
        *,
        soft_deadline_seconds: float = DEFAULT_SOFT_PREPARATION_DEADLINE_SECONDS,
        clock: Callable[[], float] | None = None,
        runtime: LLMRuntime | None = None,
        runtime_config: RuntimeConfig | None = None,
        heuristic_registry: HeuristicRegistry | None = None,
    ) -> None:
        if runtime is not None and runtime_config is not None:
            raise ValueError("Pass either runtime or runtime_config, not both")
        self._adapter = AuthentIQAdapter()
        self._soft_deadline_seconds = float(soft_deadline_seconds)
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock
        self._runtime: LLMRuntime | None = runtime
        self._runtime_config = runtime_config
        self._runtime_identity: str | None = None
        self._mock_derived_evaluation_seen = False
        self._unverified_evaluation_seen = False
        self._heuristic_registry: HeuristicRegistry | None = heuristic_registry
        self._preparation: PreparationSessionState | None = None
        self._selector_state: AdaptiveSelectorState | None = None
        self._outstanding_suggestion: SelectedSuggestion | None = None
        self._outstanding_payload: dict[str, Any] | None = None
        self._cached_followup_suggestion: SelectedSuggestion | None = None
        self._last_turn_outcome: TurnEvaluationContext | None = None
        self._asked_history: list[AskedTurnRecord] = []
        self._current_asked_record: AskedTurnRecord | None = None
        self._last_assertion_verifications: tuple[Any, ...] = ()
        self._judgment_engine = JudgmentEngine()
        self._judgment_state: JudgmentSessionState | None = None
        self._turn_evaluation_history: list[TurnEvaluationRecord] = []
        self._adhoc_checklist_cache: dict[
            tuple[str, str, tuple[str, ...]],
            tuple[list[ExpectedFact], ChecklistMode, str | None],
        ] = {}

    @property
    def turn_evaluation_history(self) -> tuple[TurnEvaluationRecord, ...]:
        """Return in-memory session per-turn evaluation records in chronological order."""
        return tuple(self._turn_evaluation_history)

    @property
    def runtime_identity(self) -> str | None:
        """Return the selected backend for the current or last finalized interview."""
        return self._runtime_identity

    @property
    def task_diagnostics(self) -> tuple[Any, ...]:
        """Return privacy-safe gateway diagnostics for the active session."""
        gateway = self._adapter._gateway  # noqa: SLF001
        return () if gateway is None else gateway.task_diagnostics

    @property
    def judgment_state(self) -> JudgmentSessionState | None:
        """Return Stage 1–2 internal ``JudgmentSessionState`` initialized in ``start()``."""
        return self._judgment_state

    def judgment_snapshot(self) -> JudgmentSnapshot | None:
        """Return read-only Stage 2 ``JudgmentSnapshot`` without altering external ``notes()``."""
        if self._judgment_state is None:
            return None
        return self._judgment_engine.snapshot(self._judgment_state)

    def finalize_judgment(self) -> JudgmentResult | None:
        """Return conservative Stage 2 ``JudgmentResult`` without altering external ``report()``."""
        if self._judgment_state is None:
            return None
        return self._judgment_engine.finalize_judgment(
            self._judgment_state,
            registry=self._heuristic_registry,
        )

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
        self._adapter._gateway = None  # noqa: SLF001
        self._runtime_identity = None
        self._mock_derived_evaluation_seen = False
        self._unverified_evaluation_seen = False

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
        effective_config = (
            self._runtime_config
            if self._runtime_config is not None
            else runtime_config_from_environment()
        )
        runtime_instance = (
            self._runtime
            if self._runtime is not None
            else create_runtime(effective_config)
        )
        gateway = LLMGateway(
            runtime=runtime_instance,
            owns_runtime=(self._runtime is None),
        )

        # Fail at startup for an explicitly selected real runtime instead of
        # allowing the gateway's task-level deterministic fallback to hide an
        # unavailable model/package. The gateway initializes this instance only
        # once and reuses it for all methods in this interview.
        try:
            gateway.initialize()
        except Exception:
            gateway.close()
            self._runtime_identity = None
            raise
        self._runtime_identity = gateway.runtime_identity
        get_gateway_logger().info("Interview runtime selected: %s", self._runtime_identity)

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
        self._cached_followup_suggestion = None
        self._last_turn_outcome = None
        self._asked_history = []
        self._current_asked_record = None
        self._last_assertion_verifications = ()
        self._judgment_state = None
        self._turn_evaluation_history = []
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
            brief_name_by_repo = {
                bp["repo"]: bp["name"]
                for bp in brief_projects
                if isinstance(bp.get("repo"), str) and isinstance(bp.get("name"), str)
            }
            matched_list = matched.projects if matched is not None else ()
            project_names_by_id: dict[str, str] = {}
            for rec in matched_list:
                repo_key = rec.project.repo_name
                if repo_key is not None and repo_key in brief_name_by_repo:
                    project_names_by_id[rec.project.project_id] = brief_name_by_repo[repo_key]
                else:
                    project_names_by_id[rec.project.project_id] = rec.project.name
            self._selector_state = AdaptiveSelectorState.from_question_pool(
                question_pool,
                project_names_by_id=project_names_by_id,
            )
        try:
            self._judgment_state = self._judgment_engine.initialize_session(
                matched_records=matched.projects if matched is not None else (),
                verification=verification,
                extraction=extraction,
                ranking=ranking,
                profiles=profiles_by_repo,
                ledger=ledger,
                validation_context=validation_context,
                question_pool=question_pool,
                zero_repo_fallback_used=bool(
                    question_pool.zero_repo_fallback_used if question_pool is not None else False
                ),
            )
        except Exception as exc:  # noqa: BLE001 - keep start() contract resilient
            traceback.print_exc(file=sys.stderr)
            warnings.append(f"judgment_init_failed:{type(exc).__name__}")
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
            cached = self._cached_followup_suggestion
            self._cached_followup_suggestion = None
            if (
                cached is not None
                and cached.question is not None
                and sm.turn < 10
                and cached.question.pq_id not in sel_state.used_pq_ids
            ):
                selected = cached
            else:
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
            if self._selector_state is not None:
                asked_pq_id = (
                    outcome.record.matched_pq_id
                    or f"adhoc_t{outcome.record.turn_index}_{content_hash_id({'q': outcome.record.asked_text})}"
                )
                parent_pq_id = (
                    self._outstanding_suggestion.question.followup_of
                    if (
                        (
                            outcome.record.source == "suggested_verbatim"
                            or (
                                outcome.record.source == "suggested_modified"
                                and not outcome.record.topic_changed
                            )
                        )
                        and self._outstanding_suggestion is not None
                        and self._outstanding_suggestion.question is not None
                    )
                    else None
                )
                record_asked_in_memory(
                    self._selector_state,
                    pq_id=asked_pq_id,
                    asked_question=outcome.record.asked_text,
                    parent_pq_id=parent_pq_id,
                    area=outcome.record.mapped_area,
                    level=outcome.record.mapped_level,
                    project_id=outcome.record.mapped_project_id,
                    expected_fact_ids=[f.fact_id for f in outcome.record.expected_facts],
                )
            if self._judgment_state is not None:
                self._judgment_engine.bind_asked_turn(self._judgment_state, outcome.record)
        except Exception:  # noqa: BLE001 - preserve asked() '{}' protocol guarantee
            traceback.print_exc(file=sys.stderr)
            if self._selector_state is not None:
                self._selector_state.outstanding_pq_id = None
            self._current_asked_record = None

        self._outstanding_suggestion = None
        self._outstanding_payload = None
        self._cached_followup_suggestion = None
        self._last_turn_outcome = None
        return result

    def record(self, candidate_answer: str) -> dict[str, Any]:
        """Grade the active asked turn, validate its evidence, and return official Feedback."""
        turn_deadline = self._clock() + 18.0
        self._cached_followup_suggestion = None
        try:
            self.ensure_current_checklist()
        except Exception:  # noqa: BLE001 - conservative boundary guard before adapter record
            traceback.print_exc(file=sys.stderr)

        rec = self._current_asked_record
        state_machine = self._adapter._state_machine  # noqa: SLF001
        validation_context = self._adapter._validation_context  # noqa: SLF001
        gateway = self._adapter._gateway  # noqa: SLF001
        if (
            rec is None
            or state_machine is None
            or validation_context is None
            or gateway is None
            or rec.turn_index != state_machine.turn
            or rec.asked_text != self._adapter._current_question  # noqa: SLF001
        ):
            record_matches = (
                rec is not None
                and state_machine is not None
                and rec.turn_index == state_machine.turn
                and rec.asked_text == self._adapter._current_question  # noqa: SLF001
            )
            if not record_matches:
                fallback_feedback = {
                    "assessment": (
                        "I could not assess this answer because the asked-question record was unavailable."
                        if candidate_answer.strip()
                        else "No answer was provided, so this turn does not demonstrate the requested knowledge."
                    ),
                    "follow_up": "Could you restate the technical question and explain the relevant implementation?",
                }
            else:
                fallback_feedback = render_feedback(
                    candidate_answer=candidate_answer,
                    fact_results=[],
                    specificity="no_answer" if not candidate_answer.strip() else "generic",
                    checklist_available=bool(rec.expected_facts),
                    evaluation_available=False,
                )
            feedback = self._adapter.record(
                candidate_answer=candidate_answer,
                feedback_payload=fallback_feedback,
            )
            fallback_asked = rec if rec is not None else self._build_fallback_asked_record(state_machine)
            if fallback_asked is not None:
                self._persist_turn_evaluation(
                    asked_record=fallback_asked,
                    candidate_answer=candidate_answer,
                    evaluation=None,
                    assertion_verifications=(),
                    evidence_items=(),
                    fallback_used=True,
                    fallback_reason=(
                        "asked_record_unavailable"
                        if not record_matches
                        else (fallback_asked.checklist_reason or "session_state_unavailable")
                    ),
                )
            self._current_asked_record = None
            return feedback

        if gateway.runtime_identity == "mock":
            # Mock responses are useful for wiring and demonstrations, but they do
            # not evaluate technical correctness and must never enter judgment as
            # covered answer evidence.
            mock_feedback = {
                "assessment": (
                    "Simulation only: the mock runtime did not assess technical correctness. "
                    "This answer cannot support a candidate skill or job-fit assessment."
                ),
                "follow_up": None,
            }
            feedback = self._adapter.record(
                candidate_answer=candidate_answer,
                feedback_payload=mock_feedback,
            )
            self._persist_turn_evaluation(
                asked_record=rec,
                candidate_answer=candidate_answer,
                evaluation=None,
                assertion_verifications=(),
                evidence_items=(),
                fallback_used=True,
                fallback_reason="mock_runtime",
            )
            self._recover_adaptive_memory(rec)
            self._current_asked_record = None
            return feedback

        feedback: dict[str, Any] | None = None
        persisted_turn = False
        try:
            turn_summary = ""
            if self._selector_state is not None:
                cur_pq_id = (
                    rec.matched_pq_id
                    or f"adhoc_t{rec.turn_index}_{content_hash_id({'q': rec.asked_text})}"
                )
                lineage_entry = self._selector_state.memory.lineage_by_pq_id.get(cur_pq_id)
                root_id = lineage_entry[1] if lineage_entry is not None else cur_pq_id
                turn_summary = build_bounded_followup_context(
                    self._selector_state.memory,
                    root_pq_id=root_id,
                    original_question=rec.asked_text,
                ).recent_turn_summary
            grading = grade_answer(
                rec,
                candidate_answer,
                gateway=gateway,
                turn_summary=turn_summary,
            )
            if (
                grading.evaluation_invoked
                and grading.evaluation_provenance != "runtime_declared"
            ):
                is_mock_derived = grading.evaluation_provenance == "mock_derived"
                self._mock_derived_evaluation_seen |= is_mock_derived
                self._unverified_evaluation_seen |= not is_mock_derived
                withheld_feedback = {
                    "assessment": (
                        "Simulation only: MT-08 output was mock-derived, so this answer was not assessed."
                        if is_mock_derived
                        else "Assessment withheld: MT-08 evaluation provenance was missing or unverified."
                    ),
                    "follow_up": None,
                }
                feedback = self._adapter.record(
                    candidate_answer=candidate_answer,
                    feedback_payload=withheld_feedback,
                )
                withheld_reason = (
                    grading.failure_reason
                    if grading.fallback_used and grading.failure_reason
                    else (
                        "mock_derived_evaluation"
                        if is_mock_derived
                        else "unverified_evaluation_provenance"
                    )
                )
                self._persist_turn_evaluation(
                    asked_record=rec,
                    candidate_answer=candidate_answer,
                    evaluation=None,
                    assertion_verifications=(),
                    evidence_items=(),
                    fallback_used=True,
                    evaluation_provenance=grading.evaluation_provenance,
                    fallback_reason=withheld_reason,
                )
                get_gateway_logger().info(
                    "Turn evidence diag turn=%d checklist_mode=%s checklist_available=%s checklist_reason=%s "
                    "provenance=%s fallback_used=True fallback_reason=%s evidence_built=0",
                    rec.turn_index,
                    rec.checklist_mode,
                    bool(rec.expected_facts) and not rec.insufficient_evidence,
                    rec.checklist_reason or "none",
                    grading.evaluation_provenance,
                    withheld_reason,
                )
                self._recover_adaptive_memory(rec)
                self._current_asked_record = None
                return feedback
            try:
                assertion_result = extract_assertions(candidate_answer, gateway=gateway)
            except Exception:  # noqa: BLE001 - MT-09 failure does not invalidate MT-08 grading
                traceback.print_exc(file=sys.stderr)
                assertion_result = AssertionExtractionResult((), True)
            profiles = self._preparation.profiles if self._preparation is not None else {}
            # Verification is deliberately observational. MT-09 assertions never
            # create EvidenceItems; only checklist facts with validated anchors do.
            try:
                verification_results = verify_assertions(
                    assertion_result,
                    profiles,
                    validation_context=validation_context,
                )
            except Exception:  # noqa: BLE001 - conservative assertion-only fallback
                traceback.print_exc(file=sys.stderr)
                verification_results = ()
            # Keep the computed deterministic classifications available locally for
            # diagnostics without promoting them into evidence or wire feedback.
            self._last_assertion_verifications = verification_results

            assessable_facts = [
                fact
                for fact in rec.expected_facts
                if fact.grounding is not None
                and fact.grounding.structural_valid
                and fact.grounding.assessable
            ]
            checklist_available = bool(assessable_facts) and not rec.insufficient_evidence
            fact_results = list(grading.output.fact_results)
            fact_results = [
                FactResult(
                    fact_id=result.fact_id,
                    status=(
                        # A valid anchor proves that a source exists, not that
                        # its contents conflict with the answer. The current
                        # MT-08 contract has no quote or conflict rationale, so
                        # its contradiction label cannot support code evidence.
                        "partial" if result.status == "contradicted"
                        else result.status
                    ),
                )
                for result in fact_results
            ]
            evidence_items = _build_turn_evidence(
                record=rec,
                candidate_answer=candidate_answer,
                fact_results=fact_results,
                fallback_used=grading.fallback_used,
                evaluation_provenance=grading.evaluation_provenance,
                validation_context=validation_context,
            )
            # MT-09's narrow deterministic checks remain diagnostic; they do
            # not identify which expected fact an assertion conflicts with.
            # Therefore this T-4.4 path does not promote MT-08 output to a
            # code-backed contradiction.
            contradiction_supported = False

            specificity = grading.output.specificity
            if grading.fallback_used:
                specificity = "no_answer" if not candidate_answer.strip() else "vague"
            elif contradiction_supported:
                specificity = "specific_incorrect"
            elif specificity == "specific_incorrect":
                # An MT-08 incorrect label without a validated contradictory
                # repository anchor is not a code contradiction.
                specificity = "vague"
            elif checklist_available:
                required_ids = {fact.fact_id for fact in rec.expected_facts if fact.required}
                by_id = {result.fact_id: result.status for result in fact_results}
                if (
                    not required_ids
                    or not all(by_id.get(fact_id) == "covered" for fact_id in required_ids)
                    or (rec.grounding_mode == "repo_grounded" and not evidence_items)
                ):
                    if specificity == "specific_correct":
                        specificity = "vague"

            manipulation_flags = sorted(
                set(grading.output.manipulation_flags)
                | set(detect_answer_manipulation(candidate_answer))
            )
            evaluation = Evaluation(
                fact_results=fact_results,
                specificity=specificity,
                demonstrated=[item.fact_id for item in fact_results if item.status == "covered"],
                assertions=list(assertion_result.assertions),
                manipulation_flags=manipulation_flags,
                fallback_used=grading.fallback_used or assertion_result.fallback_used,
                feedback=FeedbackContent(
                    assessment="Answer evaluated against the asked question and its validated checklist.",
                    follow_up=None,
                ),
            )
            deterministic_contradiction = any(
                item.status == "contradicted" and bool(item.anchors)
                for item in verification_results
            )
            repo_names = tuple(
                sorted(
                    {
                        *(self._preparation.profiles.keys() if self._preparation is not None else ()),
                        *(
                            [m.project.repo_name for m in self._preparation.matched.projects if m.project.repo_name]
                            if self._preparation is not None and self._preparation.matched is not None
                            else []
                        ),
                    }
                )
            )
            feedback_payload = render_feedback(
                candidate_answer=candidate_answer,
                fact_results=fact_results,
                specificity=specificity,
                checklist_available=checklist_available,
                evaluation_available=not grading.fallback_used,
                contradiction_supported_by_repository=contradiction_supported,
                deterministic_contradiction_detected=deterministic_contradiction,
                expected_facts=rec.expected_facts,
                mapped_area=rec.mapped_area,
                mapped_level=rec.mapped_level,
                repo_names=repo_names,
            )
            ledger_before = len(self._adapter._ledger._items) if self._adapter._ledger is not None else 0  # noqa: SLF001
            feedback = self._adapter.record(
                candidate_answer=candidate_answer,
                feedback_payload=feedback_payload,
                evidence_items=evidence_items,
            )
            ledger_after = len(self._adapter._ledger._items) if self._adapter._ledger is not None else 0  # noqa: SLF001
            judgment_links_created = self._persist_turn_evaluation(
                asked_record=rec,
                candidate_answer=candidate_answer,
                evaluation=evaluation,
                assertion_verifications=verification_results,
                evidence_items=evidence_items,
                fallback_used=grading.fallback_used,
                evaluation_provenance=grading.evaluation_provenance,
                fallback_reason=grading.failure_reason,
            )
            persisted_turn = True
            full_cov_count = sum(
                1
                for f in rec.expected_facts
                if f.grounding is not None
                and f.grounding.structural_valid
                and f.grounding.assessable
                and f.grounding.full_coverage_allowed
            )
            valid_repo_anchors = sum(
                1
                for f in rec.expected_facts
                for a in f.anchors
                if isinstance(a, (CodeAnchor, CommitAnchor))
                and validate_anchor(a, validation_context).valid
            )
            expected_fact_ids = {f.fact_id for f in rec.expected_facts}
            actual_fact_ids = {r.fact_id for r in fact_results}
            fact_id_match = bool(expected_fact_ids) and actual_fact_ids == expected_fact_ids
            u_lvl = (
                self._judgment_state.understanding_assessments[rec.mapped_project_id].demonstrated_level
                if self._judgment_state is not None
                and rec.mapped_project_id in self._judgment_state.understanding_assessments
                else None
            )
            dr_lvl = (
                self._judgment_state.design_reasoning_assessments[rec.mapped_project_id].demonstrated_level
                if self._judgment_state is not None
                and rec.mapped_project_id in self._judgment_state.design_reasoning_assessments
                else None
            )
            unassigned_turns = (
                list(self._judgment_state.unassigned_turn_evaluations)
                if self._judgment_state is not None
                else []
            )
            get_gateway_logger().info(
                "Turn evidence diag turn=%d checklist_mode=%s checklist_available=%s checklist_reason=%s "
                "mapped_area=%s mapped_level=%s disagreement=%s "
                "expected_facts=%d assessable=%d full_coverage=%d grounding_statuses=%s "
                "grounding_reasons=%s mt08_incomplete=%s mt08_statuses=%s fact_id_match=%s "
                "mt08_missing=%s mt08_dup=%s mt08_unk=%s mt08_alt=%s "
                "provenance=%s fallback_used=%s fallback_reason=%s has_answer_quote=%s has_area=%s has_level=%s "
                "valid_repo_anchors=%d evidence_built=%d ledger_before=%d ledger_after=%d "
                "judgment_links=%d u_level=%s dr_level=%s unassigned=%s",
                rec.turn_index,
                rec.checklist_mode,
                checklist_available,
                rec.checklist_reason or "none",
                rec.mapped_area,
                rec.mapped_level,
                rec.disagreement_detected,
                len(rec.expected_facts),
                len(assessable_facts),
                full_cov_count,
                [f.grounding.semantic_status if f.grounding is not None else "none" for f in rec.expected_facts],
                [
                    (f.grounding.failure_reason or "none") if f.grounding is not None else "no_grounding"
                    for f in rec.expected_facts
                ],
                bool(expected_fact_ids) and not fact_id_match,
                [r.status for r in fact_results],
                fact_id_match,
                list(grading.fact_id_diagnostics.missing_fact_ids),
                list(grading.fact_id_diagnostics.duplicate_fact_ids),
                list(grading.fact_id_diagnostics.unknown_fact_ids),
                list(grading.fact_id_diagnostics.altered_fact_ids),
                grading.evaluation_provenance,
                grading.fallback_used,
                grading.failure_reason or "none",
                answer_evidence_quote(candidate_answer) is not None,
                (rec.mapped_area or rec.mt06_area) is not None,
                (rec.mapped_level or rec.mt06_level) is not None,
                valid_repo_anchors,
                len(evidence_items),
                ledger_before,
                ledger_after,
                judgment_links_created,
                u_lvl,
                dr_lvl,
                unassigned_turns,
            )

            # Only update adaptive coverage after grading and evidence validation.
            eligible_suggested = (
                rec.source in ("suggested_verbatim", "suggested_modified")
                and rec.matched_pq_id is not None
            )
            eligible_interviewer_own = (
                rec.source == "interviewer_own"
                and rec.grounding_mode == "repo_grounded"
                and rec.checklist_mode == "adhoc_mt07"
                and not rec.disagreement_detected
                and rec.mapped_area != "ownership"
            )
            if (
                checklist_available
                and not grading.fallback_used
                and not rec.p21_off_topic
                and (eligible_suggested or eligible_interviewer_own)
                and rec.classification_scope == "technical_mapped"
                and rec.mapped_project_id is not None
                and rec.mapped_area is not None
                and rec.mapped_level is not None
            ):
                self.apply_turn_evaluation(
                    TurnEvaluationContext(
                        turn_index=rec.turn_index,
                        matched_pq_id=None if rec.source == "interviewer_own" else rec.matched_pq_id,
                        project_id=rec.mapped_project_id,
                        area=rec.mapped_area,
                        level=rec.mapped_level,
                        evaluation=evaluation,
                    )
                )
            # Phase B: Atomic InterviewMemory update & optional QT-9/MT-10 follow-up (never alters Phase A)
            if self._selector_state is not None:
                if (
                    not grading.fallback_used
                    and grading.evaluation_provenance == "runtime_declared"
                    and rec.classification_scope == "technical_mapped"
                ):
                    try:
                        self._run_adaptive_phase_b(
                            rec=rec,
                            candidate_answer=candidate_answer,
                            evaluation=evaluation,
                            checklist_available=checklist_available,
                            grading_fallback=grading.fallback_used,
                            evaluation_provenance=grading.evaluation_provenance,
                            gateway=gateway,
                            validation_context=validation_context,
                            turn_deadline=turn_deadline,
                        )
                    except Exception:  # noqa: BLE001 - Phase B failure never corrupts Phase A or record()
                        traceback.print_exc(file=sys.stderr)
                else:
                    self._recover_adaptive_memory(rec)
        except Exception:  # noqa: BLE001 - preserve record protocol and state on evaluator failure
            traceback.print_exc(file=sys.stderr)
            if feedback is None:
                feedback = self._adapter.record(
                    candidate_answer=candidate_answer,
                    feedback_payload={
                        "assessment": "I could not assess this answer reliably for the asked question.",
                        "follow_up": "Could you briefly explain the relevant implementation detail?",
                    },
                )
            if not persisted_turn:
                self._persist_turn_evaluation(
                    asked_record=rec,
                    candidate_answer=candidate_answer,
                    evaluation=None,
                    assertion_verifications=(),
                    evidence_items=(),
                    fallback_used=True,
                    fallback_reason="record_exception",
                )
        self._current_asked_record = None
        assert feedback is not None
        return feedback

    def _run_adaptive_phase_b(
        self,
        *,
        rec: AskedTurnRecord,
        candidate_answer: str,
        evaluation: Evaluation,
        checklist_available: bool,
        grading_fallback: bool,
        evaluation_provenance: str,
        gateway: LLMGateway,
        validation_context: ValidationContext,
        turn_deadline: float,
    ) -> None:
        """Atomically update InterviewMemory and optionally cache an MT-10 follow-up."""
        sel_state = self._selector_state
        if sel_state is None:
            return
        cur_pq_id = (
            rec.matched_pq_id
            or f"adhoc_t{rec.turn_index}_{content_hash_id({'q': rec.asked_text})}"
        )
        lineage_entry = sel_state.memory.lineage_by_pq_id.get(cur_pq_id)
        parent_pq_id = lineage_entry[0] if lineage_entry is not None else None
        root_pq_id = lineage_entry[1] if lineage_entry is not None else cur_pq_id

        decision = decide_next_adaptive_action(
            state=sel_state,
            turn=rec.turn_index,
            evaluation=evaluation,
            expected_facts=rec.expected_facts,
            project_id=rec.mapped_project_id,
            area=rec.mapped_area,
            level=rec.mapped_level,
            checklist_available=checklist_available,
            fallback_used=grading_fallback,
            evaluation_provenance=evaluation_provenance,
        )
        committed = update_memory_after_turn(
            sel_state,
            turn_index=rec.turn_index,
            pq_id=cur_pq_id,
            asked_question=rec.asked_text,
            candidate_answer=candidate_answer,
            evaluation=evaluation,
            expected_facts=rec.expected_facts,
            decision=decision,
            project_id=rec.mapped_project_id,
            area=rec.mapped_area,
            level=rec.mapped_level,
            parent_pq_id=parent_pq_id,
        )
        if not committed or decision.action != "TARGETED_FOLLOWUP":
            return

        pool = self._preparation.question_pool if self._preparation is not None else None
        if pool is None or rec.mapped_area is None or rec.mapped_level is None:
            return

        # Prefer zero-LLM grounded QT-9 probe when available and cache it so suggest() cannot drop it
        qt9_outcome = self._last_turn_outcome
        if qt9_outcome is None and rec.mapped_area is not None and rec.mapped_level is not None:
            qt9_outcome = TurnEvaluationContext(
                turn_index=rec.turn_index,
                matched_pq_id=cur_pq_id,
                project_id=rec.mapped_project_id,
                area=rec.mapped_area,
                level=rec.mapped_level,
                evaluation=evaluation,
            )
        if qt9_outcome is not None:
            qt9_probe = _select_qt9_probe(
                qt9_outcome,
                pool=pool,
                state=sel_state,
                validation_context=validation_context,
            )
            if qt9_probe is not None:
                self._cached_followup_suggestion = SelectedSuggestion(
                    question=qt9_probe,
                    reason=qt9_probe.reason,
                    directive="qt9_probe",
                    template_id="QT-9",
                    is_repo_grounded=True,
                    grounding_mode="repo_grounded",
                )
                return

        remaining = turn_deadline - self._clock()
        if remaining < 4.0:
            return

        root_facts = list(rec.expected_facts)
        root_question_text = rec.asked_text
        for pq in (*pool.questions, *pool.all_candidates):
            if pq.pq_id == root_pq_id:
                root_facts = list(pq.expected_facts) or root_facts
                root_question_text = pq.text
                break

        ctx = build_bounded_followup_context(
            sel_state.memory,
            root_pq_id=root_pq_id,
            original_question=root_question_text,
        )
        unresolved_ids = list(ctx.unresolved_fact_ids) or list(decision.unresolved_required_fact_ids)
        if not unresolved_ids:
            return

        excerpts: list[RankedExcerpt] = []
        seen_paths: set[str] = set()
        for fact in root_facts:
            if fact.fact_id not in unresolved_ids:
                continue
            for anc in fact.anchors:
                if isinstance(anc, CodeAnchor) and anc.path not in seen_paths and len(excerpts) < 2:
                    snippet, _is_trunc, err = validation_context.read_anchor_content(
                        anc, max_bytes=1200
                    )
                    if snippet and err is None:
                        seen_paths.add(anc.path)
                        excerpts.append(
                            RankedExcerpt(
                                excerpt_id=f"ex_{len(excerpts) + 1}",
                                source_type="code",
                                content=snippet[:400],
                            )
                        )

        mt10_input = MT10Input(
            original_question=ctx.original_question,
            candidate_answer=candidate_answer[:600],
            area=rec.mapped_area,
            level=rec.mapped_level,
            checklist=[
                ChecklistItem(fact_id=f.fact_id, text=f.text)
                for f in root_facts
                if f.fact_id in unresolved_ids
            ],
            unresolved_fact_ids=unresolved_ids,
            covered_fact_ids=list(ctx.covered_fact_ids),
            recent_turn_summary=ctx.recent_turn_summary,
            excerpts=excerpts,
        )
        resp = gateway.invoke(
            "MT-10",
            mt10_input,
            timeout_seconds=min(3.5, max(0.5, remaining - 0.5)),
        )
        if resp.fallback_used or not isinstance(resp.output, MT10Output):
            return

        val = validate_mt10_output(
            resp.output,
            parent_pq_id=cur_pq_id,
            parent_question_text=rec.asked_text,
            parent_expected_facts=root_facts,
            unresolved_fact_ids=unresolved_ids,
            asked_questions=sel_state.memory.asked_questions,
            candidate_answer=candidate_answer,
            project_id=rec.mapped_project_id,
            area=rec.mapped_area,
            level=rec.mapped_level,
            parent_targets=rec.matched_targets,
        )
        if val.valid and val.question is not None:
            self._cached_followup_suggestion = SelectedSuggestion(
                question=val.question,
                reason=val.question.reason,
                directive="qt9_probe",
                template_id=None,
                is_repo_grounded=bool(val.question.anchors),
                grounding_mode="repo_grounded" if val.question.anchors else "resume_only_fallback",
            )

    def _recover_adaptive_memory(self, rec: AskedTurnRecord) -> None:
        """Idempotently record failed/fallback turn metadata without altering scores or facts."""
        if self._selector_state is None:
            return
        try:
            cur_pq_id = (
                rec.matched_pq_id
                or f"adhoc_t{rec.turn_index}_{content_hash_id({'q': rec.asked_text})}"
            )
            lineage_entry = self._selector_state.memory.lineage_by_pq_id.get(cur_pq_id)
            parent_pq_id = lineage_entry[0] if lineage_entry is not None else None
            recover_memory_after_failed_evaluation(
                self._selector_state,
                turn_index=rec.turn_index,
                pq_id=cur_pq_id,
                asked_question=rec.asked_text,
                project_id=rec.mapped_project_id,
                area=rec.mapped_area,
                level=rec.mapped_level,
                parent_pq_id=parent_pq_id,
            )
        except Exception:  # noqa: BLE001 - recovery never breaks record()
            traceback.print_exc(file=sys.stderr)

    def _build_fallback_asked_record(self, state_machine: InterviewStateMachine | None) -> AskedTurnRecord | None:
        """Build a conservative placeholder AskedTurnRecord when adapter recorded a turn without one."""
        if state_machine is None or state_machine.turn < 1:
            return None
        turns = getattr(self._adapter, "_turns", ())  # noqa: SLF001
        raw_question = turns[-1][1] if turns else ""
        asked_text = " ".join(str(raw_question).split()).strip() or f"Turn {state_machine.turn} question"
        return AskedTurnRecord(
            turn_index=min(10, max(1, int(state_machine.turn))),
            asked_text=asked_text,
            source="interviewer_own",
            matched_pq_id=None,
            suggested_text=None,
            similarity=0.0,
            h02_calibrated=False,
            h02_threshold_used=None,
            topic_changed=True,
            classification_scope="unclassified",
            mapped_project_id=None,
            mapped_area=None,
            mapped_level=None,
            grounding_mode="ungrounded",
            neutral_handling=True,
            coverage_updated=False,
            checklist_mode="insufficient_evidence",
            expected_facts=[],
            insufficient_evidence=True,
            checklist_reason="asked_record_unavailable",
        )

    def _persist_turn_evaluation(
        self,
        *,
        asked_record: AskedTurnRecord,
        candidate_answer: str,
        evaluation: Evaluation | None,
        assertion_verifications: Sequence[Any],
        evidence_items: Sequence[EvidenceItem],
        fallback_used: bool,
        evaluation_provenance: str = "unverified",
        fallback_reason: str | None = None,
    ) -> int:
        """Retain in-memory session ``TurnEvaluationRecord`` history & update judgment state."""
        try:
            non_evidentiary = bool(
                asked_record.p21_off_topic
                or asked_record.classification_scope != "technical_mapped"
            )
            non_ev_reason = (
                "p21_personal_or_off_topic"
                if asked_record.p21_off_topic
                else (
                    "unclassified_question"
                    if asked_record.classification_scope != "technical_mapped"
                    else None
                )
            )
            verification_records = [
                AssertionVerificationRecord(
                    assertion=item.assertion,
                    status=item.status,
                    anchors=list(item.anchors),
                )
                for item in assertion_verifications
            ]
            matched_template_id: str | None = None
            matched_question_type: str | None = None
            matched_targets: list[str] = list(asked_record.matched_targets)
            pool = self._preparation.question_pool if self._preparation is not None else None
            if pool is not None and asked_record.matched_pq_id:
                pq_id = asked_record.matched_pq_id
                for pq in (*pool.questions, *pool.all_candidates, *pool.standby_probes):
                    if pq.pq_id == pq_id:
                        if not matched_targets:
                            matched_targets = list(pq.targets)
                        if not asked_record.topic_changed:
                            matched_template_id = pool.template_ids_by_pq_id.get(pq_id)
                            matched_question_type = pq.question_type
                        break

            answer_status = "answered" if candidate_answer.strip() else "empty"
            turn_rec = TurnEvaluationRecord(
                turn_index=asked_record.turn_index,
                asked_record=asked_record.model_copy(deep=True),
                candidate_answer=candidate_answer,
                answer_status=answer_status,
                evaluation=evaluation.model_copy(deep=True) if evaluation is not None else None,
                evaluation_provenance=evaluation_provenance,
                assertion_verifications=verification_records,
                evidence_ids=[item.evidence_id for item in evidence_items],
                fallback_used=bool(fallback_used),
                fallback_reason=fallback_reason,
                non_evidentiary=non_evidentiary,
                non_evidentiary_reason=non_ev_reason,
                matched_template_id=matched_template_id,
                matched_question_type=matched_question_type,
                matched_targets=matched_targets,
                semantic_criterion_tags=[],
            )
            existing_idx = next(
                (
                    idx
                    for idx, item in enumerate(self._turn_evaluation_history)
                    if item.turn_index == turn_rec.turn_index
                ),
                None,
            )
            if existing_idx is None:
                self._turn_evaluation_history.append(turn_rec)
            else:
                self._turn_evaluation_history[existing_idx] = turn_rec

            if self._judgment_state is not None and self._adapter._ledger is not None:  # noqa: SLF001
                links = self._judgment_engine.record_turn_evaluation(
                    self._judgment_state,
                    turn_rec,
                    ledger=self._adapter._ledger,  # noqa: SLF001
                    validation_context=self._adapter._validation_context,  # noqa: SLF001
                )
                return len(links)
        except Exception:  # noqa: BLE001 - judgment persistence never breaks record() wire output
            traceback.print_exc(file=sys.stderr)
        return 0

    def notes(self) -> dict[str, Any]:
        """Return live ``Notes`` (``verified``, ``contradicted``, ``unclear``)."""
        sm, ledger, val_ctx = self._adapter._require_session()  # noqa: SLF001
        sm.assert_notes_allowed()
        if self._judgment_state is None:
            return self._adapter.notes()
        try:
            snap = self._judgment_engine.snapshot(self._judgment_state)
            has_answered = bool(self._turn_evaluation_history) or bool(
                self._adapter._turns  # noqa: SLF001
            )
            rendered = render_notes(
                snapshot=snap,
                ledger=ledger,
                validation_context=val_ctx,
                has_answered_turn=has_answered,
            )
            return rendered.notes
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            return {"verified": [], "contradicted": [], "unclear": []}

    def report(self) -> dict[str, Any]:
        """Return the final validated ``Report`` dict."""
        sm, ledger, val_ctx = self._adapter._require_session()  # noqa: SLF001
        sm.on_report()
        turn_count = len(self._adapter._turns)  # noqa: SLF001
        try:
            if self._judgment_state is None:
                report_payload = self._adapter._build_conservative_report(  # noqa: SLF001
                    turn_count, include_heuristics=True
                )
            else:
                heuristics_override = (
                    self._heuristic_registry.export_for_report()
                    if self._heuristic_registry is not None
                    else _adapter_mod.export_for_report()
                )
                judgment_result = self._judgment_engine.finalize_judgment(
                    self._judgment_state,
                    registry=self._heuristic_registry,
                )
                brief_projects = (
                    self._preparation.brief_result.brief.get("projects", ())
                    if self._preparation is not None
                    else ()
                )
                has_answered = bool(self._turn_evaluation_history) or bool(
                    self._adapter._turns  # noqa: SLF001
                )
                rendered = render_report(
                    judgment=judgment_result,
                    ledger=ledger,
                    validation_context=val_ctx,
                    has_answered_turn=has_answered,
                    turn_count=turn_count,
                    brief_projects=brief_projects,
                    heuristics_override=heuristics_override,
                )
                report_payload = rendered.report
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            report_payload = self._adapter._build_conservative_report(  # noqa: SLF001
                turn_count, include_heuristics=False
            )
        finally:
            if self._adapter._gateway is not None:  # noqa: SLF001
                self._adapter._gateway.close()  # noqa: SLF001

        if self._runtime_identity == "mock" or self._mock_derived_evaluation_seen:
            report_payload = dict(report_payload)
            simulation_notice = (
                "SIMULATION ONLY — mock runtime; technical correctness was not evaluated, "
                "and this report is not a candidate assessment. "
                if self._runtime_identity == "mock"
                else "SIMULATION ONLY — mock-derived MT-08 output; technical correctness was "
                "not assessed and this report is not a candidate assessment. "
            )
            report_payload["summary"] = (
                simulation_notice + str(report_payload["summary"])
            )
        elif self._unverified_evaluation_seen:
            report_payload = dict(report_payload)
            report_payload["summary"] = (
                "EVALUATION WITHHELD -- runtime evaluation provenance was not verified; "
                "candidate answers were not assessed. "
                + str(report_payload["summary"])
            )
        return report_payload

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
