"""Thin harness adapter connecting AuthentIQ internal components to starter-kit."""

from __future__ import annotations

import sys
import traceback
from collections.abc import Mapping, Sequence
from typing import Any

from ai_interviewer.harness_adapter.mapper import (
    map_area_assessment_to_external,
    map_ranking_entry_to_external,
    parse_rank_params,
    parse_start_input,
    read_text_utf8_replace,
    sanitize_single_line,
    validate_brief_payload,
    validate_feedback_payload,
    validate_notes_payload,
    validate_ranking_payload,
    validate_report_payload,
    validate_suggestion_payload,
)
from ai_interviewer.llm_gateway import LLMGateway, MockLLMRuntime
from ai_interviewer.models import (
    AreaAssessment,
    InterviewInput,
    InterviewMode,
    RankingEntry,
    TierKeys,
)
from ai_interviewer.registry import export_for_report
from ai_interviewer.state_evidence import (
    EvidenceLedger,
    InterviewStateMachine,
    InvalidStateTransitionError,
    ValidationContext,
)
from ai_interviewer.utils.hashing import content_hash_id

_STUB_PLAN: tuple[tuple[str, str], ...] = (
    ("ownership", "Pending T-4.1 planner: probe repository authorship and process history."),
    ("understanding", "Pending T-4.1 planner: probe core project behavior and execution flow."),
    ("design_reasoning", "Pending T-4.1 planner: probe design trade-offs and adaptation."),
    ("job_fit", "Pending T-4.1 planner: probe concrete job-description requirements."),
)


class AuthentIQAdapter:
    """Thread-safe thin adapter coordinating state, ledger, registry, and gateway.

    All interview-scoped state is initialized inside ``start()`` (and never in
    ``__init__``) so ``ClassSystem``'s dedicated worker thread owns all handles.
    ``rank()`` is completely stateless and works on a fresh instance without ``start()``.
    """

    def __init__(self) -> None:
        self._state_machine: InterviewStateMachine | None = None
        self._ledger: EvidenceLedger | None = None
        self._validation_context: ValidationContext | None = None
        self._gateway: LLMGateway | None = None
        self._input: InterviewInput | None = None
        self._turns: list[tuple[int, str, str]] = []
        self._current_question: str | None = None

    def _require_session(self) -> tuple[InterviewStateMachine, EvidenceLedger, ValidationContext]:
        if (
            self._state_machine is None
            or self._ledger is None
            or self._validation_context is None
        ):
            raise InvalidStateTransitionError(
                "Interview session is not initialized; start() must be called first"
            )
        return self._state_machine, self._ledger, self._validation_context

    def _build_conservative_brief(self, interview_input: InterviewInput) -> dict[str, Any]:
        summary = (
            "AuthentIQ T-1.5 conservative adapter stub "
            f"(mode={interview_input.mode}): repository analysis and claim verification "
            "are not yet implemented; 0 project claims verified."
        )
        return validate_brief_payload(
            {
                "summary": summary,
                "projects": [],
                "plan": [{"area": area, "focus": focus} for area, focus in _STUB_PLAN],
            }
        )

    def _build_conservative_suggestion(self, reason: str) -> dict[str, Any]:
        return validate_suggestion_payload(
            {
                "question": None,
                "reason": sanitize_single_line(reason),
            }
        )

    def _build_conservative_feedback(self, turn: int, word_count: int) -> dict[str, Any]:
        return validate_feedback_payload(
            {
                "assessment": (
                    f"Turn {turn} recorded ({word_count} word(s)); answer evaluation "
                    "is not implemented in the T-1.5 adapter stub."
                ),
                "follow_up": None,
            }
        )

    def _build_conservative_notes(self) -> dict[str, Any]:
        return validate_notes_payload(
            {
                "verified": [],
                "contradicted": [],
                "unclear": [],
            }
        )

    def _build_conservative_report(self, turn_count: int, *, include_heuristics: bool) -> dict[str, Any]:
        unassessed_skill = map_area_assessment_to_external(
            AreaAssessment(area="ownership", internal_level=0)
        )
        understanding_skill = map_area_assessment_to_external(
            AreaAssessment(area="understanding", internal_level=0)
        )
        design_skill = map_area_assessment_to_external(
            AreaAssessment(area="design_reasoning", internal_level=0)
        )
        heuristics = export_for_report() if include_heuristics else []
        summary = (
            "AuthentIQ T-1.5 conservative adapter stub: no candidate or repository "
            "evaluation was performed, so verdict is Inconclusive and every skill "
            "and job_fit level is null (areas were uncovered/unassessed, not failed "
            f"below level 1). {turn_count} turn(s) recorded."
        )
        return validate_report_payload(
            {
                "verdict": "Inconclusive",
                "evidence": [],
                "summary": summary,
                "projects": [],
                "skills": {
                    "ownership": unassessed_skill,
                    "understanding": understanding_skill,
                    "design_reasoning": design_skill,
                },
                "job_fit": [],
                "heuristics": heuristics,
            }
        )

    # ------------------------------------------------------------------
    # Organiser seven-method interface
    # ------------------------------------------------------------------

    def start(
        self,
        resume: Mapping[str, Any],
        repos: Sequence[Mapping[str, Any]],
        job_description: Mapping[str, Any],
        build_results: Sequence[Mapping[str, Any]],
        mode: InterviewMode,
    ) -> dict[str, Any]:
        """Initialize a fresh interview session and return a validated ``Brief``."""
        if mode not in ("copilot", "ai_only"):
            raise ValueError(f"Unsupported interview mode: {mode!r}")

        parsed_input = parse_start_input(
            resume=resume,
            repos=repos,
            job_description=job_description,
            build_results=build_results,
            mode=mode,
        )

        if self._gateway is not None:
            self._gateway.close()

        state_machine = InterviewStateMachine()
        state_machine.reset()
        state_machine.on_start()

        build_texts: dict[str, list[str]] = {}
        for br in parsed_input.build_results:
            logs = [read_text_utf8_replace(br.build_log_path)]
            if br.run_output_path is not None:
                logs.append(read_text_utf8_replace(br.run_output_path))
            build_texts[br.repo] = logs

        self._state_machine = state_machine
        self._ledger = EvidenceLedger()
        self._validation_context = ValidationContext(
            repo_paths={repo.name: repo.path for repo in parsed_input.repos},
            resume_text=parsed_input.resume_text,
            jd_text=parsed_input.jd_text,
            build_texts=build_texts,
        )
        self._gateway = LLMGateway(runtime=MockLLMRuntime())
        self._input = parsed_input
        self._turns = []
        self._current_question = None

        return self._build_conservative_brief(parsed_input)

    def suggest(self) -> dict[str, Any]:
        """Advance state ``READY -> SUGGESTED`` and return a valid ``Suggestion``."""
        sm, _ledger, _ctx = self._require_session()
        sm.on_suggest()
        try:
            return self._build_conservative_suggestion(
                "AuthentIQ T-1.5 stub: adaptive question planning is not yet implemented."
            )
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            return {
                "question": None,
                "reason": "AuthentIQ T-1.5 fallback: no question available.",
            }

    def asked(self, question: str) -> dict[str, Any]:
        """Validate *question*, transition ``SUGGESTED -> AWAITING_ANSWER``, return ``{}``."""
        sm, _ledger, _ctx = self._require_session()
        if not isinstance(question, str) or not question.strip():
            raise ValueError("asked(question) requires non-whitespace text")
        if "\n" in question or "\r" in question:
            raise ValueError("asked(question) must be single-line without \\n or \\r")

        sm.on_asked()
        self._current_question = question
        return {}

    def record(self, candidate_answer: str) -> dict[str, Any]:
        """Record *candidate_answer*, transition ``AWAITING_ANSWER -> READY``, return ``Feedback``."""
        sm, _ledger, ctx = self._require_session()
        if not isinstance(candidate_answer, str):
            raise TypeError(
                f"candidate_answer must be a str, got {type(candidate_answer).__name__}"
            )

        sm.on_record()
        turn = sm.turn
        ctx.set_answer(turn, candidate_answer)
        question = self._current_question or ""
        self._turns.append((turn, question, candidate_answer))
        self._current_question = None

        try:
            word_count = len(candidate_answer.split())
            return self._build_conservative_feedback(turn, word_count)
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            return {
                "assessment": f"Turn {turn} recorded; evaluation fallback applied.",
                "follow_up": None,
            }

    def notes(self) -> dict[str, Any]:
        """Verify notes are allowed in current state and return conservative ``Notes``."""
        sm, _ledger, _ctx = self._require_session()
        sm.assert_notes_allowed()
        try:
            return self._build_conservative_notes()
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            return {"verified": [], "contradicted": [], "unclear": []}

    def report(self) -> dict[str, Any]:
        """Transition to ``FINISHED`` and return a conservative validated ``Report``."""
        sm, _ledger, _ctx = self._require_session()
        sm.on_report()
        try:
            return self._build_conservative_report(len(self._turns), include_heuristics=True)
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            return self._build_conservative_report(len(self._turns), include_heuristics=False)
        finally:
            if self._gateway is not None:
                self._gateway.close()

    def rank(
        self,
        job_description: Mapping[str, Any],
        reports: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Standalone deterministic stub ranking using only supplied arguments."""
        _jd_path, parsed_reports = parse_rank_params(job_description, reports)

        if not parsed_reports:
            return validate_ranking_payload({"ranking": []})

        try:
            keyed: list[tuple[str, str]] = []
            for candidate_id, report_obj in parsed_reports:
                report_hash = content_hash_id(report_obj)
                keyed.append((report_hash, candidate_id))
            keyed.sort(key=lambda item: (item[0], item[1]))

            entries: list[dict[str, Any]] = []
            for position, (report_hash, candidate_id) in enumerate(keyed, start=1):
                model_entry = RankingEntry(
                    position=position,
                    candidate_id=candidate_id,
                    tier_keys=TierKeys(
                        ownership_class="Inconclusive",
                        jobfit_lower=0.0,
                        jobfit_upper=0.0,
                        understanding=0,
                        design_reasoning=0,
                    ),
                    uncertainty_note="T-1.5 adapter stub: real evidence ranking not implemented yet.",
                    reason=(
                        "Stub ranking only (T-1.5 adapter): ordered deterministically "
                        f"by report digest ({report_hash}) and candidate id; no scores judged."
                    ),
                    report_hash=report_hash,
                )
                entries.append(map_ranking_entry_to_external(model_entry))
            return validate_ranking_payload({"ranking": entries})
        except Exception:  # noqa: BLE001 - conservative boundary fallback
            traceback.print_exc(file=sys.stderr)
            fallback_entries = [
                {
                    "candidate": candidate_id,
                    "reason": "Stub ranking fallback: deterministic input order preserved.",
                }
                for candidate_id, _ in sorted(parsed_reports, key=lambda pair: pair[0])
            ]
            return validate_ranking_payload({"ranking": fallback_entries})


__all__ = ["AuthentIQAdapter"]
