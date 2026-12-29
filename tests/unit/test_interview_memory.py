"""Unit tests for deterministic InterviewMemory, lineage, and atomic updates (Stage 2)."""

from __future__ import annotations

import pytest

from ai_interviewer.models import (
    Evaluation,
    ExpectedFact,
    FactResult,
    FeedbackContent,
)
from ai_interviewer.planner import (
    AdaptiveDecision,
    AdaptiveSelectorState,
    CoverageCell,
    CoverageMatrix,
    build_bounded_followup_context,
    record_asked_in_memory,
    update_memory_after_turn,
)


def _make_state() -> AdaptiveSelectorState:
    cell = CoverageCell(
        project_id="proj_1",
        project_name="Alpha",
        repo_name="alpha",
        match_status="matched",
        area="understanding",
        level=1,
        assessable=True,
        grounding_mode="repo_grounded",
        status="uncovered",
    )
    return AdaptiveSelectorState(
        coverage_matrix=CoverageMatrix(cells=[cell], project_order=["proj_1"])
    )


def _eval(spec: str, statuses: dict[str, str]) -> Evaluation:
    return Evaluation(
        fact_results=[FactResult(fact_id=k, status=v) for k, v in statuses.items()],  # type: ignore[arg-type]
        specificity=spec,  # type: ignore[arg-type]
        demonstrated=[k for k, v in statuses.items() if v == "covered"],
        feedback=FeedbackContent(assessment="Evaluated."),
    )


def test_explicit_lineage_and_depth_tracking() -> None:
    state = _make_state()
    record_asked_in_memory(
        state,
        pq_id="pq_root",
        asked_question="What does wal_append do?",
        parent_pq_id=None,
        area="understanding",
        level=1,
        project_id="proj_1",
        expected_fact_ids=["f1", "f2"],
    )
    assert state.memory.followup_root_pq_id == "pq_root"
    assert state.memory.followup_depth == 0
    assert state.memory.asked_question_ids == ["pq_root"]
    assert state.memory.asked_questions == ["What does wal_append do?"]

    record_asked_in_memory(
        state,
        pq_id="pq_fu_1",
        asked_question="How does wal_append handle fsync?",
        parent_pq_id="pq_root",
        area="understanding",
        level=1,
        project_id="proj_1",
        expected_fact_ids=["f2"],
    )
    assert state.memory.followup_root_pq_id == "pq_root"
    assert state.memory.followup_depth == 1
    assert state.memory.lineage_by_pq_id["pq_fu_1"] == ("pq_root", "pq_root")

    # Moving to a new root resets depth to 0
    record_asked_in_memory(
        state,
        pq_id="pq_other",
        asked_question="Why use SQLite?",
        parent_pq_id=None,
        area="design_reasoning",
        level=3,
        project_id="proj_1",
    )
    assert state.memory.followup_root_pq_id == "pq_other"
    assert state.memory.followup_depth == 0


def test_covered_facts_stay_covered_and_contradiction_adds_consistency_flag() -> None:
    state = _make_state()
    facts = [
        ExpectedFact(fact_id="f1", text="Appends to WAL.", required=True),
        ExpectedFact(fact_id="f2", text="Calls fsync.", required=True),
    ]
    d1 = AdaptiveDecision(
        action="TARGETED_FOLLOWUP",
        reason="f2 partial",
        unresolved_required_fact_ids=("f2",),
        all_required_covered=False,
    )
    committed = update_memory_after_turn(
        state,
        turn_index=1,
        pq_id="pq_root",
        asked_question="What does wal_append do?",
        candidate_answer="It appends records to the WAL.",
        evaluation=_eval("vague", {"f1": "covered", "f2": "partial"}),
        expected_facts=facts,
        decision=d1,
        project_id="proj_1",
        area="understanding",
        level=1,
    )
    assert committed is True
    assert state.memory.unresolved_facts["pq_root"] == ["f2"]
    assert state.memory.committed_turns == [1]

    # Idempotent repeat for turn 1 must be a no-op
    assert (
        update_memory_after_turn(
            state,
            turn_index=1,
            pq_id="pq_root",
            asked_question="What does wal_append do?",
            candidate_answer="It appends records to the WAL.",
            evaluation=_eval("vague", {"f1": "covered", "f2": "partial"}),
            expected_facts=facts,
            decision=d1,
            project_id="proj_1",
            area="understanding",
            level=1,
        )
        is False
    )

    # Turn 2 contradicts f1 while covering f2 -> f1 stays covered in T1 summary, flag added
    d2 = AdaptiveDecision(
        action="MOVE_TO_NEXT_TOPIC",
        reason="Done",
        unresolved_required_fact_ids=(),
        all_required_covered=True,
    )
    update_memory_after_turn(
        state,
        turn_index=2,
        pq_id="pq_fu_1",
        parent_pq_id="pq_root",
        asked_question="How does wal_append flush?",
        candidate_answer="Actually it never uses a WAL, only fsync.",
        evaluation=_eval("specific_incorrect", {"f1": "contradicted", "f2": "covered"}),
        expected_facts=facts,
        decision=d2,
        project_id="proj_1",
        area="understanding",
        level=1,
    )
    assert state.memory.turn_history[0].covered_fact_ids == ["f1"]
    assert state.memory.unresolved_facts["pq_root"] == []
    assert "proj_1:understanding:1" in state.memory.covered_topics
    assert len(state.memory.consistency_flags) >= 1


def test_atomic_memory_update_rolls_back_on_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _make_state()
    record_asked_in_memory(state, pq_id="pq_root", asked_question="What does X do?")
    before_dump = state.memory.model_dump()

    from ai_interviewer.planner import selector as sel_mod

    orig_validate = sel_mod.InterviewMemory.model_validate

    def _boom(_cls, _data):
        raise ValueError("simulated validation failure")

    monkeypatch.setattr(sel_mod.InterviewMemory, "model_validate", classmethod(_boom))
    with pytest.raises(ValueError, match="simulated validation failure"):
        update_memory_after_turn(
            state,
            turn_index=1,
            pq_id="pq_root",
            asked_question="What does X do?",
            candidate_answer="It processes requests.",
            evaluation=_eval("specific_correct", {"f1": "covered"}),
            expected_facts=[ExpectedFact(fact_id="f1", text="Processes requests.", required=True)],
            decision=AdaptiveDecision(action="MOVE_TO_NEXT_TOPIC", reason="ok", all_required_covered=True),
            project_id="proj_1",
            area="understanding",
            level=1,
        )
    monkeypatch.setattr(sel_mod.InterviewMemory, "model_validate", orig_validate)
    assert state.memory.model_dump() == before_dump
    assert 1 not in state.memory.committed_turns


def test_bounded_followup_context_respects_char_budget() -> None:
    state = _make_state()
    facts = [ExpectedFact(fact_id="f1", text="Explains X.", required=True)]
    for t in range(1, 5):
        update_memory_after_turn(
            state,
            turn_index=t,
            pq_id=f"pq_{t}",
            parent_pq_id="pq_1" if t > 1 else None,
            asked_question="Q" * 120,
            candidate_answer="A" * 500,
            evaluation=_eval("vague", {"f1": "partial"}),
            expected_facts=facts,
            decision=AdaptiveDecision(action="TARGETED_FOLLOWUP", reason="partial", unresolved_required_fact_ids=("f1",)),
            project_id="proj_1",
            area="understanding",
            level=1,
        )
    ctx = build_bounded_followup_context(
        state.memory,
        root_pq_id="pq_1",
        original_question="Original question about X?",
        max_turns=2,
        max_total_chars=600,
    )
    assert ctx.total_chars <= 600
    assert ctx.unresolved_fact_ids == ("f1",)
