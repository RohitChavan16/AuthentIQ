"""Unit tests for the deterministic adaptive decision engine (Stage 1)."""

from __future__ import annotations

from ai_interviewer.models import (
    Evaluation,
    ExpectedFact,
    FactResult,
    FeedbackContent,
)
from ai_interviewer.planner import (
    AdaptiveSelectorState,
    CoverageCell,
    CoverageMatrix,
    QT10ClarificationEvidence,
    decide_next_adaptive_action,
)
from ai_interviewer.models import AnswerAnchor, CodeAnchor


def _make_state(*, level1_status: str = "probed", level2_assessable: bool = True, depth: int = 0) -> AdaptiveSelectorState:
    cells = [
        CoverageCell(
            project_id="proj_1",
            project_name="Alpha",
            repo_name="alpha",
            match_status="matched",
            area="understanding",
            level=1,
            assessable=True,
            grounding_mode="repo_grounded",
            status=level1_status,  # type: ignore[arg-type]
        ),
        CoverageCell(
            project_id="proj_1",
            project_name="Alpha",
            repo_name="alpha",
            match_status="matched",
            area="understanding",
            level=2,
            assessable=level2_assessable,
            grounding_mode="repo_grounded" if level2_assessable else "ineligible",
            status="uncovered" if level2_assessable else "ineligible",
        ),
    ]
    state = AdaptiveSelectorState(
        coverage_matrix=CoverageMatrix(cells=cells, project_order=["proj_1"])
    )
    state.memory.followup_depth = depth
    return state


def _make_facts(*, include_optional: bool = False) -> list[ExpectedFact]:
    facts = [
        ExpectedFact(fact_id="f_req1", text="Explains WAL append.", required=True),
        ExpectedFact(fact_id="f_req2", text="Explains fsync durability.", required=True),
    ]
    if include_optional:
        facts.append(ExpectedFact(fact_id="f_opt", text="Mentions CRC32 checksum.", required=False))
    return facts


def _eval(specificity: str, statuses: dict[str, str]) -> Evaluation:
    return Evaluation(
        fact_results=[FactResult(fact_id=k, status=v) for k, v in statuses.items()],  # type: ignore[arg-type]
        specificity=specificity,  # type: ignore[arg-type]
        demonstrated=[k for k, v in statuses.items() if v == "covered"],
        feedback=FeedbackContent(assessment="Evaluated."),
    )


def test_strong_answer_advances_difficulty_even_when_optional_fact_absent() -> None:
    state = _make_state()
    facts = _make_facts(include_optional=True)
    ev = _eval("specific_correct", {"f_req1": "covered", "f_req2": "covered", "f_opt": "absent"})
    decision = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
    )
    assert decision.action == "ADVANCE_DIFFICULTY"
    assert decision.target_level == 2
    assert decision.all_required_covered is True


def test_partial_or_vague_answer_triggers_targeted_followup() -> None:
    state = _make_state(depth=0)
    facts = _make_facts()
    ev = _eval("vague", {"f_req1": "covered", "f_req2": "partial"})
    decision = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
    )
    assert decision.action == "TARGETED_FOLLOWUP"
    assert decision.unresolved_required_fact_ids == ("f_req2",)


def test_incorrect_answer_respects_qt10_gate_and_falls_back_to_followup() -> None:
    state = _make_state(depth=0)
    facts = _make_facts()
    ev = _eval("specific_incorrect", {"f_req1": "absent", "f_req2": "partial"})
    qt10_ev = QT10ClarificationEvidence(
        project_id="proj_1",
        area="understanding",
        level=1,
        component_id="wal_append",
        assertion_kind="behavior",
        path="wal.py",
        anchor_fact_kind="persistence",
        code_anchor=CodeAnchor(repo="alpha", path="wal.py", start_line=1, end_line=5),
        answer_anchor=AnswerAnchor(turn=1, quote="It never writes to disk."),
    )
    decision = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        qt10_evidence=qt10_ev,
    )
    # QT10_GATE_ENABLED is False, so it safely routes to TARGETED_FOLLOWUP
    assert decision.action == "TARGETED_FOLLOWUP"


def test_contradicted_required_fact_with_both_qt10_gate_settings(monkeypatch) -> None:
    from ai_interviewer.planner import selector as sel_mod

    state = _make_state(depth=0)
    facts = _make_facts()
    ev = _eval("specific_incorrect", {"f_req1": "covered", "f_req2": "contradicted"})
    qt10_ev = QT10ClarificationEvidence(
        project_id="proj_1",
        area="understanding",
        level=1,
        component_id="wal_append",
        assertion_kind="behavior",
        path="wal.py",
        anchor_fact_kind="persistence",
        code_anchor=CodeAnchor(repo="alpha", path="wal.py", start_line=1, end_line=5),
        answer_anchor=AnswerAnchor(turn=1, quote="It never calls fsync."),
    )

    # Gate False: contradicted required fact stays in unresolved_required -> TARGETED_FOLLOWUP
    monkeypatch.setattr(sel_mod, "QT10_GATE_ENABLED", False)
    d_off = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        qt10_evidence=qt10_ev,
    )
    assert d_off.action == "TARGETED_FOLLOWUP"
    assert d_off.unresolved_required_fact_ids == ("f_req2",)

    # Gate True: routes to REQUEST_CLARIFICATION with valid qt10_evidence
    monkeypatch.setattr(sel_mod, "QT10_GATE_ENABLED", True)
    d_on = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        qt10_evidence=qt10_ev,
    )
    assert d_on.action == "REQUEST_CLARIFICATION"
    assert d_on.unresolved_required_fact_ids == ("f_req2",)


def test_insufficient_evidence_does_not_penalize_and_moves_on() -> None:
    state = _make_state()
    facts = _make_facts()
    decision = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=None,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=False,
        fallback_used=True,
        evaluation_provenance="unverified",
        has_eligible_next_topic=True,
    )
    assert decision.action == "MOVE_TO_NEXT_TOPIC"
    assert state.coverage_matrix.get_cell("proj_1", "understanding", 1).failure_count == 0


def test_max_followup_depth_forces_topic_transition() -> None:
    state = _make_state(depth=2)
    facts = _make_facts()
    ev = _eval("vague", {"f_req1": "covered", "f_req2": "absent"})
    decision = decide_next_adaptive_action(
        state=state,
        turn=3,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        max_followup_depth=2,
    )
    assert decision.action == "MOVE_TO_NEXT_TOPIC"


def test_no_answer_skips_followup_loop() -> None:
    state = _make_state(depth=0)
    facts = _make_facts()
    ev = _eval("no_answer", {"f_req1": "absent", "f_req2": "absent"})
    decision = decide_next_adaptive_action(
        state=state,
        turn=1,
        evaluation=ev,
        expected_facts=facts,
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
    )
    assert decision.action == "MOVE_TO_NEXT_TOPIC"


def test_hard_cap_turn_abstains() -> None:
    state = _make_state()
    decision = decide_next_adaptive_action(
        state=state,
        turn=10,
        evaluation=None,
        expected_facts=[],
        project_id="proj_1",
        area="understanding",
        level=1,
        checklist_available=True,
        fallback_used=False,
        evaluation_provenance="runtime_declared",
    )
    assert decision.action == "ABSTAIN_OR_SKIP"
