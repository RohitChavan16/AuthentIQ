"""Unit and integration tests for T-4.2 adaptive question selection & AI-only stopping."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.harness_adapter.mapper import validate_suggestion_payload
from ai_interviewer.models import (
    AnswerAnchor,
    AreaName,
    CodeAnchor,
    CommitAnchor,
    Evaluation,
    ExpectedFact,
    FactResult,
    FeedbackContent,
    PlannedQuestion,
    ResumeAnchor,
    SkillLevel,
)
from ai_interviewer.planner import (
    ASSESSMENT_AREAS,
    ASSESSMENT_LEVELS,
    AdaptiveSelectorState,
    CoverageCell,
    CoverageMatrix,
    QT10ClarificationEvidence,
    QuestionPoolResult,
    TurnEvaluationContext,
    apply_turn_evaluation,
    is_question_resume_only_fallback,
    reconcile_asked_question,
    render_suggestion_payload,
    resolve_min_q,
    select_next_question,
)
from ai_interviewer.registry import HeuristicDefinition, HeuristicRegistry
from ai_interviewer.state_evidence import ValidationContext

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
CANDIDATES_DIR = STARTER_KIT_DIR / "candidates"


def _import_starter_kit():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import candidate as cand_mod
        from harness import reference as ref_mod
        from harness import validate as val_mod

        return cand_mod, ref_mod, val_mod
    finally:
        sys.dont_write_bytecode = prev


def _stage_candidate(candidate_id: str, tmp_path: Path, *, with_ref: bool = False):
    cand_mod, _ref, _val = _import_starter_kit()
    cand_obj = cand_mod.load_candidate(str(CANDIDATES_DIR / candidate_id))
    run_dir = tmp_path / f"stage_{candidate_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir, ref_dir = cand_mod.prepare_run_folder(cand_obj, str(run_dir))
    params = cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode="copilot")
    return (params, ref_dir) if with_ref else params


def _make_code_pq(
    pq_id: str,
    *,
    project_id: str,
    repo_name: str,
    area: AreaName,
    level: SkillLevel,
    question_type: str = "explain",
    text: str | None = None,
    followup_of: str | None = None,
    targets: list[str] | None = None,
) -> PlannedQuestion:
    anc = CodeAnchor(repo=repo_name, path="app.py", start_line=1, end_line=3)
    return PlannedQuestion(
        pq_id=pq_id,
        project_id=project_id,
        area=area,
        level=level,
        question_type=question_type,  # type: ignore[arg-type]
        text=text or f"In {project_id}, explain {pq_id} at level {level}?",
        reason=f"Checks {area} level {level} for {project_id}.",
        anchors=[anc],
        expected_facts=[
            ExpectedFact(
                fact_id=f"fact_{pq_id}",
                text=f"Explain fact for {pq_id} in app.py.",
                anchors=[anc],
                required=True,
            )
        ],
        targets=targets or [project_id],
        followup_of=followup_of,
    )


def _make_pool(
    *,
    questions: list[PlannedQuestion],
    all_candidates: list[PlannedQuestion] | None = None,
    standby_probes: list[PlannedQuestion] | None = None,
    template_ids_by_pq_id: dict[str, str] | None = None,
    project_order: list[str] | None = None,
    zero_repo_fallback_used: bool = False,
    fallback_pq_ids: frozenset[str] | None = None,
) -> QuestionPoolResult:
    all_cands = list(all_candidates) if all_candidates is not None else list(questions)
    proj_order = list(project_order) if project_order is not None else list(
        dict.fromkeys(q.project_id for q in all_cands if q.project_id is not None)
    )
    fb_ids = fallback_pq_ids or frozenset(
        q.pq_id for q in all_cands if "grounding:resume_only_fallback" in q.targets
    )

    cells: list[CoverageCell] = []
    for pid in proj_order:
        for area in ASSESSMENT_AREAS:
            for lvl in ASSESSMENT_LEVELS:
                matching = [
                    q
                    for q in all_cands
                    if q.project_id == pid and q.area == area and q.level == lvl
                ]
                repo_m = [q for q in matching if q.pq_id not in fb_ids]
                fb_m = [q for q in matching if q.pq_id in fb_ids]
                if repo_m:
                    cells.append(
                        CoverageCell(
                            project_id=pid,
                            project_name=pid,
                            repo_name=f"repo_{pid}",
                            match_status="matched",
                            area=area,
                            level=lvl,
                            assessable=True,
                            grounding_mode="repo_grounded",
                            candidate_pq_ids=[q.pq_id for q in repo_m],
                            retained_pq_ids=[
                                q.pq_id for q in repo_m if any(pq.pq_id == q.pq_id for pq in questions)
                            ],
                            provenance_anchors=[a for q in repo_m for a in q.anchors],
                            status="uncovered",
                        )
                    )
                elif fb_m:
                    cells.append(
                        CoverageCell(
                            project_id=pid,
                            project_name=pid,
                            repo_name=None,
                            match_status="unmatched",
                            area=area,
                            level=lvl,
                            assessable=False,
                            grounding_mode="resume_only_fallback",
                            ineligible_reason="resume_only_fallback_only",
                            fallback_pq_ids=[q.pq_id for q in fb_m],
                            provenance_anchors=[a for q in fb_m for a in q.anchors],
                            status="ineligible",
                        )
                    )
                else:
                    cells.append(
                        CoverageCell(
                            project_id=pid,
                            project_name=pid,
                            repo_name=f"repo_{pid}",
                            match_status="matched",
                            area=area,
                            level=lvl,
                            assessable=False,
                            grounding_mode="ineligible",
                            ineligible_reason="insufficient_verified_evidence",
                            status="ineligible",
                        )
                    )

    grounding_map = {
        q.pq_id: ("resume_only_fallback" if q.pq_id in fb_ids else "repo_grounded")
        for q in [*all_cands, *(standby_probes or [])]
    }
    tpl_map = dict(template_ids_by_pq_id or {})
    for q in all_cands:
        tpl_map.setdefault(q.pq_id, "QT-1")
    for p in standby_probes or []:
        tpl_map.setdefault(p.pq_id, "QT-9")

    return QuestionPoolResult(
        coverage_matrix=CoverageMatrix(cells=cells, project_order=proj_order),
        questions=tuple(questions),
        standby_probes=tuple(standby_probes or []),
        all_candidates=tuple(all_cands),
        template_ids_by_pq_id=tpl_map,  # type: ignore[arg-type]
        grounding_modes_by_pq_id=grounding_map,  # type: ignore[arg-type]
        fallback_pq_ids=fb_ids,
        skipped_candidates=(),
        candidate_count_considered=len(all_cands),
        retained_count=len(questions),
        skipped_count=0,
        zero_repo_fallback_used=zero_repo_fallback_used,
        elapsed_seconds=0.0,
        per_project_elapsed_seconds={},
        warnings=(),
    )


def _eval(specificity: str) -> Evaluation:
    return Evaluation(
        fact_results=[FactResult(fact_id="f1", status="covered" if specificity == "specific_correct" else "partial")],
        specificity=specificity,  # type: ignore[arg-type]
        demonstrated=[],
        assertions=[],
        manipulation_flags=[],
        fallback_used=False,
        feedback=FeedbackContent(assessment="Evaluated.", follow_up=None),
    )


def _calibrated_min_q_registry(min_q: int) -> HeuristicRegistry:
    defs = []
    from ai_interviewer.registry import REGISTRY

    for item in REGISTRY.all():
        if item.heuristic_id == "H-08":
            defs.append(
                HeuristicDefinition(
                    heuristic_id="H-08",
                    name=item.name,
                    raw_signal=item.raw_signal,
                    threshold=min_q,
                    verdict_effect=item.verdict_effect,
                    source="Test calibration",
                    calibrated=True,
                    optional=False,
                )
            )
        else:
            defs.append(item)
    return HeuristicRegistry(definitions=defs)


# ---------------------------------------------------------------------------
# 1. Outcome-Driven Transitions (Requirements 1-10)
# ---------------------------------------------------------------------------


def test_selection_transitions_level_advancement_qt9_qt10_and_ceiling_isolation() -> None:
    """Test specific_correct L1->L2, L3->L4, L4 boundary, vague/generic QT-9, specific_incorrect QT-10, and per-project ceiling."""
    q_u1 = _make_code_pq("pq_u1", project_id="p1", repo_name="r1", area="understanding", level=1)
    q_u2 = _make_code_pq("pq_u2", project_id="p1", repo_name="r1", area="understanding", level=2, question_type="how")
    q_d3 = _make_code_pq("pq_d3", project_id="p1", repo_name="r1", area="design_reasoning", level=3, question_type="why")
    q_d4 = _make_code_pq("pq_d4", project_id="p1", repo_name="r1", area="design_reasoning", level=4, question_type="adapt")
    q_p2_u1 = _make_code_pq("pq_p2_u1", project_id="p2", repo_name="r2", area="understanding", level=1)
    probe_u1 = _make_code_pq(
        "pq_u1_probe",
        project_id="p1",
        repo_name="r1",
        area="understanding",
        level=1,
        question_type="probe",
        text="In run (p1), what happens on invalid input?",
        followup_of="pq_u1",
    )
    probe_p2_u1 = _make_code_pq(
        "pq_p2_u1_probe",
        project_id="p2",
        repo_name="r2",
        area="understanding",
        level=1,
        question_type="probe",
        text="In helper (p2), what happens on invalid input?",
        followup_of="pq_p2_u1",
    )

    pool = _make_pool(
        questions=[q_u1, q_u2, q_d3, q_d4, q_p2_u1],
        standby_probes=[probe_u1, probe_p2_u1],
        template_ids_by_pq_id={
            "pq_u1": "QT-1",
            "pq_u2": "QT-2",
            "pq_d3": "QT-3",
            "pq_d4": "QT-4",
            "pq_p2_u1": "QT-1",
            "pq_u1_probe": "QT-9",
            "pq_p2_u1_probe": "QT-9",
        },
        project_order=["p1", "p2"],
    )

    # 1. specific_correct L1 -> selects L2 (putting q_d3 first to prove directive overrides general order if needed)
    st = AdaptiveSelectorState.from_question_pool(pool)
    st.used_pq_ids.append("pq_u1")
    out_u1 = TurnEvaluationContext(1, "pq_u1", "p1", "understanding", 1, _eval("specific_correct"))
    apply_turn_evaluation(st, pool, out_u1)
    sel_l2 = select_next_question(pool=pool, state=st, mode="copilot", turn=1, last_outcome=out_u1)
    assert sel_l2.question is not None and sel_l2.question.pq_id == "pq_u2"
    assert sel_l2.directive == "advance_level"

    # 2. specific_correct L3 -> selects L4
    st.used_pq_ids.append("pq_d3")
    out_d3 = TurnEvaluationContext(2, "pq_d3", "p1", "design_reasoning", 3, _eval("specific_correct"))
    apply_turn_evaluation(st, pool, out_d3)
    sel_l4 = select_next_question(pool=pool, state=st, mode="copilot", turn=2, last_outcome=out_d3)
    assert sel_l4.question is not None and sel_l4.question.pq_id == "pq_d4"
    assert sel_l4.directive == "advance_level"

    # 3. specific_correct at L4 -> never advances beyond L4; moves by need order to p2
    st.used_pq_ids.extend(["pq_u2", "pq_d4"])
    out_d4 = TurnEvaluationContext(3, "pq_d4", "p1", "design_reasoning", 4, _eval("specific_correct"))
    apply_turn_evaluation(st, pool, out_d4)
    sel_after_l4 = select_next_question(pool=pool, state=st, mode="copilot", turn=3, last_outcome=out_d4)
    assert sel_after_l4.question is not None and sel_after_l4.question.pq_id == "pq_p2_u1"
    assert sel_after_l4.question.level <= 4
    assert sel_after_l4.directive == "need_order"

    # 4 & 5 & 8 & 9 & 10. vague / generic -> QT-9 probe; 1st failure != ceiling; 2nd failure -> ceiling on p1 only (not p2)
    for spec in ("vague", "generic"):
        st_v = AdaptiveSelectorState.from_question_pool(pool)
        st_v.used_pq_ids.append("pq_u1")
        out_first = TurnEvaluationContext(1, "pq_u1", "p1", "understanding", 1, _eval(spec))
        apply_turn_evaluation(st_v, pool, out_first)
        cell_p1 = st_v.coverage_matrix.get_cell("p1", "understanding", 1)
        assert cell_p1 is not None and cell_p1.failure_count == 1 and cell_p1.ceiling_reached is False

        sel_probe = select_next_question(pool=pool, state=st_v, mode="copilot", turn=1, last_outcome=out_first)
        assert sel_probe.question is not None and sel_probe.question.pq_id == "pq_u1_probe"
        assert sel_probe.template_id == "QT-9"
        assert sel_probe.question.area == "understanding" and sel_probe.question.level == 1
        assert sel_probe.question.project_id == "p1"

        # Consume probe cleanly and fail a 2nd time at level 1 -> marks ceiling on p1 only
        st_v.used_pq_ids.append("pq_u1_probe")
        st_v.used_probe_parent_ids.append("pq_u1")
        out_second = TurnEvaluationContext(2, "pq_u1_probe", "p1", "understanding", 1, _eval(spec))
        apply_turn_evaluation(st_v, pool, out_second)
        assert cell_p1.failure_count == 2 and cell_p1.ceiling_reached is True and cell_p1.status == "ceiling"
        cell_p2 = st_v.coverage_matrix.get_cell("p2", "understanding", 1)
        assert cell_p2 is not None and cell_p2.ceiling_reached is False and cell_p2.failure_count == 0
        # Because p1 understanding hit ceiling at L1, selector must NOT advance p1 understanding to L2 or re-probe p1
        sel_next = select_next_question(pool=pool, state=st_v, mode="copilot", turn=2, last_outcome=out_second)
        assert sel_next.question is not None and sel_next.question.pq_id != "pq_u2"
        assert sel_next.question.pq_id != "pq_u1_probe"

    # 6 & 7. specific_incorrect -> QT-10 MUST stay gated inactive (D3 / Stage 2) and never leak path or expected fact
    st_inc = AdaptiveSelectorState.from_question_pool(pool)
    st_inc.used_pq_ids.append("pq_u1")
    out_missing_anc = TurnEvaluationContext(1, "pq_u1", "p1", "understanding", 1, _eval("specific_incorrect"), qt10_evidence=None)
    apply_turn_evaluation(st_inc, pool, out_missing_anc)
    sel_no_qt10 = select_next_question(pool=pool, state=st_inc, mode="copilot", turn=1, last_outcome=out_missing_anc)
    assert sel_no_qt10.template_id != "QT-10"
    assert sel_no_qt10.template_id != "QT-9"  # Never substitutes QT-9 claiming it is clarification
    assert sel_no_qt10.fallback_reason == "qt10_gated_pending_d3_approval"

    # Even with valid CodeAnchor + AnswerAnchor in QT10ClarificationEvidence, QT-10 stays gated inactive
    qt10_ev = QT10ClarificationEvidence(
        project_id="p1",
        area="understanding",
        level=1,
        component_id="run",
        assertion_kind="in-memory storage",
        path="app.py",
        anchor_fact_kind="data persistence and storage management",
        code_anchor=CodeAnchor(repo="r1", path="app.py", start_line=1, end_line=2),
        answer_anchor=AnswerAnchor(turn=1, quote="it stores everything in memory"),
        followup_of="pq_u1",
    )
    st_inc2 = AdaptiveSelectorState.from_question_pool(pool)
    st_inc2.used_pq_ids.append("pq_u1")
    out_with_anc = TurnEvaluationContext(1, "pq_u1", "p1", "understanding", 1, _eval("specific_incorrect"), qt10_evidence=qt10_ev)
    apply_turn_evaluation(st_inc2, pool, out_with_anc)
    sel_qt10 = select_next_question(pool=pool, state=st_inc2, mode="copilot", turn=1, last_outcome=out_with_anc)
    assert sel_qt10.template_id != "QT-10"
    assert sel_qt10.directive != "qt10_clarification"
    assert sel_qt10.fallback_reason == "qt10_gated_pending_d3_approval"
    if sel_qt10.question is not None:
        assert qt10_ev.path not in sel_qt10.question.text
        assert qt10_ev.anchor_fact_kind not in sel_qt10.question.text

    sel_bad_turn = select_next_question(pool=pool, state=st_inc2, mode="copilot", turn=0, last_outcome=out_with_anc)
    assert sel_bad_turn.template_id != "QT-10"
    assert sel_bad_turn.fallback_reason == "qt10_gated_pending_d3_approval"


# ---------------------------------------------------------------------------
# 2. Coverage, Need Order, Fairness, and Grounding (Requirements 11-18)
# ---------------------------------------------------------------------------


def test_need_order_project_relevance_volume_invariance_and_grounding_safety() -> None:
    """Verify exact docs/05 §8 need order, higher-relevance project precedence regardless of symbol volume, and zero fallback inflation."""
    # Top relevance project p_small has 2 questions; secondary p_huge has 6 questions -> p_small still goes first
    p_small_u1 = _make_code_pq("pq_s_u1", project_id="p_small", repo_name="r_small", area="understanding", level=1)
    p_small_o1 = _make_code_pq("pq_s_o1", project_id="p_small", repo_name="r_small", area="ownership", level=1, question_type="history")
    p_huge_u1 = _make_code_pq("pq_h_u1", project_id="p_huge", repo_name="r_huge", area="understanding", level=1)
    p_huge_o1 = _make_code_pq("pq_h_o1", project_id="p_huge", repo_name="r_huge", area="ownership", level=1, question_type="history")
    p_huge_o2 = _make_code_pq("pq_h_o2", project_id="p_huge", repo_name="r_huge", area="ownership", level=2)
    p_huge_d3 = _make_code_pq("pq_h_d3", project_id="p_huge", repo_name="r_huge", area="design_reasoning", level=3, question_type="why")
    p_huge_jf = _make_code_pq("pq_h_jf", project_id="p_huge", repo_name="r_huge", area="job_fit", level=2, targets=["req_sql"])
    p_huge_d4 = _make_code_pq("pq_h_d4", project_id="p_huge", repo_name="r_huge", area="design_reasoning", level=4, question_type="adapt")

    pool = _make_pool(
        questions=[p_huge_u1, p_huge_o1, p_huge_o2, p_huge_d3, p_huge_jf, p_huge_d4, p_small_u1, p_small_o1],
        template_ids_by_pq_id={
            "pq_s_u1": "QT-1",
            "pq_s_o1": "QT-5",
            "pq_h_u1": "QT-1",
            "pq_h_o1": "QT-5",
            "pq_h_o2": "QT-7",
            "pq_h_d3": "QT-3",
            "pq_h_jf": "QT-8",
            "pq_h_d4": "QT-4",
        },
        project_order=["p_small", "p_huge"],
    )
    st = AdaptiveSelectorState.from_question_pool(pool)
    order: list[str] = []
    for _ in range(8):
        sel = select_next_question(pool=pool, state=st, mode="copilot", turn=len(order))
        assert sel.question is not None
        order.append(sel.question.pq_id)
        reconcile_asked_question(st, pool, asked_question=sel.question.text, outstanding=sel)

    # Exact docs/05 §8 priority order:
    # 1) understanding L1-L2 on top project (p_small_u1)
    # 2) ownership across projects L1 (p_small_o1, p_huge_o1) then L2 (p_huge_o2)
    # 3) design_reasoning L3 (p_huge_d3)
    # 4) job_fit uncovered requirements (p_huge_jf)
    # 5) design_reasoning L4 (p_huge_d4)
    # 6) secondary project understanding (p_huge_u1)
    assert order == [
        "pq_s_u1",
        "pq_s_o1",
        "pq_h_o1",
        "pq_h_o2",
        "pq_h_d3",
        "pq_h_jf",
        "pq_h_d4",
        "pq_h_u1",
    ]
    # Ineligible cells never become failed/ceiling
    ineligible = [c for c in st.coverage_matrix.cells if not c.assessable]
    assert ineligible and all(c.status == "ineligible" and c.failure_count == 0 and not c.ceiling_reached for c in ineligible)

    # Zero-repo fallback grounding safety: resume-only QT-7 preserves grounding metadata and never counts as repo assessable
    fb_q = PlannedQuestion(
        pq_id="pq_fb_python",
        project_id="p_zero",
        area="ownership",
        level=2,
        question_type="explain",
        text="Your resume states python in p_zero. Where is it implemented and how did you set it up?",
        reason="Zero-repo fallback: verifies a resume technology claim in conversation only.",
        anchors=[ResumeAnchor(quote="- Built Python scripts.")],
        expected_facts=[
            ExpectedFact(
                fact_id="f_fb",
                text="Describe Python usage.",
                anchors=[ResumeAnchor(quote="- Built Python scripts.")],
                required=True,
            )
        ],
        targets=["p_zero", "python", "grounding:resume_only_fallback"],
    )
    fb_pool = _make_pool(
        questions=[fb_q],
        template_ids_by_pq_id={"pq_fb_python": "QT-7"},
        project_order=["p_zero"],
        zero_repo_fallback_used=True,
    )
    fb_state = AdaptiveSelectorState.from_question_pool(fb_pool)
    assert is_question_resume_only_fallback(fb_q, fb_pool) is True
    assert fb_state.coverage_matrix.assessable_cells() == ()

    sel_fb = select_next_question(pool=fb_pool, state=fb_state, mode="copilot", turn=0)
    assert sel_fb.question is not None and sel_fb.question.pq_id == "pq_fb_python"
    assert sel_fb.is_repo_grounded is False
    assert sel_fb.grounding_mode == "resume_only_fallback"
    assert sel_fb.directive == "zero_repo_fallback"
    assert "grounding:resume_only_fallback" in sel_fb.question.targets

    reconcile_asked_question(fb_state, fb_pool, asked_question=fb_q.text, outstanding=sel_fb)
    apply_turn_evaluation(
        fb_state,
        fb_pool,
        TurnEvaluationContext(1, "pq_fb_python", "p_zero", "ownership", 2, _eval("specific_correct")),
    )
    assert fb_state.fallback_attempt_count >= 1
    assert fb_state.coverage_matrix.assessable_cells() == ()
    fb_cell = fb_state.coverage_matrix.get_cell("p_zero", "ownership", 2)
    assert fb_cell is not None and fb_cell.assessable is False and fb_cell.status == "ineligible"


# ---------------------------------------------------------------------------
# 3. Lifecycle, Idempotency & Copilot Reset (Requirements 19-23, 32-35)
# ---------------------------------------------------------------------------


def test_copilot_suggest_idempotency_reset_and_schema_hygiene(tmp_path: Path, capsys) -> None:
    """Repeated suggest() before asked() is idempotent without incrementing turn/attempts; start() resets clean; schema & stdout clean."""
    params1 = _stage_candidate("candidate_01", tmp_path)
    copilot = AuthentIQCopilot()
    copilot.start(**params1)

    assert copilot.selector_state is not None
    initial_used = list(copilot.selector_state.used_pq_ids)
    assert initial_used == []

    s1 = copilot.suggest()
    s2 = copilot.suggest()
    s3 = copilot.suggest()
    assert s1 == s2 == s3
    assert s1["question"] is not None
    assert "\n" not in s1["question"] and "\r" not in s1["question"]
    assert "\n" not in s1["reason"] and "\r" not in s1["reason"]
    assert validate_suggestion_payload(s1) == s1
    assert copilot._adapter._state_machine.turn == 0  # noqa: SLF001
    assert copilot.selector_state.used_pq_ids == []

    # Ask verbatim, record answer, then verify next suggest advances (no stale cache)
    copilot.asked(s1["question"])
    assert copilot._adapter._state_machine.turn == 1  # noqa: SLF001
    assert len(copilot.selector_state.used_pq_ids) == 1
    copilot.record("find_tags extracts #tag tokens from message strings.")
    s4 = copilot.suggest()
    assert s4["question"] is not None and s4["question"] != s1["question"]

    # Starting a new interview on the same copilot resets outstanding suggestion & selector state cleanly
    params6 = _stage_candidate("candidate_06", tmp_path)
    copilot.start(**params6)
    assert copilot._adapter._state_machine.turn == 0  # noqa: SLF001
    assert copilot.selector_state is not None
    assert copilot.selector_state.used_pq_ids == []
    s_new = copilot.suggest()
    assert s_new["project"] in ("pagesim", "emberkv")

    captured = capsys.readouterr()
    assert captured.out == ""


# ---------------------------------------------------------------------------
# 4. AI-Only Stopping Rule & Copilot Exhaustion (Requirements 24-31)
# ---------------------------------------------------------------------------


def test_ai_only_stop_rule_min_q_vs_hard_cap_and_copilot_exhaustion() -> None:
    """Test Condition A (turn >= 10), Condition B (MIN_Q + resolved/exhausted), ineligible non-failure, and copilot exhaustion."""
    # Uncalibrated default H-08 ('TBD (<= 10)') resolves to None (never invents threshold)
    assert resolve_min_q() is None
    assert resolve_min_q(_calibrated_min_q_registry(4)) == 4

    q1 = _make_code_pq("pq_1", project_id="p1", repo_name="r1", area="understanding", level=1)
    q2 = _make_code_pq("pq_2", project_id="p1", repo_name="r1", area="ownership", level=1, question_type="history")
    q3 = _make_code_pq("pq_3", project_id="p1", repo_name="r1", area="design_reasoning", level=3, question_type="why")
    pool = _make_pool(
        questions=[q1, q2, q3],
        template_ids_by_pq_id={"pq_1": "QT-1", "pq_2": "QT-5", "pq_3": "QT-3"},
        project_order=["p1"],
    )
    reg_min2 = _calibrated_min_q_registry(2)

    # Turn 10 hard cap always stops
    st_cap = AdaptiveSelectorState.from_question_pool(pool)
    sel_cap = select_next_question(pool=pool, state=st_cap, mode="ai_only", turn=10, registry=reg_min2)
    assert sel_cap.question is None and sel_cap.directive == "hard_cap_stop"
    assert validate_suggestion_payload(render_suggestion_payload(sel_cap))["question"] is None

    # Turn 1 (< MIN_Q=2): ai_only continues while eligible work remains
    st = AdaptiveSelectorState.from_question_pool(pool)
    st.used_pq_ids.append("pq_1")
    apply_turn_evaluation(st, pool, TurnEvaluationContext(1, "pq_1", "p1", "understanding", 1, _eval("specific_correct")))
    sel_before_minq = select_next_question(pool=pool, state=st, mode="ai_only", turn=1, registry=reg_min2)
    assert sel_before_minq.question is not None and sel_before_minq.question.pq_id == "pq_2"

    # Turn 2 (>= MIN_Q=2) while active design_reasoning/ownership remain: ai_only continues
    sel_active = select_next_question(pool=pool, state=st, mode="ai_only", turn=2, registry=reg_min2)
    assert sel_active.question is not None

    # Once active areas are covered/exhausted/ceiling AND ownership decided at turn >= MIN_Q -> ai_only stops cleanly
    st.used_pq_ids.extend(["pq_2", "pq_3"])
    apply_turn_evaluation(st, pool, TurnEvaluationContext(2, "pq_2", "p1", "ownership", 1, _eval("specific_correct")))
    apply_turn_evaluation(st, pool, TurnEvaluationContext(3, "pq_3", "p1", "design_reasoning", 3, _eval("specific_correct")))
    st.ownership_verdict_decided = True
    sel_stop = select_next_question(pool=pool, state=st, mode="ai_only", turn=3, registry=reg_min2)
    assert sel_stop.question is None and sel_stop.directive == "ai_only_stop"
    assert "H-08 threshold 2" in sel_stop.reason
    # Repeated null suggestions remain deterministic
    assert select_next_question(pool=pool, state=st, mode="ai_only", turn=3, registry=reg_min2) == sel_stop

    # Also test Condition B when all areas reached ceiling/L4 with unasked backup question still in all_candidates
    backup_q3 = _make_code_pq("pq_3_extra", project_id="p1", repo_name="r1", area="understanding", level=1)
    pool_extra = _make_pool(
        questions=[q1, q2],
        all_candidates=[q1, q2, backup_q3],
        template_ids_by_pq_id={"pq_1": "QT-1", "pq_2": "QT-5", "pq_3_extra": "QT-1"},
        project_order=["p1"],
    )
    st_extra = AdaptiveSelectorState.from_question_pool(pool_extra, ownership_verdict_decided=True)
    # Mark p1 understanding L1 ceiling (2nd failure) and p1 ownership L1 covered
    st_extra.used_pq_ids.extend(["pq_1", "pq_2"])
    apply_turn_evaluation(st_extra, pool_extra, TurnEvaluationContext(1, "pq_1", "p1", "understanding", 1, _eval("vague")))
    apply_turn_evaluation(st_extra, pool_extra, TurnEvaluationContext(1, "pq_1", "p1", "understanding", 1, _eval("vague")))
    apply_turn_evaluation(st_extra, pool_extra, TurnEvaluationContext(2, "pq_2", "p1", "ownership", 1, _eval("specific_correct")))
    sel_ai_stop_early = select_next_question(pool=pool_extra, state=st_extra, mode="ai_only", turn=2, registry=reg_min2)
    assert sel_ai_stop_early.question is None and sel_ai_stop_early.directive == "ai_only_stop"

    # Wait: what if copilot has 1 remaining unblocked cell (q_open) when turn >= MIN_Q and ownership_verdict_decided=True?
    q_open = _make_code_pq("pq_open", project_id="p1", repo_name="r1", area="job_fit", level=2)
    pool_cop = _make_pool(
        questions=[q1, q_open],
        template_ids_by_pq_id={"pq_1": "QT-1", "pq_open": "QT-8"},
        project_order=["p1"],
    )
    st_cop = AdaptiveSelectorState.from_question_pool(pool_cop, ownership_verdict_decided=True)
    st_cop.used_pq_ids.append("pq_1")
    apply_turn_evaluation(st_cop, pool_cop, TurnEvaluationContext(1, "pq_1", "p1", "understanding", 1, _eval("specific_correct")))
    sel_cop = select_next_question(pool=pool_cop, state=st_cop, mode="copilot", turn=2, registry=reg_min2)
    assert sel_cop.question is not None and sel_cop.question.pq_id == "pq_open"
    st_cop.used_pq_ids.append("pq_open")
    sel_cop_exhaust = select_next_question(pool=pool_cop, state=st_cop, mode="copilot", turn=3, registry=reg_min2)
    assert sel_cop_exhaust.question is None and sel_cop_exhaust.directive == "pool_exhausted"


# ---------------------------------------------------------------------------
# 5. Scripted Multi-Turn Adaptive Test & Latency Benchmark (Section 12-13)
# ---------------------------------------------------------------------------


def test_scripted_multiturn_adaptive_flow_and_suggest_latency_across_all_six_candidates(
    tmp_path: Path,
) -> None:
    """Run controlled adaptive 10-turn flow on candidate_01 and measure suggest() latency across candidate_01..06."""
    _cand_mod, ref_mod, val_mod = _import_starter_kit()

    latencies: dict[str, dict[str, float]] = {}
    for idx in range(1, 7):
        cid = f"candidate_{idx:02d}"
        params = _stage_candidate(cid, tmp_path)
        copilot = AuthentIQCopilot()
        copilot.start(**params)

        t0 = time.monotonic()
        s_first = copilot.suggest()
        t_first_ms = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        s_repeat = copilot.suggest()
        t_repeat_ms = (time.monotonic() - t1) * 1000.0

        assert s_first == s_repeat
        assert s_first["question"] is not None
        assert validate_suggestion_payload(s_first) == s_first
        # Official CALL_LIMIT_SECONDS = 20s; deterministic suggest() must stay well under 1s
        assert t_first_ms < 1000.0
        assert t_repeat_ms < 1000.0
        latencies[cid] = {"first_ms": round(t_first_ms, 3), "repeat_ms": round(t_repeat_ms, 3)}

    assert len(latencies) == 6

    # Scripted multi-turn adaptive sequence on candidate_01 using controlled Evaluation fixtures
    params01, ref_dir01 = _stage_candidate("candidate_01", tmp_path / "scripted", with_ref=True)
    params01["mode"] = "ai_only"
    copilot = AuthentIQCopilot()
    brief = copilot.start(**params01)
    assert brief["projects"]

    calls = [{"method": "start", "params": params01, "result": brief, "error": None}]
    asked_ids: list[str] = []
    directives: list[str] = []

    for turn_num in range(1, 11):
        t_s = time.monotonic()
        sug = copilot.suggest()
        assert (time.monotonic() - t_s) < 1.0
        calls.append({"method": "suggest", "params": {}, "result": sug, "error": None})
        assert isinstance(sug["question"], str)
        outstanding = copilot.outstanding_suggestion
        assert outstanding is not None and outstanding.question is not None
        directives.append(outstanding.directive)
        asked_ids.append(outstanding.question.pq_id)

        ack = copilot.asked(sug["question"])
        assert ack == {}
        calls.append({"method": "asked", "params": {"question": sug["question"]}, "result": ack, "error": None})

        # Keep this T-4.2 synthetic-outcome test independent of the new T-4.4
        # record() grader; outcomes are applied explicitly just below.
        fb = copilot._adapter.record(  # noqa: SLF001
            f"Turn {turn_num} detailed technical answer about implementation."
        )
        calls.append({"method": "record", "params": {"candidate_answer": f"Turn {turn_num} detailed technical answer about implementation."}, "result": fb, "error": None})

        # Controlled adaptive fixtures:
        # Turn 1: specific_correct -> advances L1 -> L2 on Turn 2
        # Turn 2: vague -> triggers targeted QT-9 probe on Turn 3
        # Remaining turns: specific_correct
        spec = "vague" if turn_num == 2 else "specific_correct"
        pq = outstanding.question
        copilot.apply_turn_evaluation(
            TurnEvaluationContext(
                turn_index=turn_num,
                matched_pq_id=pq.pq_id,
                project_id=pq.project_id,
                area=pq.area,
                level=pq.level,
                evaluation=_eval(spec),
            )
        )

    assert len(asked_ids) == 10
    assert directives[1] == "advance_level"  # Turn 1 specific_correct L1 -> Turn 2 L2
    assert directives[2] == "qt9_probe"  # Turn 2 vague -> Turn 3 targeted QT-9

    rep = copilot.report()
    calls.append({"method": "report", "params": {}, "result": rep, "error": None})

    problems, _warnings = val_mod.validate_transcript(
        {"calls": calls},
        ref_mod.Reference(str(Path(ref_dir01).parent)),
    )
    assert problems == []


def test_aud05_covered_cell_immune_to_subsequent_vague_or_inconclusive_probes() -> None:
    """AUD-05: Already-covered cells never accumulate failure_count or regress to ceiling on subsequent probes."""
    u1 = _make_code_pq("pq_u1", project_id="p1", repo_name="r1", area="understanding", level=1)
    u2_a = _make_code_pq("pq_u2_a", project_id="p1", repo_name="r1", area="understanding", level=2)
    u2_b = _make_code_pq("pq_u2_b", project_id="p1", repo_name="r1", area="understanding", level=2)
    o1 = _make_code_pq("pq_o1", project_id="p1", repo_name="r1", area="ownership", level=1)
    pool = _make_pool(
        questions=[u1, u2_a, u2_b, o1],
        template_ids_by_pq_id={"pq_u1": "QT-1", "pq_u2_a": "QT-2", "pq_u2_b": "QT-2", "pq_o1": "QT-5"},
        project_order=["p1"],
    )
    st = AdaptiveSelectorState.from_question_pool(pool)
    cell_u1 = st.coverage_matrix.get_cell("p1", "understanding", 1)
    cell_u2 = st.coverage_matrix.get_cell("p1", "understanding", 2)
    assert cell_u1 is not None and cell_u2 is not None

    # 1. Cover u1 via specific_correct evaluation
    apply_turn_evaluation(
        st,
        pool,
        TurnEvaluationContext(
            turn_index=1,
            matched_pq_id="pq_u1",
            project_id="p1",
            area="understanding",
            level=1,
            evaluation=_eval("specific_correct"),
        ),
    )
    assert cell_u1.status == "covered"
    assert cell_u1.failure_count == 0
    assert cell_u1.ceiling_reached is False

    # 2. Subsequent vague probes, repeated vague turns, and inconclusive/no_answer probes never demote covered cell
    for idx, bad_spec in enumerate(("vague", "vague", "generic", "specific_incorrect", "no_answer"), start=2):
        apply_turn_evaluation(
            st,
            pool,
            TurnEvaluationContext(
                turn_index=idx,
                matched_pq_id=None,
                project_id="p1",
                area="understanding",
                level=1,
                evaluation=_eval(bad_spec),
            ),
        )
        assert cell_u1.status == "covered"
        assert cell_u1.failure_count == 0
        assert cell_u1.ceiling_reached is False

    # 3. Uncovered cell u2 retains existing ceiling policy after two vague probes
    apply_turn_evaluation(
        st,
        pool,
        TurnEvaluationContext(
            turn_index=7,
            matched_pq_id="pq_u2_a",
            project_id="p1",
            area="understanding",
            level=2,
            evaluation=_eval("vague"),
        ),
    )
    assert cell_u2.status == "probed" and cell_u2.failure_count == 1 and cell_u2.ceiling_reached is False

    apply_turn_evaluation(
        st,
        pool,
        TurnEvaluationContext(
            turn_index=8,
            matched_pq_id="pq_u2_b",
            project_id="p1",
            area="understanding",
            level=2,
            evaluation=_eval("vague"),
        ),
    )
    assert cell_u2.status == "ceiling" and cell_u2.failure_count == 2 and cell_u2.ceiling_reached is True

    # 4. Future selection advances to remaining uncovered ownership cell deterministically
    next_sug = select_next_question(pool=pool, state=st, mode="copilot", turn=8)
    assert next_sug.question is not None and next_sug.question.pq_id == "pq_o1"
