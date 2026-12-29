"""Focused deterministic tests for T-5.2 conservative Notes & Report rendering."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.judgment import (
    CandidateSkillAssessment,
    JudgmentEngine,
    JudgmentSessionState,
    JudgmentSnapshot,
    ProjectAssessmentContext,
    SnapshotNoteEntry,
    TurnEvaluationRecord,
)
from ai_interviewer.judgment.models import (
    DesignReasoningAssessment,
    JobFitRequirementAssessment,
    ProjectUnderstandingAssessment,
)
from ai_interviewer.models import (
    AnswerAnchor,
    CodeAnchor,
    Evaluation,
    EvidenceItem,
    ExpectedFact,
    FactGroundingResult,
    FactResult,
    FeedbackContent,
    JobDescriptionAnchor,
)
from ai_interviewer.registry import is_measured_record
from ai_interviewer.report_rank import render_notes, render_report
from ai_interviewer.state_evidence import EvidenceLedger, ValidationContext

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
CANDIDATES_DIR = STARTER_KIT_DIR / "candidates"
SCHEMAS_DIR = STARTER_KIT_DIR / "schemas"


def _import_kit_validate():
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


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    for rel, content in files.items():
        path = repo_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo_dir, check=True, capture_output=True)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return rev.stdout.strip()


def _assert_matches_starter_kit_schema_keys(
    notes: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> None:
    if notes is not None:
        schema = json.loads((SCHEMAS_DIR / "notes.schema.json").read_text(encoding="utf-8"))
        assert set(schema["required"]).issubset(notes.keys())
        for group in schema["required"]:
            assert isinstance(notes[group], list)
            item_req = set(schema["properties"][group]["items"]["required"])
            for entry in notes[group]:
                assert item_req.issubset(entry.keys())
                assert isinstance(entry["text"], str) and entry["text"].strip()
                assert isinstance(entry["evidence"], list)
    if report is not None:
        schema = json.loads((SCHEMAS_DIR / "report.schema.json").read_text(encoding="utf-8"))
        assert set(schema["required"]).issubset(report.keys())
        assert report["verdict"] in schema["properties"]["verdict"]["enum"]
        assert isinstance(report["summary"], str) and report["summary"].strip()
        assert set(schema["properties"]["skills"]["required"]).issubset(report["skills"].keys())
        for area in schema["properties"]["skills"]["required"]:
            skill_obj = report["skills"][area]
            assert set(schema["properties"]["skills"]["properties"][area]["required"]).issubset(skill_obj.keys())
            assert skill_obj["level"] in schema["properties"]["skills"]["properties"][area]["properties"]["level"]["enum"]
            assert isinstance(skill_obj["evidence"], list)
        proj_req = set(schema["properties"]["projects"]["items"]["required"])
        for proj in report["projects"]:
            assert proj_req.issubset(proj.keys())
            assert proj["verdict"] in schema["properties"]["projects"]["items"]["properties"]["verdict"]["enum"]
        jf_req = set(schema["properties"]["job_fit"]["items"]["required"])
        for jf in report["job_fit"]:
            assert jf_req.issubset(jf.keys())
            assert jf["level"] in schema["properties"]["job_fit"]["items"]["properties"]["level"]["enum"]
        h_req = set(schema["properties"]["heuristics"]["items"]["required"])
        for h in report["heuristics"]:
            assert h_req.issubset(h.keys())


def test_notes_renderer_pre_turn1_post_turn_pairing_and_conflict_handling(tmp_path: Path) -> None:
    """Notes keeps verified/contradicted paired cleanly and demotes unpaired or ambiguous entries to unclear."""
    repo_dir = tmp_path / "repo_a"
    _init_git_repo(repo_dir, {"src/app.py": "def run():\n    return 42\n"})
    ledger = EvidenceLedger()
    val_ctx = ValidationContext(
        repo_paths={"repo_a": repo_dir},
        answers={1: "run computes and returns 42 synchronously."},
    )
    ev_repo_only = EvidenceItem(
        evidence_id="ev_repo",
        source_type="code",
        polarity="supports",
        strength="strong",
        strength_rule_id="TEST",
        target=("claim", "c1"),
        area="understanding",
        level=1,
        anchors=[CodeAnchor(repo="repo_a", path="src/app.py", start_line=1, end_line=2)],
        produced_by="verifier",
    )
    ev_ans_only = EvidenceItem(
        evidence_id="ev_ans_only",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_ans"),
        area="understanding",
        level=1,
        anchors=[AnswerAnchor(turn=1, quote="run computes and returns 42 synchronously.")],
        produced_by="grader",
        turn_index=1,
        grounding=FactGroundingResult(
            fact_id="f_ans",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    ev_paired = EvidenceItem(
        evidence_id="ev_paired",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_pair"),
        area="understanding",
        level=2,
        anchors=[
            AnswerAnchor(turn=1, quote="run computes and returns 42 synchronously."),
            CodeAnchor(repo="repo_a", path="src/app.py", start_line=1, end_line=2),
        ],
        produced_by="grader",
        turn_index=1,
        grounding=FactGroundingResult(
            fact_id="f_pair",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    assert ledger.append(ev_repo_only, val_ctx)
    assert ledger.append(ev_ans_only, val_ctx)
    assert ledger.append(ev_paired, val_ctx)

    snap = JudgmentSnapshot(
        turn_count=1,
        note_entries=[
            SnapshotNoteEntry(
                bucket="verified",
                text="Verified repo claim in repo_a.",
                dimension="claim_verification",
                project_id="p1",
                evidence_ids=["ev_repo"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Answer-only understanding claim.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_ans_only"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Paired understanding demonstration in repo_a.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_paired"],
            ),
            SnapshotNoteEntry(
                bucket="unclear",
                text="Unresolved conflict on storage scope.",
                dimension="clarification",
                project_id="p1",
                evidence_ids=[],
            ),
        ],
    )

    # Pre-turn-1 (has_answered_turn=False): repo-only verified stays in verified cleanly
    pre = render_notes(
        snapshot=JudgmentSnapshot(turn_count=0, note_entries=[snap.note_entries[0], snap.note_entries[3]]),
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=False,
    )
    _assert_matches_starter_kit_schema_keys(notes=pre.notes)
    assert len(pre.notes["verified"]) == 1
    assert pre.notes["contradicted"] == []
    assert len(pre.notes["unclear"]) == 1

    # Post-turn (has_answered_turn=True): only paired entries stay in verified; unpaired demote to unclear
    post = render_notes(
        snapshot=snap,
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=True,
    )
    _assert_matches_starter_kit_schema_keys(notes=post.notes)
    assert post.contradicted_count == 0
    assert post.verified_count == 1
    assert post.notes["verified"][0]["text"] == "Paired understanding demonstration in repo_a."
    assert post.demoted_unpaired_count == 2
    assert post.unclear_count == 3

    # Verify with official starter-kit validate._validate_notes directly (0 problems, 0 warnings)
    _cand_mod, _ref_mod, val_mod = _import_kit_validate()

    class _DummyRef:
        repo_names = {"repo_a"}

        def line_count(self, repo: str, path: str):
            return (2, None) if repo == "repo_a" and path == "src/app.py" else (None, "missing")

    problems: list[dict] = []
    warnings: list[dict] = []
    chk = val_mod._Checker(
        "notes",
        _DummyRef(),
        {1: "run computes and returns 42 synchronously."},
        problems,
        warnings,
    )
    val_mod._validate_notes(chk, post.notes, True)
    assert problems == []
    assert warnings == []


def test_report_renderer_preserves_open_boundaries_pair_fallbacks_and_null_reasons(tmp_path: Path) -> None:
    """Report preserves Inconclusive verdict, null ownership/job_fit levels, and paired skill evidence."""
    repo_dir = tmp_path / "repo_r"
    _init_git_repo(repo_dir, {"main.py": "def solve(x):\n    return x + 1\n"})
    ledger = EvidenceLedger()
    val_ctx = ValidationContext(
        repo_paths={"repo_r": repo_dir},
        jd_text="- Python\n- Technical communication\n",
        answers={
            1: "solve increments x by one cleanly.",
            2: "Answer without repository anchor on design trade-offs.",
        },
    )
    ev_u_pair = EvidenceItem(
        evidence_id="ev_u_pair",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_u"),
        area="understanding",
        level=2,
        anchors=[
            AnswerAnchor(turn=1, quote="solve increments x by one cleanly."),
            CodeAnchor(repo="repo_r", path="main.py", start_line=1, end_line=2),
        ],
        produced_by="grader",
        turn_index=1,
        grounding=FactGroundingResult(
            fact_id="f_u",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    ev_dr_unpaired = EvidenceItem(
        evidence_id="ev_dr_unpaired",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t2:f_dr"),
        area="design_reasoning",
        level=3,
        anchors=[AnswerAnchor(turn=2, quote="Answer without repository anchor on design trade-offs.")],
        produced_by="grader",
        turn_index=2,
        grounding=FactGroundingResult(
            fact_id="f_dr",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    assert ledger.append(ev_u_pair, val_ctx)
    assert ledger.append(ev_dr_unpaired, val_ctx)

    engine = JudgmentEngine()
    state = JudgmentSessionState()
    state.projects["p1"] = ProjectAssessmentContext(
        project_id="p1",
        project_name="Solver",
        repo_name="repo_r",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )
    state.understanding_assessments["p1"] = ProjectUnderstandingAssessment(
        project_id="p1",
        demonstrated_level=2,
        null_reason=None,
        supporting_link_ids=["l_u"],
        rationale="Demonstrated",
    )
    state.design_reasoning_assessments["p1"] = DesignReasoningAssessment(
        project_id="p1",
        level_3_why_status="demonstrated",
        demonstrated_level=3,
        null_reason=None,
        supporting_link_ids=["l_dr"],
        rationale="Demonstrated without repo link",
    )
    state.job_fit_assessments["req_py"] = JobFitRequirementAssessment(
        req_id="req_py",
        requirement_text="Python",
        jd_anchor=JobDescriptionAnchor(quote="Python"),
        skills=["python"],
        evidence_policy="repository_demonstrable",
        assessment_status="evidenced",
        linked_project_ids=["p1"],
        linked_evidence_ids=["ev_u_pair"],
        repo_evidence_present=True,
        answer_explanation_present=True,
        null_reason=None,
        rationale="Evidenced",
    )
    state.job_fit_assessments["req_comm"] = JobFitRequirementAssessment(
        req_id="req_comm",
        requirement_text="Technical communication",
        jd_anchor=JobDescriptionAnchor(quote="Technical communication"),
        skills=[],
        evidence_policy="non_repository",
        assessment_status="not_assessed",
        null_reason="not_assessed",
        rationale="Not probed",
    )

    from ai_interviewer.judgment.models import EvidenceClaimLink

    state.evidence_links.extend(
        [
            EvidenceClaimLink(
                link_id="l_u",
                provenance_id="prov_u",
                evidence_id="ev_u_pair",
                project_id="p1",
                dimension="project_understanding",
                epistemic_capability="component_behavior",
                structural_valid=True,
                semantic_relevance="topically_bound",
                semantic_relation="model_labeled_supports",
                contradiction_status="none",
                independence_status="unverified",
                validation_method="test",
                rationale="paired",
            ),
            EvidenceClaimLink(
                link_id="l_dr",
                provenance_id="prov_dr",
                evidence_id="ev_dr_unpaired",
                project_id="p1",
                dimension="design_reasoning",
                epistemic_capability="candidate_understanding",
                structural_valid=True,
                semantic_relevance="topically_bound",
                semantic_relation="model_labeled_supports",
                contradiction_status="none",
                independence_status="self_reported_only",
                validation_method="test",
                rationale="unpaired",
            ),
        ]
    )

    j_res = engine.finalize_judgment(state)
    rendered = render_report(
        judgment=j_res,
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=True,
        turn_count=2,
        brief_projects=[{"name": "Solver", "repo": "repo_r"}],
    )
    rep = rendered.report
    _assert_matches_starter_kit_schema_keys(report=rep)

    assert rep["verdict"] == "Inconclusive"
    assert rep["projects"] == [
        {"name": "Solver", "repo": "repo_r", "verdict": "Inconclusive", "evidence": []}
    ]
    assert rep["skills"]["ownership"] == {"level": None, "evidence": []}
    # Understanding has paired repo+answer evidence -> level 2 preserved
    assert rep["skills"]["understanding"]["level"] == 2
    assert {ev["type"] for ev in rep["skills"]["understanding"]["evidence"]} == {"answer", "code"}
    # Design reasoning lacks repo evidence -> falls back to null conservatively (0 pair warnings!)
    assert rep["skills"]["design_reasoning"] == {"level": None, "evidence": []}
    assert "insufficient paired repository/conversation evidence" in rep["summary"]
    # Job fit preserves flat requirements with level=None and JD/linked evidence
    assert len(rep["job_fit"]) == 2
    assert all(jf["level"] is None for jf in rep["job_fit"])
    assert [jf["assessment_status"] for jf in rep["job_fit"]] == ["not_assessed", "evidenced"]
    assert rep["job_fit"][0]["evidence"] == [
        {"type": "job_description", "quote": "Technical communication"}
    ]
    assert any(ev["type"] == "job_description" for ev in rep["job_fit"][1]["evidence"])
    # Heuristics remain unmeasured placeholders
    assert len(rep["heuristics"]) >= 1
    assert all(not is_measured_record(h) for h in rep["heuristics"])


def test_t52_copilot_e2e_zero_turn_multi_project_validate_py_and_determinism(tmp_path: Path) -> None:
    """Validate real AuthentIQCopilot notes() & report() on 0-turn and multi-turn candidates."""
    cand_mod, ref_mod, val_mod = _import_kit_validate()

    def _run_interview(candidate_id: str, mode: str, tag: str, num_turns: int) -> tuple[dict, dict, dict, dict]:
        cand_obj = cand_mod.load_candidate(str(CANDIDATES_DIR / candidate_id))
        run_dir = tmp_path / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        data_dir, ref_dir = cand_mod.prepare_run_folder(cand_obj, str(run_dir))
        params = cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode=mode)

        cp = AuthentIQCopilot()
        brief = cp.start(**params)
        calls: list[dict[str, Any]] = [
            {"method": "start", "params": params, "result": brief, "error": None}
        ]
        notes_pre = cp.notes()
        calls.append({"method": "notes", "params": {}, "result": notes_pre, "error": None})

        for _ in range(num_turns):
            sug = cp.suggest()
            calls.append({"method": "suggest", "params": {}, "result": sug, "error": None})
            if sug["question"] is None:
                break
            asked_res = cp.asked(sug["question"])
            calls.append(
                {"method": "asked", "params": {"question": sug["question"]}, "result": asked_res, "error": None}
            )
            ans = (
                f"In {sug.get('project') or 'this project'}, input requests are validated first "
                "and persisted with deterministic module boundaries."
            )
            fb = cp.record(ans)
            calls.append({"method": "record", "params": {"candidate_answer": ans}, "result": fb, "error": None})
            notes_post = cp.notes()
            calls.append({"method": "notes", "params": {}, "result": notes_post, "error": None})

        rep = cp.report()
        calls.append({"method": "report", "params": {}, "result": rep, "error": None})

        ref_obj = ref_mod.Reference(str(run_dir))
        problems, warnings = val_mod.validate_transcript({"calls": calls}, ref_obj)
        assert problems == [], f"Problems for {candidate_id}/{mode}: {problems}"
        assert warnings == [], f"Warnings for {candidate_id}/{mode}: {warnings}"
        _assert_matches_starter_kit_schema_keys(notes=notes_pre, report=rep)
        return brief, notes_pre, notes_post if num_turns > 0 else notes_pre, rep

    # 1. Zero-turn interview on multi-project candidate_01
    b0, n0_pre, _, r0 = _run_interview("candidate_01", "copilot", "c01_zero", 0)
    assert r0["verdict"] == "Inconclusive"
    assert r0["skills"]["ownership"] == {"level": None, "evidence": []}
    assert r0["skills"]["understanding"] == {"level": None, "evidence": []}
    assert r0["skills"]["design_reasoning"] == {"level": None, "evidence": []}
    assert [p["name"] for p in r0["projects"]] == [p["name"] for p in b0["projects"]]
    assert "not_assessed" in r0["summary"]
    assert n0_pre["contradicted"] == []

    # 2. Multi-turn determinism across two identical ai_only runs on candidate_06 (failed build, multi-project)
    b6_a, n6_pre_a, n6_post_a, r6_a = _run_interview("candidate_06", "ai_only", "c06_a", 4)
    b6_b, n6_pre_b, n6_post_b, r6_b = _run_interview("candidate_06", "ai_only", "c06_b", 4)
    assert b6_a == b6_b
    assert n6_pre_a == n6_pre_b
    assert n6_post_a == n6_post_b
    assert r6_a == r6_b
    assert r6_a["verdict"] == "Inconclusive"
    assert [p["name"] for p in r6_a["projects"]] == [p["name"] for p in b6_a["projects"]]
    assert all(p["verdict"] == "Inconclusive" for p in r6_a["projects"])
    assert r6_a["skills"]["ownership"] == {"level": None, "evidence": []}
    assert all(jf["level"] is None for jf in r6_a["job_fit"])
    assert all(not is_measured_record(h) for h in r6_a["heuristics"])

    # 3. Copilot mode multi-turn on candidate_02
    _b2, _n2_pre, _n2_post, r2 = _run_interview("candidate_02", "copilot", "c02_cop", 4)
    assert r2["verdict"] == "Inconclusive"
    assert r2["skills"]["ownership"] == {"level": None, "evidence": []}


def test_t52_answer_integrity_five_cases_and_demo_script_placeholder_guard(tmp_path: Path) -> None:
    """Placeholder, empty, generic, and question-echo answers cannot produce non-null skill levels."""
    from ai_interviewer.evaluator import grade_answer
    from ai_interviewer.llm_gateway.gateway import LLMGateway
    from ai_interviewer.llm_gateway.prompts import BuiltPrompt
    from ai_interviewer.llm_gateway.runtime import GenerationConfig, MockLLMRuntime, RawGeneration

    cand_mod, ref_mod, val_mod = _import_kit_validate()

    # Over-eager MT-08 responder returning covered + specific_correct regardless of answer text
    def _over_eager(prompt: BuiltPrompt, _cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            import re

            fids = re.findall(r'label="checklist\[\d+\]:([^"]+)"', prompt.user_content)
            payload = {
                "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fids],
                "specificity": "specific_correct",
                "manipulation_flags": [],
            }
            return RawGeneration(text=json.dumps(payload), finish_reason="stop")
        return RawGeneration(text='{"assertions": []}', finish_reason="stop")

    rec = AskedTurnRecord(
        turn_index=1,
        asked_text="How does selfchat store messages and index tags?",
        source="suggested_verbatim",
        matched_pq_id="pq_1",
        suggested_text="How does selfchat store messages and index tags?",
        similarity=1.0,
        h02_calibrated=False,
        topic_changed=False,
        classification_scope="technical_mapped",
        mapped_project_id="p1",
        mapped_area="understanding",
        mapped_level=2,
        grounding_mode="repo_grounded",
        checklist_mode="reused_suggested",
        expected_facts=[
            ExpectedFact(
                fact_id="f_u2",
                text="Explain entry/start behavior and downstream handling.",
                required=True,
                grounding=FactGroundingResult(
                    fact_id="f_u2",
                    structural_valid=True,
                    structural_status="valid",
                    semantic_status="supported",
                    assessable=True,
                    full_coverage_allowed=True,
                    validation_method="deterministic_template",
                ),
            )
        ],
    )
    for bad_answer in (
        "Placeholder answer 2. Replace this with what the candidate said.",
        "",
        "Yes, I did that.",
        "How does selfchat store messages and index tags?",
    ):
        g_mock = grade_answer(rec, bad_answer, gateway=LLMGateway(runtime=MockLLMRuntime()))
        assert all(fr.status == "absent" for fr in g_mock.output.fact_results)
        assert g_mock.output.specificity != "specific_correct"

        g_eager = grade_answer(rec, bad_answer, gateway=LLMGateway(runtime=MockLLMRuntime(responder=_over_eager)))
        assert all(fr.status == "absent" for fr in g_eager.output.fact_results)
        assert g_eager.output.specificity != "specific_correct"

    g_substantive = grade_answer(
        rec,
        "Messages are persisted as append-only JSON lines in store.py and find_tags parses #tag tokens.",
        gateway=LLMGateway(runtime=MockLLMRuntime(responder=_over_eager)),
    )
    assert [fr.status for fr in g_substantive.output.fact_results] == ["covered"]
    assert g_substantive.output.specificity == "specific_correct"

    def _run_c01_with_answers(tag: str, answers: list[str]) -> tuple[dict, dict, list, list]:
        cand_obj = cand_mod.load_candidate(str(CANDIDATES_DIR / "candidate_01"))
        run_dir = tmp_path / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        data_dir, _ = cand_mod.prepare_run_folder(cand_obj, str(run_dir))
        params = cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode="ai_only")
        cp = AuthentIQCopilot()
        brief = cp.start(**params)
        calls: list[dict[str, Any]] = [
            {"method": "start", "params": params, "result": brief, "error": None}
        ]
        last_notes = cp.notes()
        for idx, ans in enumerate(answers):
            sug = cp.suggest()
            calls.append({"method": "suggest", "params": {}, "result": sug, "error": None})
            assert sug["question"] is not None
            # For the question-echo case, pass the exact asked question back as the answer
            actual_ans = sug["question"] if ans == "__ECHO_QUESTION__" else ans
            asked_res = cp.asked(sug["question"])
            calls.append({"method": "asked", "params": {"question": sug["question"]}, "result": asked_res, "error": None})
            fb = cp.record(actual_ans)
            calls.append({"method": "record", "params": {"candidate_answer": actual_ans}, "result": fb, "error": None})
            last_notes = cp.notes()
            calls.append({"method": "notes", "params": {}, "result": last_notes, "error": None})
            assert len(fb["assessment"]) > 0 and idx >= 0
        rep = cp.report()
        calls.append({"method": "report", "params": {}, "result": rep, "error": None})
        ref_obj = ref_mod.Reference(str(run_dir))
        problems, warnings = val_mod.validate_transcript({"calls": calls}, ref_obj)
        _assert_matches_starter_kit_schema_keys(notes=last_notes, report=rep)
        return last_notes, rep, problems, warnings

    # Case 1..4 on full AuthentIQCopilot: NEVER emit verified skill demonstration or non-null level
    for case_tag, bad_ans in (
        ("case_placeholder", "Placeholder answer 2. Replace this with what the candidate said."),
        ("case_empty", ""),
        ("case_generic", "Yes, I did that."),
        ("case_echo", "__ECHO_QUESTION__"),
    ):
        notes_bad, rep_bad, p_bad, w_bad = _run_c01_with_answers(case_tag, [bad_ans, bad_ans, bad_ans])
        assert p_bad == [] and w_bad == []
        assert notes_bad["verified"] == [], f"{case_tag} leaked verified note: {notes_bad['verified']}"
        assert notes_bad["contradicted"] == []
        assert rep_bad["skills"]["understanding"] == {"level": None, "evidence": []}
        assert rep_bad["skills"]["design_reasoning"] == {"level": None, "evidence": []}
        assert rep_bad["skills"]["ownership"] == {"level": None, "evidence": []}

    # Case 5: Even a substantive answer cannot earn assessment under the mock runtime.
    sub_ans = (
        "Input lines are persisted sequentially via store.py JSON-lines storage while find_tags "
        "scans message text with regex tokens and updates state atomically."
    )
    notes_sim, rep_sim, p_sim, w_sim = _run_c01_with_answers("case_substantive", [sub_ans, sub_ans])
    assert p_sim == [] and w_sim == []
    assert notes_sim["verified"] == []
    assert rep_sim["summary"].startswith("SIMULATION ONLY — mock runtime")
    assert rep_sim["skills"]["understanding"] == {"level": None, "evidence": []}
    assert rep_sim["skills"]["design_reasoning"] == {"level": None, "evidence": []}
    assert rep_sim["skills"]["ownership"] == {"level": None, "evidence": []}


def test_t52_scoped_pairing_blocks_cross_project_and_unlinked_pairs(tmp_path: Path) -> None:
    """Merely having one unrelated code anchor and one answer anchor must not form a valid pair."""
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    _init_git_repo(repo_a, {"a.py": "def fn_a():\n    return 1\n"})
    _init_git_repo(repo_b, {"b.py": "def fn_b():\n    return 2\n"})

    ledger = EvidenceLedger()
    val_ctx = ValidationContext(
        repo_paths={"repo_a": repo_a, "repo_b": repo_b},
        answers={1: "fn_a validates payload before writing state."},
    )
    ev_ans_p1 = EvidenceItem(
        evidence_id="ev_ans_p1",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f1"),
        area="understanding",
        level=2,
        anchors=[AnswerAnchor(turn=1, quote="fn_a validates payload before writing state.")],
        produced_by="grader",
        turn_index=1,
        grounding=FactGroundingResult(
            fact_id="f1",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    ev_code_p2 = EvidenceItem(
        evidence_id="ev_code_p2",
        source_type="code",
        polarity="supports",
        strength="strong",
        strength_rule_id="TEST",
        target=("claim", "c_p2"),
        area="understanding",
        level=1,
        anchors=[CodeAnchor(repo="repo_b", path="b.py", start_line=1, end_line=2)],
        produced_by="verifier",
    )
    ev_code_p1 = EvidenceItem(
        evidence_id="ev_code_p1",
        source_type="code",
        polarity="supports",
        strength="strong",
        strength_rule_id="TEST",
        target=("claim", "c_p1"),
        area="understanding",
        level=1,
        anchors=[CodeAnchor(repo="repo_a", path="a.py", start_line=1, end_line=2)],
        produced_by="verifier",
    )
    assert ledger.append(ev_ans_p1, val_ctx)
    assert ledger.append(ev_code_p2, val_ctx)
    assert ledger.append(ev_code_p1, val_ctx)

    ctx_p1 = ProjectAssessmentContext(
        project_id="p1",
        project_name="ProjA",
        repo_name="repo_a",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )
    ctx_unmatched = ProjectAssessmentContext(
        project_id="p_unmatched",
        project_name="UnmatchedProj",
        repo_name=None,
        match_status="unmatched",
        relevance_state="unmatched",
        build_status="unknown",
        evidence_quality_note="unmatched",
    )

    # 1. Notes: p1 (repo_a) with [ev_ans_p1, ev_code_p2] (cross-project!) AND [ev_ans_p1, ev_code_p1] (separate items!) -> demoted!
    snap = JudgmentSnapshot(
        turn_count=1,
        project_contexts=[ctx_p1, ctx_unmatched],
        note_entries=[
            SnapshotNoteEntry(
                bucket="verified",
                text="Cross-project unpaired claim.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_ans_p1", "ev_code_p2"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Unlinked separate repo and answer items.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_ans_p1", "ev_code_p1"],
            ),
        ],
    )
    rendered_notes = render_notes(
        snapshot=snap,
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=True,
    )
    assert rendered_notes.notes["verified"] == []
    assert rendered_notes.demoted_unpaired_count == 2
    assert len(rendered_notes.notes["unclear"]) == 2

    # 2. Report: unmatched project with cross-repo CodeAnchor cannot emit a non-null skill level
    from ai_interviewer.judgment.models import EvidenceClaimLink, JudgmentResult, OwnershipAggregationResult
    from ai_interviewer.models import Verdict

    j_res = JudgmentResult(
        projects=[ctx_unmatched],
        understanding_assessments=[
            ProjectUnderstandingAssessment(
                project_id="p_unmatched",
                demonstrated_level=2,
                null_reason=None,
                supporting_link_ids=["l_cross"],
                rationale="synthetic cross-repo test",
            )
        ],
        candidate_understanding=CandidateSkillAssessment(
            area="understanding",
            internal_level=2,
            external_level=2,
            null_reason=None,
            assessed_project_ids=["p_unmatched"],
            supporting_link_ids=["l_cross"],
            evidence_ids=["ev_ans_p1", "ev_code_p2"],
            rationale="mixed synthetic test",
        ),
        evidence_links=[
            EvidenceClaimLink(
                link_id="l_cross",
                provenance_id="prov_x",
                evidence_id="ev_code_p2",
                project_id="p_unmatched",
                dimension="project_understanding",
                epistemic_capability="component_behavior",
                structural_valid=True,
                semantic_relevance="topically_bound",
                semantic_relation="model_labeled_supports",
                contradiction_status="none",
                independence_status="unverified",
                validation_method="test",
                rationale="cross repo",
            )
        ],
        ownership_aggregation=OwnershipAggregationResult(rationale="open"),
        verdict=Verdict(verdict="Inconclusive", reason="open"),
    )
    rep = render_report(
        judgment=j_res,
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=True,
        turn_count=1,
        brief_projects=[{"name": "UnmatchedProj", "repo": None}],
    ).report
    assert rep["skills"]["understanding"] == {"level": None, "evidence": []}


def test_copilot_report_preserves_custom_heuristic_registry_and_default_status(tmp_path: Path) -> None:
    """AuthentIQCopilot.report() preserves injected custom HeuristicRegistry without marking measured."""
    from ai_interviewer.registry import HeuristicDefinition, HeuristicRegistry

    repo_dir = tmp_path / "mini_repo"
    _init_git_repo(repo_dir, {"app.py": "def main():\n    return 1\n"})
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("# Projects\n## MiniApp\n- Built app.py\n", encoding="utf-8")
    resume_pdf = tmp_path / "resume.pdf"
    resume_pdf.write_bytes(b"%PDF-1.4\n")
    jd_md = tmp_path / "job_description.md"
    jd_md.write_text("# Requirements\n- Python\n", encoding="utf-8")
    build_log = tmp_path / "build.log"
    build_log.write_text("ok\n", encoding="utf-8")
    run_out = tmp_path / "run_output.txt"
    run_out.write_text("ok\n", encoding="utf-8")
    params = {
        "resume": {"pdf_path": str(resume_pdf), "text_path": str(resume_txt)},
        "repos": [{"name": "mini_repo", "url": "https://gitforge.example/u/mini_repo", "path": str(repo_dir)}],
        "job_description": {"path": str(jd_md)},
        "build_results": [
            {
                "repo": "mini_repo",
                "status": "success",
                "environment": "python:3.11",
                "build_command": "python -m py_compile app.py",
                "build_exit_code": 0,
                "build_log_path": str(build_log),
                "run_command": "python app.py",
                "run_exit_code": 0,
                "run_output_path": str(run_out),
            }
        ],
        "mode": "copilot",
    }

    custom_entries = (
        HeuristicDefinition(
            heuristic_id="H-01",
            name="Custom Repository Match",
            raw_signal="Custom signal",
            threshold="TBD-custom",
            verdict_effect="Custom effect",
            source="Custom-Test-Registry",
            calibrated=False,
            optional=False,
        ),
        HeuristicDefinition(
            heuristic_id="H-03",
            name="Custom Bulk Commit",
            raw_signal="Custom commit share",
            threshold="TBD-bulk",
            verdict_effect="Custom bulk effect",
            source="Custom-Test-Registry",
            calibrated=False,
            optional=False,
        ),
    )
    custom_reg = HeuristicRegistry(definitions=custom_entries)

    cp_custom = AuthentIQCopilot(heuristic_registry=custom_reg)
    cp_custom.start(**params)
    rep_custom = cp_custom.report()

    _assert_matches_starter_kit_schema_keys(report=rep_custom)
    assert [h["name"] for h in rep_custom["heuristics"]] == [
        "Custom Repository Match",
        "Custom Bulk Commit",
    ]
    assert all(h["source"] == "Custom-Test-Registry" for h in rep_custom["heuristics"])
    assert all(not is_measured_record(h) for h in rep_custom["heuristics"])

    # Default registry behavior remains unchanged
    cp_default = AuthentIQCopilot()
    cp_default.start(**params)
    rep_default = cp_default.report()
    assert len(rep_default["heuristics"]) > 2
    assert all(not is_measured_record(h) for h in rep_default["heuristics"])


def test_cross_item_evidence_pairing_in_notes_and_report(tmp_path: Path) -> None:
    """Separate repo & answer EvidenceItems pair ONLY via valid explicit same-project/scope links."""
    from ai_interviewer.judgment.models import EvidenceClaimLink, JudgmentResult, OwnershipAggregationResult
    from ai_interviewer.models import Verdict

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    _init_git_repo(repo_a, {"app.py": "def handle():\n    return 1\n"})
    _init_git_repo(repo_b, {"other.py": "def other():\n    return 2\n"})

    ledger = EvidenceLedger()
    val_ctx = ValidationContext(
        repo_paths={"repo_a": repo_a, "repo_b": repo_b},
        answers={1: "handle validates inputs and returns 1."},
    )
    ev_repo_a = EvidenceItem(
        evidence_id="ev_repo_a",
        source_type="code",
        polarity="supports",
        strength="strong",
        strength_rule_id="TEST",
        target=("project", "p1"),
        area="understanding",
        level=2,
        anchors=[CodeAnchor(repo="repo_a", path="app.py", start_line=1, end_line=2)],
        produced_by="verifier",
    )
    ev_repo_b = EvidenceItem(
        evidence_id="ev_repo_b",
        source_type="code",
        polarity="supports",
        strength="strong",
        strength_rule_id="TEST",
        target=("project", "p2"),
        area="understanding",
        level=2,
        anchors=[CodeAnchor(repo="repo_b", path="other.py", start_line=1, end_line=2)],
        produced_by="verifier",
    )
    ev_ans = EvidenceItem(
        evidence_id="ev_ans",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f1"),
        area="understanding",
        level=2,
        anchors=[AnswerAnchor(turn=1, quote="handle validates inputs and returns 1.")],
        produced_by="grader",
        turn_index=1,
        grounding=FactGroundingResult(
            fact_id="f_ans",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    ev_same_item = EvidenceItem(
        evidence_id="ev_same_item",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_same"),
        area="understanding",
        level=2,
        anchors=[
            AnswerAnchor(turn=1, quote="handle validates inputs and returns 1."),
            CodeAnchor(repo="repo_a", path="app.py", start_line=1, end_line=2),
        ],
        produced_by="grader",
        turn_index=1,
        grounding=FactGroundingResult(
            fact_id="f_same",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    assert ledger.append(ev_repo_a, val_ctx)
    assert ledger.append(ev_repo_b, val_ctx)
    assert ledger.append(ev_ans, val_ctx)
    assert ledger.append(ev_same_item, val_ctx)

    ctx_p1 = ProjectAssessmentContext(
        project_id="p1",
        project_name="ProjA",
        repo_name="repo_a",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )

    def _mk_link(
        lid: str,
        ev_id: str,
        *,
        pid: str = "p1",
        scope: str | None = "scope_1",
        valid: bool = True,
    ) -> EvidenceClaimLink:
        return EvidenceClaimLink(
            link_id=lid,
            provenance_id=f"prov_{lid}",
            evidence_id=ev_id,
            project_id=pid,
            contribution_scope=scope,
            dimension="project_understanding",
            epistemic_capability="component_behavior",
            structural_valid=valid,
            semantic_relevance="topically_bound",
            semantic_relation="model_labeled_supports",
            contradiction_status="none",
            independence_status="unverified",
            validation_method="test",
            rationale="test link",
        )

    l_repo_a = _mk_link("l_ra", "ev_repo_a", scope="scope_1")
    l_ans_s1 = _mk_link("l_ans_s1", "ev_ans", scope="scope_1")
    l_ans_s2 = _mk_link("l_ans_s2", "ev_ans", scope="scope_2")
    l_repo_b = _mk_link("l_rb", "ev_repo_b", pid="p1", scope="scope_1")
    l_invalid = _mk_link("l_inv", "ev_ans", scope="scope_1", valid=False)
    l_same = _mk_link("l_same", "ev_same_item", scope="scope_same")

    # 1. Notes: valid linked separate items (with duplicate IDs) pair; cross-project, unlinked,
    # incompatible scope, and invalid link fail to pair; same-item remains compatible.
    snap = JudgmentSnapshot(
        turn_count=1,
        project_contexts=[ctx_p1],
        evidence_links=[l_repo_a, l_ans_s1, l_ans_s2, l_repo_b, l_invalid, l_same],
        note_entries=[
            SnapshotNoteEntry(
                bucket="verified",
                text="Valid cross-item pair.",
                dimension="project_understanding",
                project_id="p1",
                contribution_scope="scope_1",
                evidence_ids=["ev_repo_a", "ev_ans", "ev_ans"],
                link_ids=["l_ra", "l_ans_s1", "l_ra"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Cross-project repo_b with p1 answer.",
                dimension="project_understanding",
                project_id="p1",
                contribution_scope="scope_1",
                evidence_ids=["ev_repo_b", "ev_ans"],
                link_ids=["l_rb", "l_ans_s1"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Same-project without explicit link_ids.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_repo_a", "ev_ans"],
                link_ids=[],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Incompatible contribution scopes.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_repo_a", "ev_ans"],
                link_ids=["l_ra", "l_ans_s2"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Invalid structural link.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_repo_a", "ev_ans"],
                link_ids=["l_ra", "l_inv"],
            ),
            SnapshotNoteEntry(
                bucket="verified",
                text="Same-item pair.",
                dimension="project_understanding",
                project_id="p1",
                evidence_ids=["ev_same_item"],
                link_ids=["l_same"],
            ),
        ],
    )
    notes_res = render_notes(
        snapshot=snap,
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=True,
    )
    assert [e["text"] for e in notes_res.notes["verified"]] == [
        "Valid cross-item pair.",
        "Same-item pair.",
    ]
    assert notes_res.demoted_unpaired_count == 4

    # 2. Report: valid cross-item pair preserves level=2; incompatible scope / invalid anchor -> null
    def _run_report(links: list[EvidenceClaimLink], sup_ids: list[str], ctx_override=None) -> dict[str, Any]:
        jr = JudgmentResult(
            projects=[ctx_p1],
            understanding_assessments=[
                ProjectUnderstandingAssessment(
                    project_id="p1",
                    demonstrated_level=2,
                    null_reason=None,
                    supporting_link_ids=sup_ids,
                    rationale="test",
                )
            ],
            candidate_understanding=CandidateSkillAssessment(
                area="understanding",
                internal_level=2,
                external_level=2,
                null_reason=None,
                assessed_project_ids=["p1"],
                supporting_link_ids=sup_ids,
                evidence_ids=["ev_repo_a", "ev_ans"],
                rationale="test",
            ),
            evidence_links=links,
            ownership_aggregation=OwnershipAggregationResult(rationale="open"),
            verdict=Verdict(verdict="Inconclusive", reason="open"),
        )
        return render_report(
            judgment=jr,
            ledger=ledger,
            validation_context=ctx_override or val_ctx,
            has_answered_turn=True,
            turn_count=1,
            brief_projects=[{"name": "ProjA", "repo": "repo_a"}],
        ).report

    rep_ok = _run_report([l_repo_a, l_ans_s1], ["l_ra", "l_ans_s1", "l_ra"])
    assert rep_ok["skills"]["understanding"]["level"] == 2
    assert {e["type"] for e in rep_ok["skills"]["understanding"]["evidence"]} == {"code", "answer"}

    rep_mismatch_scope = _run_report([l_repo_a, l_ans_s2], ["l_ra", "l_ans_s2"])
    assert rep_mismatch_scope["skills"]["understanding"] == {"level": None, "evidence": []}

    # Unresolved answer anchor in ValidationContext -> falls back to null
    val_ctx_no_ans = ValidationContext(repo_paths={"repo_a": repo_a, "repo_b": repo_b}, answers={})
    rep_bad_anchor = _run_report([l_repo_a, l_ans_s1], ["l_ra", "l_ans_s1"], ctx_override=val_ctx_no_ans)
    assert rep_bad_anchor["skills"]["understanding"] == {"level": None, "evidence": []}

