"""Unit and contract tests for harness_adapter, mapper, and AuthentIQCopilot (T-1.5)."""

from __future__ import annotations

import inspect
import json
import sys
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.harness_adapter.mapper import (
    ensure_json_safe,
    map_area_assessment_to_external,
    map_claim_state,
    map_internal_level,
    map_job_fit_to_external,
    sanitize_single_line,
    validate_brief_payload,
    validate_feedback_payload,
    validate_notes_payload,
    validate_ranking_payload,
    validate_report_payload,
    validate_suggestion_payload,
)
from ai_interviewer.models import (
    AreaAssessment,
    JobDescriptionAnchor,
    JobFitScore,
    EvidenceItem,
)
from ai_interviewer.state_evidence import InvalidStateTransitionError

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
SAMPLE_RUN_DIR = STARTER_KIT_DIR / "examples" / "sample_run"


def _import_kit_modules():
    """Import starter-kit harness modules without writing bytecode into starter-kit/."""
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import limits, systems, validate

        return limits, systems, validate
    finally:
        sys.dont_write_bytecode = prev


def _sample_start_params(tmp_path: Path) -> dict:
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("Built sample project.", encoding="utf-8")
    jd_md = tmp_path / "job_description.md"
    jd_md.write_text("# Requirements\n- Python\n", encoding="utf-8")
    return {
        "resume": {"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        "repos": [],
        "job_description": {"path": str(jd_md)},
        "build_results": [],
        "mode": "copilot",
    }


def test_copilot_exposes_exact_seven_method_signatures() -> None:
    """AuthentIQCopilot exposes all seven organiser methods with matching parameter names."""
    copilot = AuthentIQCopilot()
    expected = {
        "start": ["resume", "repos", "job_description", "build_results", "mode"],
        "suggest": [],
        "asked": ["question"],
        "record": ["candidate_answer"],
        "notes": [],
        "report": [],
        "rank": ["job_description", "reports"],
    }
    for name, params in expected.items():
        fn = getattr(copilot, name, None)
        assert callable(fn)
        assert list(inspect.signature(fn).parameters.keys()) == params


def test_internal_to_external_mappings_and_single_line_rules() -> None:
    """Verify 0->null, unclear->unverifiable, single-line sanitization, and required keys."""
    assert map_internal_level(0) is None
    assert map_internal_level(1) == 1
    assert map_internal_level(4) == 4
    with pytest.raises(TypeError):
        map_internal_level(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        map_internal_level(5)

    assert map_claim_state("unclear") == "unverifiable"
    assert map_claim_state("verified") == "verified"
    assert map_claim_state("contradicted") == "contradicted"

    skill_null = map_area_assessment_to_external(AreaAssessment(area="ownership", internal_level=0))
    assert skill_null == {"level": None, "evidence": []}

    ev = EvidenceItem(
        evidence_id="ev_jf",
        source_type="job_description",
        polarity="supports",
        strength="moderate",
        strength_rule_id="R1",
        target=("requirement", "req_1"),
        area="job_fit",
        level=2,
        anchors=[JobDescriptionAnchor(quote="Python")],
        produced_by="test",
    )
    jf = map_job_fit_to_external(
        JobFitScore(
            req_id="req_1",
            requirement="Python",
            jd_quote="Python",
            internal_level=2,
            verified=True,
            evidence_ids=["ev_jf"],
        ),
        evidence_items=[ev],
    )
    assert jf == {
        "requirement": "Python",
        "level": 2,
        "evidence": [{"type": "job_description", "quote": "Python"}],
    }

    assert sanitize_single_line("Line 1\r\nLine 2\t!") == "Line 1 Line 2 !"
    with pytest.raises(ValidationError):
        validate_suggestion_payload({"question": "Line1\nLine2", "reason": "ok"})
    with pytest.raises(ValidationError):
        validate_ranking_payload({"ranking": [{"candidate": "c1", "reason": "a\rb"}]})

    # follow_up key must be preserved even when None; question key preserved even when None
    fb = validate_feedback_payload({"assessment": "Recorded.", "follow_up": None})
    assert "follow_up" in fb and fb["follow_up"] is None
    sg = validate_suggestion_payload({"question": None, "reason": "No more questions."})
    assert "question" in sg and sg["question"] is None


def test_sample_run_fixtures_validate_against_mapper_validators() -> None:
    """Organiser sample_run JSON outputs validate cleanly through mapper validators."""
    brief = json.loads((SAMPLE_RUN_DIR / "brief.json").read_text(encoding="utf-8"))
    notes = json.loads((SAMPLE_RUN_DIR / "notes.json").read_text(encoding="utf-8"))
    report = json.loads((SAMPLE_RUN_DIR / "report.json").read_text(encoding="utf-8"))
    transcript = json.loads((SAMPLE_RUN_DIR / "transcript.json").read_text(encoding="utf-8"))

    assert validate_brief_payload(brief) == brief
    assert validate_notes_payload(notes) == notes
    assert validate_report_payload(report) == report

    for call in transcript["calls"]:
        if call["method"] == "suggest":
            assert validate_suggestion_payload(call["result"]) == call["result"]
        elif call["method"] == "record":
            assert validate_feedback_payload(call["result"]) == call["result"]


def test_class_system_worker_thread_lifecycle_and_validate_py_parity(tmp_path: Path) -> None:
    """ClassSystem dispatches on worker thread; full interview passes validate.py cleanly."""
    limits, systems, validate = _import_kit_modules()

    class DummyRef:
        repo_names = set()

        def resume_text(self) -> str:
            return "Built sample project."

        def job_description_text(self) -> str:
            return "# Requirements\n- Python\n"

    # Copilot mode with interviewer's own question and empty answer
    copilot = AuthentIQCopilot()
    creator_thread_id = threading.get_ident()
    worker_thread_ids: set[int] = set()

    orig_start = copilot.start

    def _wrapped_start(**kwargs):
        worker_thread_ids.add(threading.get_ident())
        return orig_start(**kwargs)

    copilot.start = _wrapped_start  # type: ignore[method-assign]
    sys_obj = systems.ClassSystem(copilot=copilot)
    try:
        start_params = _sample_start_params(tmp_path)
        brief, _, _ = sys_obj.call("start", start_params, limits.START_LIMIT_SECONDS, False)
        notes0, _, _ = sys_obj.call("notes", {}, limits.CALL_LIMIT_SECONDS, False)
        sugg1, _, _ = sys_obj.call("suggest", {}, limits.CALL_LIMIT_SECONDS, False)
        asked1, _, _ = sys_obj.call(
            "asked", {"question": "What does your project do?"}, limits.CALL_LIMIT_SECONDS, False
        )
        fb1, _, _ = sys_obj.call("record", {"candidate_answer": ""}, limits.CALL_LIMIT_SECONDS, False)
        notes1, _, _ = sys_obj.call("notes", {}, limits.CALL_LIMIT_SECONDS, False)
        rep, _, _ = sys_obj.call("report", {}, limits.CALL_LIMIT_SECONDS, False)
    finally:
        sys_obj.stop()

    assert worker_thread_ids and creator_thread_id not in worker_thread_ids
    assert sugg1["question"] is None
    assert asked1 == {}
    assert "Simulation only" in fb1["assessment"]
    assert fb1["follow_up"] is None
    assert rep["verdict"] == "Inconclusive"
    assert rep["skills"]["ownership"] == {"level": None, "evidence": []}

    transcript = {
        "calls": [
            {"method": "start", "params": start_params, "result": brief, "error": None},
            {"method": "notes", "params": {}, "result": notes0, "error": None},
            {"method": "suggest", "params": {}, "result": sugg1, "error": None},
            {"method": "asked", "params": {"question": "What does your project do?"}, "result": asked1, "error": None},
            {"method": "record", "params": {"candidate_answer": ""}, "result": fb1, "error": None},
            {"method": "notes", "params": {}, "result": notes1, "error": None},
            {"method": "report", "params": {}, "result": rep, "error": None},
        ]
    }
    problems, warnings = validate.validate_transcript(transcript, DummyRef())
    assert problems == []
    assert warnings == []


def test_ai_only_and_zero_turn_report_valid(tmp_path: Path) -> None:
    """AI-only mode returns question=None cleanly; 0-turn report passes validate.py."""
    _limits, _systems, validate = _import_kit_modules()

    class DummyRef:
        repo_names = set()

        def resume_text(self) -> str:
            return "Built sample project."

        def job_description_text(self) -> str:
            return "# Requirements\n- Python\n"

    copilot = AuthentIQCopilot()
    params = _sample_start_params(tmp_path)
    params["mode"] = "ai_only"

    brief = copilot.start(**params)
    sugg = copilot.suggest()
    assert sugg["question"] is None
    rep = copilot.report()

    transcript = {
        "calls": [
            {"method": "start", "params": params, "result": brief, "error": None},
            {"method": "suggest", "params": {}, "result": sugg, "error": None},
            {"method": "report", "params": {}, "result": rep, "error": None},
        ]
    }
    problems, warnings = validate.validate_transcript(transcript, DummyRef())
    assert problems == []
    assert warnings == []


def test_missing_files_degrade_cleanly_and_invalid_state_preserves_state(tmp_path: Path) -> None:
    """Unreadable resume/JD paths degrade safely; invalid state calls do not corrupt state."""
    copilot = AuthentIQCopilot()

    # Calling suggest/notes/report before start fails cleanly
    with pytest.raises(InvalidStateTransitionError):
        copilot.suggest()
    with pytest.raises(InvalidStateTransitionError):
        copilot.notes()

    brief = copilot.start(
        resume={"pdf_path": str(tmp_path / "missing.pdf"), "text_path": str(tmp_path / "missing.txt")},
        repos=[],
        job_description={"path": str(tmp_path / "missing_jd.md")},
        build_results=[],
        mode="copilot",
    )
    assert brief["projects"] == []

    copilot.suggest()
    # Invalid multiline question in asked() must NOT increment turn or change state
    with pytest.raises(ValueError, match="single-line"):
        copilot.asked("Line 1\nLine 2")
    assert copilot._adapter._state_machine.turn == 0  # noqa: SLF001

    copilot.asked("Valid question?")
    # notes() is forbidden between asked() and record()
    with pytest.raises(InvalidStateTransitionError):
        copilot.notes()
    # Valid record still succeeds after rejected notes()
    fb = copilot.record("Valid answer.")
    assert "Simulation only" in fb["assessment"]
    assert fb["follow_up"] is None


def test_standalone_rank_fresh_object_and_permutation_invariance(tmp_path: Path) -> None:
    """rank() runs on a fresh instance without start(), is permutation-invariant, and passes validate_ranking."""
    _limits, _systems, validate = _import_kit_modules()

    jd = {"path": str(tmp_path / "jd.md")}
    rep_a = {"verdict": "Inconclusive", "summary": "A"}
    rep_b = {"verdict": "Inconclusive", "summary": "B"}

    r1 = AuthentIQCopilot().rank(jd, [{"candidate": "candidate_01", "report": rep_a}, {"candidate": "candidate_02", "report": rep_b}])
    r2 = AuthentIQCopilot().rank(jd, [{"candidate": "candidate_02", "report": rep_b}, {"candidate": "candidate_01", "report": rep_a}])

    assert r1 == r2
    assert validate.validate_ranking(r1, ["candidate_01", "candidate_02"]) == []


def test_unexpected_exception_in_adapter_logs_stderr_and_returns_conservative_fallback(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Unexpected handler error logs traceback to stderr and returns conservative fallback."""
    copilot = AuthentIQCopilot()
    copilot.start(**_sample_start_params(tmp_path))

    def _boom(*_args, **_kwargs):
        raise RuntimeError("unexpected registry failure")

    monkeypatch.setattr("ai_interviewer.harness_adapter.adapter.export_for_report", _boom)

    rep = copilot.report()
    assert rep["verdict"] == "Inconclusive"
    assert rep["heuristics"] == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "RuntimeError: unexpected registry failure" in captured.err


def test_ensure_json_safe_rejects_nan_and_excessive_nesting() -> None:
    """JSON safety checks reject NaN and nesting > 100."""
    with pytest.raises(ValueError):
        ensure_json_safe({"x": float("nan")})

    deep: dict = {}
    cur = deep
    for _ in range(105):
        nxt: dict = {}
        cur["a"] = nxt
        cur = nxt
    with pytest.raises(ValueError, match="nesting"):
        ensure_json_safe(deep)
