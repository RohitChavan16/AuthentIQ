"""Priority 3B deterministic mock regression & controlled assessment scenario tests.

NOTE: All tests in this module use deterministic mock runtimes (``MockLLMRuntime`` /
``_RuntimeDeclaredMock``). They verify pipeline mechanics, diagnostics, fail-closed
gates, routing invariants, and report projections under controlled inputs; they do
NOT claim real-model (Tesla T4 Qwen2.5-7B) assessment accuracy.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.evaluator.asked_handler import AskedTurnRecord, PendingChecklistSpec, resolve_adhoc_checklist
from ai_interviewer.evaluator.grader import FactIdValidationDiagnostics, grade_answer
from ai_interviewer.judgment.levels import scope_key
from ai_interviewer.llm_gateway.gateway import LLMGateway
from ai_interviewer.llm_gateway.prompts import BuiltPrompt
from ai_interviewer.llm_gateway.runtime import GenerationConfig, LLMRuntime, MockLLMRuntime, RawGeneration
from ai_interviewer.llm_gateway.tasks import RankedExcerpt
from ai_interviewer.models import CodeAnchor, ExpectedFact, FactGroundingResult
from ai_interviewer.planner.selector import SelectedSuggestion
from ai_interviewer.state_evidence.validators import ValidationContext
from tests.unit.test_asked_handler import _stage_candidate


class _RuntimeDeclaredMock(LLMRuntime):
    """Deterministic mock runtime declaring ``evaluation_provenance='runtime_declared'``."""

    def __init__(self, responder=None, *, exclusive: bool = False) -> None:
        self._delegate = MockLLMRuntime(responder=responder)
        self._exclusive = exclusive

    @property
    def runtime_id(self) -> str:
        return "runtime-declared-p3b-mock"

    @property
    def requires_exclusive_context(self) -> bool:
        return self._exclusive

    def initialize(self) -> None:
        self._delegate.initialize()

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
        _ = cancel_token
        raw = self._delegate.generate(prompt, config)
        return RawGeneration(
            text=raw.text,
            finish_reason=raw.finish_reason,
            evaluation_provenance="runtime_declared",
        )

    def generate_cancellable(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
        return self.generate(prompt, config, cancel_token=cancel_token)

    def restart(self) -> None:
        self._delegate.restart()

    def close(self) -> None:
        self._delegate.close()


def _extract_checklist_fact_ids(user_content: str) -> list[str]:
    fact_ids: list[str] = []
    for line in user_content.splitlines():
        if "checklist[" in line and ":" in line:
            after = line.split(":", 1)[1].strip()
            fid = after.split()[0].rstrip("],\"'")
            if fid and fid not in fact_ids:
                fact_ids.append(fid)
    return fact_ids


def _make_asked_record(facts: list[ExpectedFact], *, area: str = "understanding", level: int = 1) -> AskedTurnRecord:
    return AskedTurnRecord(
        turn_index=1,
        asked_text="How does find_tags handle hashtags in selfchat/message.py?",
        source="suggested_verbatim",
        matched_pq_id="pq_test_1",
        suggested_text="How does find_tags handle hashtags in selfchat/message.py?",
        similarity=1.0,
        h02_calibrated=False,
        h02_threshold_used=None,
        topic_changed=False,
        classification_scope="technical_mapped",
        mapped_project_id="proj_selfchat",
        mapped_area=area,  # type: ignore[arg-type]
        mapped_level=level,  # type: ignore[arg-type]
        grounding_mode="repo_grounded",
        neutral_handling=False,
        coverage_updated=False,
        checklist_mode="reused_suggested",
        expected_facts=facts,
        insufficient_evidence=False,
    )


def _grounded_fact(fact_id: str, text: str, *, required: bool = True, full_cov: bool = True) -> ExpectedFact:
    return ExpectedFact(
        fact_id=fact_id,
        text=text,
        anchors=[CodeAnchor(repo="selfchat", path="selfchat/message.py", start_line=1, end_line=10)],
        required=required,
        grounding=FactGroundingResult(
            fact_id=fact_id,
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported" if full_cov else "partially_supported",
            assessable=True,
            full_coverage_allowed=full_cov,
            verified_excerpt_ids=["ex_1"],
            supporting_span="def find_tags",
            explanation="Verified in repo.",
            project_id="proj_selfchat",
            repo_name="selfchat",
            validation_method="llm_semantic",
        ),
    )


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> ValidationContext:
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    return ValidationContext(repo_paths={repo_dir.name: repo_dir})


def _stage_minimal_candidate(tmp_path: Path) -> dict[str, Any]:
    """Create a minimal single-repo candidate bundle for fast, deterministic scenario tests."""
    repo_dir = tmp_path / "selfchat"
    _init_git_repo(
        repo_dir,
        {
            "selfchat/message.py": (
                "import re\n"
                "TAG_RE = re.compile(r'#(\\w+)')\n"
                "def find_tags(text: str) -> list[str]:\n"
                "    tags: list[str] = []\n"
                "    for m in TAG_RE.findall(text):\n"
                "        low = m.lower()\n"
                "        if low not in tags:\n"
                "            tags.append(low)\n"
                "    return tags\n"
            ),
            "selfchat/store.py": (
                "import json\n"
                "class Store:\n"
                "    def __init__(self, path: str) -> None:\n"
                "        self.path = path\n"
                "    def lines(self) -> list[dict]:\n"
                "        return []\n"
            ),
        },
    )
    resume_txt = tmp_path / "resume.txt"
    resume_pdf = tmp_path / "resume.pdf"
    jd_path = tmp_path / "job_description.md"
    resume_txt.write_text(
        "PROJECTS\n"
        "selfchat\n"
        "- Built hashtag extraction with find_tags in selfchat/message.py and JSONL Store in selfchat/store.py.\n",
        encoding="utf-8",
    )
    resume_pdf.write_bytes(b"%PDF-1.4\n%minimal\n")
    jd_path.write_text("Backend Python engineer with testing and git experience.\n", encoding="utf-8")
    return {
        "resume": {"pdf_path": str(resume_pdf), "text_path": str(resume_txt)},
        "repos": [{"name": "selfchat", "url": str(repo_dir), "path": str(repo_dir)}],
        "job_description": {"path": str(jd_path)},
        "build_results": [],
        "mode": "copilot",
    }


# ---------------------------------------------------------------------------
# Phase 2A — MT-08 fact ID validation & distinguishable failure diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("returned_ids", "expected_missing", "expected_dup", "expected_unk", "expected_alt"),
    [
        (["fact_alpha"], ("fact_beta",), (), (), ()),
        (["fact_alpha", "fact_alpha"], ("fact_beta",), ("fact_alpha",), (), ()),
        (["fact_alpha", "completely_unknown_99"], ("fact_beta",), (), ("completely_unknown_99",), ()),
        (["fact_alpha", "beta"], ("fact_beta",), (), (), ("beta",)),
        (["fact_alpha", "FACT_BETA"], ("fact_beta",), (), (), ("FACT_BETA",)),
        (["fact_alpha", " fact_beta "], ("fact_beta",), (), (), (" fact_beta ",)),
    ],
)
def test_mt08_fact_id_validation_failure_modes_are_distinguishable_and_never_repaired(
    returned_ids: list[str],
    expected_missing: tuple[str, ...],
    expected_dup: tuple[str, ...],
    expected_unk: tuple[str, ...],
    expected_alt: tuple[str, ...],
) -> None:
    """Missing, duplicated, unknown, and altered MT-08 fact_ids fail closed without silent repair."""
    facts = [
        _grounded_fact("fact_alpha", "find_tags uses TAG_RE."),
        _grounded_fact("fact_beta", "find_tags lowercases matched tags."),
    ]
    rec = _make_asked_record(facts)

    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        _ = config
        if prompt.task_id == "MT-08":
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": "covered"} for fid in returned_ids],
                        "specificity": "specific_correct",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
            )
        return RawGeneration(text="{}", finish_reason="stop")

    gw = LLMGateway(runtime=_RuntimeDeclaredMock(_responder))
    res = grade_answer(rec, "find_tags uses TAG_RE and lowercases tags.", gateway=gw)

    assert res.fallback_used is True
    assert res.failure_reason is not None and "checklist identity mismatch" in res.failure_reason
    assert res.output.fact_results == []
    assert res.output.specificity == "vague"
    assert res.fact_id_diagnostics == FactIdValidationDiagnostics(
        missing_fact_ids=expected_missing,
        duplicate_fact_ids=expected_dup,
        unknown_fact_ids=expected_unk,
        altered_fact_ids=expected_alt,
    )


# ---------------------------------------------------------------------------
# Phase 2B — Timeout & fallback observability without unsupported EvidenceItems
# ---------------------------------------------------------------------------


def test_mt08_timeout_is_observable_in_turn_record_and_logs(tmp_path: Path, caplog) -> None:
    """MT-08 timeout records fallback_reason on TurnEvaluationRecord and Turn evidence diag."""

    def _slow_mt08_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            time.sleep(0.15)
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_minimal_candidate(tmp_path)
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_slow_mt08_responder, exclusive=True))
    copilot.start(**params)

    import ai_interviewer.evaluator.grader as grader_mod

    orig_timeout = grader_mod.MT08_TIMEOUT_SECONDS
    grader_mod.MT08_TIMEOUT_SECONDS = 0.05
    try:
        with caplog.at_level(logging.INFO, logger="ai_interviewer.llm_gateway"):
            copilot.suggest()
            copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
            copilot.record("find_tags uses TAG_RE to extract, lowercase, and deduplicate hashtags.")
    finally:
        grader_mod.MT08_TIMEOUT_SECONDS = orig_timeout

    assert [item for item in copilot._adapter._ledger._items if item.source_type == "answer"] == []  # noqa: SLF001
    turn_rec = copilot.turn_evaluation_history[-1]
    assert turn_rec.fallback_used is True
    assert turn_rec.fallback_reason is not None and "timeout" in turn_rec.fallback_reason.lower()
    diag_records = [r.getMessage() for r in caplog.records if "Turn evidence diag" in r.getMessage()]
    assert len(diag_records) == 1
    assert "fallback_reason=" in diag_records[0]


def test_mt07_timeout_falls_back_to_lexical_and_creates_zero_evidence(tmp_path: Path) -> None:
    """MT-07 timeout falls back to adhoc_lexical_fallback, preserves timeout reason, and is non-assessable."""
    repo_dir = tmp_path / "selfchat"
    ctx = _init_git_repo(
        repo_dir,
        {"selfchat/message.py": "def find_tags(text: str) -> list[str]:\n    return []\n"},
    )
    anc = CodeAnchor(repo="selfchat", path="selfchat/message.py", start_line=1, end_line=2)
    ex = RankedExcerpt(excerpt_id="ex_1", source_type="code", content="def find_tags(text: str): return []")
    pending = PendingChecklistSpec(
        project_id="proj_selfchat",
        project_name="selfchat",
        repo_name="selfchat",
        question_text="How does find_tags work?",
        area="understanding",
        level=1,
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_1": anc},
        reasons_by_excerpt_id={"ex_1": "matched symbol find_tags"},
    )

    def _slow_mt07(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-07":
            time.sleep(0.15)
        return MockLLMRuntime().generate(prompt, config)

    gw = LLMGateway(runtime=_RuntimeDeclaredMock(_slow_mt07, exclusive=True))
    facts, mode, calls, reason = resolve_adhoc_checklist(
        pending, gateway=gw, validation_context=ctx, timeout_seconds=0.05
    )
    assert calls == 1
    assert mode == "adhoc_lexical_fallback"
    assert reason is not None and "timeout" in reason.lower()
    assert all(f.grounding is not None and f.grounding.assessable is False for f in facts)


# ---------------------------------------------------------------------------
# Phase 2C — MT-07 fact extraction grounding edge cases
# ---------------------------------------------------------------------------


def test_mt07_extraction_single_multi_partial_and_failed_grounding(tmp_path: Path) -> None:
    """Verify resolve_adhoc_checklist across 1 valid, 2 candidate, partially grounded, and failed grounding."""
    repo_dir = tmp_path / "selfchat"
    ctx = _init_git_repo(
        repo_dir,
        {
            "selfchat/message.py": (
                "import re\n"
                "TAG_RE = re.compile(r'#(\\w+)')\n"
                "def find_tags(text: str) -> list[str]:\n"
                "    return sorted({m.lower() for m in TAG_RE.findall(text)})\n"
            )
        },
    )
    anc = CodeAnchor(repo="selfchat", path="selfchat/message.py", start_line=1, end_line=4)
    ex = RankedExcerpt(
        excerpt_id="ex_1",
        source_type="code",
        content="TAG_RE = re.compile(r'#(\\w+)')\ndef find_tags(text: str) -> list[str]:\n    return sorted({m.lower() for m in TAG_RE.findall(text)})",
    )
    pending = PendingChecklistSpec(
        project_id="proj_selfchat",
        project_name="selfchat",
        repo_name="selfchat",
        question_text="How does find_tags work?",
        area="understanding",
        level=1,
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_1": anc},
        reasons_by_excerpt_id={"ex_1": "matched symbol find_tags"},
    )

    mode: dict[str, Any] = {"case": "one_valid"}

    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        _ = config
        if prompt.task_id == "MT-07":
            if mode["case"] in ("one_valid", "partial_only"):
                facts = [{"text": "find_tags uses TAG_RE to extract tags.", "excerpt_ids": ["ex_1"], "required": True}]
            else:
                facts = [
                    {"text": "find_tags uses TAG_RE to extract tags.", "excerpt_ids": ["ex_1"], "required": True},
                    {"text": "find_tags lowercases and deduplicates tags.", "excerpt_ids": ["ex_1"], "required": True},
                ]
            return RawGeneration(text=json.dumps({"facts": facts}), finish_reason="stop")
        if prompt.task_id == "EV-01":
            if mode["case"] == "all_fail":
                status = "unsupported"
                sup: list[str] = []
            elif mode["case"] == "partial_only":
                status = "partially_supported"
                sup = ["ex_1"]
            elif mode["case"] == "mixed_two" and "lowercases" in prompt.user_content:
                status = "partially_supported"
                sup = ["ex_1"]
            else:
                status = "supported"
                sup = ["ex_1"]
            return RawGeneration(
                text=json.dumps(
                    {
                        "status": status,
                        "supporting_excerpt_ids": sup,
                        "contradicting_excerpt_ids": [],
                        "supporting_span": "def find_tags" if sup else None,
                        "explanation": "Checked against excerpt.",
                    }
                ),
                finish_reason="stop",
            )
        return RawGeneration(text="{}", finish_reason="stop")

    # 1. One valid fact
    mode["case"] = "one_valid"
    f_one, m_one, calls_one, r_one = resolve_adhoc_checklist(
        pending, gateway=LLMGateway(runtime=_RuntimeDeclaredMock(_responder)), validation_context=ctx
    )
    assert m_one == "adhoc_mt07" and calls_one == 1 and r_one is None
    assert len(f_one) == 1 and f_one[0].grounding is not None and f_one[0].grounding.full_coverage_allowed is True

    # 2. Multiple candidate facts (1 supported, 1 partially_supported -> required downgraded to False on partial)
    mode["case"] = "mixed_two"
    f_mix, m_mix, _, _ = resolve_adhoc_checklist(
        pending, gateway=LLMGateway(runtime=_RuntimeDeclaredMock(_responder)), validation_context=ctx
    )
    assert m_mix == "adhoc_mt07" and len(f_mix) == 2
    assert f_mix[0].required is True and f_mix[0].grounding.full_coverage_allowed is True
    assert f_mix[1].required is False and f_mix[1].grounding.full_coverage_allowed is False

    # 3. Partially grounded only -> assessable=True, full_coverage_allowed=False, required=False
    mode["case"] = "partial_only"
    f_part, m_part, _, _ = resolve_adhoc_checklist(
        pending, gateway=LLMGateway(runtime=_RuntimeDeclaredMock(_responder)), validation_context=ctx
    )
    assert m_part == "adhoc_mt07" and len(f_part) == 1
    assert f_part[0].required is False and f_part[0].grounding.assessable is True and f_part[0].grounding.full_coverage_allowed is False

    # 4. Failed grounding -> lexical fallback (assessable=False)
    mode["case"] = "all_fail"
    f_fail, m_fail, _, r_fail = resolve_adhoc_checklist(
        pending, gateway=LLMGateway(runtime=_RuntimeDeclaredMock(_responder)), validation_context=ctx
    )
    assert m_fail == "adhoc_lexical_fallback"
    assert r_fail == "mt07_all_facts_rejected_grounding_or_anchors"
    assert all(f.grounding is not None and f.grounding.assessable is False for f in f_fail)


# ---------------------------------------------------------------------------
# Phase 2D & Phase 3 Scenarios 1-6 — Controlled assessment & routing integrity
# ---------------------------------------------------------------------------


def _run_planned_turn_with_mt08_status(
    tmp_path: Path,
    *,
    template_id: str,
    answer_text: str,
    mt08_status: str,
    mt08_specificity: str,
    use_full_candidate: bool = False,
) -> tuple[AuthentIQCopilot, dict[str, Any], Any]:
    """Helper to run one planned question turn under controlled mock MT-08 status."""

    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": mt08_status} for fid in fids],
                        "specificity": mt08_specificity,
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot") if use_full_candidate else _stage_minimal_candidate(tmp_path)
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_responder))
    copilot.start(**params)
    pool = copilot.preparation_state.question_pool  # type: ignore[union-attr]
    q = next(
        pq
        for pq in (*pool.questions, *pool.all_candidates, *pool.standby_probes)
        if pool.template_ids_by_pq_id.get(pq.pq_id) == template_id
        and pq.expected_facts
        and any(f.grounding is not None and f.grounding.full_coverage_allowed for f in pq.expected_facts)
    )
    copilot.suggest()
    copilot._outstanding_suggestion = SelectedSuggestion(  # noqa: SLF001
        question=q,
        reason=q.reason,
        directive="need_order",
        template_id=template_id,
        is_repo_grounded=True,
        grounding_mode="repo_grounded",
    )
    copilot.asked(q.text)
    fb = copilot.record(answer_text)
    report = copilot.report()
    return copilot, report, fb


def test_scenario_1_strong_partial_and_fluent_wrong_understanding(tmp_path: Path) -> None:
    """Scenario 1: Strong (L2) vs Partial vs Fluent-but-Wrong understanding; never updates ownership."""
    c_strong, r_strong, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "strong",
        template_id="QT-2",
        answer_text="find_tags matches hashtags via TAG_RE, lowercases each tag, and deduplicates them in order.",
        mt08_status="covered",
        mt08_specificity="specific_correct",
        use_full_candidate=True,
    )
    assert r_strong["skills"]["understanding"]["level"] == 2
    assert r_strong["skills"]["ownership"]["level"] is None
    assert all(
        p.demonstrated_process_level == 0
        for p in c_strong.judgment_state.contribution_assessments.values()  # type: ignore[union-attr]
    )

    c_part, r_part, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "partial",
        template_id="QT-1",
        answer_text="It extracts hashtags from text.",
        mt08_status="partial",
        mt08_specificity="vague",
        use_full_candidate=True,
    )
    assert r_part["skills"]["understanding"]["level"] is None
    assert [i for i in c_part._adapter._ledger._items if i.source_type == "answer"] == []  # noqa: SLF001

    c_wrong, r_wrong, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "wrong",
        template_id="QT-1",
        answer_text=(
            "find_tags opens a PostgreSQL connection pool over TCP port 5432, runs a SELECT query "
            "via SQLAlchemy ORM, and caches results in Redis."
        ),
        mt08_status="absent",
        mt08_specificity="specific_incorrect",
        use_full_candidate=True,
    )
    assert r_wrong["skills"]["understanding"]["level"] is None
    assert [i for i in c_wrong._adapter._ledger._items if i.source_type == "answer"] == []  # noqa: SLF001
    assert c_wrong.turn_evaluation_history[-1].evaluation.specificity == "vague"  # type: ignore[union-attr]
    assert c_wrong.finalize_judgment().candidate_understanding.null_reason == "not_demonstrated"  # type: ignore[union-attr]


def test_scenario_2_qt3_rationale_vs_descriptive_only(tmp_path: Path) -> None:
    """Scenario 2: QT-3 trade-off/rationale awards L3 design_reasoning; descriptive-only does not; ownership untouched."""
    c_l3, r_l3, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "l3",
        template_id="QT-3",
        answer_text="Using regex and an ordered list avoids external dependencies with the trade-off of O(n) membership checks.",
        mt08_status="covered",
        mt08_specificity="specific_correct",
    )
    assert r_l3["skills"]["design_reasoning"]["level"] == 3
    assert r_l3["skills"]["ownership"]["level"] is None
    assert all(
        p.demonstrated_process_level == 0
        for p in c_l3.judgment_state.contribution_assessments.values()  # type: ignore[union-attr]
    )

    c_desc, r_desc, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "desc",
        template_id="QT-3",
        answer_text="message.py defines TAG_RE and find_tags.",
        mt08_status="partial",
        mt08_specificity="vague",
    )
    assert r_desc["skills"]["design_reasoning"]["level"] is None
    assert [i for i in c_desc._adapter._ledger._items if i.source_type == "answer"] == []  # noqa: SLF001


def test_scenario_3_qt4_concrete_adaptation_vs_generic(tmp_path: Path) -> None:
    """Scenario 3: QT-4 concrete adaptation awards L4 design_reasoning only (never D1 historical ownership)."""
    c_l4, r_l4, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "l4",
        template_id="QT-4",
        answer_text="If messages had thousands of tags, find_tags should track a seen set alongside the list for O(1) deduplication.",
        mt08_status="covered",
        mt08_specificity="specific_correct",
    )
    assert r_l4["skills"]["design_reasoning"]["level"] == 4
    assert any(
        dr.level_4_hypothetical_status == "demonstrated"
        and dr.hypothetical_adaptations
        and dr.hypothetical_adaptations[0].is_historical_ownership is False
        for dr in c_l4.judgment_state.design_reasoning_assessments.values()  # type: ignore[union-attr]
    )
    assert all(
        p.level_4_historical_evolution.status == "not_assessed"
        for p in c_l4.judgment_state.contribution_assessments.values()  # type: ignore[union-attr]
    )

    c_gen, r_gen, _ = _run_planned_turn_with_mt08_status(
        tmp_path / "gen",
        template_id="QT-4",
        answer_text="I would optimize it to handle more scale.",
        mt08_status="absent",
        mt08_specificity="generic",
    )
    assert r_gen["skills"]["design_reasoning"]["level"] is None
    assert [i for i in c_gen._adapter._ledger._items if i.source_type == "answer"] == []  # noqa: SLF001


def test_scenario_4_adhoc_understanding_vs_adhoc_ownership(tmp_path: Path) -> None:
    """Scenario 4: Ad-hoc understanding grounds EvidenceItems; ad-hoc ownership stays unassigned."""
    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-06":
            if "author" in prompt.user_content.lower() or "commit" in prompt.user_content.lower():
                return RawGeneration(
                    text=json.dumps({"area": "ownership", "level": 2, "identifiers": ["find_tags"]}),
                    finish_reason="stop",
                )
            return RawGeneration(
                text=json.dumps({"area": "understanding", "level": 1, "identifiers": ["find_tags"]}),
                finish_reason="stop",
            )
        if prompt.task_id == "MT-08":
            fids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fids],
                        "specificity": "specific_correct" if fids else "vague",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_minimal_candidate(tmp_path)
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_responder))
    copilot.start(**params)

    # Turn 1: ad-hoc understanding
    copilot.suggest()
    copilot.asked("In selfchat/message.py, what does find_tags do with hashtags?")
    copilot.record("find_tags uses TAG_RE to extract, lowercase, and deduplicate hashtags.")
    assert len([i for i in copilot._adapter._ledger._items if i.source_type == "answer"]) == 1  # noqa: SLF001

    # Turn 2: ad-hoc ownership -> must remain unassigned
    copilot.suggest()
    copilot.asked("Which commit did you author for find_tags in selfchat/message.py?")
    copilot.record("I authored the initial commit implementing find_tags with TAG_RE.")

    j_state = copilot.judgment_state
    assert j_state is not None
    assert 2 in j_state.unassigned_turn_evaluations
    t2 = next(t for t in j_state.turn_history if t.turn_index == 2)
    assert t2.unassigned_reason == "interviewer_own_not_ownership_evidence"
    assert all(p.demonstrated_process_level == 0 for p in j_state.contribution_assessments.values())


def test_scenario_5_planned_qt7_targets_only_matching_claim_and_keeps_report_null(tmp_path: Path) -> None:
    """Scenario 5: Planned QT-7 updates only its targeted claim's D1 criteria; external ownership stays null."""
    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fids],
                        "specificity": "specific_correct",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_responder))
    copilot.start(**params)
    pool = copilot.preparation_state.question_pool  # type: ignore[union-attr]
    qt7 = next(
        pq
        for pq in (*pool.questions, *pool.all_candidates)
        if pool.template_ids_by_pq_id.get(pq.pq_id) == "QT-7"
        and any(t.startswith("clm_") for t in pq.targets)
    )
    target_claim_id = next(t for t in qt7.targets if t.startswith("clm_"))

    copilot.suggest()
    copilot._outstanding_suggestion = SelectedSuggestion(  # noqa: SLF001
        question=qt7,
        reason=qt7.reason,
        directive="need_order",
        template_id="QT-7",
        is_repo_grounded=True,
        grounding_mode="repo_grounded",
    )
    copilot.asked(qt7.text)
    copilot.record("Implemented in selfchat/message.py using find_tags and TAG_RE.")

    j_state = copilot.judgment_state
    assert j_state is not None
    target_claim = next(c for c in j_state.atomic_claims if c.claim_id == target_claim_id)
    target_key = scope_key(
        target_claim.project_id,
        target_claim.contribution_category or "implementation",
        target_claim.contribution_scope,
    )
    assert j_state.contribution_assessments[target_key].demonstrated_process_level >= 1
    for key, proc in j_state.contribution_assessments.items():
        if key != target_key:
            assert proc.demonstrated_process_level == 0

    report = copilot.report()
    assert report["verdict"] == "Inconclusive"
    assert report["skills"]["ownership"]["level"] is None


def test_scenario_6_contradictory_answer_and_unsupported_claims_stay_inconclusive(tmp_path: Path) -> None:
    """Scenario 6: MT-09 contradictions and unsupported resume claims never create EvidenceItems or Not Author."""
    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-09":
            return RawGeneration(
                text=json.dumps(
                    {
                        "assertions": [
                            {"kind": "symbol", "text": "find_tags does not exist"},
                        ]
                    }
                ),
                finish_reason="stop",
            )
        if prompt.task_id == "MT-08":
            fids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": "contradicted"} for fid in fids],
                        "specificity": "specific_incorrect",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_minimal_candidate(tmp_path)
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_responder))
    copilot.start(**params)
    copilot.suggest()
    copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
    copilot.record("find_tags does not exist in selfchat.")

    turn_rec = copilot.turn_evaluation_history[-1]
    assert any(av.status == "contradicted" for av in turn_rec.assertion_verifications)
    assert [i for i in copilot._adapter._ledger._items if i.source_type == "answer"] == []  # noqa: SLF001

    report = copilot.report()
    assert report["verdict"] == "Inconclusive"
    assert all(p["verdict"] == "Inconclusive" for p in report["projects"])
    assert report["skills"]["ownership"]["level"] is None
    assert report["skills"]["understanding"]["level"] is None


def test_mt08_timeout_budget_stays_within_20s_record_limit() -> None:
    """MT08_TIMEOUT_SECONDS=7.5 keeps planned and ad-hoc record() paths bounded below 20s."""
    from ai_interviewer.evaluator.grader import MT08_TIMEOUT_SECONDS, MT09_TIMEOUT_SECONDS

    assert MT08_TIMEOUT_SECONDS == 7.5
    assert MT08_TIMEOUT_SECONDS + MT09_TIMEOUT_SECONDS < 18.0
    assert 8.5 + MT08_TIMEOUT_SECONDS + MT09_TIMEOUT_SECONDS <= 20.0


def test_validate_priority3b_t4_runner_structural_validation(tmp_path: Path) -> None:
    """Structurally validate all 14 T4 runner scenarios, Store QT-4 fixture, and S6 evaluator."""
    import importlib.util

    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "validate_priority3b_t4.py"
    spec = importlib.util.spec_from_file_location("validate_priority3b_t4", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    scenarios = mod.build_scenarios()
    assert len(scenarios) == 14
    assert len({s["scenario_id"] for s in scenarios}) == 14

    # Verify Store QT-4 question builder against candidate_01
    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot()
    copilot.start(**params)
    qt4_q = mod._build_store_qt4_question(copilot)  # noqa: SLF001
    assert qt4_q is not None
    assert "Store" in qt4_q.text
    assert all(f.grounding is not None and f.grounding.full_coverage_allowed for f in qt4_q.expected_facts)
    assert all(
        any(a.repo == "selfchat" and a.path == "selfchat/store.py" for a in f.anchors)
        for f in qt4_q.expected_facts
    )

    # Verify S6 evaluator checks AttributionConfidenceAssessment.state properly
    ok_res = {
        "report": {"verdict": "Inconclusive", "projects": [{"verdict": "Inconclusive"}], "skills": {"ownership": {"level": None}}},
        "evidence_ledger": [],
        "judgment_summary": {"attribution_assessments": {"k1": {"state": "inconclusive"}, "k2": {"state": "partially_supported"}}},
    }
    status_ok, _ = mod._eval_s6_unsupported_claim(ok_res, copilot)  # noqa: SLF001
    assert status_ok == "passed"

    bad_res = {
        "report": {"verdict": "Inconclusive", "projects": [{"verdict": "Inconclusive"}], "skills": {"ownership": {"level": None}}},
        "evidence_ledger": [],
        "judgment_summary": {"attribution_assessments": {"k1": {"state": "strongly_supported"}}},
    }
    status_bad, _ = mod._eval_s6_unsupported_claim(bad_res, copilot)  # noqa: SLF001
    assert status_bad == "failed"
