"""End-to-end evidence pipeline regression tests (Phase 2).

Verifies the complete flow:
MT-05 -> ProjectProfile -> Question Generation -> MT-07 -> EV-01 -> MT-08 -> EvidenceLedger -> Final Report.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ai_interviewer.copilot import AuthentIQCopilot, _build_turn_evidence
from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.llm_gateway.prompts import BuiltPrompt
from ai_interviewer.llm_gateway.runtime import GenerationConfig, LLMRuntime, MockLLMRuntime, RawGeneration
from ai_interviewer.llm_gateway.tasks import FactResult
from ai_interviewer.models import AnswerAnchor, CodeAnchor, CommitAnchor, ExpectedFact, FactGroundingResult
from ai_interviewer.state_evidence.validators import ValidationContext
from tests.unit.test_asked_handler import _stage_candidate


class _RuntimeDeclaredMock(LLMRuntime):
    """Wrap MockLLMRuntime so generated answers carry evaluation_provenance='runtime_declared'."""

    def __init__(self, responder=None) -> None:
        self._delegate = MockLLMRuntime(responder=responder)

    @property
    def runtime_id(self) -> str:
        return "runtime-declared-e2e-mock"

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


def test_grounded_script_produces_verified_evidence_in_final_report(tmp_path: Path) -> None:
    """Relevant answers with valid grounding produce EvidenceItems in EvidenceLedger and report()."""
    script_path = Path(__file__).resolve().parents[2] / "starter-kit" / "examples" / "scripts" / "candidate_01_grounded_script.json"
    script_data = json.loads(script_path.read_text(encoding="utf-8"))
    turns = script_data["turns"]
    assert len(turns) == 3
    assert all(isinstance(t["question"], str) and t["question"].strip() for t in turns)

    def _covering_mt08_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fact_ids],
                    "specificity": "specific_correct" if fact_ids else "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_covering_mt08_responder))
    copilot.start(**params)

    for turn in turns:
        suggested = copilot.suggest()
        assert suggested["question"]
        copilot.asked(turn["question"])
        copilot.record(turn["answer"])

    notes = copilot.notes()
    report = copilot.report()
    assert isinstance(notes, dict)

    # 1. Verify genuine covered FactResults and runtime_declared non-fallback evaluation
    covered_turns = [
        t for t in copilot.turn_evaluation_history
        if t.evaluation is not None
        and any(fr.status == "covered" for fr in t.evaluation.fact_results)
    ]
    assert covered_turns
    assert all(
        t.evaluation_provenance == "runtime_declared" and not t.fallback_used
        for t in covered_turns
    )

    # 2. Verify Answer EvidenceItems in EvidenceLedger: CodeAnchor/CommitAnchor, project & candidate attribution
    answer_items = [
        item for item in copilot._adapter._ledger._items  # noqa: SLF001
        if item.source_type == "answer"
    ]
    assert answer_items
    profiled_repos = set(copilot._preparation.profiles.keys())  # noqa: SLF001
    for item in answer_items:
        assert item.polarity == "supports"
        assert item.turn_index in {1, 2, 3}
        repo_anchors = [a for a in item.anchors if isinstance(a, (CodeAnchor, CommitAnchor))]
        ans_anchors = [a for a in item.anchors if isinstance(a, AnswerAnchor)]
        assert repo_anchors
        assert all(a.repo in profiled_repos for a in repo_anchors)
        assert ans_anchors
        assert any(a.quote and a.quote in turns[a.turn - 1]["answer"] for a in ans_anchors)

    # 3. Verify final report projects and skill evidence mapping
    report_repos = {p["repo"] for p in report["projects"]}
    assert profiled_repos.issubset(report_repos)
    skill_evidence = (
        report["skills"]["understanding"]["evidence"]
        + report["skills"]["design_reasoning"]["evidence"]
    )
    assert any(item.get("type") == "answer" and item.get("quote") for item in skill_evidence)
    assert any(
        item.get("type") in {"code", "commit"} and item.get("repo") in profiled_repos
        for item in skill_evidence
    )


def test_dynamic_question_generation_remains_supported(tmp_path: Path) -> None:
    """Dynamic suggest() question generation continues to work and produce EvidenceItems."""
    def _covering_mt08_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fact_ids],
                    "specificity": "specific_correct" if fact_ids else "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_covering_mt08_responder))
    copilot.start(**params)

    suggested = copilot.suggest()
    assert isinstance(suggested["question"], str) and suggested["question"].strip()
    copilot.asked(suggested["question"])
    copilot.record("In selfchat/message.py, find_tags uses TAG_RE to extract, lowercase, and deduplicate tags.")

    answer_items = [
        item for item in copilot._adapter._ledger._items  # noqa: SLF001
        if item.source_type == "answer"
    ]
    assert answer_items


def test_irrelevant_answers_do_not_produce_verified_evidence(tmp_path: Path) -> None:
    """Off-topic answers do not produce verified EvidenceItems even with valid question grounding."""
    def _absent_mt08_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "absent"} for fid in fact_ids],
                    "specificity": "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_absent_mt08_responder))
    copilot.start(**params)
    suggested = copilot.suggest()
    assert suggested["question"]
    copilot.asked(suggested["question"])
    copilot.record("Tlawng Raft uses leader election and append-only log replication.")

    report = copilot.report()
    assert [item for item in copilot._adapter._ledger._items if item.source_type == "answer"] == []  # noqa: SLF001
    assert report["skills"]["understanding"]["evidence"] == []
    assert report["skills"]["design_reasoning"]["evidence"] == []


def test_invalid_grounding_and_fallback_evaluation_cannot_produce_evidence(tmp_path: Path) -> None:
    """_build_turn_evidence rejects ungrounded facts, invalid anchors, and fallback evaluations."""
    repo_dir = tmp_path / "selfchat"
    (repo_dir / "selfchat").mkdir(parents=True)
    msg_file = repo_dir / "selfchat" / "message.py"
    msg_file.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 25)) + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    valid_anchor = CodeAnchor(repo="selfchat", path="selfchat/message.py", start_line=10, end_line=18)
    missing_anchor = CodeAnchor(repo="selfchat", path="nonexistent/file.py", start_line=1, end_line=5)
    ctx = ValidationContext(repo_paths={"selfchat": repo_dir})

    def _make_record(fact: ExpectedFact) -> AskedTurnRecord:
        return AskedTurnRecord(
            turn_index=1,
            asked_text="How does find_tags work?",
            source="suggested_verbatim",
            similarity=1.0,
            h02_calibrated=True,
            topic_changed=False,
            classification_scope="technical_mapped",
            mapped_area="understanding",
            mapped_level=2,
            expected_facts=[fact],
            checklist_mode="reused_suggested",
            grounding_mode="repo_grounded",
            insufficient_evidence=False,
        )

    # 1. Invalid grounding (full_coverage_allowed=False) -> rejected
    ungrounded_fact = ExpectedFact(
        fact_id="f1",
        text="find_tags lowercases tags.",
        anchors=[valid_anchor],
        required=True,
        grounding=FactGroundingResult(
            fact_id="f1",
            structural_valid=True,
            structural_status="valid",
            semantic_status="insufficient_evidence",
            assessable=False,
            full_coverage_allowed=False,
            validation_method="llm_semantic",
        ),
    )
    assert _build_turn_evidence(
        record=_make_record(ungrounded_fact),
        candidate_answer="find_tags lowercases and deduplicates tags.",
        fact_results=[FactResult(fact_id="f1", status="covered")],
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        validation_context=ctx,
    ) == []

    # 2. Invalid anchor -> rejected
    bad_anchor_fact = ExpectedFact(
        fact_id="f2",
        text="Missing file.",
        anchors=[missing_anchor],
        required=True,
        grounding=FactGroundingResult(
            fact_id="f2",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    assert _build_turn_evidence(
        record=_make_record(bad_anchor_fact),
        candidate_answer="find_tags lowercases and deduplicates tags.",
        fact_results=[FactResult(fact_id="f2", status="covered")],
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        validation_context=ctx,
    ) == []

    # 3. Valid grounding + fallback_used=True or non-runtime provenance -> rejected
    valid_fact = ExpectedFact(
        fact_id="f3",
        text="find_tags lowercases tags.",
        anchors=[valid_anchor],
        required=True,
        grounding=FactGroundingResult(
            fact_id="f3",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        ),
    )
    assert _build_turn_evidence(
        record=_make_record(valid_fact),
        candidate_answer="find_tags lowercases and deduplicates tags.",
        fact_results=[FactResult(fact_id="f3", status="covered")],
        fallback_used=True,
        evaluation_provenance="runtime_declared",
        validation_context=ctx,
    ) == []
    assert _build_turn_evidence(
        record=_make_record(valid_fact),
        candidate_answer="find_tags lowercases and deduplicates tags.",
        fact_results=[FactResult(fact_id="f3", status="covered")],
        fallback_used=False,
        evaluation_provenance="unverified",
        validation_context=ctx,
    ) == []

    # 4. Valid grounding + runtime_declared + non-fallback -> produces EvidenceItem
    items = _build_turn_evidence(
        record=_make_record(valid_fact),
        candidate_answer="find_tags lowercases and deduplicates tags.",
        fact_results=[FactResult(fact_id="f3", status="covered")],
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        validation_context=ctx,
    )
    assert len(items) == 1
    assert items[0].evidence_id.startswith("ev_")


def test_three_relevant_answers_produce_three_verified_evidence_items_and_progress_suggestions(
    tmp_path: Path,
) -> None:
    """Three overridden turns produce >=3 verified EvidenceItems and suggest() progresses without repeating."""
    script_path = Path(__file__).resolve().parents[2] / "starter-kit" / "examples" / "scripts" / "candidate_01_grounded_script.json"
    turns = json.loads(script_path.read_text(encoding="utf-8"))["turns"]
    assert len(turns) == 3

    def _covering_mt08_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fact_ids],
                    "specificity": "specific_correct" if fact_ids else "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_covering_mt08_responder))
    copilot.start(**params)

    suggested_questions: list[str] = []
    for turn in turns:
        suggested = copilot.suggest()
        assert isinstance(suggested["question"], str) and suggested["question"].strip()
        suggested_questions.append(suggested["question"])
        copilot.asked(turn["question"])
        fb = copilot.record(turn["answer"])
        assert "insufficient validated checklist evidence" not in fb["assessment"].lower()

    # suggest() must progress instead of repeating the first overridden question on all 3 turns
    assert len(set(suggested_questions)) == 3

    answer_items = [
        item for item in copilot._adapter._ledger._items  # noqa: SLF001
        if item.source_type == "answer"
    ]
    assert len(answer_items) >= 3
    assert {item.turn_index for item in answer_items} == {1, 2, 3}
    for item in answer_items:
        assert item.target[0] == "turn"
        assert item.target[1].startswith(f"t{item.turn_index}:")
        ans_anchors = [a for a in item.anchors if isinstance(a, AnswerAnchor)]
        repo_anchors = [a for a in item.anchors if isinstance(a, (CodeAnchor, CommitAnchor))]
        assert len(ans_anchors) == 1 and ans_anchors[0].turn == item.turn_index
        assert repo_anchors and all(a.repo in copilot._preparation.profiles for a in repo_anchors)  # noqa: SLF001


def test_truncated_mt09_output_rejected_and_falls_back() -> None:
    """Truncated MT-09 JSON (finish_reason='length') is never accepted as valid assertions."""
    from ai_interviewer.evaluator.grader import extract_assertions
    from ai_interviewer.llm_gateway.gateway import LLMGateway

    def _truncated_mt09(_prompt: BuiltPrompt, _config: GenerationConfig) -> RawGeneration:
        return RawGeneration(
            text='{"assertions": [{"text": "find_tags lowercases", "kind": "behav',
            finish_reason="length",
            evaluation_provenance="runtime_declared",
        )

    gw = LLMGateway(runtime=_RuntimeDeclaredMock(_truncated_mt09))
    res = extract_assertions("find_tags lowercases and deduplicates tags.", gateway=gw)
    assert res.fallback_used is True
    assert res.assertions == ()
    diag = gw.task_diagnostics[-1]
    assert diag.task_id == "MT-09"
    assert diag.schema_validated is False
    assert diag.fallback_used is True


def test_mt04_fallback_preserves_four_distinct_skills_without_validation_error() -> None:
    """MT-04 deterministic fallback and extractor preserve ['postgresql', 'sql', 'sqlite', 'storage']."""
    from ai_interviewer.job.extractor import extract_jd_requirements, extract_requirement_lines_fallback
    from ai_interviewer.llm_gateway.gateway import LLMGateway

    jd = (
        "# Requirements\n"
        "- Experience with PostgreSQL, postgresql, SQLite, SQL queries, and durable storage engines.\n"
    )
    fallback_items, has_heading, _ = extract_requirement_lines_fallback(jd)
    assert has_heading is True
    assert len(fallback_items) == 1
    assert len(fallback_items[0].skills) == len(set(fallback_items[0].skills))
    assert set(["postgresql", "sql", "sqlite", "storage"]).issubset(set(fallback_items[0].skills))

    def _failing_mt04(_prompt: BuiltPrompt, _config: GenerationConfig) -> RawGeneration:
        return RawGeneration(text="{invalid json", finish_reason="length", evaluation_provenance="runtime_declared")

    gw = LLMGateway(runtime=_RuntimeDeclaredMock(_failing_mt04))
    res = extract_jd_requirements(jd, gateway=gw)
    assert res.mt04_fallback_used is True
    assert len(res.requirements) == 1
    assert set(["postgresql", "sql", "sqlite", "storage"]).issubset(set(res.requirements[0].skills))


def test_empty_mt07_output_is_not_treated_as_assessable_evidence(tmp_path: Path) -> None:
    """Schema-valid MT-07 output with facts=[] skips EV-01 and never produces verified EvidenceItems."""
    seen_tasks: list[str] = []

    def _empty_mt07_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        seen_tasks.append(prompt.task_id)
        if prompt.task_id == "MT-07":
            return RawGeneration(
                text='{"facts": []}',
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_empty_mt07_responder))
    copilot.start(**params)

    copilot.suggest()
    copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
    fb = copilot.record("find_tags uses TAG_RE to extract, lowercase, and deduplicate hashtags.")

    assert "MT-07" in seen_tasks
    assert "EV-01" not in seen_tasks
    assert "insufficient validated checklist evidence" in fb["assessment"].lower()
    assert [item for item in copilot._adapter._ledger._items if item.source_type == "answer"] == []  # noqa: SLF001
    report = copilot.report()
    assert report["skills"]["understanding"]["evidence"] == []
    assert report["skills"]["design_reasoning"]["evidence"] == []


def test_mt07_invalid_excerpt_id_rejected_and_diagnosable(tmp_path: Path) -> None:
    """MT-07 facts citing non-existent excerpt_ids are rejected before EV-01 and remain diagnosable."""
    seen_tasks: list[str] = []

    def _bad_excerpt_mt07_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        seen_tasks.append(prompt.task_id)
        if prompt.task_id == "MT-07":
            return RawGeneration(
                text=json.dumps({
                    "facts": [
                        {
                            "text": "find_tags uses TAG_RE.",
                            "excerpt_ids": ["ex_invented_999"],
                            "required": True,
                            "category": "control_flow",
                        }
                    ]
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_bad_excerpt_mt07_responder))
    copilot.start(**params)

    copilot.suggest()
    copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
    fb = copilot.record("find_tags uses TAG_RE to extract hashtags.")

    assert "MT-07" in seen_tasks
    assert "EV-01" not in seen_tasks
    assert "insufficient validated checklist evidence" in fb["assessment"].lower()
    asked_rec = copilot.asked_history[-1]
    assert asked_rec.checklist_mode == "adhoc_lexical_fallback"
    assert asked_rec.checklist_reason == "mt07_all_facts_rejected_grounding_or_anchors"
    assert all(f.grounding is not None and not f.grounding.assessable for f in asked_rec.expected_facts)


def test_mt07_ev01_grounding_failure_is_diagnosable_and_blocks_evidence(tmp_path: Path) -> None:
    """When MT-07 cites a valid excerpt_id but EV-01 returns insufficient_evidence, no EvidenceItem is created."""
    seen_tasks: list[str] = []

    def _ev01_fail_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        seen_tasks.append(prompt.task_id)
        if prompt.task_id == "EV-01":
            return RawGeneration(
                text=json.dumps({
                    "status": "insufficient_evidence",
                    "supporting_excerpt_ids": [],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": None,
                    "explanation": "Excerpt does not substantiate claim.",
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_ev01_fail_responder))
    copilot.start(**params)

    copilot.suggest()
    copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
    fb = copilot.record("find_tags uses TAG_RE to extract hashtags.")

    assert "MT-07" in seen_tasks
    assert "EV-01" in seen_tasks
    assert "insufficient validated checklist evidence" in fb["assessment"].lower()
    asked_rec = copilot.asked_history[-1]
    assert asked_rec.checklist_mode == "adhoc_lexical_fallback"
    assert asked_rec.checklist_reason == "mt07_all_facts_rejected_grounding_or_anchors"
    assert [item for item in copilot._adapter._ledger._items if item.source_type == "answer"] == []  # noqa: SLF001


def test_single_mt07_fact_single_ev01_produces_evidence_item_and_report(tmp_path: Path) -> None:
    """One MT-07 fact -> one EV-01 call -> record() -> EvidenceItem -> EvidenceLedger -> report."""
    seen_tasks: list[str] = []

    def _single_fact_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        seen_tasks.append(prompt.task_id)
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fact_ids],
                    "specificity": "specific_correct" if fact_ids else "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_single_fact_responder))
    copilot.start(**params)

    copilot.suggest()
    copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
    fb = copilot.record("find_tags uses TAG_RE to extract, lowercase, and deduplicate hashtags.")

    assert seen_tasks.count("MT-07") == 1
    assert seen_tasks.count("EV-01") == 1
    assert "insufficient validated checklist evidence" not in fb["assessment"].lower()
    answer_items = [item for item in copilot._adapter._ledger._items if item.source_type == "answer"]  # noqa: SLF001
    assert len(answer_items) == 1
    report = copilot.report()
    assert any(
        item.get("type") == "answer"
        for item in report["skills"]["understanding"]["evidence"] + report["skills"]["design_reasoning"]["evidence"]
    )


def test_two_mt07_facts_budget_exhaustion_preserves_first_validated_fact(tmp_path: Path) -> None:
    """Aggregate-budget exhaustion after fact 1 preserves fact 1 as assessable and rejects fact 2."""
    from ai_interviewer.llm_gateway.gateway import LLMGateway
    from ai_interviewer.llm_gateway.tasks import RankedExcerpt
    from ai_interviewer.state_evidence.grounding import FactGroundingValidator

    repo_dir = tmp_path / "selfchat"
    (repo_dir / "selfchat").mkdir(parents=True)
    (repo_dir / "selfchat" / "message.py").write_text(
        "def find_tags(text):\n    return sorted({m.lower() for m in TAG_RE.findall(text)})\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    ctx = ValidationContext(repo_paths={"selfchat": repo_dir})
    anc = CodeAnchor(repo="selfchat", path="selfchat/message.py", start_line=1, end_line=2)
    ex = RankedExcerpt(excerpt_id="ex_1", source_type="code", content="def find_tags(text): ...")
    f1 = ExpectedFact(fact_id="f1", text="find_tags lowercases matched tags.", anchors=[anc], required=True)
    f2 = ExpectedFact(fact_id="f2", text="find_tags returns sorted unique tags.", anchors=[anc], required=False)

    now = [0.0]

    def _clock() -> float:
        return now[0]

    def _ev01_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        now[0] += 0.12
        return MockLLMRuntime().generate(prompt, config)

    gw = LLMGateway(runtime=_RuntimeDeclaredMock(_ev01_responder))
    validator = FactGroundingValidator()
    validated, diag = validator.validate_facts(
        [f1, f2],
        validation_context=ctx,
        expected_project_id="proj_selfchat",
        expected_repo_name="selfchat",
        excerpts_by_fact_id={"f1": [ex], "f2": [ex]},
        anchors_by_excerpt_id={"ex_1": anc},
        gateway=gw,
        total_budget_seconds=0.15,
        clock=_clock,
    )
    assert diag["budget_exhausted"] is True
    assert validated[0].grounding is not None and validated[0].grounding.assessable is True
    assert validated[1].grounding is not None and validated[1].grounding.assessable is False
    assert validated[1].grounding.failure_reason == "grounding_budget_exhausted"


def test_ev01_timeout_and_busy_recovery_allows_subsequent_mt08() -> None:
    """EV-01 timeout -> busy_timed_out -> worker finishes -> MT-08 recovers and succeeds."""
    import threading
    import time
    from ai_interviewer.llm_gateway.gateway import LLMGateway
    from ai_interviewer.llm_gateway.tasks import ChecklistItem, FactGroundingInput, MT08Input, RankedExcerpt

    release_ev01 = threading.Event()

    class _ExclusiveRecoveryRuntime(MockLLMRuntime):
        @property
        def requires_exclusive_context(self) -> bool:
            return True

        def generate_cancellable(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            if prompt.task_id == "EV-01":
                release_ev01.wait(timeout=0.3)
            raw = super().generate(prompt, config)
            return RawGeneration(
                text=raw.text,
                finish_reason=raw.finish_reason,
                evaluation_provenance="runtime_declared",
            )

    gw = LLMGateway(runtime=_ExclusiveRecoveryRuntime(), default_timeout_seconds=0.05)
    ev_resp = gw.invoke_fact_grounding(
        FactGroundingInput(
            fact_text="find_tags lowercases tags.",
            excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content="m.lower()")],
        ),
        timeout_seconds=0.05,
    )
    assert ev_resp.fallback_used is True
    assert gw.runtime_state == "busy_timed_out"

    # Let the timed-out worker finish, then MT-08 must recover to ready and succeed.
    time.sleep(0.35)
    mt08_resp = gw.invoke(
        "MT-08",
        MT08Input(
            asked_text="How does find_tags work?",
            checklist=[ChecklistItem(fact_id="f1", text="find_tags lowercases tags.")],
            candidate_answer="find_tags lowercases matched tags.",
        ),
        timeout_seconds=2.0,
    )
    assert mt08_resp.fallback_used is False
    assert gw.runtime_state == "ready"


def test_ev01_partially_supported_blocks_evidence_item_and_logs_safe_diag(
    tmp_path: Path, caplog
) -> None:
    """EV-01 partially_supported allows grading but blocks full-coverage EvidenceItem creation; logs stay safe."""
    import logging

    def _partial_ev01_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "EV-01":
            return RawGeneration(
                text=json.dumps({
                    "status": "partially_supported",
                    "supporting_excerpt_ids": [
                        prompt.user_content.split('label="excerpt[0]:', 1)[1].split('"', 1)[0]
                    ],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": "def find_tags",
                    "explanation": "Supports extraction only.",
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fact_ids],
                    "specificity": "specific_correct",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_partial_ev01_responder))
    copilot.start(**params)

    secret_answer_phrase = "UNIQUE_CANDIDATE_PHRASE_XYZ_987"
    with caplog.at_level(logging.INFO, logger="ai_interviewer.llm_gateway"):
        copilot.suggest()
        copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
        copilot.record(f"find_tags uses TAG_RE and {secret_answer_phrase}.")

    assert [item for item in copilot._adapter._ledger._items if item.source_type == "answer"] == []  # noqa: SLF001
    diag_records = [r.getMessage() for r in caplog.records if "Turn evidence diag" in r.getMessage()]
    assert len(diag_records) == 1
    assert "full_coverage=0" in diag_records[0]
    assert "evidence_built=0" in diag_records[0]
    assert secret_answer_phrase not in diag_records[0]
    assert "TAG_RE" not in diag_records[0]


def test_mt08_fact_id_mismatch_and_non_covered_statuses_block_evidence(tmp_path: Path) -> None:
    """MT-08 fact_id mismatch (incomplete=True) and partial/contradicted statuses never produce EvidenceItems."""
    mode = {"case": "mismatch"}

    def _mt08_gate_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            if mode["case"] == "mismatch":
                return RawGeneration(
                    text=json.dumps({
                        "fact_results": [{"fact_id": "wrong_id_123", "status": "covered"}],
                        "specificity": "specific_correct",
                        "manipulation_flags": [],
                    }),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [
                        {"fact_id": fid, "status": mode["case"]} for fid in fact_ids
                    ],
                    "specificity": "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return MockLLMRuntime().generate(prompt, config)

    for case in ("mismatch", "partial", "absent", "contradicted"):
        mode["case"] = case
        params = _stage_candidate("candidate_01", tmp_path / case, mode="copilot")
        copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_mt08_gate_responder))
        copilot.start(**params)
        copilot.suggest()
        copilot.asked("In selfchat/message.py, how does find_tags handle hashtags?")
        copilot.record("find_tags uses TAG_RE to extract, lowercase, and deduplicate hashtags.")
        assert [item for item in copilot._adapter._ledger._items if item.source_type == "answer"] == []  # noqa: SLF001


def test_mt06_design_reasoning_l2_reconciles_to_understanding_and_reaches_report(tmp_path: Path) -> None:
    """MT-06 returning design_reasoning level<=2 on an understanding question reconciles and populates report."""
    def _mt06_dr_l2_responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-06":
            return RawGeneration(
                text=json.dumps({"area": "design_reasoning", "level": 2, "identifiers": []}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-08":
            fact_ids = _extract_checklist_fact_ids(prompt.user_content)
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fact_ids],
                    "specificity": "specific_correct" if fact_ids else "vague",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return MockLLMRuntime().generate(prompt, config)

    params = _stage_candidate("candidate_01", tmp_path, mode="copilot")
    copilot = AuthentIQCopilot(runtime=_RuntimeDeclaredMock(_mt06_dr_l2_responder))
    copilot.start(**params)

    copilot.suggest()
    copilot.asked("In selfchat/store.py, how does Store handle corrupted or truncated JSON lines?")
    copilot.record("Store._lines reads JSONL line by line, catches ValueError on broken lines, and continues.")

    asked_rec = copilot.asked_history[-1]
    assert asked_rec.mapped_area == "understanding"
    assert asked_rec.disagreement_detected is False
    answer_items = [item for item in copilot._adapter._ledger._items if item.source_type == "answer"]  # noqa: SLF001
    assert len(answer_items) == 1

    report = copilot.report()
    assert report["verdict"] == "Inconclusive"
    assert report["skills"]["ownership"] == {"level": None, "evidence": []}
    assert report["skills"]["understanding"]["level"] >= 1
    assert any(ev.get("type") == "answer" for ev in report["skills"]["understanding"]["evidence"])
    assert any(ev.get("type") == "code" for ev in report["skills"]["understanding"]["evidence"])
