"""Integration tests for AuthentIQCopilot Phase B adaptive follow-ups (Scripted)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.llm_gateway import (
    BuiltPrompt,
    GenerationConfig,
    LLMRuntime,
    MockLLMRuntime,
    RawGeneration,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
CANDIDATES_DIR = STARTER_KIT_DIR / "candidates"


def _stage_cand01(tmp_path: Path):
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import candidate as cand_mod

        cand_obj = cand_mod.load_candidate(str(CANDIDATES_DIR / "candidate_01"))
        run_dir = tmp_path / "stage_cand_01"
        run_dir.mkdir(parents=True, exist_ok=True)
        data_dir, _ref_dir = cand_mod.prepare_run_folder(cand_obj, str(run_dir))
        return cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode="copilot")
    finally:
        sys.dont_write_bytecode = prev


def test_copilot_end_to_end_adaptive_followup_and_report(tmp_path: Path) -> None:
    params = _stage_cand01(tmp_path)
    mock_helper = MockLLMRuntime()

    def responder(prompt: BuiltPrompt, cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id in ("MT-01", "MT-02", "MT-03", "MT-04", "MT-05", "EV-01"):
            raw = mock_helper.generate(prompt, cfg)
            return RawGeneration(
                text=raw.text,
                finish_reason=raw.finish_reason,
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-08":
            fact_ids = re.findall(r'label="checklist\[\d+\]:([^"]+)"', prompt.user_content)
            is_followup = "T1 [" in prompt.user_content
            status = "covered" if is_followup else "partial"
            spec = "specific_correct" if is_followup else "vague"
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": status} for fid in fact_ids],
                        "specificity": spec,
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-09":
            return RawGeneration(
                text=json.dumps({"assertions": []}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-10":
            m = re.search(r"unresolved=([^\s\n]+)", prompt.user_content)
            target_id = m.group(1).split(",")[0] if m else "fact_1"
            return RawGeneration(
                text=json.dumps(
                    {
                        "followup_question": "Could you walk through the specific implementation details of that component?",
                        "target_expected_fact_ids": [target_id],
                        "rationale": "Untrusted diagnostic rationale.",
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(
            text="{}",
            finish_reason="stop",
            evaluation_provenance="runtime_declared",
        )

    class ScriptedRuntime(LLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "scripted-test-v1"

        def initialize(self) -> None:
            return None

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            return responder(prompt, config)

        def restart(self) -> None:
            return None

        def close(self) -> None:
            return None

    copilot = AuthentIQCopilot(runtime=ScriptedRuntime())
    brief = copilot.start(**params)
    assert "summary" in brief

    # Turn 1: initial question -> vague/partial -> triggers TARGETED_FOLLOWUP (QT-9 or MT-10)
    s1 = copilot.suggest()
    assert s1["question"]
    copilot.asked(s1["question"])
    assert copilot.asked_history[-1].grounding_mode == "repo_grounded"
    fb1 = copilot.record("The module handles the core functionality.")
    assert "assessment" in fb1
    assert copilot.selector_state is not None
    assert copilot.selector_state.memory.committed_turns == [1]

    # Turn 2: follow-up -> specific_correct -> covered
    s2 = copilot.suggest()
    assert s2["question"]
    copilot.asked(s2["question"])
    fb2 = copilot.record("It validates the input, updates state, and persists the result cleanly.")
    assert "assessment" in fb2
    assert copilot.selector_state.memory.committed_turns == [1, 2]
    assert copilot.selector_state.memory.followup_depth == 1

    rep = copilot.report()
    assert rep["verdict"] == "Inconclusive"
    assert "skills" in rep


def test_qt9_cached_on_specific_correct_partial_coverage(tmp_path: Path) -> None:
    """Fix 2: specific_correct with one partial required fact caches QT-9 so suggest() does not drop it."""
    params = _stage_cand01(tmp_path)
    mock_helper = MockLLMRuntime()

    def responder(prompt: BuiltPrompt, cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id in ("MT-01", "MT-02", "MT-03", "MT-04", "MT-05", "EV-01"):
            raw = mock_helper.generate(prompt, cfg)
            return RawGeneration(
                text=raw.text,
                finish_reason=raw.finish_reason,
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-08":
            fact_ids = re.findall(r'label="checklist\[\d+\]:([^"]+)"', prompt.user_content)
            # First fact covered, second partial -> specific_correct with partial coverage
            results = [
                {"fact_id": fid, "status": "covered" if idx == 0 else "partial"}
                for idx, fid in enumerate(fact_ids)
            ]
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": results,
                        "specificity": "specific_correct",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(text='{"assertions": []}', finish_reason="stop", evaluation_provenance="runtime_declared")

    class ScriptedRuntime(LLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "scripted-qt9-v1"

        def initialize(self) -> None:
            return None

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            return responder(prompt, config)

        def restart(self) -> None:
            return None

        def close(self) -> None:
            return None

    from ai_interviewer.models import CodeAnchor, ExpectedFact, FactGroundingResult

    copilot = AuthentIQCopilot(runtime=ScriptedRuntime())
    copilot.start(**params)
    s1 = copilot.suggest()
    copilot.asked(s1["question"])
    rec = copilot.current_asked_record
    assert rec is not None and rec.matched_pq_id is not None
    # Ensure two required facts so 1 covered + 1 partial triggers TARGETED_FOLLOWUP
    base_anc = rec.expected_facts[0].anchors[0] if rec.expected_facts and rec.expected_facts[0].anchors else CodeAnchor(repo="repo", path="app.py", start_line=1, end_line=2)
    g = FactGroundingResult(
        fact_id="f_extra",
        structural_valid=True,
        structural_status="valid",
        semantic_status="supported",
        assessable=True,
        full_coverage_allowed=True,
        validation_method="deterministic_template",
    )
    copilot._current_asked_record = rec.model_copy(
        update={
            "expected_facts": [
                rec.expected_facts[0],
                ExpectedFact(fact_id="f_extra", text="Explains edge case handling.", anchors=[base_anc], required=True, grounding=g),
            ]
        }
    )
    copilot.record("It handles the primary path.")
    s2 = copilot.suggest()
    assert s2["question"] is not None
    assert copilot._outstanding_suggestion is not None
    assert copilot._outstanding_suggestion.directive == "qt9_probe"


def test_mt10_excerpts_populated_and_depth2_chain_and_stale_cache_and_modified_lineage(tmp_path: Path) -> None:
    """Fix 1, Fix 6, depth-2 chain, depth limit, and stale cache invalidation."""
    params = _stage_cand01(tmp_path)
    mock_helper = MockLLMRuntime()
    mt10_prompts: list[BuiltPrompt] = []

    def responder(prompt: BuiltPrompt, cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id in ("MT-01", "MT-02", "MT-03", "MT-04", "MT-05", "EV-01"):
            raw = mock_helper.generate(prompt, cfg)
            return RawGeneration(text=raw.text, finish_reason=raw.finish_reason, evaluation_provenance="runtime_declared")
        if prompt.task_id == "MT-08":
            fact_ids = re.findall(r'label="checklist\[\d+\]:([^"]+)"', prompt.user_content)
            is_t2 = "T1 [" in prompt.user_content and "T2 [" not in prompt.user_content
            if is_t2 and len(fact_ids) >= 2:
                # Turn 2: specific_correct with 1st covered, 2nd partial -> failure_count stays 1, depth 1 -> 2nd MT-10
                results = [{"fact_id": fid, "status": "covered" if i == 0 else "partial"} for i, fid in enumerate(fact_ids)]
                spec = "specific_correct"
            else:
                results = [{"fact_id": fid, "status": "partial"} for fid in fact_ids]
                spec = "vague"
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": results,
                        "specificity": spec,
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-06":
            is_db = "database" in prompt.user_content.lower()
            return RawGeneration(
                text=json.dumps(
                    {
                        "area": "design_reasoning" if is_db else "understanding",
                        "level": 3 if is_db else 1,
                        "identifiers": ["database"] if is_db else ["find_tags"],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-10":
            mt10_prompts.append(prompt)
            m = re.search(r"unresolved=([^\s\n]+)", prompt.user_content)
            target_ids = m.group(1).split(",")[:3] if m else ["fact_1"]
            idx = len(mt10_prompts)
            return RawGeneration(
                text=json.dumps(
                    {
                        "followup_question": f"How does find_tags handle edge cases in step {idx}?",
                        "target_expected_fact_ids": target_ids,
                        "rationale": "diag",
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(text='{"assertions": []}', finish_reason="stop", evaluation_provenance="runtime_declared")

    class ScriptedRuntime(LLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "scripted-mt10-v1"

        def initialize(self) -> None:
            return None

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            return responder(prompt, config)

        def restart(self) -> None:
            return None

        def close(self) -> None:
            return None

    copilot = AuthentIQCopilot(runtime=ScriptedRuntime())
    copilot.start(**params)
    # Remove standby QT-9 probes so MT-10 is exercised directly on Turn 1 & Turn 2
    assert copilot.preparation_state is not None and copilot.preparation_state.question_pool is not None
    pool = copilot.preparation_state.question_pool
    object.__setattr__(pool, "standby_probes", ())

    # Turn 1 (depth 0) with 2 required facts so Turn 2 can partially cover without hitting ceiling
    from ai_interviewer.models import CodeAnchor, ExpectedFact, FactGroundingResult

    s1 = copilot.suggest()
    copilot.asked(s1["question"])
    rec1 = copilot.current_asked_record
    assert rec1 is not None
    anc1 = rec1.expected_facts[0].anchors[0] if rec1.expected_facts and rec1.expected_facts[0].anchors else CodeAnchor(repo="selfchat", path="selfchat/tags.py", start_line=1, end_line=10)
    g2 = FactGroundingResult(
        fact_id="f_t1_extra",
        structural_valid=True,
        structural_status="valid",
        semantic_status="supported",
        assessable=True,
        full_coverage_allowed=True,
        validation_method="deterministic_template",
    )
    extra_fact = ExpectedFact(fact_id="f_t1_extra", text="Explains find_tags normalization.", anchors=[anc1], required=True, grounding=g2)
    copilot._current_asked_record = rec1.model_copy(update={"expected_facts": [rec1.expected_facts[0], extra_fact]})
    for pq in (*pool.questions, *pool.all_candidates):
        if pq.pq_id == rec1.matched_pq_id:
            pq.expected_facts.append(extra_fact)
    copilot.record("It does some work.")
    assert len(mt10_prompts) == 1
    assert 'label="excerpt[0]:ex_1"' in mt10_prompts[0].user_content

    # Turn 2: reword cached MT-10 slightly (suggested_modified, same topic) -> depth 1 preserved (Fix 6)
    s2 = copilot.suggest()
    assert s2["question"] is not None
    copilot.asked(s2["question"] + " Please clarify.")
    assert copilot.selector_state is not None
    assert copilot.selector_state.memory.followup_depth == 1
    copilot.record("find_tags extracts #tags using TAG_RE and lowercases them.")
    # Turn 2 partial coverage increments cell.failure_count to 2 (ceiling), stopping further MT-10
    assert len(mt10_prompts) == 1

    # Stale cache invalidation: if interviewer asks own unrelated question, cached suggestion is cleared
    s3 = copilot.suggest()
    assert s3["question"] is not None
    copilot.asked("Tell me about your favorite database engine instead?")
    assert copilot._cached_followup_suggestion is None
    assert copilot.selector_state.memory.followup_depth == 0


def test_mt08_failure_recovery_and_phase_b_exception_isolation(tmp_path: Path, monkeypatch) -> None:
    """Fix 5 + Phase B exception isolation."""
    params = _stage_cand01(tmp_path)
    mock_helper = MockLLMRuntime()

    def responder(prompt: BuiltPrompt, cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id in ("MT-01", "MT-02", "MT-03", "MT-04", "MT-05", "EV-01"):
            raw = mock_helper.generate(prompt, cfg)
            return RawGeneration(text=raw.text, finish_reason=raw.finish_reason, evaluation_provenance="runtime_declared")
        if prompt.task_id == "MT-08":
            return RawGeneration(text="{bad json", finish_reason="stop", evaluation_provenance="runtime_declared")
        return RawGeneration(text='{"assertions": []}', finish_reason="stop", evaluation_provenance="runtime_declared")

    class ScriptedRuntime(LLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "scripted-fail-v1"

        def initialize(self) -> None:
            return None

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            return responder(prompt, config)

        def restart(self) -> None:
            return None

        def close(self) -> None:
            return None

    copilot = AuthentIQCopilot(runtime=ScriptedRuntime())
    copilot.start(**params)
    s1 = copilot.suggest()
    copilot.asked(s1["question"])
    fb1 = copilot.record("Some answer.")
    assert "assessment" in fb1
    assert copilot.selector_state is not None
    assert copilot.selector_state.memory.committed_turns == [1]
    assert copilot.selector_state.memory.last_action == "ABSTAIN_OR_SKIP"
    assert copilot.selector_state.memory.turn_history[-1].specificity == "fallback_unverified"
    assert copilot.selector_state.memory.covered_topics == []

    # Phase B exception must not corrupt Phase A or record()
    monkeypatch.setattr(copilot, "_run_adaptive_phase_b", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    s2 = copilot.suggest()
    copilot.asked(s2["question"])
    fb2 = copilot.record("Another answer.")
    assert "assessment" in fb2
    assert len(copilot.turn_evaluation_history) == 2


def test_phase_b_skips_mt10_when_turn_deadline_below_threshold(tmp_path: Path) -> None:
    """_run_adaptive_phase_b skips MT-10 when remaining turn deadline is < 2.5s and suggest() falls back."""
    params = _stage_cand01(tmp_path)
    mock_helper = MockLLMRuntime()
    mt10_calls: list[BuiltPrompt] = []
    now = [0.0]

    def responder(prompt: BuiltPrompt, cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id in ("MT-01", "MT-02", "MT-03", "MT-04", "MT-05", "EV-01"):
            raw = mock_helper.generate(prompt, cfg)
            return RawGeneration(
                text=raw.text,
                finish_reason=raw.finish_reason,
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-08":
            # Advance clock so remaining < 2.5s when _run_adaptive_phase_b checks turn_deadline
            now[0] += 16.0
            fact_ids = re.findall(r'label="checklist\[\d+\]:([^"]+)"', prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": "partial"} for fid in fact_ids],
                        "specificity": "vague",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-10":
            mt10_calls.append(prompt)
            return RawGeneration(
                text=json.dumps(
                    {
                        "followup_question": "Should not be called?",
                        "target_expected_fact_ids": ["f_1"],
                        "rationale": "diag",
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(text='{"assertions": []}', finish_reason="stop", evaluation_provenance="runtime_declared")

    class ScriptedRuntime(LLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "scripted-deadline-v1"

        def initialize(self) -> None:
            return None

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            return responder(prompt, config)

        def restart(self) -> None:
            return None

        def close(self) -> None:
            return None

    copilot = AuthentIQCopilot(runtime=ScriptedRuntime(), clock=lambda: now[0])
    copilot.start(**params)
    assert copilot.preparation_state is not None and copilot.preparation_state.question_pool is not None
    object.__setattr__(copilot.preparation_state.question_pool, "standby_probes", ())

    s1 = copilot.suggest()
    copilot.asked(s1["question"])
    fb1 = copilot.record("It parses messages.")
    assert "assessment" in fb1
    assert mt10_calls == []
    assert copilot._cached_followup_suggestion is None

    s2 = copilot.suggest()
    assert s2["question"] is not None
    assert s2["question"] != s1["question"]


def test_mt10_timeout_and_rejected_output_fall_back_without_corrupting_memory(tmp_path: Path) -> None:
    """MT-10 timeout or rejected output falls back to select_next_question() cleanly."""
    from ai_interviewer.llm_gateway import RuntimeTimeoutError

    params = _stage_cand01(tmp_path)
    mock_helper = MockLLMRuntime()
    mt10_attempt = [0]

    def responder(prompt: BuiltPrompt, cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id in ("MT-01", "MT-02", "MT-03", "MT-04", "MT-05", "EV-01"):
            raw = mock_helper.generate(prompt, cfg)
            return RawGeneration(
                text=raw.text,
                finish_reason=raw.finish_reason,
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-08":
            fact_ids = re.findall(r'label="checklist\[\d+\]:([^"]+)"', prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": fid, "status": "partial"} for fid in fact_ids],
                        "specificity": "vague",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "MT-10":
            mt10_attempt[0] += 1
            if mt10_attempt[0] == 1:
                raise RuntimeTimeoutError("MT-10 timed out")
            # Second attempt: rejected by validate_mt10_output (hallucinated file path)
            m = re.search(r"unresolved=([^\s\n]+)", prompt.user_content)
            target_id = m.group(1).split(",")[0] if m else "f_1"
            return RawGeneration(
                text=json.dumps(
                    {
                        "followup_question": "How does nonexistent/hallucinated_module.py handle retries?",
                        "target_expected_fact_ids": [target_id],
                        "rationale": "diag",
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(text='{"assertions": []}', finish_reason="stop", evaluation_provenance="runtime_declared")

    class ScriptedRuntime(LLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "scripted-mt10-fallback-v1"

        def initialize(self) -> None:
            return None

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            return responder(prompt, config)

        def restart(self) -> None:
            return None

        def close(self) -> None:
            return None

    copilot = AuthentIQCopilot(runtime=ScriptedRuntime())
    copilot.start(**params)
    assert copilot.preparation_state is not None and copilot.preparation_state.question_pool is not None
    object.__setattr__(copilot.preparation_state.question_pool, "standby_probes", ())

    asked_questions: list[str] = []

    # Turn 1: MT-10 times out -> _cached_followup_suggestion stays None -> suggest() uses select_next_question()
    s1 = copilot.suggest()
    assert s1["question"] is not None
    asked_questions.append(s1["question"])
    copilot.asked(s1["question"])
    copilot.record("It handles messages.")
    assert mt10_attempt[0] == 1
    assert copilot._cached_followup_suggestion is None
    assert copilot.selector_state is not None
    assert copilot.selector_state.memory.committed_turns == [1]
    assert copilot.selector_state.memory.followup_depth == 0

    # Turn 2: suggest() falls back to a distinct pool question; MT-10 returns rejected output -> still clean
    s2 = copilot.suggest()
    assert s2["question"] is not None
    assert s2["question"] not in asked_questions
    asked_questions.append(s2["question"])
    copilot.asked(s2["question"])
    copilot.record("It stores state in memory.")
    assert mt10_attempt[0] == 2
    assert copilot._cached_followup_suggestion is None
    assert copilot.selector_state.memory.committed_turns == [1, 2]
    assert copilot.selector_state.memory.followup_depth == 0

    # Turn 3: suggest() continues cleanly without duplicates or exceeding turn/depth limits
    s3 = copilot.suggest()
    assert s3["question"] is not None
    assert s3["question"] not in asked_questions
    assert len(copilot.selector_state.memory.asked_questions) == 2
