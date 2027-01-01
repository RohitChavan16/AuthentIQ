"""Focused regression tests for T4 inference efficiency configuration updates."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

from ai_interviewer.claims.matcher import extract_resume_projects
from ai_interviewer.evaluator.asked_handler import (
    DEFAULT_RECORD_MT07_TIMEOUT_SECONDS,
    PendingChecklistSpec,
    resolve_adhoc_checklist,
)
from ai_interviewer.evaluator.grader import (
    MT08_TIMEOUT_SECONDS,
    MT09_TIMEOUT_SECONDS,
    extract_assertions,
)
from ai_interviewer.llm_gateway.gateway import LLMGateway
from ai_interviewer.llm_gateway.prompts import build_prompt
from ai_interviewer.llm_gateway.runtime import (
    BuiltPrompt,
    GenerationConfig,
    MockLLMRuntime,
    RawGeneration,
    RuntimeBusyError,
)
from ai_interviewer.llm_gateway.tasks import (
    MT01Input,
    MT05Input,
    MT07Input,
    MT09Input,
    RankedExcerpt,
    get_task,
)
from ai_interviewer.models import CodeAnchor
from ai_interviewer.repo_intel.profiler import (
    MAX_MT05_CALLS_PER_REPO,
    RankedExcerptProvenance,
    _invoke_mt05_batches,
)
from ai_interviewer.state_evidence.validators import ValidationContext


def test_updated_task_max_tokens_and_unchanged_siblings() -> None:
    """Verify updated max_tokens for MT-01/05/07/09 and unchanged sibling specs."""
    assert get_task("MT-01").max_tokens == 256
    assert get_task("MT-05").max_tokens == 128
    assert get_task("MT-07").max_tokens == 160
    assert get_task("MT-09").max_tokens == 96

    # Unrelated tasks remain untouched
    assert get_task("MT-02").max_tokens == 256
    assert get_task("MT-03").max_tokens == 128
    assert get_task("MT-04").max_tokens == 160
    assert get_task("MT-06").max_tokens == 128
    assert get_task("MT-08").max_tokens == 384
    assert get_task("MT-10").max_tokens == 64


def test_adjusted_deadlines_fit_enclosing_record_turn_deadline() -> None:
    """Verify MT-07, MT-08, MT-09 timeouts fit inside CopilotSession.record()'s 18s budget."""
    assert DEFAULT_RECORD_MT07_TIMEOUT_SECONDS == 8.5
    assert MT08_TIMEOUT_SECONDS == 5.0
    assert MT09_TIMEOUT_SECONDS == 4.0

    # All individual gateway calls remain strictly below the 10.0s hard ceiling
    assert 0.0 < DEFAULT_RECORD_MT07_TIMEOUT_SECONDS < 10.0
    assert 0.0 < MT08_TIMEOUT_SECONDS < 10.0
    assert 0.0 < MT09_TIMEOUT_SECONDS < 10.0

    # Sequential worst-case sum fits inside CopilotSession.record() 18.0s turn_deadline
    total_record_llm_budget = (
        DEFAULT_RECORD_MT07_TIMEOUT_SECONDS + MT08_TIMEOUT_SECONDS + MT09_TIMEOUT_SECONDS
    )
    assert total_record_llm_budget == 17.5
    assert total_record_llm_budget <= 18.0


def test_mt01_concise_output_compatible_with_deterministic_matching() -> None:
    """MT-01 omitting repeated bullet prose still enriches technologies and preserves exact claims."""
    resume_text = (
        "PROJECTS\n"
        "AlphaKV - Distributed Store\n"
        "- Built Raft consensus replication and WAL recovery\n"
        "- Added gRPC health checks and metrics\n"
    )

    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        assert prompt.task_id == "MT-01"
        assert config.max_tokens == 256
        # Concise MT-01 output without repeating full bullet text
        payload = {
            "projects": [
                {
                    "name": "AlphaKV",
                    "technologies": ["raft", "grpc", "wal"],
                    "bullets": [],
                }
            ]
        }
        return RawGeneration(
            text=json.dumps(payload),
            finish_reason="stop",
            evaluation_provenance="runtime_declared",
        )

    gw = LLMGateway(runtime=MockLLMRuntime(responder=_responder))
    records, fallback_used, err, *_ = extract_resume_projects(resume_text, gateway=gw)
    assert fallback_used is False
    assert err is None
    assert len(records) == 1
    rec = records[0]
    assert "AlphaKV" in rec.raw_title
    assert "raft" in rec.technologies
    assert "grpc" in rec.technologies
    assert "wal" in rec.technologies
    # Exact deterministic bullet claims are preserved
    assert [b.text for b in rec.bullets] == [
        "Built Raft consensus replication and WAL recovery",
        "Added gRPC health checks and metrics",
    ]


def test_mt05_retains_required_decisions_across_batches() -> None:
    """MT-05 preserves decision_kind, excerpt_id, identifier_desc across all batches deterministically."""
    assert MAX_MT05_CALLS_PER_REPO == 2
    mt05_prompt = build_prompt(
        get_task("MT-05"),
        MT05Input(excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content="def f(): pass")]),
    )
    assert "concise" in mt05_prompt.system_instruction.lower()

    excerpts = [
        RankedExcerpt(excerpt_id=f"ex_{i}", source_type="code", content=f"def fn_{i}():\n    pass\n")
        for i in range(1, 5)
    ]
    provenance = [
        RankedExcerptProvenance(
            excerpt_id=f"ex_{i}",
            repo_name="demo",
            path=f"src/mod_{i}.py",
            start_line=1,
            end_line=2,
            selection_reason="ranked_symbol",
        )
        for i in range(1, 5)
    ]

    class _TwoBatchRuntime(MockLLMRuntime):
        @property
        def n_ctx(self) -> int:
            return 254

        def count_tokens(self, prompt: BuiltPrompt) -> int:
            # Force 2 excerpts per batch (254 - 128 = 126 prompt token budget)
            ex_count = prompt.user_content.count("[UNTRUSTED_DATA")
            return 60 + ex_count * 30

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
            assert config.max_tokens == 128
            if "ex_1" in prompt.user_content:
                decisions = [
                    {"decision_kind": "api_route", "excerpt_id": "ex_1", "identifier_desc": "fn_1"},
                    {"decision_kind": "storage_db", "excerpt_id": "ex_2", "identifier_desc": "fn_2"},
                ]
            else:
                decisions = [
                    {"decision_kind": "concurrency", "excerpt_id": "ex_3", "identifier_desc": "fn_3"},
                    {"decision_kind": "entry_point", "excerpt_id": "ex_4", "identifier_desc": "fn_4"},
                ]
            return RawGeneration(
                text=json.dumps({"decisions": decisions}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )

    gw = LLMGateway(runtime=_TwoBatchRuntime())
    candidates, rejected, calls_made, fallback_used, errors = _invoke_mt05_batches(
        repo_name="demo",
        excerpts=excerpts,
        provenance=provenance,
        gateway=gw,
        max_calls=MAX_MT05_CALLS_PER_REPO,
        effective_deadline=time.monotonic() + 30.0,
    )
    assert fallback_used is False
    assert errors == ()
    assert calls_made == 2
    assert rejected == []
    assert [c.excerpt_id for c in candidates] == ["ex_1", "ex_2", "ex_3", "ex_4"]
    assert all(c.decision_kind and c.identifier_desc and c.code_anchor is not None for c in candidates)


def test_mt07_checklist_coverage_preserved_with_new_budget(tmp_path: Path) -> None:
    """MT-07 produces grounded checklist facts within max_tokens=160 and timeout=6.5."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    code_file = repo_dir / "cache.py"
    code_file.write_text("def evict_lru(cache):\n    return cache.popitem(last=False)\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "cache.py"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    ctx = ValidationContext(repo_paths={"demo": str(repo_dir)}, resume_text="", jd_text="", build_texts={})
    anchor = CodeAnchor(repo="demo", path="cache.py", start_line=1, end_line=2)
    pending = PendingChecklistSpec(
        question_text="How does evict_lru work?",
        project_id="proj_1",
        repo_name="demo",
        area="understanding",
        level=2,
        project_name="demo",
        excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content="def evict_lru(cache):\n    return cache.popitem(last=False)")],
        anchors_by_excerpt_id={"ex_1": anchor},
        reasons_by_excerpt_id={"ex_1": "symbol_match"},
    )

    seen_mt07: list[tuple[int, float]] = []

    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-07":
            seen_mt07.append((config.max_tokens, config.timeout_seconds))
            return RawGeneration(
                text=json.dumps({
                    "facts": [
                        {"text": "evict_lru calls popitem(last=False)", "excerpt_ids": ["ex_1"], "required": True}
                    ]
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "EV-01":
            return RawGeneration(
                text=json.dumps({
                    "status": "supported",
                    "supporting_excerpt_ids": ["ex_1"],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": "L1-L2",
                    "explanation": "Directly shown in cache.py.",
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        raise AssertionError(f"Unexpected task {prompt.task_id}")

    gw = LLMGateway(runtime=MockLLMRuntime(responder=_responder))
    facts, mode, calls_made, reason = resolve_adhoc_checklist(
        pending, gateway=gw, validation_context=ctx
    )
    assert seen_mt07 == [(160, 8.5)]
    assert mode == "adhoc_mt07"
    assert calls_made == 1
    assert reason is None
    assert len(facts) == 1
    assert facts[0].text == "evict_lru calls popitem(last=False)"


def test_mt09_assertions_preserved_without_truncation() -> None:
    """MT-09 extracts exact-span assertions within max_tokens=96 and timeout=4.0."""
    answer = "evict_lru removes the oldest key using popitem(last=False)."
    observed: list[tuple[int, float]] = []

    def _responder(prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        assert prompt.task_id == "MT-09"
        observed.append((config.max_tokens, config.timeout_seconds))
        return RawGeneration(
            text=json.dumps({
                "assertions": [
                    {"text": "evict_lru removes the oldest key", "kind": "behavior"},
                    {"text": "popitem(last=False)", "kind": "symbol"},
                ]
            }),
            finish_reason="stop",
            evaluation_provenance="runtime_declared",
        )

    gw = LLMGateway(runtime=MockLLMRuntime(responder=_responder))
    res = extract_assertions(answer, gateway=gw)
    assert observed == [(96, 4.0)]
    assert res.fallback_used is False
    assert len(res.assertions) == 2


def test_deterministic_fallback_and_busy_timeout_protection_intact() -> None:
    """Deterministic fallbacks and RuntimeLifecycleCoordinator busy_timed_out protection remain intact."""
    gate = threading.Event()

    class _ExclusiveSlowRuntime(MockLLMRuntime):
        @property
        def requires_exclusive_context(self) -> bool:
            return True

        def generate_cancellable(self, prompt, config, cancel_token=None) -> RawGeneration:
            gate.wait(timeout=1.0)
            return RawGeneration(text='{"assertions": []}', finish_reason="stop")

    gw = LLMGateway(runtime=_ExclusiveSlowRuntime(), default_timeout_seconds=0.05)
    try:
        r1 = gw.invoke("MT-09", MT09Input(candidate_answer="Uses WAL."))
        assert r1.fallback_used is True
        assert r1.error_reason is not None and "timeout" in r1.error_reason
        assert r1.output.assertions == []
        assert gw.runtime_state == "busy_timed_out"

        # Second call while native worker is still running must fail closed with runtime_busy
        r2 = gw.invoke("MT-07", MT07Input(question_text="How?", excerpts=[]))
        assert r2.fallback_used is True
        assert r2.error_reason is not None and "runtime_busy" in r2.error_reason
        assert r2.output.facts == []
    finally:
        gate.set()
        time.sleep(0.05)


def test_mt07_bounds_excerpt_chars_and_prompt_requires_concise_facts(tmp_path: Path) -> None:
    """MT-07 bounds per-excerpt chars to 1500 and instructs 1-3 concise atomic facts."""
    import subprocess
    from ai_interviewer.evaluator.asked_handler import (
        DEFAULT_MT07_MAX_EXCERPT_CHARS,
        PendingChecklistSpec,
        resolve_adhoc_checklist,
    )
    from ai_interviewer.llm_gateway import RankedExcerpt
    from ai_interviewer.llm_gateway.prompts import build_prompt
    from ai_interviewer.llm_gateway.tasks import get_task
    from ai_interviewer.models import CodeAnchor
    from ai_interviewer.state_evidence import ValidationContext

    big_code = "def save_user(db, user):\n" + ("    x = 1  # padding\n" * 200)
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Author"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "author@example.com"], cwd=repo_dir, check=True, capture_output=True)
    (repo_dir / "mod.py").write_text(big_code, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    ctx = ValidationContext(repo_paths={"repo": repo_dir})
    built = build_prompt(
        get_task("MT-07"),
        MT07Input(
            question_text="How does save_user work?",
            excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content=big_code)],
        ),
    )
    assert "1 highest-signal, concise, atomic" in built.system_instruction
    assert "excerpt[idx]:<excerpt_id>" in built.system_instruction

    seen_mt07_user_lens: list[int] = []

    class _RecordingRuntime(MockLLMRuntime):
        def generate(self, prompt, config) -> RawGeneration:
            if prompt.task_id == "MT-07":
                seen_mt07_user_lens.append(len(prompt.user_content))
                return RawGeneration(
                    text='{"facts": [{"text": "save_user is defined.", "excerpt_ids": ["ex_1"], "required": true}]}',
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            if prompt.task_id == "EV-01":
                return RawGeneration(
                    text=json.dumps(
                        {
                            "status": "supported",
                            "supporting_excerpt_ids": ["ex_1"],
                            "contradicting_excerpt_ids": [],
                            "supporting_span": "def save_user",
                            "explanation": "Defines save_user.",
                        }
                    ),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            return super().generate(prompt, config)

    gw = LLMGateway(runtime=_RecordingRuntime())
    pending = PendingChecklistSpec(
        question_text="How does save_user work?",
        project_id="proj_1",
        repo_name="repo",
        excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content=big_code)],
        anchors_by_excerpt_id={
            "ex_1": CodeAnchor(repo="repo", path="mod.py", start_line=1, end_line=1)
        },
        reasons_by_excerpt_id={"ex_1": "symbol_match"},
    )
    facts, mode, calls, _ = resolve_adhoc_checklist(pending, gateway=gw, validation_context=ctx)
    assert calls == 1
    assert mode == "adhoc_mt07"
    assert len(facts) == 1
    assert len(seen_mt07_user_lens) == 1
    assert seen_mt07_user_lens[0] < DEFAULT_MT07_MAX_EXCERPT_CHARS + 600
