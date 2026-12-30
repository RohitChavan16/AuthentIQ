"""Hardware-independent T-0.5 Stage A unit tests for DEF-T05-02, DEF-T05-03, and DEF-T05-04.

All tests run exclusively against deterministic fake/mock runtime bindings and
synchronization primitives without real llama.cpp bindings, model files, or T4 hardware.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.llm_gateway import (
    TASK_REGISTRY,
    BuiltPrompt,
    CancellationToken,
    ChecklistItem,
    GenerationConfig,
    LLMGateway,
    LLMRuntime,
    MT01Input,
    MT02Input,
    MT03Input,
    MT03Output,
    MT08Input,
    MT09Input,
    MockLLMRuntime,
    RawGeneration,
    RuntimeUnavailableError,
    get_runtime_lifecycle,
    get_task,
)


class FakeNativeRuntime(LLMRuntime):
    """Fake non-thread-safe native runtime instrumented for race/abort/token tests."""

    def __init__(
        self,
        *,
        n_ctx: int | None = None,
        token_counter: Any = None,
        cooperative_cancel: bool = False,
        reset_timeout_fails: bool = False,
    ) -> None:
        self._n_ctx = n_ctx
        self._token_counter = token_counter
        self._cooperative_cancel = cooperative_cancel
        self._reset_timeout_fails = reset_timeout_fails
        self._guard = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.overlap_detected = False
        self.lifecycle_overlap = False
        self.init_count = 0
        self.restart_count = 0
        self.generate_calls = 0
        self.close_count = 0
        self.cancel_hook_calls = 0
        self.reset_timeout_calls = 0

        self.entered = threading.Event()
        self.release = threading.Event()
        self.should_block = False
        self.crash_after_release: BaseException | None = None
        self.response_factory: Any = None

    @property
    def runtime_id(self) -> str:
        return "fake-native-exclusive-v1"

    @property
    def requires_exclusive_context(self) -> bool:
        return True

    @property
    def n_ctx(self) -> int | None:
        return self._n_ctx

    def count_tokens(self, prompt: BuiltPrompt) -> int | None:
        if callable(self._token_counter):
            return self._token_counter(prompt)
        return self._token_counter

    def initialize(self) -> None:
        with self._guard:
            if self.in_flight > 0:
                self.lifecycle_overlap = True
            self.init_count += 1

    def restart(self) -> None:
        with self._guard:
            if self.in_flight > 0:
                self.lifecycle_overlap = True
            self.restart_count += 1

    def close(self) -> None:
        with self._guard:
            if self.in_flight > 0:
                self.lifecycle_overlap = True
            self.close_count += 1

    def cancel_active_generation(self) -> None:
        self.cancel_hook_calls += 1

    def reset_after_timeout(self) -> None:
        self.reset_timeout_calls += 1
        if self._reset_timeout_fails:
            raise RuntimeError("Native KV reset failed")

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        return self.generate_cancellable(prompt, config, cancel_token=None)

    def generate_cancellable(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
        cancel_token: CancellationToken | None = None,
    ) -> RawGeneration:
        with self._guard:
            self.generate_calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            if self.in_flight > 1:
                self.overlap_detected = True

        try:
            self.entered.set()
            if self.should_block:
                if self._cooperative_cancel and cancel_token is not None:
                    # Wait deterministically for cooperative cancellation OR manual release
                    cancelled_evt = threading.Event()
                    cancel_token.register_callback(cancelled_evt.set)
                    while not self.release.is_set() and not cancelled_evt.is_set():
                        cancelled_evt.wait(timeout=1.0)
                    if cancelled_evt.is_set():
                        raise RuntimeError("Aborted cooperatively via CancellationToken")
                else:
                    self.release.wait(timeout=2.0)

            if self.crash_after_release is not None:
                raise self.crash_after_release

            if callable(self.response_factory):
                return self.response_factory(prompt, config)
            return RawGeneration(
                text=json.dumps({"claims": [{"claim_type": "feature", "quote": "Built WAL"}]}),
                finish_reason="stop",
                tokens_generated=10,
            )
        finally:
            with self._guard:
                self.in_flight -= 1


def _sample_payloads() -> dict[str, dict[str, Any]]:
    """Minimal schema-valid outputs for all ten MT tasks."""
    return {
        "MT-01": {
            "projects": [
                {
                    "name": "LedgerVault",
                    "technologies": ["python"],
                    "bullets": ["Built append-only ledger"],
                }
            ]
        },
        "MT-02": {"claims": [{"claim_type": "feature", "quote": "Built append-only ledger"}]},
        "MT-03": {"label": "supports", "excerpt_id": "ex_1"},
        "MT-04": {
            "requirements": [
                {"quote": "Strong Python concurrency", "skills": ["python"], "assessable": True}
            ]
        },
        "MT-05": {
            "decisions": [
                {
                    "decision_kind": "architecture",
                    "excerpt_id": "ex_1",
                    "identifier_desc": "WALWriter",
                }
            ]
        },
        "MT-06": {"area": "understanding", "level": 2, "identifiers": ["WALWriter"]},
        "MT-07": {"facts": [{"text": "Appends before fsync", "excerpt_ids": ["ex_1"]}]},
        "MT-08": {
            "fact_results": [{"fact_id": "f1", "status": "covered"}],
            "specificity": "specific_correct",
            "manipulation_flags": ["direct_override"],
        },
        "MT-09": {"assertions": [{"text": "Writes WAL synchronously", "kind": "behavior"}]},
        "MT-10": {
            "followup_question": "How does WALWriter ensure durability before acknowledging writes?",
            "target_expected_fact_ids": ["f1"],
            "rationale": "Targets missing durability detail.",
        },
    }


def test_exclusive_context_serializes_concurrent_calls_without_overlap() -> None:
    """Two concurrent callers against one non-thread-safe runtime never overlap."""
    rt = FakeNativeRuntime()
    rt.should_block = True
    gw1 = LLMGateway(runtime=rt, default_timeout_seconds=2.0)
    gw2 = LLMGateway(runtime=rt, default_timeout_seconds=2.0)

    results: list[Any] = []
    errors: list[BaseException] = []

    def _call_one() -> None:
        try:
            results.append(gw1.invoke("MT-02", MT02Input(bullet_text="First bullet")))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _call_two() -> None:
        try:
            results.append(gw2.invoke("MT-02", MT02Input(bullet_text="Second bullet")))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_call_one)
    t1.start()
    assert rt.entered.wait(timeout=2.0)
    assert get_runtime_lifecycle(rt).state == "generating"

    t2 = threading.Thread(target=_call_two)
    t2.start()
    # Allow t2 to block waiting on coordinator condition while t1 holds the exclusive slot
    rt.should_block = False
    rt.release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert not errors
    assert len(results) == 2
    assert all(not r.fallback_used for r in results)
    assert rt.overlap_detected is False
    assert rt.max_in_flight == 1
    assert rt.generate_calls == 2
    assert get_runtime_lifecycle(rt).state == "ready"


def test_timed_out_exclusive_context_blocks_second_call_until_safe_unwind() -> None:
    """A stuck timed-out request prevents a second generation from entering the context."""
    rt = FakeNativeRuntime(cooperative_cancel=False)
    rt.should_block = True
    gw = LLMGateway(runtime=rt, default_timeout_seconds=0.05, cancel_grace_seconds=0.0)
    coord = get_runtime_lifecycle(rt)

    first = gw.invoke("MT-02", MT02Input(bullet_text="Slow first call"))
    assert first.fallback_used is True
    assert first.error_reason is not None and "timeout" in first.error_reason.lower()
    assert coord.state == "busy_timed_out"
    assert rt.cancel_hook_calls >= 1

    # While first worker is still blocked inside FakeNativeRuntime, second call must fast-fail
    second = gw.invoke("MT-02", MT02Input(bullet_text="Second concurrent call"))
    assert second.fallback_used is True
    assert second.error_reason is not None and "runtime_busy" in second.error_reason
    assert rt.generate_calls == 1
    assert rt.overlap_detected is False

    # Releasing stuck worker resets cleanly and allows third call to succeed
    rt.should_block = False
    rt.release.set()
    deadline_evt = threading.Event()
    for _ in range(200):
        if coord.state == "ready":
            break
        deadline_evt.wait(timeout=0.01)

    assert coord.state == "ready"
    assert rt.reset_timeout_calls == 1
    third = gw.invoke("MT-02", MT02Input(bullet_text="Recovered third call"))
    assert third.fallback_used is False
    assert rt.generate_calls == 2


def test_sequential_call_waits_for_busy_timed_out_recovery_without_overlap() -> None:
    """A sequential request waits within its timeout budget for a timed-out worker to finish and reset."""
    rt = FakeNativeRuntime(cooperative_cancel=False)
    rt.should_block = True
    gw = LLMGateway(runtime=rt, default_timeout_seconds=0.05, cancel_grace_seconds=0.0)
    coord = get_runtime_lifecycle(rt)

    first = gw.invoke("MT-02", MT02Input(bullet_text="Slow first call"))
    assert first.fallback_used is True
    assert first.error_reason is not None and "timeout" in first.error_reason.lower()
    assert coord.state == "busy_timed_out"

    # Release the timed-out worker shortly after the second call begins waiting
    releaser = threading.Timer(0.08, rt.release.set)
    releaser.start()
    try:
        rt.should_block = False
        second = gw.invoke(
            "MT-02",
            MT02Input(bullet_text="Sequential call after timeout"),
            timeout_seconds=1.0,
        )
    finally:
        releaser.cancel()
        releaser.join(timeout=1.0)

    assert second.fallback_used is False
    assert rt.overlap_detected is False
    assert rt.max_in_flight == 1
    assert rt.reset_timeout_calls == 1
    assert rt.generate_calls == 2
    assert coord.state == "ready"


def test_permanently_stuck_worker_still_fails_with_runtime_busy() -> None:
    """A worker that stays stuck past the next request's timeout still fails safely with RuntimeBusyError."""
    rt = FakeNativeRuntime(cooperative_cancel=False)
    rt.should_block = True
    gw = LLMGateway(runtime=rt, default_timeout_seconds=0.05, cancel_grace_seconds=0.0)
    coord = get_runtime_lifecycle(rt)

    first = gw.invoke("MT-02", MT02Input(bullet_text="Permanently stuck call"))
    assert first.fallback_used is True
    assert coord.state == "busy_timed_out"

    try:
        second = gw.invoke(
            "MT-02",
            MT02Input(bullet_text="Blocked while still stuck"),
            timeout_seconds=0.05,
        )
        assert second.fallback_used is True
        assert second.error_reason is not None and "runtime_busy" in second.error_reason
        assert rt.overlap_detected is False
        assert rt.generate_calls == 1
        assert rt.reset_timeout_calls == 0
        assert coord.state == "busy_timed_out"
    finally:
        rt.should_block = False
        rt.release.set()
        gw.close(wait_timeout_seconds=1.0)


def test_timed_out_crash_or_failed_reset_transitions_to_unavailable() -> None:
    """Unclean timed-out unwind moves exclusive context to unavailable rather than ready."""
    rt = FakeNativeRuntime(cooperative_cancel=False, reset_timeout_fails=True)
    rt.should_block = True
    gw = LLMGateway(runtime=rt, default_timeout_seconds=0.05, cancel_grace_seconds=0.0)
    coord = get_runtime_lifecycle(rt)

    resp = gw.invoke("MT-02", MT02Input(bullet_text="Slow call"))
    assert resp.fallback_used is True
    assert coord.state == "busy_timed_out"

    rt.release.set()
    waiter = threading.Event()
    for _ in range(200):
        if coord.state == "unavailable":
            break
        waiter.wait(timeout=0.01)
    assert coord.state == "unavailable"

    blocked = gw.invoke("MT-02", MT02Input(bullet_text="After unavailable"))
    assert blocked.fallback_used is True
    assert blocked.error_reason is not None and "runtime_unavailable" in blocked.error_reason
    assert rt.generate_calls == 1


def test_cooperative_cancellation_unwinds_inside_grace_and_stays_ready() -> None:
    """Cooperative cancellation callback allows clean unwind and immediate next call."""
    rt = FakeNativeRuntime(cooperative_cancel=True)
    rt.should_block = True
    gw = LLMGateway(runtime=rt, default_timeout_seconds=0.05, cancel_grace_seconds=0.5)
    coord = get_runtime_lifecycle(rt)

    first = gw.invoke("MT-02", MT02Input(bullet_text="Cancelled cooperatively"))
    assert first.fallback_used is True
    assert coord.state == "ready"
    assert rt.cancel_hook_calls >= 1

    rt.should_block = False
    second = gw.invoke("MT-02", MT02Input(bullet_text="Immediate retry succeeds"))
    assert second.fallback_used is False
    assert rt.overlap_detected is False
    assert rt.generate_calls == 2


def test_close_waits_for_cooperative_active_generation_and_never_races() -> None:
    """Closing a gateway-owned runtime cancels active work and waits before closing."""
    rt = FakeNativeRuntime(cooperative_cancel=True)
    rt.should_block = True
    gw = LLMGateway(
        runtime=rt,
        default_timeout_seconds=5.0,
        owns_runtime=True,
        shutdown_wait_seconds=1.0,
    )
    coord = get_runtime_lifecycle(rt)
    call_results: list[Any] = []

    t = threading.Thread(
        target=lambda: call_results.append(
            gw.invoke("MT-02", MT02Input(bullet_text="Active during close"))
        )
    )
    t.start()
    assert rt.entered.wait(timeout=2.0)

    final_state = gw.close()
    t.join(timeout=2.0)

    assert final_state == "closed"
    assert coord.state == "closed"
    assert rt.close_count == 1
    assert rt.lifecycle_overlap is False
    assert call_results[0].fallback_used is True


def test_close_on_stuck_noncancellable_worker_enters_unavailable_without_unsafe_free(capsys) -> None:
    """If an active worker ignores cancel past close deadline, close avoids freeing live context."""
    rt = FakeNativeRuntime(cooperative_cancel=False)
    rt.should_block = True
    gw = LLMGateway(
        runtime=rt,
        default_timeout_seconds=5.0,
        owns_runtime=True,
        shutdown_wait_seconds=0.05,
    )
    coord = get_runtime_lifecycle(rt)

    t = threading.Thread(
        target=lambda: gw.invoke("MT-02", MT02Input(bullet_text="Stuck worker"))
    )
    t.start()
    assert rt.entered.wait(timeout=2.0)

    try:
        final_state = gw.close()
        assert final_state == "unavailable"
        assert coord.state == "unavailable"
        assert rt.close_count == 0
        assert rt.lifecycle_overlap is False
    finally:
        rt.release.set()
        t.join(timeout=2.0)

    captured = capsys.readouterr()
    assert captured.out == ""


def test_restart_during_active_generation_cancels_or_marks_unavailable_safely() -> None:
    """Coordinator restart waits for cooperative exit and blocks unsafe concurrent restart."""
    rt_coop = FakeNativeRuntime(cooperative_cancel=True)
    rt_coop.should_block = True
    gw_coop = LLMGateway(runtime=rt_coop, default_timeout_seconds=5.0)
    coord_coop = get_runtime_lifecycle(rt_coop)

    t1 = threading.Thread(
        target=lambda: gw_coop.invoke("MT-02", MT02Input(bullet_text="Restart coop"))
    )
    t1.start()
    assert rt_coop.entered.wait(timeout=2.0)
    rt_coop.should_block = False
    coord_coop.restart(wait_timeout_seconds=1.0)
    t1.join(timeout=2.0)
    assert coord_coop.state == "ready"
    assert rt_coop.restart_count >= 1
    assert rt_coop.lifecycle_overlap is False

    rt_stuck = FakeNativeRuntime(cooperative_cancel=False)
    rt_stuck.should_block = True
    gw_stuck = LLMGateway(runtime=rt_stuck, default_timeout_seconds=5.0)
    coord_stuck = get_runtime_lifecycle(rt_stuck)

    t2 = threading.Thread(
        target=lambda: gw_stuck.invoke("MT-02", MT02Input(bullet_text="Restart stuck"))
    )
    t2.start()
    assert rt_stuck.entered.wait(timeout=2.0)
    try:
        with pytest.raises(RuntimeUnavailableError, match="still running"):
            coord_stuck.restart(wait_timeout_seconds=0.05)
        assert coord_stuck.state == "unavailable"
        assert rt_stuck.restart_count == 0
        assert rt_stuck.lifecycle_overlap is False
    finally:
        rt_stuck.release.set()
        t2.join(timeout=2.0)


def test_caller_owned_vs_gateway_owned_lifecycle_and_copilot_reuse(tmp_path: Path) -> None:
    """Caller-owned runtimes survive session gateway.close(); owned ones shut down."""
    owned_rt = MockLLMRuntime()
    gw_default = LLMGateway()
    assert gw_default.owns_runtime is True
    assert gw_default.close() == "closed"
    assert gw_default.runtime_state == "closed"

    gw_owned = LLMGateway(runtime=owned_rt, owns_runtime=True)
    gw_owned.invoke("MT-02", MT02Input(bullet_text="Owned"))
    assert gw_owned.close() == "closed"
    assert owned_rt.close_count == 1

    shared_rt = MockLLMRuntime()
    gw_shared = LLMGateway(runtime=shared_rt)
    assert gw_shared.owns_runtime is False
    gw_shared.invoke("MT-02", MT02Input(bullet_text="Shared"))
    assert gw_shared.close() == "ready"
    assert shared_rt.close_count == 0

    # Shared runtime inside AuthentIQCopilot survives report() and next start() without re-init
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("# Projects\n- DemoApp: Built CLI tool in Python", encoding="utf-8")
    resume_pdf = tmp_path / "resume.pdf"
    resume_pdf.write_bytes(b"%PDF-1.4\n")
    jd_md = tmp_path / "jd.md"
    jd_md.write_text("# Requirements\n- Python CLI experience\n", encoding="utf-8")

    cop = AuthentIQCopilot(runtime=shared_rt)
    start_args = (
        {"text_path": str(resume_txt), "pdf_path": str(resume_pdf)},
        [],
        {"path": str(jd_md)},
        [],
        "copilot",
    )
    cop.start(*start_args)
    cop.report()
    assert shared_rt.init_count == 1
    assert shared_rt.close_count == 0
    cop.start(*start_args)
    cop.report()
    assert shared_rt.init_count == 1
    assert shared_rt.close_count == 0


def test_context_overflow_preflight_falls_back_without_runtime_restart() -> None:
    """When prompt_tokens + max_tokens > n_ctx, gateway falls back cleanly with 0 restarts."""
    # MT-02 max_tokens is 256; n_ctx=300 => prompt_tokens=45 overflows (45+256=301>300)
    rt = FakeNativeRuntime(n_ctx=300, token_counter=lambda _p: 45)
    gw = LLMGateway(runtime=rt)
    inp = MT02Input(bullet_text="Implemented streaming compaction")

    resp = gw.invoke("MT-02", inp)
    assert resp.fallback_used is True
    assert resp.attempts == 1
    assert rt.restart_count == 0
    assert rt.generate_calls == 0
    assert gw.cache_size == 0
    assert resp.error_reason is not None and "context_overflow" in resp.error_reason
    assert resp.output.claims[0].quote == "Implemented streaming compaction"

    # Exact fit (44 + 256 == 300) must proceed to generation normally
    rt_ok = FakeNativeRuntime(n_ctx=300, token_counter=lambda _p: 44)
    gw_ok = LLMGateway(runtime=rt_ok)
    resp_ok = gw_ok.invoke("MT-02", inp)
    assert resp_ok.fallback_used is False
    assert rt_ok.generate_calls == 1


def test_tokenizer_failure_during_preflight_falls_back_without_restart() -> None:
    """Tokenizer failures degrade deterministically without crashing or restarting."""
    def _broken_tok(_prompt: BuiltPrompt) -> int:
        raise RuntimeError("corrupt tokenizer vocabulary")

    for bad_counter in (_broken_tok, lambda _p: None, lambda _p: -5):
        rt = FakeNativeRuntime(n_ctx=512, token_counter=bad_counter)
        gw = LLMGateway(runtime=rt)
        resp = gw.invoke("MT-02", MT02Input(bullet_text="Implemented WAL"))
        assert resp.fallback_used is True
        assert resp.attempts == 1
        assert rt.restart_count == 0
        assert rt.generate_calls == 0
        assert gw.cache_size == 0
        assert resp.error_reason is not None and "tokenizer_error" in resp.error_reason


def test_all_nine_mt_schemas_emit_minlength_and_validate_defs_anyof_empty_whitespace() -> None:
    """Audit all ten MT schemas: deterministic JSON Schema, minLength=1, $defs/$ref/anyOf, strict validation."""
    valid_payloads = _sample_payloads()
    assert set(valid_payloads) == {*(f"MT-0{i}" for i in range(1, 10)), "MT-10"}

    defs_tasks = {"MT-01", "MT-02", "MT-04", "MT-05", "MT-07", "MT-08", "MT-09"}
    for task_id, spec in TASK_REGISTRY.items():
        schema_1 = spec.output_model.model_json_schema()
        schema_2 = spec.output_model.model_json_schema()
        assert json.dumps(schema_1, sort_keys=True) == json.dumps(schema_2, sort_keys=True)
        assert schema_1.get("additionalProperties") is False
        assert '"minLength": 1' in json.dumps(schema_1)

        if task_id in defs_tasks:
            assert "$defs" in schema_1
            assert "$ref" in json.dumps(schema_1)

        validated = spec.output_model.model_validate(valid_payloads[task_id])
        assert validated is not None

    # MT-03 nullable anyOf contract
    mt03_schema = get_task("MT-03").output_model.model_json_schema()
    excerpt_anyof = mt03_schema["properties"]["excerpt_id"]["anyOf"]
    assert {"minLength": 1, "type": "string"} in excerpt_anyof
    assert {"type": "null"} in excerpt_anyof
    assert MT03Output.model_validate({"label": "not_found", "excerpt_id": None}).excerpt_id is None
    assert MT03Output.model_validate({"label": "supports", "excerpt_id": "ex_1"}).excerpt_id == "ex_1"
    with pytest.raises(ValidationError):
        MT03Output.model_validate({"label": "supports", "excerpt_id": None})
    with pytest.raises(ValidationError):
        MT03Output.model_validate({"label": "contradicts", "excerpt_id": None})
    with pytest.raises(ValidationError):
        MT03Output.model_validate({"label": "not_found", "excerpt_id": "ex_1"})
    with pytest.raises(ValidationError):
        MT03Output.model_validate({"label": "supports", "excerpt_id": ""})
    with pytest.raises(ValidationError):
        MT03Output.model_validate({"label": "supports", "excerpt_id": "   "})

    mt08_schema = get_task("MT-08").output_model.model_json_schema()
    assert set(mt08_schema.get("required", [])) == {
        "fact_results",
        "specificity",
        "manipulation_flags",
    }

    # Reject empty ("") and whitespace-only ("   ") values across all NonEmptyText output fields
    invalid_cases: list[tuple[str, dict[str, Any]]] = [
        ("MT-01", {"projects": [{"name": "", "technologies": ["py"], "bullets": ["b"]}]}),
        ("MT-01", {"projects": [{"name": "   ", "technologies": ["py"], "bullets": ["b"]}]}),
        ("MT-01", {"projects": [{"name": "App", "technologies": [""], "bullets": ["b"]}]}),
        ("MT-01", {"projects": [{"name": "App", "technologies": ["py"], "bullets": ["  "]}]}),
        ("MT-02", {"claims": [{"claim_type": "feature", "quote": ""}]}),
        ("MT-02", {"claims": [{"claim_type": "feature", "quote": "\t\n "}]}),
        ("MT-03", {"label": "supports", "excerpt_id": ""}),
        ("MT-04", {"requirements": [{"quote": "", "skills": [], "assessable": True}]}),
        ("MT-04", {"requirements": [{"quote": "Req", "skills": [" "], "assessable": True}]}),
        ("MT-05", {"decisions": [{"decision_kind": "", "excerpt_id": "e", "identifier_desc": "d"}]}),
        ("MT-05", {"decisions": [{"decision_kind": "k", "excerpt_id": " ", "identifier_desc": "d"}]}),
        ("MT-06", {"area": "understanding", "level": 2, "identifiers": [""]}),
        ("MT-06", {"area": "understanding", "level": 2, "identifiers": ["   "]}),
        ("MT-07", {"facts": [{"text": "", "excerpt_ids": ["ex_1"]}]}),
        ("MT-07", {"facts": [{"text": "Valid", "excerpt_ids": [" "]}]}),
        ("MT-08", {"fact_results": [{"fact_id": "", "status": "covered"}], "specificity": "generic", "manipulation_flags": []}),
        ("MT-08", {"fact_results": [{"fact_id": "   ", "status": "covered"}], "specificity": "generic", "manipulation_flags": []}),
        ("MT-08", {"fact_results": [], "specificity": "generic", "manipulation_flags": [""]}),
        ("MT-08", {"specificity": "generic", "manipulation_flags": []}),
        ("MT-08", {"fact_results": [], "specificity": "generic"}),
        ("MT-09", {"assertions": [{"text": "", "kind": "behavior"}]}),
        ("MT-09", {"assertions": [{"text": "Valid", "kind": "   "}]}),
        ("MT-10", {"followup_question": "", "target_expected_fact_ids": ["f1"], "rationale": "diag"}),
        ("MT-10", {"followup_question": "   ", "target_expected_fact_ids": ["f1"], "rationale": "diag"}),
        ("MT-10", {"followup_question": "Valid question?", "target_expected_fact_ids": [], "rationale": "diag"}),
        ("MT-10", {"followup_question": "Valid question?", "target_expected_fact_ids": [""], "rationale": "diag"}),
        ("MT-10", {"followup_question": "Valid question?", "target_expected_fact_ids": ["f1"], "rationale": "   "}),
    ]
    for task_id, bad_payload in invalid_cases:
        spec = get_task(task_id)
        with pytest.raises(ValidationError):
            spec.output_model.model_validate(bad_payload)

    # Gateway fallback check when model returns empty or whitespace-only structured fields
    for bad_text in ('{"label": "supports", "excerpt_id": ""}', '{"label": "supports", "excerpt_id": "   "}'):
        gw = LLMGateway(
            runtime=MockLLMRuntime(
                responder=lambda _p, _c, t=bad_text: RawGeneration(text=t, finish_reason="stop")
            )
        )
        resp = gw.invoke("MT-03", MT03Input(claim_text="Built WAL", excerpts=[]))
        assert resp.fallback_used is True
        assert resp.error_reason is not None and "invalid_output" in resp.error_reason
        assert gw.cache_size == 0
