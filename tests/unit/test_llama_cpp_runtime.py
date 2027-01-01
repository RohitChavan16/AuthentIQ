"""Offline unit tests for LlamaCppRuntime, environment probing, and E-01 harness.

All tests inject fake llama_cpp modules / temporary local files; none download
weights or claim real T4 GGUF verification.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import pytest

from ai_interviewer.llm_gateway import (
    CancellationToken,
    GenerationConfig,
    LLMGateway,
    LlamaCppRuntime,
    PINNED_LLAMA_CPP_VERSION,
    RuntimeConfig,
    RuntimeCrashError,
    RuntimeTimeoutError,
    RuntimeUnavailableError,
    create_runtime,
    probe_llama_cpp_environment,
)
from ai_interviewer.llm_gateway.prompts import build_prompt
from ai_interviewer.llm_gateway.tasks import ChecklistItem, MT06Input, MT08Input, get_task

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCH_SCRIPT = _REPO_ROOT / "scripts" / "bench_runtime.py"


def _make_dummy_gguf(tmp_path: Path, name: str = "dummy.gguf", payload: bytes = b"GGUF\x03\x00\x00\x00test") -> tuple[Path, str]:
    path = tmp_path / name
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    return path, digest


class _FakeLlamaInstance:
    """Fake llama_cpp.Llama engine supporting dict/stream responses and telemetry."""

    def __init__(self, *, controller: dict[str, Any], **kwargs: Any) -> None:
        self.init_kwargs = dict(kwargs)
        self.controller = controller
        self.closed = False
        self.reset_calls = 0
        self.tokenize_calls = 0
        self.chat_calls: list[dict[str, Any]] = []

        if controller.get("emit_init_stdout"):
            print("FAKE_LLAMA_C_INIT_BANNER_SHOULD_GO_TO_STDERR")

        init_exc = controller.get("init_exception")
        if init_exc is not None:
            raise init_exc

        self._n_ctx = int(kwargs.get("n_ctx") or controller.get("default_n_ctx", 4096))
        controller["instances"].append(self)

    def n_ctx(self) -> int:
        return self._n_ctx

    def tokenize(self, text_bytes: bytes, add_bos: bool = True) -> list[int]:
        self.tokenize_calls += 1
        token_divisor = int(self.controller.get("token_divisor", 0))
        if token_divisor > 0:
            n_tokens = max(1, (len(text_bytes) + token_divisor - 1) // token_divisor)
        else:
            words = text_bytes.decode("utf-8", errors="replace").split()
            n_tokens = max(1, len(words))
        return list(range(n_tokens + (1 if add_bos else 0)))

    def create_chat_completion(self, **kwargs: Any) -> Any:
        self.chat_calls.append(dict(kwargs))
        if self.controller.get("emit_generate_stdout"):
            print("FAKE_LLAMA_GENERATE_STDOUT_SHOULD_GO_TO_STDERR")

        handler = self.controller.get("chat_handler")
        if callable(handler):
            return handler(self, kwargs)

        payload = self.controller.get(
            "response_json",
            {"area": "understanding", "level": 2, "identifiers": ["WALWriter"]},
        )
        text = payload if isinstance(payload, str) else json.dumps(payload)
        if kwargs.get("stream"):
            chunks = self.controller.get("stream_chunks")
            if chunks is None:
                chunks = [
                    {"choices": [{"delta": {"content": text[:10]}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": text[10:]}, "finish_reason": "stop"}]},
                ]
            return iter(chunks)

        return {
            "choices": [
                {
                    "message": {"content": text},
                    "finish_reason": self.controller.get("finish_reason", "stop"),
                }
            ],
            "usage": {"completion_tokens": 14},
        }

    def reset(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self.closed = True


def _make_fake_llama_module(
    *,
    version: str = PINNED_LLAMA_CPP_VERSION,
    supports_gpu_offload: bool = True,
    system_info: bytes | str = b"CUDA : ARCHS = 750 | BLAS = 1",
    controller: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    ctrl: dict[str, Any] = {"instances": []}
    if controller:
        ctrl.update(controller)

    class _FakeModule:
        __version__ = version

        @staticmethod
        def Llama(**kwargs: Any) -> _FakeLlamaInstance:
            return _FakeLlamaInstance(controller=ctrl, **kwargs)

        @staticmethod
        def llama_supports_gpu_offload() -> bool:
            return supports_gpu_offload

        @staticmethod
        def llama_print_system_info() -> bytes | str:
            return system_info

    return _FakeModule, ctrl


def test_probe_llama_cpp_environment_reports_pinned_match_and_gpu_offload() -> None:
    fake_mod, _ = _make_fake_llama_module(
        version=PINNED_LLAMA_CPP_VERSION,
        supports_gpu_offload=True,
        system_info=b"CUDA : ARCHS = 750",
    )
    info = probe_llama_cpp_environment(llama_module=fake_mod)
    assert info["installed"] is True
    assert info["version"] == PINNED_LLAMA_CPP_VERSION
    assert info["version_matches_pinned"] is True
    assert info["supports_gpu_offload"] is True
    assert info["system_info"] == "CUDA : ARCHS = 750"
    assert info["error"] is None


def test_probe_llama_cpp_environment_detects_version_mismatch_and_missing_pkg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mod, _ = _make_fake_llama_module(version="0.3.1", supports_gpu_offload=False)
    mismatch = probe_llama_cpp_environment(llama_module=fake_mod)
    assert mismatch["installed"] is True
    assert mismatch["version_matches_pinned"] is False
    assert mismatch["supports_gpu_offload"] is False

    import builtins

    real_import = builtins.__import__

    def _deny_llama_cpp(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "llama_cpp":
            raise ModuleNotFoundError("No module named 'llama_cpp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _deny_llama_cpp)
    missing = probe_llama_cpp_environment(llama_module=None)
    assert missing["installed"] is False
    assert missing["version"] is None
    assert missing["supports_gpu_offload"] is None
    assert "llama_cpp" in str(missing["error"])


def test_create_runtime_preserves_pending_local_gate_and_builds_llama_cpp(tmp_path: Path) -> None:
    with pytest.raises(RuntimeUnavailableError, match="D-M1..D-M7"):
        create_runtime(RuntimeConfig(backend="pending_local"))

    no_model_rt = create_runtime(RuntimeConfig(backend="llama_cpp", model_path=None))
    assert isinstance(no_model_rt, LlamaCppRuntime)
    with pytest.raises(RuntimeUnavailableError, match="model_path"):
        no_model_rt.initialize()

    with pytest.raises(ValueError, match="64-character hex"):
        RuntimeConfig(backend="llama_cpp", model_path="model.gguf", model_sha256="not-a-sha")

    model_file, digest = _make_dummy_gguf(tmp_path)
    rt = create_runtime(
        RuntimeConfig(
            backend="llama_cpp",
            model_path=str(model_file),
            model_sha256=digest.upper(),
        )
    )
    assert isinstance(rt, LlamaCppRuntime)
    assert rt._llama is None


def test_gateway_explicit_runtime_initialization_failure_is_not_hidden(tmp_path: Path) -> None:
    model_file, _ = _make_dummy_gguf(tmp_path)

    def missing_package():
        raise ModuleNotFoundError("No module named 'llama_cpp'")

    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file)),
        llama_module_loader=missing_package,
    )
    gateway = LLMGateway(runtime=runtime, owns_runtime=True)
    assert gateway.runtime_identity == "llama_cpp"
    with pytest.raises(RuntimeUnavailableError, match="failed to import"):
        gateway.initialize()
    assert gateway.runtime_state == "unavailable"
    gateway.close()


def test_llama_cpp_runtime_initialize_rejects_missing_remote_corrupt_sha_version_and_cpu_only(
    tmp_path: Path,
) -> None:
    fake_mod, _ = _make_fake_llama_module()

    # Missing file
    missing_rt = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(tmp_path / "missing.gguf")),
        llama_module_loader=lambda: fake_mod,
    )
    with pytest.raises(RuntimeUnavailableError, match="not found"):
        missing_rt.initialize()

    # Remote URI rejected (strictly offline)
    for uri in ("hf://org/model/model.gguf", "https://example.com/model.gguf", "http://example.com/model.gguf"):
        remote_rt = LlamaCppRuntime(
            RuntimeConfig(backend="llama_cpp", model_path=uri),
            llama_module_loader=lambda: fake_mod,
        )
        with pytest.raises(RuntimeUnavailableError, match="remote model URI"):
            remote_rt.initialize()

    model_file, digest = _make_dummy_gguf(tmp_path)

    # SHA-256 mismatch
    bad_sha_rt = LlamaCppRuntime(
        RuntimeConfig(
            backend="llama_cpp",
            model_path=str(model_file),
            model_sha256="0" * 64,
        ),
        llama_module_loader=lambda: fake_mod,
    )
    with pytest.raises(RuntimeUnavailableError, match="SHA-256 mismatch"):
        bad_sha_rt.initialize()

    # Version mismatch
    old_mod, _ = _make_fake_llama_module(version="0.3.20")
    ver_rt = LlamaCppRuntime(
        RuntimeConfig(
            backend="llama_cpp",
            model_path=str(model_file),
            expected_llama_cpp_version=PINNED_LLAMA_CPP_VERSION,
        ),
        llama_module_loader=lambda: old_mod,
    )
    with pytest.raises(RuntimeUnavailableError, match="mismatch"):
        ver_rt.initialize()

    # GPU offload disabled when required
    cpu_mod, _ = _make_fake_llama_module(supports_gpu_offload=False)
    gpu_req_rt = LlamaCppRuntime(
        RuntimeConfig(
            backend="llama_cpp",
            model_path=str(model_file),
            n_gpu_layers=-1,
            require_gpu_offload=True,
        ),
        llama_module_loader=lambda: cpu_mod,
    )
    with pytest.raises(RuntimeUnavailableError, match="GPU offload"):
        gpu_req_rt.initialize()

    # Corrupt GGUF / constructor exception
    err_mod, _ = _make_fake_llama_module(controller={"init_exception": ValueError("invalid gguf magic")})
    corrupt_rt = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), model_sha256=digest),
        llama_module_loader=lambda: err_mod,
    )
    with pytest.raises(RuntimeUnavailableError, match="Failed to initialize LlamaCppRuntime"):
        corrupt_rt.initialize()
    assert corrupt_rt._llama is None


def test_llama_cpp_runtime_gateway_inference_schema_and_stdout_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_file, digest = _make_dummy_gguf(tmp_path)
    fake_mod, ctrl = _make_fake_llama_module(
        controller={
            "emit_init_stdout": True,
            "emit_generate_stdout": True,
            "response_json": {
                "area": "design_reasoning",
                "level": 3,
                "identifiers": ["WALWriter"],
            },
        }
    )

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    monkeypatch.setattr(sys, "stdout", captured_stdout)
    monkeypatch.setattr(sys, "stderr", captured_stderr)

    runtime = LlamaCppRuntime(
        RuntimeConfig(
            backend="llama_cpp",
            model_path=str(model_file),
            model_sha256=digest,
            n_ctx=2048,
            n_gpu_layers=-1,
            n_batch=256,
            flash_attn=True,
            expected_llama_cpp_version=PINNED_LLAMA_CPP_VERSION,
        ),
        llama_module_loader=lambda: fake_mod,
    )
    gw = LLMGateway(runtime=runtime, owns_runtime=True)
    try:
        resp = gw.invoke("MT-06", MT06Input(question_text="Why split WAL segments?"))
        assert resp.fallback_used is False
        assert resp.evaluation_provenance == "runtime_declared"
        assert resp.output.area == "design_reasoning"
        assert resp.output.level == 3
        assert resp.output.identifiers == ["WALWriter"]
        assert runtime.model_sha256 == digest
        assert runtime.n_ctx == 2048

        instance = ctrl["instances"][0]
        assert instance.init_kwargs["n_gpu_layers"] == -1
        assert instance.init_kwargs["n_ctx"] == 2048
        assert instance.init_kwargs["n_batch"] == 256
        assert instance.init_kwargs["flash_attn"] is True
        assert instance.init_kwargs["verbose"] is False
        assert instance.chat_calls[0]["response_format"]["type"] == "json_object"
        assert "schema" in instance.chat_calls[0]["response_format"]
    finally:
        gw.close()

    assert instance.closed is True
    assert runtime._llama is None
    # Zero stdout leakage allowed from Llama.__init__ or create_chat_completion
    assert captured_stdout.getvalue() == ""
    assert "FAKE_LLAMA_C_INIT_BANNER_SHOULD_GO_TO_STDERR" in captured_stderr.getvalue()
    assert "FAKE_LLAMA_GENERATE_STDOUT_SHOULD_GO_TO_STDERR" in captured_stderr.getvalue()


def test_llama_cpp_runtime_streaming_cancellation_restart_and_context_overflow(
    tmp_path: Path,
) -> None:
    model_file, _ = _make_dummy_gguf(tmp_path)
    gate = threading.Event()
    cancel_acked = threading.Event()
    stream_stats = {"chunks_yielded": 0}
    calls = 0

    def _chat_handler(_inst: _FakeLlamaInstance, kwargs: dict[str, Any]) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("CUDA illegal memory access")

        if calls >= 3 and kwargs.get("stream"):
            def _slow_stream():
                stream_stats["chunks_yielded"] += 1
                yield {"choices": [{"delta": {"content": '{"area": '}, "finish_reason": None}]}
                gate.set()
                cancel_acked.wait(timeout=2.0)
                stream_stats["chunks_yielded"] += 1
                yield {"choices": [{"delta": {"content": '"x"'}, "finish_reason": None}]}
                yield {"choices": [{"delta": {"content": "}"}, "finish_reason": "stop"}]}

            return _slow_stream()

        mt08_json = json.dumps(
            {
                "fact_results": [{"fact_id": "f1", "status": "covered"}],
                "specificity": "specific_correct",
                "manipulation_flags": [],
            }
        )
        if kwargs.get("stream"):
            return iter(
                [
                    {"choices": [{"delta": {"content": mt08_json[:25]}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": mt08_json[25:]}, "finish_reason": "stop"}]},
                ]
            )

        return {
            "choices": [
                {
                    "message": {"content": mt08_json},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 20},
        }

    fake_mod, ctrl = _make_fake_llama_module(
        controller={"chat_handler": _chat_handler}
    )
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), n_ctx=1024),
        llama_module_loader=lambda: fake_mod,
    )
    gw = LLMGateway(runtime=runtime, owns_runtime=True)
    try:
        # 1) Runtime error -> RuntimeCrashError -> single gateway restart & recovery
        mt08_inp = MT08Input(
            asked_text="How does fsync ensure durability?",
            checklist=[ChecklistItem(fact_id="f1", text="Calls os.fsync")],
            candidate_answer="We write to the file and invoke os.fsync.",
        )
        resp = gw.invoke("MT-08", mt08_inp)
        assert resp.fallback_used is False
        assert resp.attempts == 2
        assert ctrl["instances"][0].closed is True
        assert len(ctrl["instances"]) == 2

        # 2) Context overflow preflight fallback without calling chat completion
        before_calls = len(ctrl["instances"][1].chat_calls)
        huge_inp = MT06Input(question_text="word " * 1200)
        overflow_resp = gw.invoke("MT-06", huge_inp)
        assert overflow_resp.fallback_used is True
        assert overflow_resp.evaluation_provenance == "unverified"
        assert overflow_resp.error_reason is not None
        assert overflow_resp.error_reason.startswith("context_overflow")
        overflow_diag = gw.task_diagnostics[-1]
        assert overflow_diag.fallback_used is True
        assert overflow_diag.inference_completed is False
        assert len(ctrl["instances"][1].chat_calls) == before_calls

        # 3) Cooperative streaming cancellation on raw runtime
        token = CancellationToken()

        def _canceller() -> None:
            gate.wait(timeout=2.0)
            token.cancel()
            cancel_acked.set()

        canceller = threading.Thread(target=_canceller, daemon=True)
        canceller.start()
        prompt = build_prompt(get_task("MT-06"), MT06Input(question_text="Classify question."))
        with pytest.raises(RuntimeTimeoutError, match="cancelled"):
            runtime.generate_cancellable(
                prompt,
                GenerationConfig(timeout_seconds=5.0),
                cancel_token=token,
            )
        canceller.join(timeout=2.0)
        assert stream_stats["chunks_yielded"] <= 2
    finally:
        gw.close()


def test_bench_runtime_cli_e01_mock_smoke_and_scope_guards(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")

    # Unsupported experiment rejected with exit code 2
    bad_exp = subprocess.run(
        [sys.executable, "-B", str(_BENCH_SCRIPT), "--exp", "E-02"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert bad_exp.returncode == 2
    assert json.loads(bad_exp.stdout)["status"] == "UNSUPPORTED_SCOPE"

    # Missing model path without --probe-only or --mock-smoke rejected cleanly
    no_model = subprocess.run(
        [sys.executable, "-B", str(_BENCH_SCRIPT), "--exp", "E-01"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert no_model.returncode == 2

    # Mock smoke E-01 run verifies gateway, failure modes, and subprocess stdout isolation
    out_file = tmp_path / "e01_smoke.json"
    smoke = subprocess.run(
        [sys.executable, "-B", str(_BENCH_SCRIPT), "--exp", "E-01", "--mock-smoke", "--out", str(out_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert smoke.returncode == 0, smoke.stderr
    assert "[bench_runtime]" in smoke.stderr
    payload = json.loads(smoke.stdout)
    assert payload == json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["experiment"] == "E-01"
    assert payload["mock_only"] is True
    assert payload["e01_verified"] is False
    assert payload["status"] == "MOCK_SMOKE_PASSED"
    assert payload["failure_checks"]["missing_model"]["passed"] is True
    assert payload["failure_checks"]["corrupt_model"]["passed"] is True
    assert payload["failure_checks"]["malformed_output"]["passed"] is True
    assert payload["gateway_checks"]["MT-06"]["passed"] is True
    assert payload["gateway_checks"]["MT-01"]["passed"] is True
    assert payload["gateway_checks"]["MT-08"]["passed"] is True
    assert payload["stdout_isolation_check"]["passed"] is True


def test_task_diagnostics_distinguish_real_inference_from_fallback(tmp_path: Path) -> None:
    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, _ = _make_fake_llama_module(controller={"response_json": "{truncated"})
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file)),
        llama_module_loader=lambda: fake_mod,
    )
    gateway = LLMGateway(runtime=runtime, owns_runtime=True)
    response = gateway.invoke("MT-06", MT06Input(question_text="What does WALWriter do?"))
    assert response.fallback_used is True
    diag = gateway.task_diagnostics[-1]
    assert diag.runtime_selected == "llama_cpp"
    assert diag.runtime_initialized is True
    assert diag.submitted_to_model is True
    assert diag.inference_completed is True
    assert diag.schema_validated is False
    assert diag.fallback_used is True
    assert "question" not in diag.model_dump_json()
    gateway.close()


def test_cpu_runtime_configuration_passes_zero_gpu_layers_and_disables_gpu_requirement(
    tmp_path: Path,
) -> None:
    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, controller = _make_fake_llama_module(supports_gpu_offload=False)
    runtime = LlamaCppRuntime(
        RuntimeConfig(
            backend="llama_cpp", model_path=str(model_file), n_gpu_layers=0,
            require_gpu_offload=False, n_ctx=2048, n_batch=128,
        ),
        llama_module_loader=lambda: fake_mod,
    )
    runtime.initialize()
    kwargs = controller["instances"][0].init_kwargs
    assert kwargs["n_gpu_layers"] == 0
    assert kwargs["n_ctx"] == 2048
    assert kwargs["n_batch"] == 128
    runtime.close()


def test_gpu_required_rejects_zero_layer_configuration(tmp_path: Path) -> None:
    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, _ = _make_fake_llama_module(supports_gpu_offload=True)
    runtime = LlamaCppRuntime(
        RuntimeConfig(
            backend="llama_cpp", model_path=str(model_file), n_gpu_layers=0,
            require_gpu_offload=True,
        ),
        llama_module_loader=lambda: fake_mod,
    )
    with pytest.raises(RuntimeUnavailableError, match="n_gpu_layers=0"):
        runtime.initialize()


def test_llama_cpp_runtime_resets_kv_cache_before_every_inference_and_handles_missing_reset(
    tmp_path: Path,
) -> None:
    from ai_interviewer.llm_gateway.tasks import MT03Input, RankedExcerpt

    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, controller = _make_fake_llama_module(
        controller={"response_json": {"label": "supports", "excerpt_id": "ex_1"}}
    )
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )
    gw = LLMGateway(runtime=runtime, owns_runtime=True)
    ex = [RankedExcerpt(excerpt_id="ex_1", source_type="code", content="x = 1")]
    try:
        r1 = gw.invoke("MT-03", MT03Input(claim_text="Claim 1", excerpts=ex))
        r2 = gw.invoke("MT-03", MT03Input(claim_text="Claim 2", excerpts=ex))
        assert r1.fallback_used is False and r2.fallback_used is False
        instance = controller["instances"][0]
        assert instance.reset_calls == 2
        assert len(instance.chat_calls) == 2

        # Gracefully handle a runtime instance whose reset attribute is non-callable
        instance.__dict__["reset"] = None
        r3 = gw.invoke("MT-03", MT03Input(claim_text="Claim 3", excerpts=ex))
        assert r3.fallback_used is False
    finally:
        gw.close()


def test_llama_cpp_runtime_consumes_streaming_and_non_streaming_telemetry(tmp_path: Path) -> None:
    """LlamaCppRuntime._consume_completion captures prompt_tokens and timing breakdowns."""
    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, _ = _make_fake_llama_module()
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )
    non_stream = runtime._consume_completion(
        {
            "choices": [{"message": {"content": '{"assertions": []}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 55, "completion_tokens": 6},
        },
        cancel_token=None,
    )
    assert non_stream.prompt_tokens == 55
    assert non_stream.tokens_generated == 6
    assert non_stream.total_ms is not None and non_stream.total_ms >= 0.0
    assert non_stream.prefill_ms is None
    assert non_stream.decode_ms is None

    stream = runtime._consume_completion(
        iter(
            [
                {"choices": [{"delta": {"content": '{"assertions":'}}]},
                {"choices": [{"delta": {"content": " []}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 60}},
            ]
        ),
        cancel_token=None,
    )
    assert stream.prompt_tokens == 60
    assert stream.tokens_generated == 2
    assert stream.prefill_ms is not None and stream.prefill_ms >= 0.0
    assert stream.decode_ms is not None and stream.decode_ms >= 0.0
    assert stream.total_ms is not None and stream.total_ms >= 0.0


def test_llama_cpp_runtime_caches_compiled_grammar_by_schema_and_tracks_hits(tmp_path: Path) -> None:
    """Identical schemas compile once; different schemas compile separately; telemetry tracks hits/misses."""
    from ai_interviewer.llm_gateway.tasks import MT03Input, MT06Input, RankedExcerpt

    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, controller = _make_fake_llama_module(
        controller={"response_json": {"label": "supports", "excerpt_id": "ex_1"}}
    )
    compile_calls: list[str] = []

    class _FakeGrammar:
        def __init__(self, schema_json: str) -> None:
            self.schema_json = schema_json
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

        @classmethod
        def from_json_schema(cls, schema_json: str, verbose: bool = False) -> _FakeGrammar:
            compile_calls.append(schema_json)
            return cls(schema_json)

    fake_mod.LlamaGrammar = _FakeGrammar
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )
    gw = LLMGateway(runtime=runtime, owns_runtime=True)
    ex = [RankedExcerpt(excerpt_id="ex_1", source_type="code", content="x = 1")]
    try:
        r1 = gw.invoke("MT-03", MT03Input(claim_text="Claim 1", excerpts=ex))
        r2 = gw.invoke("MT-03", MT03Input(claim_text="Claim 2", excerpts=ex))
        assert r1.fallback_used is False and r2.fallback_used is False
        assert len(compile_calls) == 1
        assert runtime.grammar_cache_misses == 1
        assert runtime.grammar_cache_hits == 1
        assert gw.task_diagnostics[0].grammar_cache_hit is False
        assert gw.task_diagnostics[1].grammar_cache_hit is True

        instance = controller["instances"][0]
        assert "grammar" in instance.chat_calls[0]
        assert "response_format" not in instance.chat_calls[0]
        assert instance.chat_calls[0]["grammar"] is instance.chat_calls[1]["grammar"]
        assert instance.chat_calls[0]["grammar"].reset_calls == 1

        # Different schema (MT-06) compiles separately
        controller["response_json"] = {"area": "design_reasoning", "level": 2, "identifiers": []}
        r3 = gw.invoke("MT-06", MT06Input(question_text="How does it work?"))
        assert r3.fallback_used is False
        assert len(compile_calls) == 2
        assert runtime.grammar_cache_misses == 2
        assert runtime.grammar_cache_hits == 1
    finally:
        gw.close()
    assert runtime.grammar_cache_hits == 1


def test_llama_cpp_runtime_grammar_cache_thread_safe_and_failure_falls_back(tmp_path: Path) -> None:
    """Concurrent schema lookups compile once; compiler errors fall back cleanly to response_format."""
    import concurrent.futures
    import threading
    import time
    from ai_interviewer.llm_gateway.tasks import MT03Input, RankedExcerpt

    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, controller = _make_fake_llama_module(
        controller={"response_json": {"label": "supports", "excerpt_id": "ex_1"}}
    )
    compile_count = 0
    compile_lock = threading.Lock()

    class _ConcurrentFakeGrammar:
        @classmethod
        def from_json_schema(cls, schema_json: str, verbose: bool = False) -> _ConcurrentFakeGrammar:
            nonlocal compile_count
            time.sleep(0.02)
            with compile_lock:
                compile_count += 1
            return cls()

    fake_mod.LlamaGrammar = _ConcurrentFakeGrammar
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )
    runtime.initialize()
    try:
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: runtime._get_or_compile_grammar(schema), range(6)))
        assert compile_count == 1
        assert len({id(g) for g, _ in results}) == 1
        assert runtime.grammar_cache_misses == 1
        assert runtime.grammar_cache_hits == 5
    finally:
        runtime.close()

    # Compiler error falls back to response_format without caching failure
    class _BrokenGrammar:
        @classmethod
        def from_json_schema(cls, schema_json: str, verbose: bool = False) -> Any:
            raise RuntimeError("GBNF unsupported")

    fake_mod.LlamaGrammar = _BrokenGrammar
    runtime2 = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )
    gw2 = LLMGateway(runtime=runtime2, owns_runtime=True)
    try:
        res = gw2.invoke(
            "MT-03",
            MT03Input(
                claim_text="Claim",
                excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content="x = 1")],
            ),
        )
        assert res.fallback_used is False
        assert gw2.task_diagnostics[-1].grammar_cache_hit is None
        instance2 = controller["instances"][-1]
        assert "response_format" in instance2.chat_calls[-1]
        assert runtime2.grammar_cache_misses == 0
    finally:
        gw2.close()


def test_count_tokens_uses_registered_chat_formatter_and_special_tokens(tmp_path: Path) -> None:
    """count_tokens() formats via registered chat_handler closure and passes add_bos/special=True."""
    from types import SimpleNamespace
    from ai_interviewer.llm_gateway import TokenizerError
    from ai_interviewer.llm_gateway.prompts import build_prompt
    from ai_interviewer.llm_gateway.tasks import MT06Input, get_task

    class _FakeJinja2ChatFormatter:
        def to_chat_handler(self):
            formatter = self

            def _handler(*, messages, **_kwargs):
                return formatter(messages=messages)

            return _handler

        def __call__(self, *, messages):
            sys_txt = messages[0]["content"]
            usr_txt = messages[1]["content"]
            rendered = (
                f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
                f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            return SimpleNamespace(prompt=rendered, added_special=True)

    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, controller = _make_fake_llama_module()
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )

    # Uninitialized runtime still raises RuntimeUnavailableError
    prompt_small = build_prompt(get_task("MT-06"), MT06Input(question_text="Short?"))
    with pytest.raises(RuntimeUnavailableError, match="not initialized"):
        runtime.count_tokens(prompt_small)

    runtime.initialize()
    instance = controller["instances"][0]
    formatter = _FakeJinja2ChatFormatter()
    instance.chat_handler = formatter.to_chat_handler()

    recorded_calls: list[tuple[bytes, bool, bool]] = []

    def _special_tokenize(text_bytes: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        recorded_calls.append((text_bytes, add_bos, special))
        text = text_bytes.decode("utf-8")
        # Count special markers (<|im_start|>, <|im_end|>) as extra tokens only when special=True
        base = text.split()
        extra = (text.count("<|im_start|>") + text.count("<|im_end|>")) if special else 0
        return list(range(len(base) + extra + (1 if add_bos else 0)))

    instance.tokenize = _special_tokenize

    count_small = runtime.count_tokens(prompt_small)
    expected_small = formatter(
        messages=[
            {"role": "system", "content": prompt_small.system_instruction},
            {"role": "user", "content": prompt_small.user_content},
        ]
    )
    assert recorded_calls[-1] == (expected_small.prompt.encode("utf-8"), False, True)
    assert count_small == len(_special_tokenize(expected_small.prompt.encode("utf-8"), add_bos=False, special=True))

    # Larger prompt produces strictly larger token count
    prompt_large = build_prompt(
        get_task("MT-06"),
        MT06Input(question_text="Explain how WALWriter, CRC32 checksums, and fsync durability work together? " * 5),
    )
    count_large = runtime.count_tokens(prompt_large)
    assert count_large > count_small

    # Missing tokenize() still raises TokenizerError
    instance.tokenize = None
    with pytest.raises(TokenizerError, match="does not expose tokenize"):
        runtime.count_tokens(prompt_small)

    runtime.close()


def test_count_tokens_resolves_registered_handler_from_chat_handlers_and_rejects_unresolvable_format(
    tmp_path: Path,
) -> None:
    """Reproduce llama-cpp-python 0.3.38: chat_handler=None, handler in _chat_handlers[chat_format]."""
    from types import SimpleNamespace
    from ai_interviewer.llm_gateway import TokenizerError
    from ai_interviewer.llm_gateway.prompts import build_prompt
    from ai_interviewer.llm_gateway.tasks import MT06Input, get_task

    class _Jinja2ChatFormatter:
        def to_chat_handler(self):
            chat_formatter = self

            def _handler(*, messages, **_kwargs):
                return chat_formatter(messages=messages)

            return _handler

        def __call__(self, *, messages):
            sys_txt = messages[0]["content"]
            usr_txt = messages[1]["content"]
            rendered = (
                f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
                f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            return SimpleNamespace(prompt=rendered, added_special=True)

    model_file, _ = _make_dummy_gguf(tmp_path)
    fake_mod, controller = _make_fake_llama_module()
    runtime = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), require_gpu_offload=False),
        llama_module_loader=lambda: fake_mod,
    )
    runtime.initialize()
    instance = controller["instances"][0]

    # Exact llama-cpp-python 0.3.38 layout
    formatter = _Jinja2ChatFormatter()
    instance.chat_handler = None
    instance.chat_format = "chat_template.default"
    instance._chat_handlers = {"chat_template.default": formatter.to_chat_handler()}

    seen: list[tuple[bytes, bool, bool]] = []

    def _tok(text_bytes: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        seen.append((text_bytes, add_bos, special))
        text = text_bytes.decode("utf-8")
        return list(range(len(text.split()) + (text.count("<|im_start|>") if special else 0) + (1 if add_bos else 0)))

    instance.tokenize = _tok
    prompt = build_prompt(get_task("MT-06"), MT06Input(question_text="Short?"))
    tok_count = runtime.count_tokens(prompt)
    expected = formatter(
        messages=[
            {"role": "system", "content": prompt.system_instruction},
            {"role": "user", "content": prompt.user_content},
        ]
    )
    assert seen[-1] == (expected.prompt.encode("utf-8"), False, True)
    assert tok_count == len(_tok(expected.prompt.encode("utf-8"), add_bos=False, special=True))

    # Configured chat_format whose handler lacks a formatter must raise TokenizerError (no silent fallback)
    instance._chat_handlers = {"chat_template.default": lambda **_kw: None}
    with pytest.raises(TokenizerError, match="Could not resolve chat formatter"):
        runtime.count_tokens(prompt)

    runtime.close()
