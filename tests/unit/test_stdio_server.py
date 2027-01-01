"""Unit and subprocess tests for the stdio JSON-lines server (T-1.5)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.harness_adapter.stdio_server import (
    METHODS,
    runtime_config_from_environment,
    serve,
)
from ai_interviewer.llm_gateway.runtime import (
    LLMRuntime,
    RawGeneration,
    RuntimeConfig,
    RuntimeCrashError,
    RuntimeUnavailableError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


class FailingConfiguredRuntime(LLMRuntime):
    """Fake configured runtime for startup/task lifecycle tests; never runs a model."""

    def __init__(self, *, fail_initialize: bool = False) -> None:
        self.initialize_count = 0
        self.generate_count = 0
        self.close_count = 0
        self.fail_initialize = fail_initialize

    @property
    def runtime_id(self) -> str:
        return "fake-configured-runtime"

    def initialize(self) -> None:
        self.initialize_count += 1
        if self.fail_initialize:
            raise RuntimeUnavailableError("fake configured initialization failure")

    def restart(self) -> None:
        raise RuntimeCrashError("fake runtime restart requested")

    def generate(self, prompt, config) -> RawGeneration:
        _ = prompt, config
        self.generate_count += 1
        return RawGeneration(
            text="not valid structured output",
            finish_reason="stop",
            evaluation_provenance="runtime_declared",
        )

    def close(self) -> None:
        self.close_count += 1


def test_runtime_config_from_environment_preserves_mock_default_and_explicit_modes() -> None:
    assert runtime_config_from_environment({}).backend == "mock"
    assert runtime_config_from_environment(
        {"AUTHENTIQ_RUNTIME_BACKEND": "mock"}
    ).backend == "mock"
    real = runtime_config_from_environment(
        {
            "AUTHENTIQ_RUNTIME_BACKEND": "llama_cpp",
            "AUTHENTIQ_MODEL_PATH": "C:/models/private-model.gguf",
        }
    )
    assert real.backend == "llama_cpp"
    assert real.model_path == "C:/models/private-model.gguf"


def test_runtime_config_from_environment_parses_all_optional_settings() -> None:
    cfg = runtime_config_from_environment(
        {
            "AUTHENTIQ_RUNTIME_BACKEND": "llama_cpp",
            "AUTHENTIQ_MODEL_PATH": "C:/models/private-model.gguf",
            "AUTHENTIQ_N_CTX": "8192",
            "AUTHENTIQ_N_GPU_LAYERS": "-1",
            "AUTHENTIQ_N_THREADS": "6",
            "AUTHENTIQ_N_BATCH": "128",
            "AUTHENTIQ_FLASH_ATTN": "yes",
        }
    )
    assert cfg.backend == "llama_cpp"
    assert cfg.model_path == "C:/models/private-model.gguf"
    assert (cfg.n_ctx, cfg.n_gpu_layers, cfg.n_threads, cfg.n_batch) == (
        8192,
        -1,
        6,
        128,
    )
    assert cfg.flash_attn is True


def test_runtime_config_environment_missing_options_keep_existing_defaults() -> None:
    cfg = runtime_config_from_environment({})
    assert cfg.backend == "mock"
    assert cfg.model_path is None
    assert cfg.n_ctx is None
    assert cfg.n_gpu_layers == -1
    assert cfg.n_threads is None
    assert cfg.n_batch is None
    assert cfg.flash_attn is None


def test_runtime_config_environment_boolean_values_and_invalid_values() -> None:
    import pytest

    for value, expected in (("true", True), ("ON", True), ("1", True),
                            ("false", False), ("off", False), ("0", False)):
        cfg = runtime_config_from_environment({"AUTHENTIQ_FLASH_ATTN": value})
        assert cfg.flash_attn is expected
    with pytest.raises(ValueError, match="AUTHENTIQ_FLASH_ATTN"):
        runtime_config_from_environment({"AUTHENTIQ_FLASH_ATTN": "enabled"})


def test_runtime_config_environment_rejects_invalid_numeric_values_without_echoing() -> None:
    import pytest

    for name, value in (
        ("AUTHENTIQ_N_CTX", "512.5"),
        ("AUTHENTIQ_N_GPU_LAYERS", "many"),
        ("AUTHENTIQ_N_THREADS", "0"),
        ("AUTHENTIQ_N_BATCH", "-2"),
    ):
        with pytest.raises(ValueError) as exc_info:
            runtime_config_from_environment({name: value})
        assert name in str(exc_info.value)
        assert value not in str(exc_info.value)


def test_runtime_config_environment_rejects_invalid_numeric_ranges() -> None:
    import pytest

    for env in (
        {"AUTHENTIQ_N_CTX": "255"},
        {"AUTHENTIQ_N_GPU_LAYERS": "-2"},
        {"AUTHENTIQ_N_THREADS": "0"},
        {"AUTHENTIQ_N_BATCH": "0"},
    ):
        with pytest.raises(ValueError):
            runtime_config_from_environment(env)


def test_runtime_config_rejects_invalid_backend() -> None:
    import pytest

    with pytest.raises(ValueError, match="must be 'mock' or 'llama_cpp'"):
        runtime_config_from_environment({"AUTHENTIQ_RUNTIME_BACKEND": "typo"})


def test_missing_real_model_path_is_a_json_error_and_does_not_fall_back(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("AUTHENTIQ_RUNTIME_BACKEND", "llama_cpp")
    monkeypatch.delenv("AUTHENTIQ_MODEL_PATH", raising=False)
    request = {
        "method": "start",
        "params": _sample_start_params(tmp_path, mode="ai_only"),
    }
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    assert serve(
        in_stream=io.BytesIO(json.dumps(request).encode() + b"\n"),
        out_stream=out_buf,
        err_stream=err_buf,
    ) == 0

    replies = [json.loads(line) for line in out_buf.getvalue().splitlines()]
    assert len(replies) == 1
    assert "error" in replies[0]
    assert "requires a non-empty local GGUF model_path" in replies[0]["error"]["message"]
    assert "result" not in replies[0]
    assert "Interview runtime selected: mock" not in err_buf.getvalue()


def test_explicit_mock_environment_uses_mock_simulation_report(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("AUTHENTIQ_RUNTIME_BACKEND", "mock")
    monkeypatch.delenv("AUTHENTIQ_MODEL_PATH", raising=False)
    requests = [
        {
            "method": "start",
            "params": _sample_start_params(tmp_path, mode="ai_only"),
        },
        {"method": "report", "params": {}},
    ]
    out_buf = io.BytesIO()

    assert serve(
        in_stream=io.BytesIO(
            b"".join(json.dumps(request).encode() + b"\n" for request in requests)
        ),
        out_stream=out_buf,
        err_stream=io.StringIO(),
    ) == 0
    replies = [json.loads(line) for line in out_buf.getvalue().splitlines()]
    assert all("result" in reply for reply in replies)
    assert replies[1]["result"]["summary"].startswith("SIMULATION ONLY")


def test_real_backend_task_failure_never_selects_mock_and_lifecycle_is_per_session(
    tmp_path: Path, monkeypatch
) -> None:
    import ai_interviewer.copilot as copilot_module
    import ai_interviewer.harness_adapter.stdio_server as server_module

    created: list[FailingConfiguredRuntime] = []
    received_configs: list[RuntimeConfig] = []
    created_copilots: list[AuthentIQCopilot] = []

    def fake_factory(config: RuntimeConfig) -> FailingConfiguredRuntime:
        received_configs.append(config)
        runtime = FailingConfiguredRuntime()
        created.append(runtime)
        return runtime

    monkeypatch.setattr(copilot_module, "create_runtime", fake_factory)
    monkeypatch.setenv("AUTHENTIQ_RUNTIME_BACKEND", "llama_cpp")
    monkeypatch.setenv(
        "AUTHENTIQ_MODEL_PATH", str(tmp_path / "private-model.gguf")
    )
    monkeypatch.setenv("AUTHENTIQ_N_CTX", "8192")
    monkeypatch.setenv("AUTHENTIQ_N_GPU_LAYERS", "-1")
    monkeypatch.setenv("AUTHENTIQ_N_THREADS", "6")
    monkeypatch.setenv("AUTHENTIQ_N_BATCH", "128")
    monkeypatch.setenv("AUTHENTIQ_FLASH_ATTN", "false")
    copilot_class = AuthentIQCopilot

    def capture_copilot(*, runtime_config: RuntimeConfig) -> AuthentIQCopilot:
        copilot = copilot_class(runtime_config=runtime_config)
        created_copilots.append(copilot)
        return copilot

    monkeypatch.setattr(server_module, "AuthentIQCopilot", capture_copilot)
    params = _sample_start_params(tmp_path, mode="ai_only")
    requests = [
        {"method": method, "params": params if method == "start" else {}}
        for method in ("start", "report", "start", "report")
    ]
    out_buf = io.BytesIO()
    err_buf = io.StringIO()
    assert serve(
        in_stream=io.BytesIO(
            b"".join(json.dumps(request).encode() + b"\n" for request in requests)
        ),
        out_stream=out_buf,
        err_stream=err_buf,
    ) == 0

    assert len(received_configs) == 2
    assert all(item.backend == "llama_cpp" for item in received_configs)
    assert all(item.n_ctx == 8192 for item in received_configs)
    assert all(item.n_gpu_layers == -1 for item in received_configs)
    assert all(item.n_threads == 6 and item.n_batch == 128 for item in received_configs)
    assert all(item.flash_attn is False for item in received_configs)
    assert len(created) == 2
    assert all(runtime.initialize_count == 1 for runtime in created)
    assert all(runtime.generate_count > 0 for runtime in created)
    assert all(runtime.close_count == 1 for runtime in created)
    assert len(created_copilots) == 1
    assert created_copilots[0].runtime_identity == "custom"
    assert len(out_buf.getvalue().splitlines()) == 4
    assert all(
        "result" in json.loads(line) for line in out_buf.getvalue().splitlines()
    )
    assert str(tmp_path / "private-model.gguf") not in err_buf.getvalue()
    assert all(
        diagnostic.runtime_selected == "custom" and diagnostic.fallback_used
        for diagnostic in created_copilots[0].task_diagnostics
    )


def test_seven_public_methods_and_error_redaction_contract(tmp_path: Path, monkeypatch) -> None:
    assert METHODS == ("start", "suggest", "asked", "record", "notes", "report", "rank")
    model_path = str(tmp_path / "private-model.gguf")
    monkeypatch.setenv("AUTHENTIQ_RUNTIME_BACKEND", "llama_cpp")
    monkeypatch.setenv("AUTHENTIQ_MODEL_PATH", model_path)
    request = {
        "method": "start",
        "params": _sample_start_params(tmp_path, mode="ai_only"),
    }
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    assert serve(
        in_stream=io.BytesIO(json.dumps(request).encode() + b"\n"),
        out_stream=out_buf,
        err_stream=err_buf,
    ) == 0
    assert len(out_buf.getvalue().splitlines()) == 1
    reply = json.loads(out_buf.getvalue().splitlines()[0])
    assert "error" in reply
    assert model_path not in out_buf.getvalue().decode("utf-8")
    assert model_path not in err_buf.getvalue()


def test_real_runtime_initialization_failure_is_an_error_without_mock_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    import ai_interviewer.copilot as copilot_module

    runtimes: list[FailingConfiguredRuntime] = []

    def failing_factory(config: RuntimeConfig) -> FailingConfiguredRuntime:
        assert config.backend == "llama_cpp"
        runtime = FailingConfiguredRuntime(fail_initialize=True)
        runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(copilot_module, "create_runtime", failing_factory)
    monkeypatch.setenv("AUTHENTIQ_RUNTIME_BACKEND", "llama_cpp")
    monkeypatch.setenv("AUTHENTIQ_MODEL_PATH", str(tmp_path / "private.gguf"))
    request = {
        "method": "start",
        "params": _sample_start_params(tmp_path, mode="ai_only"),
    }
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    assert serve(
        in_stream=io.BytesIO(json.dumps(request).encode() + b"\n"),
        out_stream=out_buf,
        err_stream=err_buf,
    ) == 0

    replies = [json.loads(line) for line in out_buf.getvalue().splitlines()]
    assert len(replies) == 1
    assert "error" in replies[0]
    assert "fake configured initialization failure" in replies[0]["error"]["message"]
    assert "result" not in replies[0]
    assert len(runtimes) == 1
    assert runtimes[0].initialize_count == 1
    assert runtimes[0].generate_count == 0
    # A runtime whose initialize() failed is not marked ready by the lifecycle coordinator.
    assert runtimes[0].close_count == 0
    assert "Interview runtime selected: mock" not in err_buf.getvalue()
    assert str(tmp_path / "private.gguf") not in err_buf.getvalue()


def _sample_start_params(tmp_path: Path, mode: str = "copilot") -> dict:
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("Résumé café 🚀", encoding="utf-8")
    jd_md = tmp_path / "jd.md"
    jd_md.write_text("# Requirements\n- Python\n", encoding="utf-8")
    return {
        "resume": {"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        "repos": [],
        "job_description": {"path": str(jd_md)},
        "build_results": [],
        "mode": mode,
    }


def test_stdio_serve_processes_multiple_utf8_requests_cleanly(tmp_path: Path) -> None:
    """In-memory serve() emits exactly one UTF-8 JSON line per request with clean stdout."""
    requests = [
        {"method": "start", "params": _sample_start_params(tmp_path)},
        {"method": "suggest", "params": {}},
        {"method": "asked", "params": {"question": "Explain café architecture?"}},
        {"method": "record", "params": {"candidate_answer": "Used UTF-8 JSON lines 🚀."}},
        {"method": "notes", "params": {}},
        {"method": "report", "params": {}},
    ]
    raw_in = b"".join(
        json.dumps(req, ensure_ascii=False).encode("utf-8") + b"\n"
        for req in requests
    )
    in_buf = io.BytesIO(raw_in + b"\n")  # includes blank line to verify skip
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    exit_code = serve(
        in_stream=in_buf,
        out_stream=out_buf,
        err_stream=err_buf,
    )
    assert exit_code == 0
    assert err_buf.getvalue() == ""

    lines = out_buf.getvalue().splitlines()
    assert len(lines) == len(requests)
    replies = [json.loads(line.decode("utf-8")) for line in lines]
    assert all("result" in r and "error" not in r for r in replies)
    assert replies[1]["result"]["question"] is None
    assert replies[2]["result"] == {}
    assert "follow_up" in replies[3]["result"]
    assert replies[4]["result"] == {"verified": [], "contradicted": [], "unclear": []}
    assert replies[5]["result"]["verdict"] == "Inconclusive"


def test_stdio_redirects_accidental_stdout_prints_to_stderr(tmp_path: Path) -> None:
    """Accidental print() inside a copilot method lands in err_stream, never out_stream."""

    class NoisyCopilot(AuthentIQCopilot):
        def suggest(self):
            print("NOISY_DEBUG_LINE")
            return super().suggest()

    requests = [
        {"method": "start", "params": _sample_start_params(tmp_path)},
        {"method": "suggest", "params": {}},
        {"method": "report", "params": {}},
    ]
    in_buf = io.BytesIO(b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests))
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    exit_code = serve(NoisyCopilot(), in_stream=in_buf, out_stream=out_buf, err_stream=err_buf)
    assert exit_code == 0
    assert "NOISY_DEBUG_LINE" in err_buf.getvalue()
    assert b"NOISY_DEBUG_LINE" not in out_buf.getvalue()
    assert len(out_buf.getvalue().splitlines()) == 3


def test_stdio_malformed_and_fatal_protocol_errors_emit_error_envelope() -> None:
    """Malformed JSON, NaN, unknown method, and invalid state produce {\"error\": {\"message\": ...}}."""
    bad_lines = [
        b"{not valid json\n",
        b'{"method":"suggest","params":{"x":NaN}}\n',
        b'{"method":"unknown_method","params":{}}\n',
        b'{"method":"suggest","params":{}}\n',  # invalid before start()
        b"\xff\xfe\xfd\n",  # invalid UTF-8
    ]
    in_buf = io.BytesIO(b"".join(bad_lines))
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    exit_code = serve(in_stream=in_buf, out_stream=out_buf, err_stream=err_buf)
    assert exit_code == 0

    lines = out_buf.getvalue().splitlines()
    assert len(lines) == len(bad_lines)
    for line in lines:
        obj = json.loads(line.decode("utf-8"))
        assert set(obj.keys()) == {"error"}
        assert isinstance(obj["error"]["message"], str)
        assert obj["error"]["message"].strip()
    assert "Traceback" in err_buf.getvalue()


def test_stdio_subprocess_interview_and_rank_eof_exit_under_10s(tmp_path: Path) -> None:
    """Real stdio_server subprocess handles interview + rank and exits 0 promptly on EOF."""
    env = os.environ.copy()
    env.pop("AUTHENTIQ_RUNTIME_BACKEND", None)
    env.pop("AUTHENTIQ_MODEL_PATH", None)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)

    interview_reqs = [
        {"method": "start", "params": _sample_start_params(tmp_path, mode="ai_only")},
        {"method": "suggest", "params": {}},
        {"method": "report", "params": {}},
    ]
    stdin_bytes = b"".join(
        json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n"
        for r in interview_reqs
    )

    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "ai_interviewer.harness_adapter.stdio_server"],
        cwd=str(REPO_ROOT),
        env=env,
        input=stdin_bytes,
        capture_output=True,
        check=False,
    )
    elapsed = time.monotonic() - t0

    assert proc.returncode == 0
    assert elapsed < 10.0
    assert b"Interview runtime selected: mock" in proc.stderr
    assert b"llama_cpp" not in proc.stderr
    out_lines = proc.stdout.splitlines()
    assert len(out_lines) == 3
    parsed = [json.loads(line.decode("utf-8")) for line in out_lines]
    assert parsed[2]["result"]["verdict"] == "Inconclusive"

    # Standalone rank in fresh process without start()
    rank_req = {
        "method": "rank",
        "params": {
            "job_description": {"path": str(tmp_path / "jd.md")},
            "reports": [
                {"candidate": "candidate_01", "report": parsed[2]["result"]},
                {"candidate": "candidate_02", "report": parsed[2]["result"]},
            ],
        },
    }
    rank_proc = subprocess.run(
        [sys.executable, "-m", "ai_interviewer.harness_adapter.stdio_server"],
        cwd=str(REPO_ROOT),
        env=env,
        input=(json.dumps(rank_req).encode("utf-8") + b"\n"),
        capture_output=True,
        check=False,
    )
    assert rank_proc.returncode == 0
    assert rank_proc.stderr == b""
    rank_lines = rank_proc.stdout.splitlines()
    assert len(rank_lines) == 1
    rank_reply = json.loads(rank_lines[0].decode("utf-8"))
    assert [item["candidate"] for item in rank_reply["result"]["ranking"]] == [
        "candidate_01",
        "candidate_02",
    ]


def test_stdio_subprocess_redirects_os_fd1_writes_to_stderr(tmp_path: Path) -> None:
    """Native fd-1 writes inside copilot methods are redirected to stderr, never stdout."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)

    params = _sample_start_params(tmp_path, mode="ai_only")
    req = json.dumps({"method": "start", "params": params}).encode("utf-8") + b"\n"
    code = (
        "import os, sys\n"
        "from ai_interviewer.copilot import AuthentIQCopilot\n"
        "from ai_interviewer.harness_adapter.stdio_server import serve\n"
        "class NativeLeakyCopilot(AuthentIQCopilot):\n"
        "    def start(self, **kwargs):\n"
        "        os.write(1, b'C_LEVEL_FD1_INSIDE_COPILOT\\n')\n"
        "        return super().start(**kwargs)\n"
        "sys.exit(serve(NativeLeakyCopilot()))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        input=req,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert b"C_LEVEL_FD1_INSIDE_COPILOT" not in proc.stdout
    assert b"C_LEVEL_FD1_INSIDE_COPILOT" in proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    assert "result" in json.loads(lines[0].decode("utf-8"))


def test_llama_cpp_defaults_n_batch_512_and_flash_attn_true_with_precedence(
    tmp_path: Path, monkeypatch
) -> None:
    """Stage 4E: llama_cpp defaults n_batch=512, flash_attn=True; mock & overrides preserved."""
    import pytest
    from ai_interviewer.copilot import AuthentIQCopilot
    from ai_interviewer.llm_gateway.runtime import RuntimeConfig

    # Mock backend keeps n_batch=None and flash_attn=None
    mock_cfg = runtime_config_from_environment({})
    assert mock_cfg.backend == "mock"
    assert mock_cfg.n_batch is None and mock_cfg.flash_attn is None

    # llama_cpp backend defaults n_batch=512 and flash_attn=True when unset
    llama_env_cfg = runtime_config_from_environment(
        {"AUTHENTIQ_RUNTIME_BACKEND": "llama_cpp", "AUTHENTIQ_MODEL_PATH": "/tmp/m.gguf"}
    )
    assert llama_env_cfg.n_batch == 512
    assert llama_env_cfg.flash_attn is True

    direct_cfg = RuntimeConfig(backend="llama_cpp", model_path="/tmp/m.gguf")
    assert direct_cfg.n_batch == 512 and direct_cfg.flash_attn is True

    # Explicit overrides take precedence over llama_cpp defaults
    override_cfg = runtime_config_from_environment(
        {
            "AUTHENTIQ_RUNTIME_BACKEND": "llama_cpp",
            "AUTHENTIQ_MODEL_PATH": "/tmp/m.gguf",
            "AUTHENTIQ_N_BATCH": "256",
            "AUTHENTIQ_FLASH_ATTN": "false",
        }
    )
    assert override_cfg.n_batch == 256
    assert override_cfg.flash_attn is False

    # ClassSystem / AuthentIQCopilot() reads AUTHENTIQ_* env vars when runtime_config=None
    captured: list[RuntimeConfig] = []

    def _fake_create_runtime(cfg: RuntimeConfig):
        captured.append(cfg)
        raise RuntimeError("stop_after_capture")

    monkeypatch.setenv("AUTHENTIQ_RUNTIME_BACKEND", "llama_cpp")
    monkeypatch.setenv("AUTHENTIQ_MODEL_PATH", "/tmp/m.gguf")
    monkeypatch.delenv("AUTHENTIQ_N_BATCH", raising=False)
    monkeypatch.delenv("AUTHENTIQ_FLASH_ATTN", raising=False)
    monkeypatch.setattr("ai_interviewer.copilot.create_runtime", _fake_create_runtime)

    copilot = AuthentIQCopilot()
    with pytest.raises(RuntimeError, match="stop_after_capture"):
        copilot.start(**_sample_start_params(tmp_path, mode="ai_only"))
    assert len(captured) == 1
    assert captured[0].backend == "llama_cpp"
    assert captured[0].n_batch == 512
    assert captured[0].flash_attn is True
