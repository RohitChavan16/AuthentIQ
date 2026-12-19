"""Runtime integration and benchmark harness for AuthentiQ (T-0.3 / E-01).

Usage examples:
    # Environment probe only (verifies llama-cpp-python version & GPU offload support)
    python3 scripts/bench_runtime.py --exp E-01 --probe-only

    # Offline mock smoke test (verifies gateway, failure modes, stdout isolation; NOT E-01 verification)
    python3 scripts/bench_runtime.py --exp E-01 --mock-smoke

    # Real offline GGUF validation on T4 (model path supplied by caller; zero network calls)
    python3 scripts/bench_runtime.py --exp E-01 --model-path /path/to/local-model.gguf
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

# Force offline environment flags before importing any ML / HF libraries.
for _offline_var in (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "LLAMA_CPP_OFFLINE",
):
    os.environ[_offline_var] = "1"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ai_interviewer.llm_gateway.gateway import LLMGateway  # noqa: E402
from ai_interviewer.llm_gateway.runtime import (  # noqa: E402
    LlamaCppRuntime,
    MockLLMRuntime,
    PINNED_LLAMA_CPP_CORE_COMMIT,
    PINNED_LLAMA_CPP_VERSION,
    PINNED_LLAMA_CPP_WRAPPER_COMMIT,
    RawGeneration,
    RuntimeConfig,
    RuntimeUnavailableError,
    probe_llama_cpp_environment,
    redirect_stdout_to_stderr,
)
from ai_interviewer.llm_gateway.tasks import (  # noqa: E402
    ChecklistItem,
    MT01Input,
    MT06Input,
    MT08Input,
)

SUPPORTED_EXPERIMENTS = ("E-01",)


def _log(message: str) -> None:
    """Emit benchmark diagnostics strictly to stderr so stdout remains clean JSON."""
    sys.stderr.write(f"[bench_runtime] {message}\n")
    sys.stderr.flush()


def _strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while rejecting NaN/Infinity constants."""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token}")

    return json.loads(raw_text, parse_constant=_reject_constant)


def _read_memory_telemetry() -> dict[str, Any]:
    """Capture host RAM and GPU VRAM telemetry without requiring optional packages."""
    telemetry: dict[str, Any] = {}
    if os.path.exists("/proc/meminfo"):
        try:
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split(":", 1)
                    if len(parts) != 2:
                        continue
                    key = parts[0].strip()
                    value_tokens = parts[1].strip().split()
                    if value_tokens and value_tokens[0].isdigit():
                        meminfo[key] = int(value_tokens[0])
            if "MemTotal" in meminfo:
                telemetry["host_ram_total_mb"] = round(meminfo["MemTotal"] / 1024.0, 2)
            if "MemAvailable" in meminfo:
                telemetry["host_ram_available_mb"] = round(meminfo["MemAvailable"] / 1024.0, 2)
        except OSError:
            pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                gpus = []
                for row in proc.stdout.strip().splitlines():
                    cols = [col.strip() for col in row.split(",")]
                    if len(cols) >= 4:
                        gpus.append(
                            {
                                "name": cols[0],
                                "vram_total_mb": int(cols[1]) if cols[1].isdigit() else cols[1],
                                "vram_used_mb": int(cols[2]) if cols[2].isdigit() else cols[2],
                                "vram_free_mb": int(cols[3]) if cols[3].isdigit() else cols[3],
                            }
                        )
                if gpus:
                    telemetry["gpus"] = gpus
        except (OSError, subprocess.SubprocessError):
            pass

    return telemetry


def _build_mock_smoke_llama_loader(
    *,
    expected_version: str = PINNED_LLAMA_CPP_VERSION,
    supports_gpu_offload: bool = True,
) -> Any:
    """Create an in-memory fake ``llama_cpp`` module strictly for ``--mock-smoke``."""

    class _MockLlamaModel:
        def __init__(self, **kwargs: Any) -> None:
            model_path = Path(str(kwargs.get("model_path", "")))
            if not model_path.is_file():
                raise ValueError(f"Missing model file: {model_path}")
            raw_header = model_path.read_bytes()[:4]
            if raw_header != b"GGUF":
                raise ValueError("Invalid GGUF magic header in smoke fixture")
            self._n_ctx = int(kwargs.get("n_ctx") or 4096)

        def n_ctx(self) -> int:
            return self._n_ctx

        def tokenize(self, text_bytes: bytes, add_bos: bool = True) -> list[int]:
            count = max(1, len(text_bytes.decode("utf-8", errors="replace").split()))
            return list(range(count + (1 if add_bos else 0)))

        def create_chat_completion(self, **kwargs: Any) -> Any:
            messages = kwargs.get("messages") or []
            user_text = ""
            if len(messages) > 1 and isinstance(messages[-1], dict):
                user_text = str(messages[-1].get("content", ""))

            response_format_str = str(kwargs.get("response_format", ""))
            if "fact_results" in response_format_str or "checklist" in user_text.lower():
                payload = {
                    "fact_results": [{"fact_id": "f1", "status": "covered"}],
                    "specificity": "specific_correct",
                    "manipulation_flags": [],
                }
            elif "projects" in response_format_str or "LedgerVault" in user_text:
                payload = {
                    "projects": [
                        {
                            "name": "LedgerVault",
                            "technologies": ["python"],
                            "bullets": ["Built WAL storage engine"],
                        }
                    ]
                }
            else:
                payload = {
                    "area": "understanding",
                    "level": 2,
                    "identifiers": ["WALWriter"],
                }

            serialized = json.dumps(payload)
            if kwargs.get("stream"):
                midpoint = max(1, len(serialized) // 2)
                return iter(
                    [
                        {"choices": [{"delta": {"content": serialized[:midpoint]}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": serialized[midpoint:]}, "finish_reason": "stop"}]},
                    ]
                )

            return {
                "choices": [
                    {
                        "message": {"content": serialized},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 16},
            }

        def reset(self) -> None:
            return None

        def close(self) -> None:
            return None

    class _MockLlamaCppModule:
        __version__ = expected_version
        Llama = _MockLlamaModel

        @staticmethod
        def llama_supports_gpu_offload() -> bool:
            return supports_gpu_offload

        @staticmethod
        def llama_print_system_info() -> bytes:
            return b"CUDA : ARCHS = 750 | MOCK_SMOKE = 1"

    return lambda: _MockLlamaCppModule


def _run_stdout_isolation_subproc(
    *,
    mock_smoke: bool,
    model_path: str | None,
    runtime_config_dict: dict[str, Any],
) -> dict[str, Any]:
    """Verify zero stray non-JSON bytes leak onto stdout inside a clean child process."""
    child_code = """
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["AUTHENTIQ_SRC_ROOT"])

from ai_interviewer.llm_gateway.gateway import LLMGateway
from ai_interviewer.llm_gateway.runtime import (
    LlamaCppRuntime,
    MockLLMRuntime,
    RawGeneration,
    RuntimeConfig,
    redirect_stdout_to_stderr,
)
from ai_interviewer.llm_gateway.tasks import MT06Input

payload_mode = os.environ["AUTHENTIQ_ISOLATION_MODE"]
cfg = RuntimeConfig(**json.loads(os.environ["AUTHENTIQ_RUNTIME_CFG_JSON"]))

with redirect_stdout_to_stderr():
    print("SIMULATED_NOISY_RUNTIME_STDOUT_LINE")
    if payload_mode == "mock":
        runtime = MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(
                text=json.dumps({"area": "understanding", "level": 2, "identifiers": ["WALWriter"]}),
                finish_reason="stop",
                tokens_generated=10,
            )
        )
    else:
        runtime = LlamaCppRuntime(cfg)
    gw = LLMGateway(runtime=runtime, owns_runtime=True)
    try:
        resp = gw.invoke("MT-06", MT06Input(question_text="How does WALWriter flush commits?"))
    finally:
        gw.close()

envelope = {
    "task_id": resp.task_id,
    "fallback_used": resp.fallback_used,
    "error_reason": resp.error_reason,
    "area": resp.output.area,
    "level": resp.output.level,
}
sys.stdout.write(json.dumps(envelope) + "\\n")
sys.stdout.flush()
"""
    env = os.environ.copy()
    env["AUTHENTIQ_SRC_ROOT"] = str(_SRC_ROOT)
    env["AUTHENTIQ_ISOLATION_MODE"] = "mock" if mock_smoke else "llama_cpp"
    env["AUTHENTIQ_RUNTIME_CFG_JSON"] = json.dumps(runtime_config_dict)
    if model_path is not None:
        env["AUTHENTIQ_MODEL_PATH"] = model_path

    proc = subprocess.run(
        [sys.executable, "-B", "-c", child_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180.0,
        check=False,
    )
    stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    strict_json_only = False
    parsed_envelope: dict[str, Any] | None = None
    if proc.returncode == 0 and len(stdout_lines) == 1 and stdout_lines[0] == proc.stdout.strip():
        try:
            candidate = _strict_json_loads(stdout_lines[0])
            if isinstance(candidate, dict):
                strict_json_only = True
                parsed_envelope = candidate
        except (ValueError, json.JSONDecodeError):
            strict_json_only = False

    stderr_has_banner = "SIMULATED_NOISY_RUNTIME_STDOUT_LINE" in proc.stderr
    return {
        "passed": bool(proc.returncode == 0 and strict_json_only and stderr_has_banner),
        "returncode": proc.returncode,
        "stdout_line_count": len(stdout_lines),
        "strict_json_only_stdout": strict_json_only,
        "stderr_captured_redirected_stdout": stderr_has_banner,
        "envelope": parsed_envelope,
        "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
    }


def _check_missing_model_failure(
    *,
    expected_version: str | None,
    require_gpu_offload: bool,
    module_loader: Any | None,
) -> dict[str, Any]:
    """Verify missing GGUF paths raise RuntimeUnavailableError and fall back cleanly."""
    missing_path = str(Path(tempfile.gettempdir()) / "authentiq_nonexistent_model_e01.gguf")
    if os.path.exists(missing_path):
        os.unlink(missing_path)

    cfg = RuntimeConfig(
        backend="llama_cpp",
        model_path=missing_path,
        n_gpu_layers=-1 if require_gpu_offload else 0,
        require_gpu_offload=require_gpu_offload,
        expected_llama_cpp_version=expected_version,
    )
    direct_error: str | None = None
    runtime = LlamaCppRuntime(cfg, llama_module_loader=module_loader)
    try:
        runtime.initialize()
    except RuntimeUnavailableError as exc:
        direct_error = str(exc)
    finally:
        runtime.close()

    gw = LLMGateway(
        runtime=LlamaCppRuntime(cfg, llama_module_loader=module_loader),
        owns_runtime=True,
    )
    try:
        resp = gw.invoke("MT-06", MT06Input(question_text="Explain WALWriter."))
    finally:
        gw.close()

    passed = bool(direct_error is not None and resp.fallback_used and "runtime_unavailable" in (resp.error_reason or ""))
    return {
        "passed": passed,
        "direct_error": direct_error,
        "gateway_fallback_used": resp.fallback_used,
        "gateway_error_reason": resp.error_reason,
    }


def _check_corrupt_model_failure(
    *,
    expected_version: str | None,
    require_gpu_offload: bool,
    module_loader: Any | None,
    probe_installed: bool,
) -> dict[str, Any]:
    """Verify corrupt GGUF initialization failure is isolated and safely falls back."""
    with tempfile.TemporaryDirectory() as tmpdir:
        corrupt_path = Path(tmpdir) / "corrupt.gguf"
        corrupt_path.write_bytes(b"NOT_A_VALID_GGUF_HEADER_" + b"\x00" * 64)
        cfg = RuntimeConfig(
            backend="llama_cpp",
            model_path=str(corrupt_path),
            n_gpu_layers=-1 if require_gpu_offload else 0,
            require_gpu_offload=require_gpu_offload,
            expected_llama_cpp_version=expected_version,
        )
        direct_error: str | None = None
        if module_loader is None and not probe_installed:
            return {
                "passed": False,
                "skipped": True,
                "reason": "llama_cpp is not installed to test corrupt GGUF init failure",
            }
        runtime = LlamaCppRuntime(cfg, llama_module_loader=module_loader)
        try:
            runtime.initialize()
        except RuntimeUnavailableError as exc:
            direct_error = str(exc)
        finally:
            runtime.close()

        gw = LLMGateway(
            runtime=LlamaCppRuntime(cfg, llama_module_loader=module_loader),
            owns_runtime=True,
        )
        try:
            resp = gw.invoke("MT-06", MT06Input(question_text="Explain WALWriter."))
        finally:
            gw.close()

    passed = bool(direct_error is not None and resp.fallback_used and "runtime_unavailable" in (resp.error_reason or ""))
    return {
        "passed": passed,
        "direct_error": direct_error,
        "gateway_fallback_used": resp.fallback_used,
        "gateway_error_reason": resp.error_reason,
    }


def _check_malformed_output_rejection() -> dict[str, Any]:
    """Verify malformed / NaN JSON model outputs are rejected and fall back deterministically."""
    bad_cases = [
        ("non_json", RawGeneration(text="not json at all {", finish_reason="stop")),
        ("nan_constant", RawGeneration(text='{"area": "understanding", "level": NaN}', finish_reason="stop")),
        ("extra_field", RawGeneration(text='{"area": "understanding", "level": 2, "unexpected": true}', finish_reason="stop")),
    ]
    results: dict[str, Any] = {}
    all_ok = True
    for label, raw_gen in bad_cases:
        gw = LLMGateway(runtime=MockLLMRuntime(responder=lambda _p, _c, g=raw_gen: g), owns_runtime=True)
        try:
            resp = gw.invoke("MT-06", MT06Input(question_text="Explain WALWriter."))
        finally:
            gw.close()
        ok = bool(resp.fallback_used and not resp.cached and "invalid_output" in (resp.error_reason or ""))
        all_ok = all_ok and ok
        results[label] = {
            "passed": ok,
            "fallback_used": resp.fallback_used,
            "cached": resp.cached,
            "error_reason": resp.error_reason,
        }
    return {"passed": all_ok, "cases": results}


def run_e01(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Run E-01 environment probe, offline GGUF validation, and failure/isolation checks."""
    expected_version = None if args.allow_unpinned_version else args.expected_version
    mock_loader = (
        _build_mock_smoke_llama_loader(
            expected_version=args.expected_version or PINNED_LLAMA_CPP_VERSION,
            supports_gpu_offload=True,
        )
        if args.mock_smoke
        else None
    )

    probe = probe_llama_cpp_environment(
        llama_module=mock_loader() if mock_loader is not None else None,
        expected_version=args.expected_version,
    )
    _log(
        f"Probe: installed={probe['installed']} version={probe['version']} "
        f"gpu_offload={probe['supports_gpu_offload']}"
    )

    report: dict[str, Any] = {
        "experiment": "E-01",
        "mock_only": bool(args.mock_smoke),
        "probe_only": bool(args.probe_only),
        "e01_verified": False,
        "status": "FAILED",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "offline_env": {
                key: os.environ.get(key)
                for key in (
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "HF_DATASETS_OFFLINE",
                    "LLAMA_CPP_OFFLINE",
                )
            },
            "pinned_targets": {
                "llama_cpp_python": PINNED_LLAMA_CPP_VERSION,
                "wrapper_commit": PINNED_LLAMA_CPP_WRAPPER_COMMIT,
                "llama_cpp_commit": PINNED_LLAMA_CPP_CORE_COMMIT,
            },
            "allow_unpinned_version": bool(args.allow_unpinned_version),
        },
        "probe": probe,
        "telemetry_before_load": _read_memory_telemetry(),
        "failure_checks": {},
        "gateway_checks": {},
        "stdout_isolation_check": None,
        "errors": [],
    }

    require_gpu_offload = bool(args.n_gpu_layers != 0 and not args.allow_cpu_only)
    if args.probe_only:
        report["status"] = "PROBE_OK" if probe["installed"] else "PROBE_MISSING_LLAMA_CPP"
        report["failure_checks"]["missing_model"] = _check_missing_model_failure(
            expected_version=expected_version,
            require_gpu_offload=require_gpu_offload,
            module_loader=None,
        )
        report["failure_checks"]["malformed_output"] = _check_malformed_output_rejection()
        return (0 if probe["installed"] else 1), report

    tmp_dir_ctx: Any = tempfile.TemporaryDirectory() if args.mock_smoke else nullcontext()
    with tmp_dir_ctx as tmp_dir:
        if args.mock_smoke:
            smoke_model = Path(str(tmp_dir)) / "smoke_fixture.gguf"
            smoke_model.write_bytes(b"GGUF\x03\x00\x00\x00smoke-fixture")
            model_path = str(smoke_model)
        else:
            model_path = args.model_path

        if not model_path:
            report["errors"].append("--model-path is required for E-01 unless --probe-only or --mock-smoke is set")
            return 2, report

        cfg = RuntimeConfig(
            backend="llama_cpp",
            model_path=model_path,
            model_sha256=args.model_sha256,
            quantization=args.quantization,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.n_threads,
            n_batch=args.n_batch,
            flash_attn=None if args.flash_attn == "auto" else (args.flash_attn == "true"),
            require_gpu_offload=require_gpu_offload,
            expected_llama_cpp_version=expected_version,
            response_format_mode=args.response_format,
        )

        # Always run failure checks cleanly before declaring E-01 verified.
        report["failure_checks"]["missing_model"] = _check_missing_model_failure(
            expected_version=expected_version,
            require_gpu_offload=require_gpu_offload,
            module_loader=mock_loader,
        )
        report["failure_checks"]["corrupt_model"] = _check_corrupt_model_failure(
            expected_version=expected_version,
            require_gpu_offload=require_gpu_offload,
            module_loader=mock_loader,
            probe_installed=bool(probe["installed"]),
        )
        report["failure_checks"]["malformed_output"] = _check_malformed_output_rejection()

        runtime = LlamaCppRuntime(cfg, llama_module_loader=mock_loader)
        gw = LLMGateway(
            runtime=runtime,
            default_timeout_seconds=args.timeout_seconds,
            owns_runtime=True,
        )

        load_start = time.monotonic()
        try:
            with redirect_stdout_to_stderr():
                runtime.initialize()
            init_ms = round((time.monotonic() - load_start) * 1000.0, 2)
            report["runtime_load"] = {
                "passed": True,
                "init_ms": init_ms,
                "model_path": model_path,
                "model_sha256": runtime.model_sha256,
                "quantization": cfg.quantization,
                "n_ctx": runtime.n_ctx,
                "n_gpu_layers": cfg.n_gpu_layers,
                "response_format_mode": cfg.response_format_mode,
            }
            report["telemetry_after_load"] = _read_memory_telemetry()

            # Gateway Task 1: MT-06
            t0 = time.monotonic()
            mt06_resp = gw.invoke(
                "MT-06",
                MT06Input(
                    question_text="Does WALWriter fsync before updating the segment index?",
                ),
            )
            mt06_ms = round((time.monotonic() - t0) * 1000.0, 2)

            # Gateway Task 2: MT-01
            t1 = time.monotonic()
            mt01_resp = gw.invoke(
                "MT-01",
                MT01Input(
                    scrubbed_resume_sections=(
                        "# LedgerVault\n"
                        "- Built WAL storage engine in Python using SQLite and fsync.\n"
                    )
                ),
            )
            mt01_ms = round((time.monotonic() - t1) * 1000.0, 2)

            # Gateway Task 3: MT-08
            t2 = time.monotonic()
            mt08_resp = gw.invoke(
                "MT-08",
                MT08Input(
                    asked_text="How does WALWriter guarantee crash safety?",
                    checklist=[ChecklistItem(fact_id="f1", text="WALWriter flushes with os.fsync")],
                    candidate_answer="WALWriter appends the record and calls os.fsync before ack.",
                ),
            )
            mt08_ms = round((time.monotonic() - t2) * 1000.0, 2)

            report["gateway_checks"] = {
                "MT-06": {
                    "passed": not mt06_resp.fallback_used,
                    "fallback_used": mt06_resp.fallback_used,
                    "error_reason": mt06_resp.error_reason,
                    "latency_ms": mt06_ms,
                    "output": mt06_resp.output.model_dump(mode="json"),
                },
                "MT-01": {
                    "passed": not mt01_resp.fallback_used,
                    "fallback_used": mt01_resp.fallback_used,
                    "error_reason": mt01_resp.error_reason,
                    "latency_ms": mt01_ms,
                    "output": mt01_resp.output.model_dump(mode="json"),
                },
                "MT-08": {
                    "passed": not mt08_resp.fallback_used,
                    "fallback_used": mt08_resp.fallback_used,
                    "error_reason": mt08_resp.error_reason,
                    "latency_ms": mt08_ms,
                    "output": mt08_resp.output.model_dump(mode="json"),
                },
            }
        except Exception as exc:
            report["runtime_load"] = {
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            report["errors"].append(f"{type(exc).__name__}: {exc}")
        finally:
            gw.close()

        report["telemetry_after_close"] = _read_memory_telemetry()

        if report.get("runtime_load", {}).get("passed"):
            report["stdout_isolation_check"] = _run_stdout_isolation_subproc(
                mock_smoke=bool(args.mock_smoke),
                model_path=None if args.mock_smoke else model_path,
                runtime_config_dict=cfg.model_dump(mode="json"),
            )

    all_failure_checks_ok = all(
        bool(item.get("passed")) for item in report["failure_checks"].values()
    )
    all_gateway_ok = bool(report["gateway_checks"]) and all(
        bool(item.get("passed")) for item in report["gateway_checks"].values()
    )
    stdout_ok = bool((report.get("stdout_isolation_check") or {}).get("passed"))
    load_ok = bool((report.get("runtime_load") or {}).get("passed"))

    if args.mock_smoke:
        smoke_ok = bool(load_ok and all_failure_checks_ok and all_gateway_ok and stdout_ok)
        report["e01_verified"] = False  # Mock tests NEVER count as real E-01 T4 verification.
        report["status"] = "MOCK_SMOKE_PASSED" if smoke_ok else "MOCK_SMOKE_FAILED"
        return (0 if smoke_ok else 1), report

    pinned_ok = bool(args.allow_unpinned_version or probe.get("version_matches_pinned"))
    gpu_offload_active = bool(probe.get("supports_gpu_offload") and args.n_gpu_layers != 0)
    verified = bool(
        probe.get("installed")
        and pinned_ok
        and gpu_offload_active
        and load_ok
        and all_failure_checks_ok
        and all_gateway_ok
        and stdout_ok
    )
    report["e01_verified"] = verified
    report["status"] = "VERIFIED" if verified else "FAILED"
    return (0 if verified else 1), report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AuthentiQ local GGUF runtime integration check (T-0.3 / E-01)"
    )
    parser.add_argument("--exp", required=True, help="Experiment identifier (currently only E-01)")
    parser.add_argument("--model-path", default=None, help="Path to caller-supplied local GGUF file")
    parser.add_argument("--model-sha256", default=None, help="Expected 64-hex SHA-256 of GGUF file")
    parser.add_argument("--quantization", default=None, help="Caller-recorded quantization label (metadata only)")
    parser.add_argument("--n-ctx", type=int, default=4096, help="Context window tokens for E-01 run")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers to offload (-1 = all)")
    parser.add_argument("--n-threads", type=int, default=None, help="Optional CPU threads count")
    parser.add_argument("--n-batch", type=int, default=None, help="Optional prompt batch size")
    parser.add_argument(
        "--flash-attn",
        choices=("auto", "true", "false"),
        default="auto",
        help="Optional flash attention toggle",
    )
    parser.add_argument(
        "--response-format",
        choices=("json_schema", "json_object", "none"),
        default="json_schema",
        help="Structured JSON generation constraint mode",
    )
    parser.add_argument(
        "--expected-version",
        default=PINNED_LLAMA_CPP_VERSION,
        help=f"Pinned llama-cpp-python version (default {PINNED_LLAMA_CPP_VERSION})",
    )
    parser.add_argument(
        "--allow-unpinned-version",
        action="store_true",
        help="Allow non-pinned llama-cpp-python version (diagnostics only; fails strict E-01 gate unless omitted)",
    )
    parser.add_argument("--allow-cpu-only", action="store_true", help="Disable GPU offload gate (diagnostics only)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens per prompt")
    parser.add_argument("--timeout-seconds", type=float, default=8.0, help="Per-call gateway timeout (< 10s)")
    parser.add_argument("--probe-only", action="store_true", help="Probe installed llama-cpp-python without loading GGUF")
    parser.add_argument("--mock-smoke", action="store_true", help="Run smoke check with injected mock llama_cpp module")
    parser.add_argument("--out", default=None, help="Optional path to write JSON report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.exp not in SUPPORTED_EXPERIMENTS:
        error_payload = {
            "experiment": args.exp,
            "status": "UNSUPPORTED_SCOPE",
            "error": (
                f"Experiment {args.exp!r} is not implemented in this milestone. "
                "Complete T-0.3 / E-01 with an approved model decision before E-02..E-05."
            ),
        }
        sys.stderr.write(error_payload["error"] + "\n")
        sys.stdout.write(json.dumps(error_payload) + "\n")
        return 2

    code, report = run_e01(args)
    serialized = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized + "\n", encoding="utf-8")
    sys.stdout.write(serialized + "\n")
    sys.stdout.flush()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
