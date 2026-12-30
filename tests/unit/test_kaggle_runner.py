"""Unit tests for scripts/kaggle_runner.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import kaggle_runner as kr  # noqa: E402


def test_resolve_model_path_single_and_split_shards(tmp_path: Path) -> None:
    input_dir = tmp_path / "kaggle_input"
    ds1 = input_dir / "qwen-ds"
    ds1.mkdir(parents=True)
    shard1 = ds1 / "qwen-00001-of-00002.gguf"
    shard2 = ds1 / "qwen-00002-of-00002.gguf"
    shard1.write_bytes(b"GGUF1")
    shard2.write_bytes(b"GGUF2")

    resolved = kr.resolve_model_path(None, kaggle_input_dir=input_dir)
    assert resolved == shard1

    # Adding a second distinct model causes explicit ambiguity failure
    ds2 = input_dir / "other-ds"
    ds2.mkdir(parents=True)
    (ds2 / "other.gguf").write_bytes(b"GGUF3")
    with pytest.raises(ValueError, match="Multiple GGUF models"):
        kr.resolve_model_path(None, kaggle_input_dir=input_dir)

    # Remote URIs are rejected
    with pytest.raises(ValueError, match="Remote model URIs"):
        kr.resolve_model_path("hf://org/model.gguf", kaggle_input_dir=input_dir)


def test_verify_model_files_sha256(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    payload = b"GGUF-test-bytes"
    model.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    ok_info = kr.verify_model_files(model, expected_sha256=expected_sha)
    assert ok_info["all_shards_present"] is True
    assert ok_info["expected_sha256_provided"] is True
    assert ok_info["sha256_verified"] is True
    assert ok_info["primary_sha256"] == expected_sha

    bad_info = kr.verify_model_files(model, expected_sha256="0" * 64)
    assert bad_info["sha256_verified"] is False

    unpinned_info = kr.verify_model_files(model)
    assert unpinned_info["expected_sha256_provided"] is False
    assert unpinned_info["sha256_verified"] is False
    assert unpinned_info["primary_sha256"] == expected_sha


def test_build_runtime_env_matches_supported_vars(tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    env = kr.build_runtime_env(
        model_path=model,
        n_ctx=8192,
        n_gpu_layers=-1,
        n_threads=4,
        n_batch=128,
        flash_attn="true",
    )
    assert env["AUTHENTIQ_RUNTIME_BACKEND"] == "llama_cpp"
    assert env["AUTHENTIQ_MODEL_PATH"] == str(model)
    assert env["AUTHENTIQ_N_CTX"] == "8192"
    assert env["AUTHENTIQ_N_GPU_LAYERS"] == "-1"
    assert env["AUTHENTIQ_N_THREADS"] == "4"
    assert env["AUTHENTIQ_N_BATCH"] == "128"
    assert env["AUTHENTIQ_FLASH_ATTN"] == "true"
    assert env["LLAMA_CPP_OFFLINE"] == "1"


def test_can_resume_stage_validates_signature_and_outputs(tmp_path: Path) -> None:
    out_json = tmp_path / "e04.json"
    out_json.write_text('{"ok": true}', encoding="utf-8")
    stage_file = tmp_path / "06_e04.json"
    stage_file.write_text(
        json.dumps(
            {
                "stage_id": "06_e04",
                "status": "passed",
                "exit_code": 0,
                "run_signature": "sig_1",
                "output_files": [str(out_json)],
            }
        ),
        encoding="utf-8",
    )

    assert kr.can_resume_stage(stage_file, expected_signature="sig_1") is not None
    assert kr.can_resume_stage(stage_file, expected_signature="sig_2") is None
    assert kr.can_resume_stage(stage_file, expected_signature="sig_1", force=True) is None

    out_json.write_text("{corrupt", encoding="utf-8")
    assert kr.can_resume_stage(stage_file, expected_signature="sig_1") is None


def test_parse_pytest_junit(tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuite name="pytest" tests="3" errors="0" failures="1" skipped="1">
  <testcase classname="tests.unit.test_a" name="test_ok" time="0.01"/>
  <testcase classname="tests.unit.test_b" name="test_real_model" time="0.01">
    <skipped message="Real local GGUF/llama_cpp runtime unavailable (AUTHENTIQ_MODEL_PATH='')"/>
  </testcase>
  <testcase classname="tests.unit.test_c" name="test_fail" time="0.01">
    <failure message="assertion failed">traceback</failure>
  </testcase>
</testsuite>
""",
        encoding="utf-8",
    )
    parsed = kr.parse_pytest_junit(junit)
    assert parsed["total"] == 3
    assert parsed["passed"] == 1
    assert parsed["failed"] == 1
    assert parsed["skipped"] == 1
    assert parsed["skipped_cases"][0]["missing_model_or_runtime"] is True


def test_run_pipeline_end_to_end_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "qwen.gguf"
    model.write_bytes(b"GGUF-fake")
    results_dir = tmp_path / "authentiq_results"

    monkeypatch.setattr(
        kr,
        "probe_llama_cpp_subprocess",
        lambda expected_version: {
            "installed": True,
            "version": expected_version,
            "pinned_version_expected": expected_version,
            "version_matches_pinned": True,
            "supports_gpu_offload": True,
            "system_info": "CUDA : ARCHS = 750",
            "error": None,
        },
    )

    def fake_run_logged(
        command: list[str],
        *,
        stage_id: str,
        logs_dir: Path,
        cwd: Path,
        env: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> kr.CommandResult:
        _ = (cwd, env, timeout_seconds)
        logs_dir.mkdir(parents=True, exist_ok=True)
        out_log = logs_dir / f"{stage_id}.stdout.log"
        err_log = logs_dir / f"{stage_id}.stderr.log"
        out_log.write_text("ok\n", encoding="utf-8")
        err_log.write_text("", encoding="utf-8")

        if "--out" in command:
            out_path = Path(command[command.index("--out") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if "bench_runtime.py" in " ".join(command):
                out_path.write_text(
                    json.dumps({"e01_verified": True, "status": "VERIFIED"}), encoding="utf-8"
                )
            elif "bench_structured_output.py" in " ".join(command):
                out_path.write_text(
                    json.dumps(
                        {
                            "is_real_model": True,
                            "benchmark_completed": True,
                            "e04_passed": False,
                            "status": "FAILED",
                            "pass_criteria": {"failure_reasons": ["schema_valid_count (required=200, observed=199)"]},
                            "modes": {
                                "json_schema": {
                                    "load_error": None,
                                    "summary": {
                                        "total_cases": 200,
                                        "inference_success_count": 200,
                                        "valid_json_count": 200,
                                        "schema_valid_count": 199,
                                        "fallback_count": 1,
                                        "truncated_count": 0,
                                        "gateway_timeout_count": 0,
                                        "production_timeout_exceeded_count": 2,
                                        "schema_crash_aborted_count": 0,
                                        "latency_ms": {"mean": 100.0, "p95": 200.0, "max": 300.0},
                                        "error_categories": {},
                                    },
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            elif "bench_e05_probe.py" in " ".join(command):
                out_path.write_text(
                    json.dumps(
                        {
                            "is_real_model": True,
                            "benchmark_completed": True,
                            "e05_passed": True,
                            "status": "PASSED",
                            "load_seconds": 1.2,
                            "load_error": None,
                            "scorecard": {"failure_reasons": [], "mandatory_gates": {}, "diagnostic_metrics": {}},
                            "cases": [],
                        }
                    ),
                    encoding="utf-8",
                )
        for arg in command:
            if arg.startswith("--junitxml="):
                xml_path = Path(arg.split("=", 1)[1])
                xml_path.parent.mkdir(parents=True, exist_ok=True)
                xml_path.write_text(
                    '<testsuite name="pytest" tests="1" errors="0" failures="0" skipped="0">'
                    '<testcase classname="tests.unit.test_a" name="test_ok" time="0.01"/></testsuite>',
                    encoding="utf-8",
                )
        return kr.CommandResult(
            command=command,
            exit_code=0,
            duration_seconds=0.1,
            stdout_log=str(out_log),
            stderr_log=str(err_log),
            stdout_text="ok\n",
            stderr_text="",
        )

    monkeypatch.setattr(kr, "_run_logged_command", fake_run_logged)

    exit_code = kr.main(
        [
            "--model-path",
            str(model),
            "--results-dir",
            str(results_dir),
            "--skip-install",
        ]
    )
    # E-04 had e04_passed=False even though exit_code=0, so overall runner must return 1
    assert exit_code == 1
    final_json = json.loads((results_dir / "final_validation.json").read_text(encoding="utf-8"))
    assert final_json["acceptance"]["e01_verified"] is True
    assert final_json["acceptance"]["e04_passed"] is False
    assert final_json["acceptance"]["e05_passed"] is True
    assert final_json["acceptance"]["overall_passed"] is False
    assert (results_dir / "final_validation.md").is_file()
