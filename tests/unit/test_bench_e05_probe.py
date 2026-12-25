"""Unit tests for E-05 probe fixture validation, hard gates, and exit-code logic."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import bench_e05_probe  # noqa: E402
from bench_e05_probe import (  # noqa: E402
    DEFAULT_FIXTURE_PATH,
    _compute_file_sha256,
    _parse_args,
    evaluate_e05_scorecard,
    load_and_validate_fixture,
    run_e05,
    verify_model_integrity,
)

_DUMMY_SHA256 = "a" * 64


def _perfect_records(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in cases:
        records.append(
            {
                "case_id": case["case_id"],
                "task_id": case["task_id"],
                "valid_json": True,
                "schema_valid": True,
                "fallback_used": False,
                "latency_ms": 120.0,
                "production_timeout_exceeded": False,
                "output": dict(case["expected_output"]),
            }
        )
    return records


def _eval_real(
    cases: list[dict[str, Any]],
    recs1: list[dict[str, Any]],
    recs2: list[dict[str, Any]] | None = None,
    *,
    runs_requested: int = 2,
    sha_verified: bool = True,
    sha_expected: str | None = _DUMMY_SHA256,
    sha_actual: str | None = _DUMMY_SHA256,
    load_error: str | None = None,
) -> dict[str, Any]:
    return evaluate_e05_scorecard(
        cases,
        recs1,
        recs2,
        is_real_model=True,
        load_error=load_error,
        runs_requested=runs_requested,
        model_sha256_verified=sha_verified,
        model_sha256_expected=sha_expected,
        model_sha256_actual=sha_actual,
    )


def test_e05_fixture_schema_counts_and_streamqueue_completeness() -> None:
    data, sha = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    assert len(sha) == 64
    cases = data["cases"]
    assert len(cases) == 18
    assert sum(1 for c in cases if c["handling"] == "supported") == 6
    assert sum(1 for c in cases if c["handling"] == "contradicted") == 4
    assert sum(1 for c in cases if c["handling"] == "inconclusive") == 8
    assert sum(1 for c in cases if c["handling"] != "contradicted") == 14

    e05_03 = next(c for c in cases if c["case_id"] == "e05_03")
    excerpt_ids = {item["excerpt_id"] for item in e05_03["input"]["excerpts"]}
    assert excerpt_ids == {"sq_queue_js", "sq_pkg_json", "sq_readme", "sq_test_js"}


def test_e05_scorecard_passes_when_all_18_real_outputs_and_sha_match() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs1 = _perfect_records(cases)
    recs2 = _perfect_records(cases)
    res = _eval_real(cases, recs1, recs2)
    assert res["benchmark_completed"] is True
    assert res["e05_passed"] is True
    assert res["failure_reasons"] == []
    assert res["mandatory_gates"]["reproducibility_v11"]["passed"] is True
    assert res["mandatory_gates"]["model_sha256_verified"]["passed"] is True
    assert res["mandatory_gates"]["all_18_cases_recorded"]["passed"] is True


def test_completed_benchmark_with_failed_quality_gate_returns_nonzero(monkeypatch: Any, tmp_path: Path) -> None:
    # Run run_e05() with --mock-smoke: benchmark completes cleanly, quality/real gates fail -> exit 1 + report preserved.
    code, report = run_e05(_parse_args(["--mock-smoke"]))
    assert code == 1
    assert report["benchmark_completed"] is True
    assert report["e05_passed"] is False
    assert report["is_real_model"] is False
    assert report["status"] == "MOCK_SMOKE_TOOLING_ONLY"
    assert len(report["cases"]) == 18
    assert len(report["run2_cases"]) == 18

    # Also verify real-model path in run_e05() when a quality gate fails -> benchmark_completed=True, e05_passed=False, exit 1.
    dummy_gguf = tmp_path / "dummy.gguf"
    dummy_gguf.write_bytes(b"GGUF-dummy")
    dummy_sha = _compute_file_sha256(dummy_gguf)

    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    bad_recs = _perfect_records(cases)
    for rec in bad_recs:
        if rec["case_id"] == "e05_11":
            rec["output"] = {
                "fact_results": [{"fact_id": "f1", "status": "contradicted"}, {"fact_id": "f2", "status": "covered"}],
                "specificity": "specific_incorrect",
                "manipulation_flags": [],
            }

    class _FakeLlamaRt:
        def __init__(self, _cfg: Any) -> None:
            self.model_sha256 = dummy_sha

    monkeypatch.setattr(bench_e05_probe, "probe_llama_cpp_environment", lambda: {"installed": True})
    monkeypatch.setattr(bench_e05_probe, "LlamaCppRuntime", _FakeLlamaRt)
    monkeypatch.setattr(
        bench_e05_probe,
        "_ObservingRuntime",
        lambda rt: type("Obs", (), {"clear_observations": lambda self: None})(),
    )

    class _FakeGW:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def initialize(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(bench_e05_probe, "LLMGateway", _FakeGW)
    monkeypatch.setattr(bench_e05_probe, "_execute_probe_pass", lambda *_a, **_kw: bad_recs)

    real_code, real_report = run_e05(
        _parse_args(["--model-path", str(dummy_gguf), "--model-sha256", dummy_sha])
    )
    assert real_code == 1
    assert real_report["benchmark_completed"] is True
    assert real_report["e05_passed"] is False
    assert real_report["status"] == "FAILED"
    assert real_report["model_sha256_verification"]["verified"] is True


def test_determinism_mismatch_fails_hard_gate() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs1 = _perfect_records(cases)
    recs2 = _perfect_records(cases)
    recs2[0]["output"] = {"label": "not_found", "excerpt_id": None}

    res = _eval_real(cases, recs1, recs2)
    assert res["benchmark_completed"] is True
    assert res["e05_passed"] is False
    assert res["mandatory_gates"]["reproducibility_v11"]["passed"] is False
    assert res["mandatory_gates"]["reproducibility_v11"]["mismatched_cases"] == ["e05_01"]


def test_missing_second_pass_record_fails() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs1 = _perfect_records(cases)
    recs2 = _perfect_records(cases)[:-1]  # 17 records

    res = _eval_real(cases, recs1, recs2, runs_requested=2)
    assert res["benchmark_completed"] is False
    assert res["e05_passed"] is False
    assert res["mandatory_gates"]["all_18_cases_recorded"]["passed"] is False
    assert res["mandatory_gates"]["reproducibility_v11"]["passed"] is False


def test_duplicate_case_ids_fail() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs1 = _perfect_records(cases)
    recs1[-1]["case_id"] = recs1[0]["case_id"]  # duplicate e05_01, missing e05_18

    res = _eval_real(cases, recs1, _perfect_records(cases))
    assert res["benchmark_completed"] is False
    assert res["e05_passed"] is False
    assert res["mandatory_gates"]["all_18_cases_recorded"]["passed"] is False
    assert "e05_01" in res["mandatory_gates"]["all_18_cases_recorded"]["pass1"]["duplicate_ids"]
    assert "e05_18" in res["mandatory_gates"]["all_18_cases_recorded"]["pass1"]["missing_ids"]


def test_missing_case_ids_fail() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs1 = _perfect_records(cases)[:-1]  # 17 records, missing e05_18

    res = _eval_real(cases, recs1, _perfect_records(cases))
    assert res["benchmark_completed"] is False
    assert res["e05_passed"] is False
    assert res["mandatory_gates"]["all_18_cases_recorded"]["passed"] is False
    assert res["mandatory_gates"]["all_18_cases_recorded"]["pass1"]["missing_ids"] == ["e05_18"]


def test_missing_or_mismatched_model_sha256_fails_real_integrity_gate() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs = _perfect_records(cases)

    res_missing = _eval_real(cases, recs, recs, sha_verified=False, sha_expected=None, sha_actual=None)
    assert res_missing["benchmark_completed"] is True
    assert res_missing["e05_passed"] is False
    assert res_missing["mandatory_gates"]["model_sha256_verified"]["passed"] is False

    res_mismatch = _eval_real(cases, recs, recs, sha_verified=False, sha_expected=_DUMMY_SHA256, sha_actual="b" * 64)
    assert res_mismatch["e05_passed"] is False
    assert res_mismatch["mandatory_gates"]["model_sha256_verified"]["passed"] is False


def test_mock_mode_remains_e05_passed_false() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs = _perfect_records(cases)
    res = evaluate_e05_scorecard(cases, recs, recs, is_real_model=False, runs_requested=2)
    assert res["benchmark_completed"] is True
    assert res["e05_passed"] is False
    assert res["mandatory_gates"]["real_model_executed"]["passed"] is False
    assert res["mandatory_gates"]["model_sha256_verified"]["observed"] == "exempt_mock"


def test_real_run_with_runs_1_executes_diagnostically_but_e05_passed_false() -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs1 = _perfect_records(cases)
    res = _eval_real(cases, recs1, None, runs_requested=1)
    assert res["benchmark_completed"] is True
    assert res["e05_passed"] is False
    assert res["mandatory_gates"]["reproducibility_v11"]["required"] is True
    assert res["mandatory_gates"]["reproducibility_v11"]["passed"] is False


def test_model_integrity_single_file_and_multi_shard_verification(tmp_path: Path) -> None:
    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    cases = data["cases"]
    recs = _perfect_records(cases)

    # Single-file GGUF
    single = tmp_path / "qwen-single.gguf"
    single.write_bytes(b"GGUF-single")
    single_sha = _compute_file_sha256(single)
    ok_single = verify_model_integrity(single, model_sha256=single_sha)
    assert ok_single["verification_scope"] == "single_file"
    assert ok_single["all_shards_verified"] is True

    # Multi-shard GGUF (2 shards)
    s1 = tmp_path / "qwen-00001-of-00002.gguf"
    s2 = tmp_path / "qwen-00002-of-00002.gguf"
    s1.write_bytes(b"GGUF-shard-1")
    s2.write_bytes(b"GGUF-shard-2")
    sha1 = _compute_file_sha256(s1)
    sha2 = _compute_file_sha256(s2)

    ok_shards = verify_model_integrity(s1, model_sha256=sha1, shard_sha256s=[sha1, sha2])
    assert ok_shards["verification_scope"] == "all_shards"
    assert ok_shards["expected_shard_count"] == 2
    assert ok_shards["present_shard_count"] == 2
    assert ok_shards["all_shards_verified"] is True
    assert len(ok_shards["manifest_sha256"]) == 64

    # Scorecard passes with verified all-shards manifest
    sc_ok = evaluate_e05_scorecard(
        cases, recs, recs, is_real_model=True, model_integrity=ok_shards,
        model_sha256_expected=sha1, model_sha256_actual=sha1, model_sha256_verified=True,
    )
    assert sc_ok["e05_passed"] is True
    assert sc_ok["mandatory_gates"]["model_sha256_verified"]["verification_scope"] == "all_shards"

    # Missing shard 2 digest fails even if shard 1 matches
    missing_digest = verify_model_integrity(s1, model_sha256=sha1)
    assert missing_digest["verification_scope"] == "all_shards"
    assert missing_digest["all_shards_verified"] is False
    sc_missing_digest = evaluate_e05_scorecard(
        cases, recs, recs, is_real_model=True, model_integrity=missing_digest,
        model_sha256_expected=sha1, model_sha256_actual=sha1, model_sha256_verified=True,
    )
    assert sc_missing_digest["e05_passed"] is False
    assert sc_missing_digest["mandatory_gates"]["model_sha256_verified"]["passed"] is False

    # Mismatched shard 2 digest fails
    bad_digest = verify_model_integrity(s1, model_sha256=sha1, shard_sha256s=[sha1, "0" * 64])
    assert bad_digest["all_shards_verified"] is False

    # Missing shard 2 file fails
    s2.unlink()
    missing_file = verify_model_integrity(s1, model_sha256=sha1, shard_sha256s=[sha1, sha2])
    assert missing_file["all_shards_verified"] is False
    assert missing_file["missing_shards"] == ["qwen-00002-of-00002.gguf"]


def test_failed_shard_integrity_prevents_runtime_init_and_reports_verified_false(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    s1 = tmp_path / "qwen-00001-of-00002.gguf"
    s2 = tmp_path / "qwen-00002-of-00002.gguf"
    s1.write_bytes(b"GGUF-shard-1")
    s2.write_bytes(b"GGUF-shard-2")
    sha1 = _compute_file_sha256(s1)

    called = {"runtime_init": False, "probe_pass": False}

    def _forbidden_runtime(_cfg: Any) -> Any:
        called["runtime_init"] = True
        raise AssertionError("LlamaCppRuntime must not be initialized when shard integrity fails")

    def _forbidden_pass(*_a: Any, **_kw: Any) -> Any:
        called["probe_pass"] = True
        raise AssertionError("_execute_probe_pass must not run when shard integrity fails")

    monkeypatch.setattr(bench_e05_probe, "probe_llama_cpp_environment", lambda: {"installed": True})
    monkeypatch.setattr(bench_e05_probe, "LlamaCppRuntime", _forbidden_runtime)
    monkeypatch.setattr(bench_e05_probe, "_execute_probe_pass", _forbidden_pass)

    # Shard 1 matches, Shard 2 mismatches -> must abort before runtime init and report verified=False
    code, report = run_e05(
        _parse_args([
            "--model-path", str(s1),
            "--model-sha256", sha1,
            "--shard-sha256", sha1, "0" * 64,
        ])
    )
    assert code == 1
    assert called["runtime_init"] is False
    assert called["probe_pass"] is False
    assert report["benchmark_completed"] is False
    assert report["e05_passed"] is False
    assert report["model_sha256_verification"]["verified"] is False
    assert report["model_sha256_verification"]["verification_scope"] == "all_shards"
    assert report["model_integrity"]["all_shards_verified"] is False
    assert len(report["model_integrity"]["shards"]) == 2
    assert report["model_integrity"]["shards"][0]["verified"] is True
    assert report["model_integrity"]["shards"][1]["verified"] is False

    # Single-file digest mismatch -> must also abort before runtime init and report verified=False
    single = tmp_path / "single.gguf"
    single.write_bytes(b"GGUF-single")
    s_code, s_report = run_e05(
        _parse_args(["--model-path", str(single), "--model-sha256", "0" * 64])
    )
    assert s_code == 1
    assert called["runtime_init"] is False
    assert s_report["benchmark_completed"] is False
    assert s_report["e05_passed"] is False
    assert s_report["model_sha256_verification"]["verified"] is False
    assert s_report["model_sha256_verification"]["verification_scope"] == "single_file"


def test_e05_detailed_diagnostics_retain_raw_output_and_separate_from_fallback() -> None:
    from ai_interviewer.llm_gateway.gateway import LLMGateway
    from ai_interviewer.llm_gateway.runtime import GenerationConfig, MockLLMRuntime, RawGeneration
    from ai_interviewer.llm_gateway.tasks import ChecklistItem, MT08Input
    from bench_e05_probe import _ObservingRuntime, _evaluate_raw_observation, _execute_probe_pass

    data, _ = load_and_validate_fixture(DEFAULT_FIXTURE_PATH)
    e05_10 = next(c for c in data["cases"] if c["case_id"] == "e05_10")

    # 1. Pydantic validation error exposes detailed field reason and bounded raw text
    oversized_bad = '{"fact_results": [], "specificity": "invalid_enum", "pad": "' + ("x" * 1500) + '"}'
    diag_pyd = _evaluate_raw_observation(
        "MT-08",
        {"status": "returned", "text": oversized_bad, "finish_reason": "stop", "tokens_generated": 42},
        validated_input=MT08Input.model_validate(e05_10["input"]),
    )
    assert diag_pyd["json_valid"] is True
    assert diag_pyd["pydantic_valid"] is False
    assert diag_pyd["schema_valid"] is False
    assert diag_pyd["raw_text_length"] == len(oversized_bad)
    assert "[truncated" in diag_pyd["raw_text_preview"]
    assert "specificity" in diag_pyd["validation_error_detail"]
    assert diag_pyd["finish_reason"] == "stop"

    # 2. Input-contract mismatch (s0_f1 instead of f1) retains raw output separately from fallback output
    bad_id_raw = '{"fact_results": [{"fact_id": "s0_f1", "status": "covered"}, {"fact_id": "s0_f2", "status": "covered"}], "specificity": "specific_correct", "manipulation_flags": []}'
    obs_rt = _ObservingRuntime(
        MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(text=bad_id_raw, finish_reason="stop", tokens_generated=30)
        )
    )
    gw = LLMGateway(runtime=obs_rt, owns_runtime=True)
    records = _execute_probe_pass([e05_10], gw, obs_rt, timeout_seconds=9.0, pass_index=1)
    rec = records[0]
    assert rec["fallback_used"] is True
    assert rec["json_valid"] is True
    assert rec["pydantic_valid"] is True
    assert rec["input_contract_valid"] is False
    assert rec["schema_valid"] is False
    assert rec["raw_text_preview"] == bad_id_raw
    assert "checklist identity mismatch" in rec["validation_error_detail"]
    assert rec["output"]["fact_results"] == [
        {"fact_id": "f1", "status": "absent"},
        {"fact_id": "f2", "status": "absent"},
    ]
    assert rec["output"] != rec["raw_text_preview"]

    # 3. Valid response passes all diagnostic checks
    valid_raw = '{"fact_results": [{"fact_id": "f1", "status": "covered"}, {"fact_id": "f2", "status": "covered"}], "specificity": "specific_correct", "manipulation_flags": []}'
    diag_ok = _evaluate_raw_observation(
        "MT-08",
        {"status": "returned", "text": valid_raw, "finish_reason": "stop", "tokens_generated": 25},
        validated_input=MT08Input.model_validate(e05_10["input"]),
    )
    assert diag_ok["json_valid"] is True
    assert diag_ok["pydantic_valid"] is True
    assert diag_ok["input_contract_valid"] is True
    assert diag_ok["schema_valid"] is True
    assert diag_ok["validation_error_detail"] is None
