"""Unit tests for E-04 structured-output benchmark reporting logic."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from bench_structured_output import evaluate_e04_report  # noqa: E402


def _perfect_summary(total: int = 200) -> dict[str, Any]:
    return {
        "total_cases": total,
        "inference_success_count": total,
        "valid_json_count": total,
        "schema_valid_count": total,
        "fallback_count": 0,
        "schema_crash_aborted_count": 0,
        "truncated_count": 0,
    }


def _mode_payload(summary: dict[str, Any], *, load_error: str | None = None) -> dict[str, Any]:
    return {
        "load_error": load_error,
        "summary": summary,
    }


def test_e04_passes_when_all_200_json_schema_outputs_succeed() -> None:
    # Even if baseline json_object has failures, e04_passed depends only on json_schema.
    bad_json_obj = _perfect_summary(200)
    bad_json_obj["valid_json_count"] = 180
    bad_json_obj["schema_valid_count"] = 175
    bad_json_obj["fallback_count"] = 25

    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema", "json_object"],
        expected_cases_per_mode=200,
        mode_results={
            "json_schema": _mode_payload(_perfect_summary(200)),
            "json_object": _mode_payload(bad_json_obj),
        },
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is True
    assert res["pass_criteria"]["failure_reasons"] == []


def test_e04_fails_on_one_invalid_json_output() -> None:
    summary = _perfect_summary(200)
    summary["valid_json_count"] = 199
    summary["schema_valid_count"] = 199
    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema"],
        expected_cases_per_mode=200,
        mode_results={"json_schema": _mode_payload(summary)},
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["valid_json_count"]["passed"] is False


def test_e04_fails_on_one_fallback() -> None:
    summary = _perfect_summary(200)
    summary["fallback_count"] = 1
    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema"],
        expected_cases_per_mode=200,
        mode_results={"json_schema": _mode_payload(summary)},
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["fallback_count"]["passed"] is False


def test_e04_fails_on_one_aborted_case() -> None:
    summary = _perfect_summary(200)
    summary["schema_crash_aborted_count"] = 1
    summary["inference_success_count"] = 199
    summary["valid_json_count"] = 199
    summary["schema_valid_count"] = 199
    summary["fallback_count"] = 1
    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema"],
        expected_cases_per_mode=200,
        mode_results={"json_schema": _mode_payload(summary)},
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["schema_crash_aborted_count"]["passed"] is False


def test_e04_fails_on_one_truncated_output() -> None:
    summary = _perfect_summary(200)
    summary["truncated_count"] = 1
    summary["fallback_count"] = 1
    summary["schema_valid_count"] = 199
    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema"],
        expected_cases_per_mode=200,
        mode_results={"json_schema": _mode_payload(summary)},
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["truncated_count"]["passed"] is False


def test_e04_fails_when_all_records_present_but_inference_unsuccessful() -> None:
    summary = _perfect_summary(200)
    summary["inference_success_count"] = 199
    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema"],
        expected_cases_per_mode=200,
        mode_results={"json_schema": _mode_payload(summary)},
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["inference_success_count"]["passed"] is False


def test_e04_fails_on_load_error_and_incomplete_execution() -> None:
    res = evaluate_e04_report(
        is_real_model=True,
        requested_modes=["json_schema", "json_object"],
        expected_cases_per_mode=200,
        mode_results={
            "json_schema": _mode_payload(_perfect_summary(0), load_error="RuntimeUnavailableError: missing"),
            "json_object": _mode_payload(_perfect_summary(200)),
        },
    )
    assert res["benchmark_completed"] is False
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["json_schema_load_succeeded"]["passed"] is False


def test_e04_never_passes_for_mock_run() -> None:
    res = evaluate_e04_report(
        is_real_model=False,
        requested_modes=["json_schema", "json_object"],
        expected_cases_per_mode=200,
        mode_results={
            "json_schema": _mode_payload(_perfect_summary(200)),
            "json_object": _mode_payload(_perfect_summary(200)),
        },
    )
    assert res["benchmark_completed"] is True
    assert res["e04_passed"] is False
    assert res["pass_criteria"]["checks"]["real_model_executed"]["passed"] is False
