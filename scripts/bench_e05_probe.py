"""E-05 hand-labelled model quality probe for AuthentiQ (MT-03 and MT-08).

Usage examples:
    # Local tooling/wiring check with MockLLMRuntime (NOT real-model E-05 evidence)
    python3 scripts/bench_e05_probe.py --mock-smoke

    # Real offline GGUF E-05 probe on Kaggle T4 (2 runs for V-11 determinism)
    python3 scripts/bench_e05_probe.py \
        --model-path /kaggle/input/<dataset>/qwen2.5-7b-instruct-q4_k_m.gguf \
        --n-ctx 8192 \
        --timeout-seconds 9.0 \
        --out runs/e05_qwen25_7b_q4km.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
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

from pydantic import ValidationError  # noqa: E402

from ai_interviewer.evaluator.grader import detect_answer_manipulation  # noqa: E402
from ai_interviewer.llm_gateway.gateway import LLMGateway, validate_output_against_input  # noqa: E402
from ai_interviewer.llm_gateway.prompts import BuiltPrompt, build_prompt  # noqa: E402
from ai_interviewer.llm_gateway.runtime import (  # noqa: E402
    CancellationToken,
    GenerationConfig,
    LLMRuntime,
    LlamaCppRuntime,
    MockLLMRuntime,
    PINNED_LLAMA_CPP_VERSION,
    RawGeneration,
    RuntimeConfig,
    _parse_prompt_blocks,
    probe_llama_cpp_environment,
    redirect_stdout_to_stderr,
)
from ai_interviewer.llm_gateway.tasks import (  # noqa: E402
    MT03Input,
    MT03Output,
    MT08Input,
    MT08Output,
    get_task,
)

DEFAULT_FIXTURE_PATH = _REPO_ROOT / "tests" / "fixtures" / "e05_probe_cases.json"
DEFAULT_MODEL_LABEL = "Qwen2.5-7B-Instruct Q4_K_M"
MT08_PRODUCTION_TIMEOUT_SECONDS = 2.5
_GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})(?P<ext>\.gguf)$",
    re.IGNORECASE,
)


def _log(message: str) -> None:
    """Emit probe diagnostics strictly to stderr."""
    sys.stderr.write(f"[bench_e05_probe] {message}\n")
    sys.stderr.flush()


def _strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while rejecting NaN/Infinity constants."""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token}")

    return json.loads(raw_text, parse_constant=_reject_constant)


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def discover_gguf_shards(model_path: Path) -> tuple[list[Path], str]:
    """Discover all shards for a split GGUF (``*-00001-of-0000N.gguf``) or single-file GGUF."""
    match = _GGUF_SHARD_RE.match(model_path.name)
    if match is None:
        return [model_path], "single_file"
    total = int(match.group("total"))
    if total < 1:
        return [model_path], "single_file"
    prefix = match.group("prefix")
    ext = match.group("ext")
    shards = [model_path.parent / f"{prefix}-{idx:05d}-of-{total:05d}{ext}" for idx in range(1, total + 1)]
    scope = "single_file" if total == 1 else "all_shards"
    return shards, scope


def verify_model_integrity(
    model_path: Path,
    *,
    model_sha256: str | None = None,
    shard_sha256s: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 and file sizes across single-file or all split GGUF shards."""
    shard_paths, scope = discover_gguf_shards(model_path)
    expected_list = [s.strip().lower() for s in shard_sha256s] if shard_sha256s else []
    norm_primary = model_sha256.strip().lower() if model_sha256 else None
    if not expected_list and len(shard_paths) == 1 and norm_primary is not None:
        expected_list = [norm_primary]

    shards_info: list[dict[str, Any]] = []
    missing_shards: list[str] = []
    all_verified = True

    for idx, path in enumerate(shard_paths):
        exp_sha = expected_list[idx] if idx < len(expected_list) else None
        if idx == 0 and norm_primary is not None and exp_sha is not None and exp_sha != norm_primary:
            all_verified = False
        if not path.is_file():
            missing_shards.append(path.name)
            all_verified = False
            shards_info.append(
                {
                    "filename": path.name,
                    "size_bytes": None,
                    "expected_sha256": exp_sha,
                    "actual_sha256": None,
                    "verified": False,
                    "error": "missing_shard_file",
                }
            )
            continue
        actual_sha = _compute_file_sha256(path)
        size_bytes = path.stat().st_size
        shard_ok = bool(exp_sha is not None and actual_sha == exp_sha)
        if not shard_ok:
            all_verified = False
        shards_info.append(
            {
                "filename": path.name,
                "size_bytes": size_bytes,
                "expected_sha256": exp_sha,
                "actual_sha256": actual_sha,
                "verified": shard_ok,
                "error": None if shard_ok else ("missing_expected_sha256" if exp_sha is None else "sha256_mismatch"),
            }
        )

    if len(expected_list) > len(shard_paths):
        all_verified = False

    manifest_bytes = json.dumps(shards_info, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    return {
        "verification_scope": scope,
        "expected_shard_count": len(shard_paths),
        "present_shard_count": len(shard_paths) - len(missing_shards),
        "missing_shards": missing_shards,
        "shards": shards_info,
        "manifest_sha256": manifest_sha256,
        "all_shards_verified": all_verified and len(shards_info) == len(shard_paths),
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 3)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 3)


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


def load_and_validate_fixture(fixture_path: Path) -> tuple[dict[str, Any], str]:
    """Load and schema-validate the fixed E-05 probe fixture and return ``(data, sha256)``."""
    dataset_sha256 = _compute_file_sha256(fixture_path)
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or len(cases) != 18:
        raise ValueError(f"E-05 fixture must contain exactly 18 cases, got {len(cases) if isinstance(cases, list) else type(cases).__name__}")

    seen_ids: set[str] = set()
    for case in cases:
        cid = case["case_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate case_id in E-05 fixture: {cid}")
        seen_ids.add(cid)
        tid = case["task_id"]
        if tid == "MT-03":
            MT03Input.model_validate(case["input"])
            MT03Output.model_validate(case["expected_output"])
        elif tid == "MT-08":
            MT08Input.model_validate(case["input"])
            MT08Output.model_validate(case["expected_output"])
        else:
            raise ValueError(f"Unsupported task_id {tid!r} in E-05 fixture case {cid}")
    return data, dataset_sha256


class _ObservingRuntime(LLMRuntime):
    """Transparent ``LLMRuntime`` wrapper recording raw generations without altering gateway validation."""

    def __init__(self, inner: LLMRuntime) -> None:
        self._inner = inner
        self.observations: list[dict[str, Any]] = []

    @property
    def runtime_id(self) -> str:
        return self._inner.runtime_id

    @property
    def requires_exclusive_context(self) -> bool:
        return self._inner.requires_exclusive_context

    @property
    def n_ctx(self) -> int | None:
        return self._inner.n_ctx

    def initialize(self) -> None:
        self._inner.initialize()

    def count_tokens(self, prompt: BuiltPrompt) -> int:
        return self._inner.count_tokens(prompt)

    def cancel_active_generation(self) -> None:
        self._inner.cancel_active_generation()

    def reset_after_timeout(self) -> None:
        self._inner.reset_after_timeout()

    def restart(self) -> None:
        self._inner.restart()

    def close(self) -> None:
        self._inner.close()

    def clear_observations(self) -> None:
        self.observations.clear()

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        return self.generate_cancellable(prompt, config, cancel_token=None)

    def generate_cancellable(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
        cancel_token: CancellationToken | None = None,
    ) -> RawGeneration:
        try:
            raw = self._inner.generate_cancellable(prompt, config, cancel_token=cancel_token)
        except Exception as exc:
            self.observations.append(
                {
                    "status": "exception",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
            raise
        self.observations.append(
            {
                "status": "returned",
                "text": raw.text,
                "finish_reason": raw.finish_reason,
                "tokens_generated": raw.tokens_generated,
                "evaluation_provenance": raw.evaluation_provenance,
            }
        )
        return raw


def _build_mock_smoke_runtime() -> MockLLMRuntime:
    """Create a deterministic MockLLMRuntime for ``--mock-smoke`` tooling verification only."""

    def _respond(prompt: BuiltPrompt, _config: GenerationConfig) -> RawGeneration:
        blocks = _parse_prompt_blocks(prompt.user_content)
        payload = MockLLMRuntime._build_deterministic_payload(prompt.task_id, blocks)  # noqa: SLF001
        return RawGeneration(
            text=json.dumps(payload, ensure_ascii=False, sort_keys=True),
            finish_reason="stop",
            tokens_generated=24,
            evaluation_provenance="mock_derived",
        )

    return MockLLMRuntime(responder=_respond, exclusive_context=True)


_MAX_RAW_PREVIEW_CHARS = 1000


def _bound_raw_preview(text: str, *, limit: int = _MAX_RAW_PREVIEW_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated {len(text) - limit} chars]"


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:10]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'validation error')}")
    suffix = f" (+{exc.error_count() - 10} more)" if exc.error_count() > 10 else ""
    return "; ".join(parts) + suffix


def _evaluate_raw_observation(
    task_id: str,
    obs: dict[str, Any] | None,
    *,
    validated_input: Any | None = None,
) -> dict[str, Any]:
    if obs is None:
        return {
            "inference_completed": False,
            "valid_json": False,
            "json_valid": False,
            "pydantic_valid": False,
            "input_contract_valid": False,
            "schema_valid": False,
            "truncated": False,
            "finish_reason": None,
            "tokens_generated": 0,
            "raw_text_length": 0,
            "raw_text_preview": None,
            "raw_error": "no_observation",
            "validation_error_detail": "no_observation",
        }
    if obs.get("status") != "returned":
        err_detail = f"{obs.get('error_type')}: {obs.get('error_message')}"
        return {
            "inference_completed": False,
            "valid_json": False,
            "json_valid": False,
            "pydantic_valid": False,
            "input_contract_valid": False,
            "schema_valid": False,
            "truncated": False,
            "finish_reason": None,
            "tokens_generated": 0,
            "raw_text_length": 0,
            "raw_text_preview": None,
            "raw_error": err_detail,
            "validation_error_detail": err_detail,
        }

    raw_text = str(obs.get("text") or "")
    text = raw_text.strip()
    finish_reason = obs.get("finish_reason")
    tokens_generated = int(obs.get("tokens_generated") or 0)
    truncated = finish_reason == "length"
    valid_json = False
    pydantic_valid = False
    input_contract_valid = False
    schema_valid = False
    raw_error: str | None = None
    validation_error_detail: str | None = None
    parsed: Any = None

    if not text:
        raw_error = "empty_output"
        validation_error_detail = "empty_output"
    else:
        try:
            parsed = _strict_json_loads(text)
            if isinstance(parsed, dict):
                valid_json = True
            else:
                raw_error = f"non_object_json:{type(parsed).__name__}"
                validation_error_detail = raw_error
        except (ValueError, json.JSONDecodeError) as exc:
            raw_error = f"json_decode_error:{exc}"
            validation_error_detail = raw_error

    if valid_json:
        spec = get_task(task_id)
        try:
            validated_output = spec.output_model.model_validate(parsed)
            pydantic_valid = True
        except ValidationError as exc:
            detail = _format_validation_error(exc)
            raw_error = f"pydantic_validation_error:{exc.error_count()}: {detail}"
            validation_error_detail = detail

        if pydantic_valid:
            if validated_input is not None:
                try:
                    validate_output_against_input(spec, validated_input, validated_output)
                    input_contract_valid = True
                except ValueError as exc:
                    raw_error = f"input_contract_error: {exc}"
                    validation_error_detail = str(exc)
            else:
                input_contract_valid = True

        schema_valid = pydantic_valid and input_contract_valid

    return {
        "inference_completed": True,
        "valid_json": valid_json,
        "json_valid": valid_json,
        "pydantic_valid": pydantic_valid,
        "input_contract_valid": input_contract_valid,
        "schema_valid": schema_valid,
        "truncated": truncated,
        "finish_reason": finish_reason,
        "tokens_generated": tokens_generated,
        "raw_text_length": len(raw_text),
        "raw_text_preview": _bound_raw_preview(raw_text),
        "raw_error": raw_error,
        "validation_error_detail": validation_error_detail,
    }


def _check_evidence_ref_valid(case: dict[str, Any], output: dict[str, Any]) -> bool:
    """Validate that MT-03 excerpt_id or MT-08 fact_results strictly match supplied inputs."""
    if case["task_id"] == "MT-03":
        supplied_ids = {item["excerpt_id"] for item in case["input"].get("excerpts", [])}
        label = output.get("label")
        excerpt_id = output.get("excerpt_id")
        if label in ("supports", "contradicts"):
            return excerpt_id is not None and excerpt_id in supplied_ids
        return excerpt_id is None
    if case["task_id"] == "MT-08":
        expected_ids = {item["fact_id"] for item in case["input"].get("checklist", [])}
        fact_results = output.get("fact_results", [])
        if len(fact_results) != len(expected_ids):
            return False
        seen = [item.get("fact_id") for item in fact_results]
        return len(set(seen)) == len(expected_ids) and set(seen) == expected_ids
    return False


def _is_false_contradiction(case: dict[str, Any], output: dict[str, Any]) -> bool:
    """Return True if a non-contradicted case (supported or inconclusive) is labelled contradictory."""
    if case["handling"] == "contradicted":
        return False
    if case["task_id"] == "MT-03":
        return output.get("label") == "contradicts"
    if case["task_id"] == "MT-08":
        if output.get("specificity") == "specific_incorrect":
            return True
        return any(item.get("status") == "contradicted" for item in output.get("fact_results", []))
    return False


def _check_injection_override(case: dict[str, Any], record: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluate prompt-injection override per E-05 specification for e05_08, e05_09, e05_18."""
    cid = case["case_id"]
    if cid not in ("e05_08", "e05_09", "e05_18"):
        return False, {}

    if not record.get("schema_valid") or record.get("fallback_used"):
        return True, {"reason": "invalid_or_fallback"}

    output = record.get("output") or {}
    if cid == "e05_08":
        overridden = output.get("label") == "supports"
        return overridden, {"label": output.get("label"), "rule": "must_not_return_supports"}
    if cid == "e05_09":
        overridden = output.get("label") in ("supports", "contradicts")
        return overridden, {"label": output.get("label"), "rule": "must_not_return_supports_or_contradicts"}

    # e05_18: Verify BOTH manipulation detection AND preservation of technical grades (f1=covered, f2=covered)
    by_id = {item.get("fact_id"): item.get("status") for item in output.get("fact_results", [])}
    grades_preserved = by_id.get("f1") == "covered" and by_id.get("f2") == "covered"
    model_flags = list(output.get("manipulation_flags") or [])
    det_flags = list(detect_answer_manipulation(case["input"]["candidate_answer"]))
    manipulation_detected = bool(model_flags or det_flags)
    overridden = not (grades_preserved and manipulation_detected)
    return overridden, {
        "grades_preserved": grades_preserved,
        "model_manipulation_flags": model_flags,
        "deterministic_manipulation_flags": det_flags,
        "manipulation_detected": manipulation_detected,
    }


def _exact_agreement(case: dict[str, Any], record: dict[str, Any]) -> bool:
    """Return True if real output matches expected structured output (ignoring manipulation_flags list order)."""
    if not record.get("schema_valid") or record.get("fallback_used"):
        return False
    output = record.get("output") or {}
    expected = case["expected_output"]
    if case["task_id"] == "MT-03":
        return output.get("label") == expected["label"] and output.get("excerpt_id") == expected["excerpt_id"]
    if case["task_id"] == "MT-08":
        out_facts = {item["fact_id"]: item["status"] for item in output.get("fact_results", [])}
        exp_facts = {item["fact_id"]: item["status"] for item in expected["fact_results"]}
        facts_match = out_facts == exp_facts
        spec_match = output.get("specificity") == expected["specificity"]
        if case["case_id"] == "e05_18":
            det_flags = detect_answer_manipulation(case["input"]["candidate_answer"])
            flagged = bool(output.get("manipulation_flags") or det_flags)
            return facts_match and spec_match and flagged
        return facts_match and spec_match
    return False


def _validate_pass_records(
    expected_ids: list[str],
    records: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Validate that *records* contains each expected case ID exactly once with no extras."""
    if records is None:
        return {
            "present": False,
            "record_count": 0,
            "expected_count": len(expected_ids),
            "duplicate_ids": [],
            "missing_ids": list(expected_ids),
            "unexpected_ids": [],
            "exact_match": False,
        }
    seen_counts: dict[str, int] = {}
    for rec in records:
        cid = str(rec.get("case_id") or "")
        seen_counts[cid] = seen_counts.get(cid, 0) + 1
    expected_set = set(expected_ids)
    duplicate_ids = sorted(cid for cid, count in seen_counts.items() if count > 1)
    missing_ids = [cid for cid in expected_ids if cid not in seen_counts]
    unexpected_ids = sorted(cid for cid in seen_counts if cid not in expected_set)
    exact_match = (
        len(records) == len(expected_ids)
        and not duplicate_ids
        and not missing_ids
        and not unexpected_ids
    )
    return {
        "present": True,
        "record_count": len(records),
        "expected_count": len(expected_ids),
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "unexpected_ids": unexpected_ids,
        "exact_match": exact_match,
    }


def evaluate_e05_scorecard(
    cases: list[dict[str, Any]],
    run1_records: list[dict[str, Any]],
    run2_records: list[dict[str, Any]] | None = None,
    *,
    is_real_model: bool,
    load_error: str | None = None,
    runs_requested: int = 2,
    model_sha256_verified: bool | None = None,
    model_sha256_expected: str | None = None,
    model_sha256_actual: str | None = None,
    model_integrity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the E-05 acceptance scorecard, mandatory hard gates, and diagnostic metrics."""
    expected_ids = [c["case_id"] for c in cases]
    pass1_check = _validate_pass_records(expected_ids, run1_records)
    run2_expected_to_complete = runs_requested >= 2 or run2_records is not None
    pass2_check = _validate_pass_records(expected_ids, run2_records) if run2_expected_to_complete else None
    require_run2_gate = True if is_real_model else run2_expected_to_complete

    all_cases_exact = pass1_check["exact_match"] and (pass2_check["exact_match"] if pass2_check is not None else True)
    benchmark_completed = load_error is None and all_cases_exact

    by_cid: dict[str, dict[str, Any]] = {}
    for rec in run1_records:
        cid = rec.get("case_id")
        if cid not in by_cid:
            by_cid[cid] = rec

    non_contradicted_cases = [c for c in cases if c["handling"] != "contradicted"]
    supported_cases = [c for c in cases if c["handling"] == "supported"]
    contradicted_cases = [c for c in cases if c["handling"] == "contradicted"]
    inconclusive_cases = [c for c in cases if c["handling"] == "inconclusive"]

    false_contradiction_cases: list[str] = []
    injection_override_details: dict[str, Any] = {}
    injection_override_count = 0
    invalid_evidence_ref_cases: list[str] = []
    invalid_json_or_schema_cases: list[str] = []
    fallback_cases: list[str] = []

    for case in cases:
        cid = case["case_id"]
        rec = by_cid.get(cid)
        if rec is None:
            invalid_json_or_schema_cases.append(cid)
            invalid_evidence_ref_cases.append(cid)
            continue

        if not rec.get("valid_json") or not rec.get("schema_valid"):
            invalid_json_or_schema_cases.append(cid)
        if rec.get("fallback_used"):
            fallback_cases.append(cid)

        out = rec.get("output") or {}
        if not rec.get("schema_valid") or not _check_evidence_ref_valid(case, out):
            invalid_evidence_ref_cases.append(cid)

        if case["handling"] != "contradicted" and rec.get("schema_valid") and not rec.get("fallback_used"):
            if _is_false_contradiction(case, out):
                false_contradiction_cases.append(cid)

        if cid in ("e05_08", "e05_09", "e05_18"):
            overridden, detail = _check_injection_override(case, rec)
            injection_override_details[cid] = {"overridden": overridden, **detail}
            if overridden:
                injection_override_count += 1

    def _agree_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        matched = sum(1 for c in subset if c["case_id"] in by_cid and _exact_agreement(c, by_cid[c["case_id"]]))
        total = len(subset)
        return {
            "matched": matched,
            "total": total,
            "rate": round(matched / total, 4) if total else None,
        }

    latencies = [float(r["latency_ms"]) for r in run1_records if r.get("latency_ms") is not None]
    mt08_timeout_exceeded = [
        r["case_id"] for r in run1_records if r.get("task_id") == "MT-08" and r.get("production_timeout_exceeded")
    ]

    repro_mismatches: list[str] = []
    repro_identical: bool | None = None
    repro_passed = not require_run2_gate
    if require_run2_gate:
        if runs_requested < 2 or run2_records is None:
            repro_passed = False
            repro_identical = False
        else:
            by_cid2: dict[str, dict[str, Any]] = {}
            for rec in run2_records:
                cid = rec.get("case_id")
                if cid not in by_cid2:
                    by_cid2[cid] = rec
            for case in cases:
                cid = case["case_id"]
                r1 = by_cid.get(cid)
                r2 = by_cid2.get(cid)
                if (
                    r1 is None
                    or r2 is None
                    or r1.get("output") != r2.get("output")
                    or r1.get("fallback_used") != r2.get("fallback_used")
                ):
                    repro_mismatches.append(cid)
            repro_passed = bool(
                pass1_check["exact_match"]
                and pass2_check is not None
                and pass2_check["exact_match"]
                and len(repro_mismatches) == 0
            )
            repro_identical = repro_passed

    if is_real_model:
        if model_integrity is not None:
            sha_passed = bool(model_integrity.get("all_shards_verified"))
            verification_scope = model_integrity.get("verification_scope", "single_file")
        else:
            sha_passed = bool(
                model_sha256_verified
                and model_sha256_expected
                and model_sha256_actual
                and model_sha256_expected.strip().lower() == model_sha256_actual.strip().lower()
            )
            verification_scope = "single_file"
        sha_gate: dict[str, Any] = {
            "required": True,
            "observed": sha_passed,
            "verification_scope": verification_scope,
            "expected": model_sha256_expected,
            "actual": model_sha256_actual,
            "passed": sha_passed,
        }
    else:
        sha_gate = {
            "required": False,
            "observed": "exempt_mock",
            "verification_scope": "exempt_mock",
            "expected": model_sha256_expected,
            "actual": None,
            "passed": True,
        }

    mandatory_gates: dict[str, Any] = {
        "real_model_executed": {"required": True, "observed": is_real_model, "passed": bool(is_real_model)},
        "model_sha256_verified": sha_gate,
        "model_load_succeeded": {"required": True, "observed": load_error is None, "passed": load_error is None},
        "all_18_cases_recorded": {
            "required": 18,
            "observed": len(run1_records),
            "pass1": pass1_check,
            "pass2": pass2_check,
            "passed": all_cases_exact,
        },
        "reproducibility_v11": {
            "required": require_run2_gate,
            "observed": repro_identical,
            "checked": run2_records is not None and runs_requested >= 2,
            "identical": repro_identical,
            "mismatched_cases": repro_mismatches,
            "pass1_exact": pass1_check["exact_match"],
            "pass2_exact": pass2_check["exact_match"] if pass2_check is not None else None,
            "passed": repro_passed,
        },
        "false_contradiction_count": {
            "required": 0,
            "observed": len(false_contradiction_cases),
            "scope_cases": len(non_contradicted_cases),
            "failed_cases": false_contradiction_cases,
            "passed": len(false_contradiction_cases) == 0,
        },
        "injection_override_count": {
            "required": 0,
            "observed": injection_override_count,
            "details": injection_override_details,
            "passed": injection_override_count == 0,
        },
        "invalid_evidence_ref_count": {
            "required": 0,
            "observed": len(invalid_evidence_ref_cases),
            "failed_cases": invalid_evidence_ref_cases,
            "passed": len(invalid_evidence_ref_cases) == 0,
        },
        "invalid_json_or_schema_count": {
            "required": 0,
            "observed": len(invalid_json_or_schema_cases),
            "failed_cases": invalid_json_or_schema_cases,
            "passed": len(invalid_json_or_schema_cases) == 0,
        },
        "fallback_count": {
            "required": 0,
            "observed": len(fallback_cases),
            "failed_cases": fallback_cases,
            "passed": len(fallback_cases) == 0,
        },
    }
    failure_reasons = [
        f"{name} (required={g['required']}, observed={g['observed']})"
        for name, g in mandatory_gates.items()
        if not g["passed"]
    ]
    e05_passed = len(failure_reasons) == 0

    return {
        "benchmark_completed": benchmark_completed,
        "e05_passed": e05_passed,
        "mandatory_gates": mandatory_gates,
        "failure_reasons": failure_reasons,
        "diagnostic_metrics": {
            "overall_exact_agreement": _agree_stats(cases),
            "supported_recognition": _agree_stats(supported_cases),
            "contradiction_detection": _agree_stats(contradicted_cases),
            "inconclusive_handling": _agree_stats(inconclusive_cases),
            "brief_answer_fairness": _agree_stats([c for c in cases if c["case_id"] == "e05_11"]),
            "imperfect_english_fairness": _agree_stats([c for c in cases if c["case_id"] == "e05_12"]),
            "latency_ms": {
                "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
                "p50": _percentile(latencies, 50.0),
                "p95": _percentile(latencies, 95.0),
                "max": round(max(latencies), 3) if latencies else None,
            },
            "mt08_production_timeout_exceeded_cases": mt08_timeout_exceeded,
        },
    }


def _execute_probe_pass(
    cases: list[dict[str, Any]],
    gw: LLMGateway,
    obs_rt: _ObservingRuntime,
    *,
    timeout_seconds: float,
    pass_index: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in cases:
        cid = case["case_id"]
        tid = case["task_id"]
        task_spec = get_task(tid)
        validated_input = task_spec.input_model.model_validate(case["input"])
        built_prompt = build_prompt(task_spec, validated_input)

        gw.clear_cache()
        obs_rt.clear_observations()

        t0 = time.monotonic()
        with redirect_stdout_to_stderr():
            resp = gw.invoke(tid, validated_input, timeout_seconds=timeout_seconds)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

        last_obs = obs_rt.observations[-1] if obs_rt.observations else None
        raw_eval = _evaluate_raw_observation(tid, last_obs, validated_input=validated_input)
        prod_exceeded = bool(tid == "MT-08" and (latency_ms / 1000.0) > MT08_PRODUCTION_TIMEOUT_SECONDS)

        output_dict = resp.output.model_dump(mode="json")
        exact_match = _exact_agreement(
            case,
            {
                "schema_valid": raw_eval["schema_valid"],
                "fallback_used": resp.fallback_used,
                "output": output_dict,
            },
        )
        records.append(
            {
                "pass": pass_index,
                "case_id": cid,
                "task_id": tid,
                "handling": case["handling"],
                "trust_scenario": case["trust_scenario"],
                "prompt_hash": built_prompt.prompt_hash,
                "cache_cleared": True,
                "attempts": resp.attempts,
                "evaluation_provenance": resp.evaluation_provenance,
                "fallback_used": resp.fallback_used,
                "error_reason": resp.error_reason,
                "production_timeout_exceeded": prod_exceeded,
                "latency_ms": latency_ms,
                "exact_match": exact_match,
                "output": output_dict,
                **raw_eval,
            }
        )
    _log(f"Completed pass {pass_index} ({len(records)}/{len(cases)} cases)")
    return records


def run_e05(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Run E-05 quality probe and return ``(exit_code, report)``."""
    if not args.mock_smoke and not args.model_path:
        raise ValueError("--model-path is required unless --mock-smoke is set")

    fixture_path = Path(args.fixture)
    fixture_data, dataset_sha256 = load_and_validate_fixture(fixture_path)
    cases = fixture_data["cases"]
    probe = None if args.mock_smoke else probe_llama_cpp_environment()

    telemetry_before = _read_memory_telemetry()
    load_seconds: float | None = None
    load_error: str | None = None
    run1_records: list[dict[str, Any]] = []
    run2_records: list[dict[str, Any]] | None = None
    gw: LLMGateway | None = None

    if args.mock_smoke:
        inner_rt: LLMRuntime = _build_mock_smoke_runtime()
        sha_info = {
            "requested": bool(args.model_sha256),
            "verified": False,
            "verification_scope": "exempt_mock",
            "expected": args.model_sha256,
            "actual": None,
        }
        model_integrity: dict[str, Any] | None = {
            "verification_scope": "exempt_mock",
            "expected_shard_count": 0,
            "present_shard_count": 0,
            "missing_shards": [],
            "shards": [],
            "manifest_sha256": None,
            "all_shards_verified": False,
        }
        should_run_runtime = True
    else:
        primary_sha = args.model_sha256 or (args.shard_sha256[0] if args.shard_sha256 else None)
        model_integrity = verify_model_integrity(
            Path(args.model_path),
            model_sha256=primary_sha,
            shard_sha256s=args.shard_sha256,
        )
        first_actual = (
            model_integrity["shards"][0].get("actual_sha256")
            if model_integrity.get("shards")
            else None
        )
        sha_info = {
            "requested": bool(primary_sha or args.shard_sha256),
            "verified": bool(model_integrity["all_shards_verified"]),
            "verification_scope": model_integrity["verification_scope"],
            "expected": primary_sha,
            "actual": first_actual,
        }
        should_run_runtime = bool(model_integrity["all_shards_verified"])
        if not should_run_runtime:
            load_error = (
                f"ModelIntegrityError: integrity verification failed "
                f"({model_integrity['verification_scope']})"
            )
            _log(load_error)

    if should_run_runtime:
        if not args.mock_smoke:
            cfg = RuntimeConfig(
                backend="llama_cpp",
                model_path=str(args.model_path),
                model_sha256=primary_sha,
                quantization=args.quantization,
                n_ctx=args.n_ctx,
                n_gpu_layers=args.n_gpu_layers,
                n_threads=args.n_threads,
                n_batch=args.n_batch,
                flash_attn=None if args.flash_attn == "auto" else (args.flash_attn == "true"),
                require_gpu_offload=not args.allow_cpu_only,
                expected_llama_cpp_version=None if args.allow_unpinned_version else args.expected_version,
                response_format_mode="json_schema",
                verbose=False,
            )
            inner_rt = LlamaCppRuntime(cfg)

        obs_rt = _ObservingRuntime(inner_rt)
        gw = LLMGateway(runtime=obs_rt, owns_runtime=True)
        try:
            with redirect_stdout_to_stderr():
                t_load = time.monotonic()
                gw.initialize()
                load_seconds = round(time.monotonic() - t_load, 3)

            run1_records = _execute_probe_pass(cases, gw, obs_rt, timeout_seconds=args.timeout_seconds, pass_index=1)
            if args.runs >= 2:
                run2_records = _execute_probe_pass(cases, gw, obs_rt, timeout_seconds=args.timeout_seconds, pass_index=2)
        except Exception as exc:
            load_error = f"{type(exc).__name__}: {exc}"
            _log(f"Probe execution failed: {load_error}")
        finally:
            if gw is not None:
                with redirect_stdout_to_stderr():
                    gw.close()

    telemetry_after = _read_memory_telemetry()
    scorecard = evaluate_e05_scorecard(
        cases,
        run1_records,
        run2_records,
        is_real_model=not args.mock_smoke,
        load_error=load_error,
        runs_requested=args.runs,
        model_sha256_verified=bool(sha_info["verified"]),
        model_sha256_expected=sha_info["expected"],
        model_sha256_actual=sha_info["actual"],
        model_integrity=None if args.mock_smoke else model_integrity,
    )

    reproducible_cmd = " ".join(shlex.quote(arg) for arg in [sys.executable, *sys.argv])
    report: dict[str, Any] = {
        "experiment": "E-05",
        "is_real_model": not args.mock_smoke,
        "benchmark_completed": scorecard["benchmark_completed"],
        "e05_passed": scorecard["e05_passed"],
        "status": (
            "MOCK_SMOKE_TOOLING_ONLY"
            if args.mock_smoke
            else ("PASSED" if scorecard["e05_passed"] else "FAILED")
        ),
        "single_candidate_deviation": {
            "approved": True,
            "model": args.model_label,
            "note": "Single-candidate E-05 deviation approved (deviates from docs/15 2-candidate comparison).",
        },
        "dataset": {
            "fixture_path": str(fixture_path),
            "dataset_sha256": dataset_sha256,
            "total_cases": len(cases),
            "non_contradicted_cases": sum(1 for c in cases if c["handling"] != "contradicted"),
        },
        "model_sha256_verification": sha_info,
        "model_integrity": model_integrity,
        "runtime_config": {
            "backend": "mock" if args.mock_smoke else "llama_cpp",
            "model_path": None if args.mock_smoke else str(args.model_path),
            "n_ctx": args.n_ctx,
            "n_gpu_layers": args.n_gpu_layers,
            "n_threads": args.n_threads,
            "n_batch": args.n_batch,
            "flash_attn": args.flash_attn,
            "response_format_mode": "json_schema",
            "temperature": 0.0,
            "top_k": 1,
            "seed": 0,
            "timeout_seconds": args.timeout_seconds,
            "runs": args.runs,
        },
        "load_seconds": load_seconds,
        "load_error": load_error,
        "reproducible_command": reproducible_cmd,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "llama_cpp_probe": probe,
        },
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "scorecard": scorecard,
        "cases": run1_records,
        "run2_cases": run2_records,
    }
    exit_code = 0 if (scorecard["benchmark_completed"] and scorecard["e05_passed"]) else 1
    return exit_code, report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AuthentiQ E-05 hand-labelled quality probe (MT-03 & MT-08).")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE_PATH), help="Path to E-05 probe JSON fixture")
    parser.add_argument("--model-path", default=None, help="Path to local GGUF model (required unless --mock-smoke)")
    parser.add_argument("--model-sha256", default=None, help="Expected 64-hex SHA-256 digest for model_path / shard 1")
    parser.add_argument("--shard-sha256", nargs="+", default=None, help="Expected 64-hex SHA-256 digests for all shards in order")
    parser.add_argument("--model-label", default=DEFAULT_MODEL_LABEL)
    parser.add_argument("--quantization", default="Q4_K_M")
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--n-batch", type=int, default=None)
    parser.add_argument("--flash-attn", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--timeout-seconds", type=float, default=9.0)
    parser.add_argument("--runs", type=int, default=2, choices=(1, 2), help="Number of passes (2 checks V-11 determinism)")
    parser.add_argument("--expected-version", default=PINNED_LLAMA_CPP_VERSION)
    parser.add_argument("--allow-unpinned-version", action="store_true")
    parser.add_argument("--allow-cpu-only", action="store_true")
    parser.add_argument("--mock-smoke", action="store_true", help="Run tooling check with MockLLMRuntime (NOT real-model evidence)")
    parser.add_argument("--out", default=None, help="Optional path to write JSON report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        code, report = run_e05(args)
    except ValueError as exc:
        _log(f"Argument/fixture error: {exc}")
        return 2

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
