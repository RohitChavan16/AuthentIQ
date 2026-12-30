"""End-to-end Kaggle Tesla T4 validation orchestrator for AuthentIQ.

Runs preflight checks, installs pinned dependencies, ensures CUDA-enabled
``llama-cpp-python==0.3.38`` (``sm_75``), locates and verifies a local GGUF
model, runs real-model smoke/E-01 checks, executes E-04 and E-05 benchmarks,
runs the full ``pytest`` suite, and writes consolidated ``final_validation.json``
and ``final_validation.md`` reports under ``/kaggle/working/authentiq_results``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ai_interviewer.llm_gateway.runtime import PINNED_LLAMA_CPP_VERSION  # noqa: E402

DEFAULT_RESULTS_DIR = Path("/kaggle/working/authentiq_results")
DEFAULT_KAGGLE_INPUT_DIR = Path("/kaggle/input")
DEFAULT_E05_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "e05_probe_cases.json"
DEFAULT_MODEL_LABEL = "Qwen2.5-7B-Instruct Q4_K_M"
DEFAULT_QUANTIZATION = "Q4_K_M"
DEFAULT_N_CTX = 8192
DEFAULT_N_GPU_LAYERS = -1
DEFAULT_TIMEOUT_SECONDS = 9.0
DEFAULT_CUDA_ARCHITECTURES = "75"

_GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})(?P<ext>\.gguf)$",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(message: str) -> None:
    sys.stderr.write(f"[kaggle_runner] {message}\n")
    sys.stderr.flush()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def discover_gguf_shards(model_path: Path) -> tuple[list[Path], str]:
    """Return all shard paths for a split GGUF or a single-element list for single-file GGUF."""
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


def discover_gguf_models(search_root: Path) -> list[Path]:
    """Find logical GGUF entrypoints under *search_root*, collapsing split shards to shard 1."""
    if not search_root.exists():
        return []
    raw_files = sorted(p for p in search_root.rglob("*.gguf") if p.is_file())
    if not raw_files:
        return []

    seen_groups: set[Path] = set()
    entrypoints: list[Path] = []
    for path in raw_files:
        match = _GGUF_SHARD_RE.match(path.name)
        if match is not None:
            total = int(match.group("total"))
            prefix = match.group("prefix")
            ext = match.group("ext")
            shard1 = path.parent / f"{prefix}-00001-of-{total:05d}{ext}"
            canonical = shard1 if shard1.is_file() else path
        else:
            canonical = path
        resolved = canonical.resolve()
        if resolved not in seen_groups:
            seen_groups.add(resolved)
            entrypoints.append(canonical)
    return sorted(entrypoints, key=lambda p: str(p))


def resolve_model_path(
    explicit_path: str | None,
    *,
    env_model_path: str | None = None,
    kaggle_input_dir: Path = DEFAULT_KAGGLE_INPUT_DIR,
) -> Path:
    """Resolve a local GGUF path from CLI, env var, or Kaggle input without downloading."""
    candidate = (explicit_path or "").strip() or (env_model_path or "").strip()
    if candidate:
        if re.match(r"^(?:https?|hf|s3|gs|ftp)://", candidate, re.IGNORECASE):
            raise ValueError(
                f"Remote model URIs are forbidden ({candidate!r}). Supply a local .gguf path."
            )
        path = Path(candidate)
        if not path.is_file():
            raise FileNotFoundError(f"Configured GGUF model file does not exist: {path}")
        return path

    discovered = discover_gguf_models(kaggle_input_dir)
    if not discovered:
        raise FileNotFoundError(
            f"No .gguf model files found under {kaggle_input_dir}. "
            "Attach a Kaggle dataset containing the GGUF model or pass --model-path."
        )
    if len(discovered) > 1:
        options = "\n  - ".join(str(p) for p in discovered)
        raise ValueError(
            f"Multiple GGUF models found under {kaggle_input_dir}; pass --model-path explicitly:\n  - {options}"
        )
    return discovered[0]


def verify_model_files(
    model_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_shard_sha256s: list[str] | None = None,
) -> dict[str, Any]:
    """Verify existence, byte sizes, and SHA-256 digests for single or split GGUF files."""
    shards, scope = discover_gguf_shards(model_path)
    exp_list = [s.strip().lower() for s in expected_shard_sha256s] if expected_shard_sha256s else []
    norm_primary = expected_sha256.strip().lower() if expected_sha256 else None
    if not exp_list and len(shards) == 1 and norm_primary is not None:
        exp_list = [norm_primary]

    expected_provided = bool(exp_list)
    shard_records: list[dict[str, Any]] = []
    missing_shards: list[str] = []
    all_present = True
    all_sha_matched = True
    total_bytes = 0

    for idx, shard_path in enumerate(shards):
        exp_sha = exp_list[idx] if idx < len(exp_list) else None
        if not shard_path.is_file():
            all_present = False
            all_sha_matched = False
            missing_shards.append(shard_path.name)
            shard_records.append(
                {
                    "filename": shard_path.name,
                    "path": str(shard_path),
                    "exists": False,
                    "size_bytes": None,
                    "expected_sha256": exp_sha,
                    "actual_sha256": None,
                    "sha256_matched": False,
                }
            )
            continue

        size_bytes = shard_path.stat().st_size
        total_bytes += size_bytes
        actual_sha = _sha256_file(shard_path)
        sha_ok = (actual_sha == exp_sha) if exp_sha is not None else None
        if exp_sha is not None and not sha_ok:
            all_sha_matched = False
        if idx == 0 and norm_primary is not None and actual_sha != norm_primary:
            all_sha_matched = False

        shard_records.append(
            {
                "filename": shard_path.name,
                "path": str(shard_path),
                "exists": True,
                "size_bytes": size_bytes,
                "expected_sha256": exp_sha,
                "actual_sha256": actual_sha,
                "sha256_matched": sha_ok,
            }
        )

    if len(exp_list) > len(shards):
        all_sha_matched = False

    return {
        "model_path": str(model_path),
        "verification_scope": scope,
        "expected_shard_count": len(shards),
        "present_shard_count": len(shards) - len(missing_shards),
        "missing_shards": missing_shards,
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / (1024**3), 3),
        "expected_sha256_provided": expected_provided,
        "all_shards_present": all_present,
        "sha256_verified": bool(expected_provided and all_present and all_sha_matched),
        "primary_sha256": shard_records[0]["actual_sha256"] if shard_records else None,
        "shards": shard_records,
    }


def build_runtime_env(
    *,
    model_path: Path,
    n_ctx: int,
    n_gpu_layers: int,
    n_threads: int | None = None,
    n_batch: int | None = None,
    flash_attn: str = "auto",
) -> dict[str, str]:
    """Build the exact AUTHENTIQ_* and offline environment variables supported by the codebase."""
    env = {
        "AUTHENTIQ_RUNTIME_BACKEND": "llama_cpp",
        "AUTHENTIQ_MODEL_PATH": str(model_path),
        "AUTHENTIQ_N_CTX": str(n_ctx),
        "AUTHENTIQ_N_GPU_LAYERS": str(n_gpu_layers),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "LLAMA_CPP_OFFLINE": "1",
    }
    if n_threads is not None:
        env["AUTHENTIQ_N_THREADS"] = str(n_threads)
    if n_batch is not None:
        env["AUTHENTIQ_N_BATCH"] = str(n_batch)
    if flash_attn in ("true", "false"):
        env["AUTHENTIQ_FLASH_ATTN"] = flash_attn
    return env


def collect_preflight_info(repo_root: Path, results_dir: Path) -> dict[str, Any]:
    """Collect Python, GPU, VRAM, RAM, disk, Git commit, and environment diagnostics."""
    info: dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cwd": str(Path.cwd()),
        "repo_root": str(repo_root),
        "results_dir": str(results_dir),
    }

    # Disk usage
    disk_targets: dict[str, Any] = {}
    for label, path in (("repo_root", repo_root), ("results_parent", results_dir.parent)):
        target = path if path.exists() else repo_root
        try:
            usage = shutil.disk_usage(target)
            disk_targets[label] = {
                "path": str(target),
                "total_gb": round(usage.total / (1024**3), 2),
                "used_gb": round(usage.used / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 2),
            }
        except OSError as exc:
            disk_targets[label] = {"path": str(target), "error": str(exc)}
    info["disk"] = disk_targets

    # Host RAM (/proc/meminfo on Linux/Kaggle)
    if os.path.exists("/proc/meminfo"):
        try:
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        tokens = parts[1].strip().split()
                        if tokens and tokens[0].isdigit():
                            meminfo[parts[0].strip()] = int(tokens[0])
            info["host_ram_mb"] = {
                "total": round(meminfo["MemTotal"] / 1024.0, 2) if "MemTotal" in meminfo else None,
                "available": round(meminfo["MemAvailable"] / 1024.0, 2) if "MemAvailable" in meminfo else None,
            }
        except OSError:
            pass

    # GPU / VRAM via nvidia-smi
    nvidia_smi = shutil.which("nvidia-smi")
    gpus: list[dict[str, Any]] = []
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for row in proc.stdout.strip().splitlines():
                    cols = [c.strip() for c in row.split(",")]
                    if len(cols) >= 5:
                        gpus.append(
                            {
                                "name": cols[0],
                                "vram_total_mb": int(cols[1]) if cols[1].isdigit() else cols[1],
                                "vram_used_mb": int(cols[2]) if cols[2].isdigit() else cols[2],
                                "vram_free_mb": int(cols[3]) if cols[3].isdigit() else cols[3],
                                "driver_version": cols[4],
                            }
                        )
        except (OSError, subprocess.SubprocessError):
            pass
    info["gpus"] = gpus

    # Git state
    git_info: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    git_bin = shutil.which("git")
    if git_bin is not None:
        try:
            rev = subprocess.run(
                [git_bin, "rev-parse", "HEAD"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            branch = subprocess.run(
                [git_bin, "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            status = subprocess.run(
                [git_bin, "status", "--porcelain"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if rev.returncode == 0:
                git_info["commit"] = rev.stdout.strip()
            if branch.returncode == 0:
                git_info["branch"] = branch.stdout.strip()
            if status.returncode == 0:
                git_info["dirty"] = bool(status.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    info["git"] = git_info

    # Kaggle / relevant environment markers (never record secrets)
    info["environment_markers"] = {
        key: os.environ.get(key)
        for key in (
            "KAGGLE_KERNEL_RUN_TYPE",
            "KAGGLE_URL_BASE",
            "CUDA_VISIBLE_DEVICES",
            "AUTHENTIQ_RUNTIME_BACKEND",
            "AUTHENTIQ_MODEL_PATH",
        )
        if os.environ.get(key) is not None
    }
    return info


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    exit_code: int
    duration_seconds: float
    stdout_log: str
    stderr_log: str
    stdout_text: str
    stderr_text: str


def _run_logged_command(
    command: list[str],
    *,
    stage_id: str,
    logs_dir: Path,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout_seconds: float | None = None,
) -> CommandResult:
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = logs_dir / f"{stage_id}.stdout.log"
    stderr_path = logs_dir / f"{stage_id}.stderr.log"

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    _log(f"[{stage_id}] Running: {' '.join(command)}")
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            env=merged_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        exit_code = proc.returncode
        stdout_text = proc.stdout
        stderr_text = proc.stderr
    except subprocess.TimeoutExpired as exc:
        exit_code = 124
        stdout_text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr_text = ((exc.stderr or "") if isinstance(exc.stderr, str) else "") + (
            f"\n[kaggle_runner] Command timed out after {timeout_seconds}s\n"
        )
    duration = round(time.monotonic() - t0, 3)

    stdout_path.write_text(stdout_text, encoding="utf-8")
    stderr_path.write_text(stderr_text, encoding="utf-8")
    return CommandResult(
        command=command,
        exit_code=exit_code,
        duration_seconds=duration,
        stdout_log=str(stdout_path),
        stderr_log=str(stderr_path),
        stdout_text=stdout_text,
        stderr_text=stderr_text,
    )


def compute_run_signature(
    *,
    git_commit: str | None,
    git_dirty: bool | None,
    model_path: str | None,
    model_sha256: str | None,
    n_ctx: int,
    n_gpu_layers: int,
    quantization: str,
    expected_llama_cpp_version: str,
) -> str:
    payload = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "model_path": model_path,
        "model_sha256": model_sha256,
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "quantization": quantization,
        "expected_llama_cpp_version": expected_llama_cpp_version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def can_resume_stage(
    stage_file: Path,
    *,
    expected_signature: str,
    force: bool = False,
) -> dict[str, Any] | None:
    """Return prior stage record iff it passed, matches *expected_signature*, and has valid outputs."""
    if force or not stage_file.is_file():
        return None
    try:
        record = _read_json(stage_file)
    except (OSError, json.JSONDecodeError):
        return None

    if record.get("status") != "passed" or record.get("exit_code") != 0:
        return None
    if record.get("run_signature") != expected_signature:
        return None

    output_files = record.get("output_files") or []
    for raw_file in output_files:
        out_path = Path(raw_file)
        if not out_path.is_file() or out_path.stat().st_size == 0:
            return None
        if out_path.suffix == ".json":
            try:
                json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        elif out_path.suffix == ".xml":
            try:
                ET.parse(out_path)
            except (OSError, ET.ParseError):
                return None
    return record


def probe_llama_cpp_subprocess(
    *,
    expected_version: str = PINNED_LLAMA_CPP_VERSION,
) -> dict[str, Any]:
    """Probe ``llama_cpp`` in a clean child process so newly built wheels are detected."""
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(_SRC_ROOT)!r}); "
        "from ai_interviewer.llm_gateway.runtime import probe_llama_cpp_environment; "
        f"print(json.dumps(probe_llama_cpp_environment(expected_version={expected_version!r})))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "installed": False,
            "version": None,
            "pinned_version_expected": expected_version,
            "version_matches_pinned": False,
            "supports_gpu_offload": None,
            "system_info": None,
            "error": proc.stderr.strip() or f"probe exited {proc.returncode}",
        }
    return json.loads(proc.stdout.strip().splitlines()[-1])


def parse_pytest_junit(junit_path: Path) -> dict[str, Any]:
    """Parse pytest JUnit XML into exact totals, failed cases, and skipped cases with reasons."""
    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))

    total = 0
    passed = 0
    failed_cases: list[dict[str, str]] = []
    error_cases: list[dict[str, str]] = []
    skipped_cases: list[dict[str, Any]] = []

    for suite in suites:
        for tc in suite.findall("testcase"):
            total += 1
            classname = tc.attrib.get("classname", "")
            name = tc.attrib.get("name", "")
            nodeid = f"{classname}::{name}" if classname else name

            failure = tc.find("failure")
            error = tc.find("error")
            skipped = tc.find("skipped")
            if failure is not None:
                failed_cases.append(
                    {"nodeid": nodeid, "message": failure.attrib.get("message", "")}
                )
            elif error is not None:
                error_cases.append(
                    {"nodeid": nodeid, "message": error.attrib.get("message", "")}
                )
            elif skipped is not None:
                reason = skipped.attrib.get("message") or (skipped.text or "").strip()
                reason_lower = reason.lower()
                missing_runtime_or_model = any(
                    tok in reason_lower
                    for tok in ("gguf", "llama_cpp", "llama-cpp", "authentiq_model_path", "runtime")
                )
                skipped_cases.append(
                    {
                        "nodeid": nodeid,
                        "reason": reason,
                        "missing_model_or_runtime": missing_runtime_or_model,
                    }
                )
            else:
                passed += 1

    return {
        "total": total,
        "passed": passed,
        "failed": len(failed_cases),
        "errors": len(error_cases),
        "skipped": len(skipped_cases),
        "failed_cases": failed_cases,
        "error_cases": error_cases,
        "skipped_cases": skipped_cases,
    }


def extract_e04_summary(e04_report: dict[str, Any]) -> dict[str, Any]:
    """Extract E-04 execution vs acceptance status and per-mode metrics without altering criteria."""
    modes_summary: dict[str, Any] = {}
    for mode_name, mode_data in (e04_report.get("modes") or {}).items():
        summary = mode_data.get("summary") or {}
        modes_summary[mode_name] = {
            "load_error": mode_data.get("load_error"),
            "total_cases": summary.get("total_cases"),
            "inference_success_count": summary.get("inference_success_count"),
            "valid_json_count": summary.get("valid_json_count"),
            "schema_valid_count": summary.get("schema_valid_count"),
            "fallback_count": summary.get("fallback_count"),
            "truncated_count": summary.get("truncated_count"),
            "gateway_timeout_count": summary.get("gateway_timeout_count"),
            "production_timeout_exceeded_count": summary.get("production_timeout_exceeded_count"),
            "schema_crash_aborted_count": summary.get("schema_crash_aborted_count"),
            "latency_ms": summary.get("latency_ms"),
            "error_categories": summary.get("error_categories"),
        }
    return {
        "is_real_model": bool(e04_report.get("is_real_model")),
        "benchmark_completed": bool(e04_report.get("benchmark_completed")),
        "e04_passed": bool(e04_report.get("e04_passed")),
        "status": e04_report.get("status"),
        "failure_reasons": (e04_report.get("pass_criteria") or {}).get("failure_reasons", []),
        "modes": modes_summary,
    }


def extract_e05_summary(e05_report: dict[str, Any]) -> dict[str, Any]:
    """Extract E-05 execution vs acceptance status, hard gates, and failed cases."""
    scorecard = e05_report.get("scorecard") or {}
    failed_cases = [
        {
            "case_id": rec.get("case_id"),
            "task_id": rec.get("task_id"),
            "handling": rec.get("handling"),
            "error_reason": rec.get("error_reason"),
            "fallback_used": rec.get("fallback_used"),
            "latency_ms": rec.get("latency_ms"),
        }
        for rec in (e05_report.get("cases") or [])
        if rec.get("error_reason") or rec.get("fallback_used")
    ]
    return {
        "is_real_model": bool(e05_report.get("is_real_model")),
        "benchmark_completed": bool(e05_report.get("benchmark_completed")),
        "e05_passed": bool(e05_report.get("e05_passed")),
        "status": e05_report.get("status"),
        "load_seconds": e05_report.get("load_seconds"),
        "load_error": e05_report.get("load_error"),
        "failure_reasons": scorecard.get("failure_reasons", []),
        "mandatory_gates": scorecard.get("mandatory_gates", {}),
        "diagnostic_metrics": scorecard.get("diagnostic_metrics", {}),
        "cases_with_errors_or_fallbacks": failed_cases,
    }


def render_final_validation_markdown(report: dict[str, Any]) -> str:
    """Render human-readable ``final_validation.md`` from ``final_validation.json``."""
    preflight = report.get("preflight") or {}
    git_info = preflight.get("git") or {}
    model = report.get("model") or {}
    runtime = report.get("runtime") or {}
    acceptance = report.get("acceptance") or {}
    e01 = report.get("e01") or {}
    e04 = report.get("e04") or {}
    e05 = report.get("e05") or {}
    pytest_res = report.get("pytest") or {}
    stages = report.get("stages") or []

    gpus = preflight.get("gpus") or []
    gpu_desc = (
        ", ".join(f"{g.get('name')} ({g.get('vram_total_mb')} MB)" for g in gpus)
        if gpus
        else "None detected"
    )

    lines = [
        "# AuthentIQ Kaggle Tesla T4 Validation Report",
        "",
        f"- **Generated (UTC):** {report.get('generated_at_utc')}",
        f"- **Overall Validation Passed:** `{acceptance.get('overall_passed')}`",
        f"- **Git Commit:** `{git_info.get('commit')}` (branch `{git_info.get('branch')}`, dirty=`{git_info.get('dirty')}`)",
        f"- **Python:** `{preflight.get('python_version')}` on `{preflight.get('platform')}`",
        f"- **GPU:** {gpu_desc}",
        f"- **Model:** `{model.get('model_label')}` (`{model.get('quantization')}`) at `{model.get('model_path')}`",
        f"- **Model Size / SHA-256:** {model.get('total_size_gb')} GB | primary=`{model.get('primary_sha256')}` | expected_verified=`{model.get('sha256_verified')}`",
        f"- **llama-cpp-python:** version=`{runtime.get('version')}` | gpu_offload=`{runtime.get('supports_gpu_offload')}`",
        "",
        "## Acceptance Criteria Summary",
        "",
        "| Check | Executed | Acceptance Passed | Details |",
        "|---|---|---|---|",
        f"| **E-01 Runtime & GPU Offload** | `{e01.get('executed')}` | `{e01.get('e01_verified')}` | status=`{e01.get('status')}` |",
        f"| **E-04 Structured Output (200 cases)** | `{e04.get('benchmark_completed')}` | `{e04.get('e04_passed')}` | status=`{e04.get('status')}` |",
        f"| **E-05 Quality Probe (18 cases × 2 runs)** | `{e05.get('benchmark_completed')}` | `{e05.get('e05_passed')}` | status=`{e05.get('status')}` |",
        f"| **Pytest Suite** | `{pytest_res.get('executed')}` | `{pytest_res.get('passed_gate')}` | passed=`{pytest_res.get('passed')}`, failed=`{pytest_res.get('failed')}`, errors=`{pytest_res.get('errors')}`, skipped=`{pytest_res.get('skipped')}` |",
        "",
        "## Stage Execution Log",
        "",
        "| Stage | Status | Exit Code | Duration (s) | Resumed |",
        "|---|---|---|---|---|",
    ]
    for st in stages:
        lines.append(
            f"| `{st.get('stage_id')}` | `{st.get('status')}` | `{st.get('exit_code')}` | `{st.get('duration_seconds')}` | `{st.get('resumed', False)}` |"
        )

    if e04.get("modes"):
        lines.extend(["", "## E-04 Mode Breakdown", ""])
        for mode_name, m in e04["modes"].items():
            lat = m.get("latency_ms") or {}
            lines.append(
                f"- **{mode_name}:** total={m.get('total_cases')}, valid_json={m.get('valid_json_count')}, "
                f"schema_valid={m.get('schema_valid_count')}, fallbacks={m.get('fallback_count')}, "
                f"truncated={m.get('truncated_count')}, prod_timeout_overruns={m.get('production_timeout_exceeded_count')}, "
                f"mean={lat.get('mean')} ms, p95={lat.get('p95')} ms, max={lat.get('max')} ms"
            )
        if e04.get("failure_reasons"):
            lines.append(f"- **E-04 Failure Reasons:** {', '.join(e04['failure_reasons'])}")

    if e05.get("failure_reasons"):
        lines.extend(
            [
                "",
                "## E-05 Failure Reasons",
                "",
                *[f"- {r}" for r in e05["failure_reasons"]],
            ]
        )

    skipped_cases = pytest_res.get("skipped_cases") or []
    if skipped_cases:
        lines.extend(["", "## Skipped Pytest Cases", ""])
        for sc in skipped_cases:
            lines.append(
                f"- `{sc.get('nodeid')}` (missing_model_or_runtime=`{sc.get('missing_model_or_runtime')}`): {sc.get('reason')}"
            )

    failed_tests = (pytest_res.get("failed_cases") or []) + (pytest_res.get("error_cases") or [])
    if failed_tests:
        lines.extend(["", "## Failed/Errored Pytest Cases", ""])
        for ft in failed_tests:
            lines.append(f"- `{ft.get('nodeid')}`: {ft.get('message')}")

    lines.append("")
    return "\n".join(lines)


def _record_stage(
    stages_dir: Path,
    *,
    stage_id: str,
    name: str,
    status: str,
    exit_code: int,
    started_at: str,
    finished_at: str,
    duration_seconds: float,
    run_signature: str,
    command: list[str] | None = None,
    stdout_log: str | None = None,
    stderr_log: str | None = None,
    output_files: list[str] | None = None,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
    resumed: bool = False,
) -> dict[str, Any]:
    record = {
        "stage_id": stage_id,
        "name": name,
        "status": status,
        "exit_code": exit_code,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": duration_seconds,
        "run_signature": run_signature,
        "command": command or [],
        "stdout_log": stdout_log,
        "stderr_log": stderr_log,
        "output_files": output_files or [],
        "summary": summary or {},
        "error": error,
        "resumed": resumed,
    }
    _write_json(stages_dir / f"{stage_id}.json", record)
    return record


def run_pipeline(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    logs_dir = results_dir / "logs"
    raw_dir = results_dir / "raw"
    stages_dir = results_dir / "stages"
    for d in (results_dir, logs_dir, raw_dir, stages_dir):
        d.mkdir(parents=True, exist_ok=True)

    force_stages = set(args.force_stage or [])
    stages: list[dict[str, Any]] = []

    # 1. Preflight
    t0 = time.monotonic()
    started = _utc_now()
    preflight = collect_preflight_info(_REPO_ROOT, results_dir)
    preflight_path = raw_dir / "preflight.json"
    _write_json(preflight_path, preflight)
    git_commit = (preflight.get("git") or {}).get("commit")
    git_dirty = (preflight.get("git") or {}).get("dirty")
    stages.append(
        _record_stage(
            stages_dir,
            stage_id="01_preflight",
            name="Preflight environment & hardware check",
            status="passed",
            exit_code=0,
            started_at=started,
            finished_at=_utc_now(),
            duration_seconds=round(time.monotonic() - t0, 3),
            run_signature="preflight",
            output_files=[str(preflight_path)],
            summary={"gpus": preflight.get("gpus"), "git": preflight.get("git")},
        )
    )

    # 2. Install pinned project dependencies
    sig_deps = compute_run_signature(
        git_commit=git_commit,
        git_dirty=git_dirty,
        model_path=None,
        model_sha256=None,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        quantization=args.quantization,
        expected_llama_cpp_version=args.expected_version,
    )
    if args.skip_install:
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="02_install_deps",
                name="Install pinned project dependencies",
                status="skipped",
                exit_code=0,
                started_at=_utc_now(),
                finished_at=_utc_now(),
                duration_seconds=0.0,
                run_signature=sig_deps,
                summary={"reason": "--skip-install specified"},
            )
        )
    else:
        prior = can_resume_stage(
            stages_dir / "02_install_deps.json",
            expected_signature=sig_deps,
            force=not args.resume or "02_install_deps" in force_stages,
        )
        if prior is not None:
            prior["resumed"] = True
            stages.append(prior)
        else:
            st = _utc_now()
            t_s = time.monotonic()
            res1 = _run_logged_command(
                [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
                stage_id="02_install_deps_req",
                logs_dir=logs_dir,
                cwd=_REPO_ROOT,
            )
            res2 = (
                _run_logged_command(
                    [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", "."],
                    stage_id="02_install_deps_editable",
                    logs_dir=logs_dir,
                    cwd=_REPO_ROOT,
                )
                if res1.exit_code == 0
                else None
            )
            exit_c = res1.exit_code if res1.exit_code != 0 else (res2.exit_code if res2 else 1)
            stages.append(
                _record_stage(
                    stages_dir,
                    stage_id="02_install_deps",
                    name="Install pinned project dependencies",
                    status="passed" if exit_c == 0 else "failed",
                    exit_code=exit_c,
                    started_at=st,
                    finished_at=_utc_now(),
                    duration_seconds=round(time.monotonic() - t_s, 3),
                    run_signature=sig_deps,
                    command=res1.command + (["&&"] + res2.command if res2 else []),
                    stdout_log=res2.stdout_log if res2 else res1.stdout_log,
                    stderr_log=res2.stderr_log if res2 else res1.stderr_log,
                    error=None if exit_c == 0 else "pip install failed; check logs",
                )
            )
            if exit_c != 0:
                return _finalize(
                    results_dir, preflight, None, None, None, None, None, None, stages, overall_ok=False
                )

    # 3. Build/install CUDA llama-cpp-python==0.3.38 for Tesla T4 (sm_75)
    probe_before = probe_llama_cpp_subprocess(expected_version=args.expected_version)
    llama_ready = bool(
        probe_before.get("installed")
        and (args.allow_unpinned_version or probe_before.get("version_matches_pinned"))
        and (args.allow_cpu_only or probe_before.get("supports_gpu_offload"))
    )
    if llama_ready and not args.force_rebuild_llama_cpp:
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="03_build_llama_cpp",
                name="Verify/build CUDA llama-cpp-python",
                status="passed",
                exit_code=0,
                started_at=_utc_now(),
                finished_at=_utc_now(),
                duration_seconds=0.0,
                run_signature=sig_deps,
                summary={"already_installed": True, "probe": probe_before},
            )
        )
        probe_after = probe_before
    else:
        st = _utc_now()
        t_s = time.monotonic()
        build_env = {
            "CMAKE_ARGS": f"-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES={DEFAULT_CUDA_ARCHITECTURES}",
            "FORCE_CMAKE": "1",
        }
        build_res = _run_logged_command(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--force-reinstall",
                "--no-binary",
                "llama-cpp-python",
                f"llama-cpp-python=={args.expected_version}",
            ],
            stage_id="03_build_llama_cpp",
            logs_dir=logs_dir,
            cwd=_REPO_ROOT,
            env=build_env,
        )
        probe_after = probe_llama_cpp_subprocess(expected_version=args.expected_version)
        ok = bool(
            build_res.exit_code == 0
            and probe_after.get("installed")
            and (args.allow_unpinned_version or probe_after.get("version_matches_pinned"))
            and (args.allow_cpu_only or probe_after.get("supports_gpu_offload"))
        )
        err_msg = None
        if not ok:
            err_msg = (
                "CUDA llama-cpp-python build/probe failed. Ensure nvcc/CUDA toolkit is available "
                f"and check {build_res.stderr_log}. Probe: {probe_after}"
            )
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="03_build_llama_cpp",
                name="Verify/build CUDA llama-cpp-python",
                status="passed" if ok else "failed",
                exit_code=0 if ok else (build_res.exit_code or 1),
                started_at=st,
                finished_at=_utc_now(),
                duration_seconds=round(time.monotonic() - t_s, 3),
                run_signature=sig_deps,
                command=build_res.command,
                stdout_log=build_res.stdout_log,
                stderr_log=build_res.stderr_log,
                summary={"probe": probe_after},
                error=err_msg,
            )
        )
        if not ok:
            return _finalize(
                results_dir, preflight, probe_after, None, None, None, None, None, stages, overall_ok=False
            )

    # 4. Locate and verify local GGUF model
    st = _utc_now()
    t_s = time.monotonic()
    try:
        model_path = resolve_model_path(
            args.model_path,
            env_model_path=os.environ.get("AUTHENTIQ_MODEL_PATH"),
            kaggle_input_dir=Path(args.kaggle_input_dir),
        )
        model_info = verify_model_files(
            model_path,
            expected_sha256=args.model_sha256,
            expected_shard_sha256s=args.shard_sha256,
        )
        model_info["model_label"] = args.model_label
        model_info["quantization"] = args.quantization
        model_ok = model_info["all_shards_present"] and (
            not model_info["expected_sha256_provided"] or model_info["sha256_verified"]
        )
        model_err = None if model_ok else "Model shard missing or SHA-256 verification failed"
    except Exception as exc:
        model_path = None
        model_info = {"error": f"{type(exc).__name__}: {exc}"}
        model_ok = False
        model_err = f"{type(exc).__name__}: {exc}"

    model_info_path = raw_dir / "model_verification.json"
    _write_json(model_info_path, model_info)
    sig_full = compute_run_signature(
        git_commit=git_commit,
        git_dirty=git_dirty,
        model_path=str(model_path) if model_path else None,
        model_sha256=model_info.get("primary_sha256"),
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        quantization=args.quantization,
        expected_llama_cpp_version=args.expected_version,
    )
    stages.append(
        _record_stage(
            stages_dir,
            stage_id="04_model_verify",
            name="Locate & verify GGUF model",
            status="passed" if model_ok else "failed",
            exit_code=0 if model_ok else 1,
            started_at=st,
            finished_at=_utc_now(),
            duration_seconds=round(time.monotonic() - t_s, 3),
            run_signature=sig_full,
            output_files=[str(model_info_path)],
            summary=model_info,
            error=model_err,
        )
    )
    if not model_ok or model_path is None:
        return _finalize(
            results_dir, preflight, probe_after, model_info, None, None, None, None, stages, overall_ok=False
        )

    # 5. Configure runtime env vars
    runtime_env = build_runtime_env(
        model_path=model_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_threads=args.n_threads,
        n_batch=args.n_batch,
        flash_attn=args.flash_attn,
    )

    # 6. Smoke test + E-01 GPU offload verification
    e01_out = raw_dir / "e01_runtime.json"
    prior_e01 = can_resume_stage(
        stages_dir / "05_smoke_e01.json",
        expected_signature=sig_full,
        force=not args.resume or "05_smoke_e01" in force_stages,
    )
    if prior_e01 is not None:
        prior_e01["resumed"] = True
        stages.append(prior_e01)
        e01_report = _read_json(e01_out)
    else:
        st = _utc_now()
        t_s = time.monotonic()
        smoke_cmd = [
            sys.executable,
            "scripts/validate_local_model.py",
            str(model_path),
            "--n-ctx",
            str(min(args.n_ctx, 2048)),
        ]
        if args.model_sha256:
            smoke_cmd.extend(["--sha256", args.model_sha256])
        if args.n_batch is not None:
            smoke_cmd.extend(["--n-batch", str(args.n_batch)])
        if args.allow_cpu_only or args.n_gpu_layers == 0:
            smoke_cmd.append("--cpu")
        smoke_res = _run_logged_command(
            smoke_cmd, stage_id="05a_smoke", logs_dir=logs_dir, cwd=_REPO_ROOT, env=runtime_env
        )

        e01_cmd = [
            sys.executable,
            "scripts/bench_runtime.py",
            "--exp",
            "E-01",
            "--model-path",
            str(model_path),
            "--n-ctx",
            str(args.n_ctx),
            "--n-gpu-layers",
            str(args.n_gpu_layers),
            "--quantization",
            args.quantization,
            "--flash-attn",
            args.flash_attn,
            "--expected-version",
            args.expected_version,
            "--out",
            str(e01_out),
        ]
        if args.model_sha256:
            e01_cmd.extend(["--model-sha256", args.model_sha256])
        if args.n_threads is not None:
            e01_cmd.extend(["--n-threads", str(args.n_threads)])
        if args.n_batch is not None:
            e01_cmd.extend(["--n-batch", str(args.n_batch)])
        if args.allow_unpinned_version:
            e01_cmd.append("--allow-unpinned-version")
        if args.allow_cpu_only:
            e01_cmd.append("--allow-cpu-only")

        e01_res = _run_logged_command(
            e01_cmd, stage_id="05b_e01", logs_dir=logs_dir, cwd=_REPO_ROOT, env=runtime_env
        )
        e01_report = _read_json(e01_out) if e01_out.is_file() else {}
        e01_ok = (
            smoke_res.exit_code == 0
            and e01_res.exit_code == 0
            and bool(e01_report.get("e01_verified"))
        )
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="05_smoke_e01",
                name="Real-model smoke test & E-01 GPU offload",
                status="passed" if e01_ok else "failed",
                exit_code=0 if e01_ok else (smoke_res.exit_code or e01_res.exit_code or 1),
                started_at=st,
                finished_at=_utc_now(),
                duration_seconds=round(time.monotonic() - t_s, 3),
                run_signature=sig_full,
                command=e01_cmd,
                stdout_log=e01_res.stdout_log,
                stderr_log=e01_res.stderr_log,
                output_files=[str(e01_out)] if e01_out.is_file() else [],
                summary={
                    "smoke_exit_code": smoke_res.exit_code,
                    "e01_status": e01_report.get("status"),
                    "e01_verified": e01_report.get("e01_verified"),
                },
                error=None if e01_ok else "Smoke test or E-01 GPU offload verification failed",
            )
        )
        if not e01_ok:
            return _finalize(
                results_dir, preflight, probe_after, model_info, e01_report, None, None, None, stages, overall_ok=False
            )

    # 7. Run E-04
    e04_out = raw_dir / "e04_structured_output.json"
    prior_e04 = can_resume_stage(
        stages_dir / "06_e04.json",
        expected_signature=sig_full,
        force=not args.resume or "06_e04" in force_stages,
    )
    if prior_e04 is not None:
        prior_e04["resumed"] = True
        stages.append(prior_e04)
        e04_report = _read_json(e04_out)
    else:
        st = _utc_now()
        t_s = time.monotonic()
        e04_cmd = [
            sys.executable,
            "scripts/bench_structured_output.py",
            "--model-path",
            str(model_path),
            "--model-label",
            args.model_label,
            "--quantization",
            args.quantization,
            "--n-ctx",
            str(args.n_ctx),
            "--n-gpu-layers",
            str(args.n_gpu_layers),
            "--flash-attn",
            args.flash_attn,
            "--timeout-seconds",
            str(args.timeout_seconds),
            "--expected-version",
            args.expected_version,
            "--include-cases",
            "--out",
            str(e04_out),
        ]
        if args.model_sha256:
            e04_cmd.extend(["--model-sha256", args.model_sha256])
        if args.n_threads is not None:
            e04_cmd.extend(["--n-threads", str(args.n_threads)])
        if args.n_batch is not None:
            e04_cmd.extend(["--n-batch", str(args.n_batch)])
        if args.allow_unpinned_version:
            e04_cmd.append("--allow-unpinned-version")
        if args.allow_cpu_only:
            e04_cmd.append("--allow-cpu-only")

        e04_res = _run_logged_command(
            e04_cmd, stage_id="06_e04", logs_dir=logs_dir, cwd=_REPO_ROOT, env=runtime_env
        )
        e04_report = _read_json(e04_out) if e04_out.is_file() else {}
        e04_exec_ok = e04_res.exit_code == 0 and bool(e04_report.get("benchmark_completed"))
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="06_e04",
                name="E-04 structured-output benchmark",
                status="passed" if e04_exec_ok else "failed",
                exit_code=e04_res.exit_code,
                started_at=st,
                finished_at=_utc_now(),
                duration_seconds=round(time.monotonic() - t_s, 3),
                run_signature=sig_full,
                command=e04_cmd,
                stdout_log=e04_res.stdout_log,
                stderr_log=e04_res.stderr_log,
                output_files=[str(e04_out)] if e04_out.is_file() else [],
                summary=extract_e04_summary(e04_report) if e04_report else {},
                error=None if e04_exec_ok else "E-04 benchmark execution failed or did not complete",
            )
        )

    # 8. Run E-05
    e05_out = raw_dir / "e05_probe.json"
    prior_e05 = can_resume_stage(
        stages_dir / "07_e05.json",
        expected_signature=sig_full,
        force=not args.resume or "07_e05" in force_stages,
    )
    if prior_e05 is not None:
        prior_e05["resumed"] = True
        stages.append(prior_e05)
        e05_report = _read_json(e05_out)
    else:
        st = _utc_now()
        t_s = time.monotonic()
        e05_cmd = [
            sys.executable,
            "scripts/bench_e05_probe.py",
            "--fixture",
            str(DEFAULT_E05_FIXTURE),
            "--model-path",
            str(model_path),
            "--model-label",
            args.model_label,
            "--quantization",
            args.quantization,
            "--n-ctx",
            str(args.n_ctx),
            "--n-gpu-layers",
            str(args.n_gpu_layers),
            "--flash-attn",
            args.flash_attn,
            "--timeout-seconds",
            str(args.timeout_seconds),
            "--runs",
            "2",
            "--expected-version",
            args.expected_version,
            "--out",
            str(e05_out),
        ]
        if args.model_sha256:
            e05_cmd.extend(["--model-sha256", args.model_sha256])
        if args.shard_sha256:
            e05_cmd.extend(["--shard-sha256", *args.shard_sha256])
        if args.n_threads is not None:
            e05_cmd.extend(["--n-threads", str(args.n_threads)])
        if args.n_batch is not None:
            e05_cmd.extend(["--n-batch", str(args.n_batch)])
        if args.allow_unpinned_version:
            e05_cmd.append("--allow-unpinned-version")
        if args.allow_cpu_only:
            e05_cmd.append("--allow-cpu-only")

        e05_res = _run_logged_command(
            e05_cmd, stage_id="07_e05", logs_dir=logs_dir, cwd=_REPO_ROOT, env=runtime_env
        )
        e05_report = _read_json(e05_out) if e05_out.is_file() else {}
        e05_exec_ok = bool(e05_report.get("benchmark_completed"))
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="07_e05",
                name="E-05 quality probe (MT-03 & MT-08)",
                status="passed" if (e05_res.exit_code == 0 and e05_exec_ok) else "failed",
                exit_code=e05_res.exit_code,
                started_at=st,
                finished_at=_utc_now(),
                duration_seconds=round(time.monotonic() - t_s, 3),
                run_signature=sig_full,
                command=e05_cmd,
                stdout_log=e05_res.stdout_log,
                stderr_log=e05_res.stderr_log,
                output_files=[str(e05_out)] if e05_out.is_file() else [],
                summary=extract_e05_summary(e05_report) if e05_report else {},
                error=None if e05_res.exit_code == 0 else "E-05 failed execution or acceptance gates",
            )
        )

    # 9. Run complete pytest suite
    junit_out = raw_dir / "pytest_junit.xml"
    prior_pytest = can_resume_stage(
        stages_dir / "08_pytest.json",
        expected_signature=sig_full,
        force=not args.resume or "08_pytest" in force_stages,
    )
    if prior_pytest is not None:
        prior_pytest["resumed"] = True
        stages.append(prior_pytest)
        pytest_summary = parse_pytest_junit(junit_out)
        pytest_summary["executed"] = True
        pytest_summary["exit_code"] = 0
        pytest_summary["passed_gate"] = pytest_summary["failed"] == 0 and pytest_summary["errors"] == 0
    else:
        st = _utc_now()
        t_s = time.monotonic()
        pytest_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "-rs",
            f"--junitxml={junit_out}",
        ]
        pytest_res = _run_logged_command(
            pytest_cmd, stage_id="08_pytest", logs_dir=logs_dir, cwd=_REPO_ROOT, env=runtime_env
        )
        pytest_summary = parse_pytest_junit(junit_out) if junit_out.is_file() else {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "failed_cases": [],
            "error_cases": [],
            "skipped_cases": [],
        }
        pytest_summary["executed"] = True
        pytest_summary["exit_code"] = pytest_res.exit_code
        pytest_summary["passed_gate"] = (
            pytest_res.exit_code == 0
            and pytest_summary["failed"] == 0
            and pytest_summary["errors"] == 0
        )
        stages.append(
            _record_stage(
                stages_dir,
                stage_id="08_pytest",
                name="Full pytest suite",
                status="passed" if pytest_summary["passed_gate"] else "failed",
                exit_code=pytest_res.exit_code,
                started_at=st,
                finished_at=_utc_now(),
                duration_seconds=round(time.monotonic() - t_s, 3),
                run_signature=sig_full,
                command=pytest_cmd,
                stdout_log=pytest_res.stdout_log,
                stderr_log=pytest_res.stderr_log,
                output_files=[str(junit_out)] if junit_out.is_file() else [],
                summary=pytest_summary,
                error=None if pytest_summary["passed_gate"] else "pytest reported failures or errors",
            )
        )

    overall_ok = bool(
        e01_report.get("e01_verified")
        and e04_report.get("e04_passed")
        and e05_report.get("e05_passed")
        and pytest_summary.get("passed_gate")
    )
    return _finalize(
        results_dir,
        preflight,
        probe_after,
        model_info,
        e01_report,
        e04_report,
        e05_report,
        pytest_summary,
        stages,
        overall_ok=overall_ok,
    )


def _finalize(
    results_dir: Path,
    preflight: dict[str, Any],
    runtime_probe: dict[str, Any] | None,
    model_info: dict[str, Any] | None,
    e01_report: dict[str, Any] | None,
    e04_report: dict[str, Any] | None,
    e05_report: dict[str, Any] | None,
    pytest_summary: dict[str, Any] | None,
    stages: list[dict[str, Any]],
    *,
    overall_ok: bool,
) -> int:
    e01_summary = {
        "executed": e01_report is not None,
        "e01_verified": bool(e01_report.get("e01_verified")) if e01_report else False,
        "status": e01_report.get("status") if e01_report else "NOT_RUN",
    }
    e04_summary = (
        extract_e04_summary(e04_report)
        if e04_report
        else {"benchmark_completed": False, "e04_passed": False, "status": "NOT_RUN"}
    )
    e05_summary = (
        extract_e05_summary(e05_report)
        if e05_report
        else {"benchmark_completed": False, "e05_passed": False, "status": "NOT_RUN"}
    )
    pytest_out = pytest_summary or {"executed": False, "passed_gate": False}

    final_payload: dict[str, Any] = {
        "generated_at_utc": _utc_now(),
        "results_dir": str(results_dir),
        "preflight": preflight,
        "runtime": runtime_probe or {},
        "model": model_info or {},
        "e01": e01_summary,
        "e04": e04_summary,
        "e05": e05_summary,
        "pytest": pytest_out,
        "acceptance": {
            "e01_verified": e01_summary["e01_verified"],
            "e04_passed": e04_summary["e04_passed"],
            "e05_passed": e05_summary["e05_passed"],
            "pytest_passed": bool(pytest_out.get("passed_gate")),
            "overall_passed": overall_ok,
        },
        "stages": stages,
    }

    final_json_path = results_dir / "final_validation.json"
    final_md_path = results_dir / "final_validation.md"
    _write_json(final_json_path, final_payload)
    final_md_path.write_text(render_final_validation_markdown(final_payload), encoding="utf-8")
    _log(f"Wrote {final_json_path} and {final_md_path} (overall_passed={overall_ok})")
    return 0 if overall_ok else 1


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate full AuthentIQ validation on Kaggle Tesla T4."
    )
    parser.add_argument("--model-path", default=None, help="Explicit local GGUF model path")
    parser.add_argument("--model-sha256", default=None, help="Optional expected 64-hex SHA-256")
    parser.add_argument("--shard-sha256", nargs="+", default=None, help="Optional expected SHA-256s for split shards")
    parser.add_argument("--model-label", default=DEFAULT_MODEL_LABEL)
    parser.add_argument("--quantization", default=DEFAULT_QUANTIZATION)
    parser.add_argument("--kaggle-input-dir", default=str(DEFAULT_KAGGLE_INPUT_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)
    parser.add_argument("--n-gpu-layers", type=int, default=DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--n-batch", type=int, default=None)
    parser.add_argument("--flash-attn", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--expected-version", default=PINNED_LLAMA_CPP_VERSION)
    parser.add_argument("--allow-unpinned-version", action="store_true")
    parser.add_argument("--allow-cpu-only", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--force-rebuild-llama-cpp", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    parser.add_argument("--force-stage", nargs="+", default=None, help="Stage IDs to force re-run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
