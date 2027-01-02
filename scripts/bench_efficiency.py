"""Complete 7-method harness efficiency benchmark for AuthentIQ (Priority 1 / DEL-2).

Executes the official ``starter-kit/harness`` against the real
``AuthentIQCopilot`` implementation across sample candidates (``start``,
``suggest``, ``asked``, ``record``, ``notes``, ``report``) and ``harness rank``
(``rank``), while sampling process RAM (``psutil``) and GPU VRAM
(``nvidia-smi``) non-blockingly in a background monitor thread.

Usage examples:
    # Real T4 GGUF benchmark (all 6 starter-kit candidates + rank)
    python3 scripts/bench_efficiency.py --runtime llama_cpp --model-path /path/to/model.gguf

    # Local CPU/mock baseline (explicitly labeled mock_cpu_baseline)
    python3 scripts/bench_efficiency.py --runtime mock --candidates candidate_01 candidate_02
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

# Force offline environment flags before importing any local runtime modules.
for _offline_var in (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "LLAMA_CPP_OFFLINE",
):
    os.environ[_offline_var] = "1"

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional in local minimal .venv
    psutil = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_interviewer.llm_gateway.runtime import (  # noqa: E402
    probe_llama_cpp_environment,
    runtime_config_from_environment,
)

COPILOT_PATH = SRC_DIR / "ai_interviewer" / "copilot.py"
DEFAULT_SCRIPT_PATH = STARTER_KIT_DIR / "examples" / "scripts" / "demo_script.json"
DEFAULT_JOB_DESCRIPTION = STARTER_KIT_DIR / "ranking" / "job_description.md"
ALL_SEVEN_METHODS: tuple[str, ...] = (
    "start",
    "suggest",
    "asked",
    "record",
    "notes",
    "report",
    "rank",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(message: str) -> None:
    sys.stderr.write(f"[bench_efficiency] {message}\n")
    sys.stderr.flush()


def compute_latency_stats(values: list[float]) -> dict[str, Any]:
    """Compute count, mean, median, p95 (when count >= 2), max, and min in seconds."""
    if not values:
        return {
            "count": 0,
            "mean_seconds": None,
            "median_seconds": None,
            "p95_seconds": None,
            "max_seconds": None,
            "min_seconds": None,
        }
    ordered = sorted(float(v) for v in values)
    count = len(ordered)
    p95: float | None = None
    if count >= 2:
        # Linear interpolation on 0..count-1 index (NIST / inclusive percentile).
        idx = 0.95 * (count - 1)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        frac = idx - lo
        p95 = round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 6)
    return {
        "count": count,
        "mean_seconds": round(sum(ordered) / count, 6),
        "median_seconds": round(statistics.median(ordered), 6),
        "p95_seconds": p95,
        "max_seconds": round(ordered[-1], 6),
        "min_seconds": round(ordered[0], 6),
    }


def _read_process_rss_bytes_fallback(pid: int) -> int | None:
    """Fallback RSS reader when psutil is unavailable."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            handle = kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
            if not handle:
                return None
            try:
                counters = _PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                    return int(counters.WorkingSetSize)
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
    status_path = Path(f"/proc/{pid}/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    tokens = line.split()
                    if len(tokens) >= 2 and tokens[1].isdigit():
                        return int(tokens[1]) * 1024
        except OSError:
            return None
    return None


def sample_process_tree_rss_mb(pid: int) -> tuple[float | None, str]:
    """Return total RSS (MiB) for *pid* and its children, plus sampler name."""
    if psutil is not None:
        try:
            root = psutil.Process(pid)
            total_bytes = 0
            procs = [root]
            try:
                procs.extend(root.children(recursive=True))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            for proc in procs:
                try:
                    total_bytes += int(proc.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if total_bytes > 0:
                return round(total_bytes / (1024.0 * 1024.0), 3), "psutil"
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None, "psutil"
    rss_bytes = _read_process_rss_bytes_fallback(pid)
    if rss_bytes is not None:
        return round(rss_bytes / (1024.0 * 1024.0), 3), "os_fallback"
    return None, "unavailable"


def query_nvidia_smi() -> dict[str, Any]:
    """Query GPU name, total VRAM (MiB), and used VRAM (MiB) via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return {"gpu_available": False, "gpus": []}
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"gpu_available": False, "gpus": []}
        gpus: list[dict[str, Any]] = []
        for row in proc.stdout.strip().splitlines():
            cols = [c.strip() for c in row.split(",")]
            if len(cols) >= 3:
                gpus.append(
                    {
                        "name": cols[0],
                        "total_vram_mb": float(cols[1]) if cols[1].replace(".", "", 1).isdigit() else None,
                        "used_vram_mb": float(cols[2]) if cols[2].replace(".", "", 1).isdigit() else None,
                    }
                )
        return {"gpu_available": bool(gpus), "gpus": gpus}
    except (OSError, subprocess.SubprocessError):
        return {"gpu_available": False, "gpus": []}


class ResourceMonitor:
    """Non-blocking background sampler for process RSS and GPU VRAM during subprocess execution."""

    def __init__(self, pid: int, *, sample_interval_s: float = 0.25) -> None:
        self.pid = pid
        self.sample_interval_s = max(0.05, sample_interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.ram_sampler: str = "psutil" if psutil is not None else "os_fallback"
        self.ram_samples_mb: list[float] = []
        self.vram_samples_mb: list[float] = []
        self.gpu_name: str | None = None
        self.total_vram_mb: float | None = None
        self.baseline_vram_mb: float | None = None
        self.final_vram_mb: float | None = None
        self.gpu_available: bool = False

    def capture_baseline(self) -> None:
        """Capture baseline GPU VRAM before launching or immediately upon start."""
        gpu_info = query_nvidia_smi()
        if gpu_info["gpu_available"] and gpu_info["gpus"]:
            first = gpu_info["gpus"][0]
            self.gpu_available = True
            self.gpu_name = first.get("name")
            self.total_vram_mb = first.get("total_vram_mb")
            self.baseline_vram_mb = first.get("used_vram_mb")
            if self.baseline_vram_mb is not None:
                self.vram_samples_mb.append(float(self.baseline_vram_mb))
        rss_mb, sampler = sample_process_tree_rss_mb(self.pid)
        self.ram_sampler = sampler
        if rss_mb is not None:
            self.ram_samples_mb.append(rss_mb)

    def _poll_once(self) -> None:
        rss_mb, sampler = sample_process_tree_rss_mb(self.pid)
        gpu_info = query_nvidia_smi() if self.gpu_available else {"gpu_available": False, "gpus": []}
        with self._lock:
            if sampler != "unavailable":
                self.ram_sampler = sampler
            if rss_mb is not None:
                self.ram_samples_mb.append(rss_mb)
            if gpu_info["gpu_available"] and gpu_info["gpus"]:
                used = gpu_info["gpus"][0].get("used_vram_mb")
                if used is not None:
                    self.vram_samples_mb.append(float(used))

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._poll_once()
            self._stop_event.wait(self.sample_interval_s)

    def start(self) -> None:
        self.capture_baseline()
        self._thread = threading.Thread(target=self._run_loop, name="efficiency-resource-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        # Capture final GPU VRAM after process finishes.
        if self.gpu_available:
            gpu_info = query_nvidia_smi()
            if gpu_info["gpu_available"] and gpu_info["gpus"]:
                self.final_vram_mb = gpu_info["gpus"][0].get("used_vram_mb")
                if self.final_vram_mb is not None:
                    self.vram_samples_mb.append(float(self.final_vram_mb))
        with self._lock:
            ram_list = list(self.ram_samples_mb)
            vram_list = list(self.vram_samples_mb)
        return {
            "ram": {
                "sampler": self.ram_sampler,
                "sample_count": len(ram_list),
                "baseline_rss_mb": ram_list[0] if ram_list else None,
                "peak_rss_mb": max(ram_list) if ram_list else None,
                "final_rss_mb": ram_list[-1] if ram_list else None,
            },
            "vram": {
                "sampler": "nvidia-smi" if self.gpu_available else "unavailable",
                "vram_scope": "total_gpu_device_used" if self.gpu_available else "unavailable",
                "vram_scope_note": (
                    "Device-wide total GPU memory used reported by nvidia-smi memory.used "
                    "(not isolated per-process VRAM)."
                    if self.gpu_available
                    else "No NVIDIA GPU detected via nvidia-smi."
                ),
                "gpu_available": self.gpu_available,
                "gpu_name": self.gpu_name,
                "total_vram_mb": self.total_vram_mb,
                "sample_count": len(vram_list),
                "baseline_used_vram_mb": self.baseline_vram_mb,
                "peak_used_vram_mb": max(vram_list) if vram_list else None,
                "final_used_vram_mb": self.final_vram_mb,
            },
        }


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_metadata() -> dict[str, Any]:
    commit = None
    dirty = None
    try:
        c = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if c.returncode == 0:
            commit = c.stdout.strip()
        s = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if s.returncode == 0:
            dirty = bool(s.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"commit": commit, "dirty": dirty}


def collect_environment_metadata(
    *,
    runtime_backend: str,
    model_path: str | None,
    inference_config: dict[str, Any],
) -> dict[str, Any]:
    """Capture hardware, model, inference config, dependency versions, and git commit."""
    gpu_info = query_nvidia_smi()
    model_info: dict[str, Any] = {
        "runtime_backend": runtime_backend,
        "runtime_label": "real_gguf" if runtime_backend == "llama_cpp" else "mock_cpu_baseline",
        "model_path": model_path,
        "model_size_bytes": None,
    }
    if model_path:
        mp = Path(model_path)
        if mp.is_file():
            model_info["model_size_bytes"] = mp.stat().st_size
    ram_total_mb: float | None = None
    if psutil is not None:
        ram_total_mb = round(psutil.virtual_memory().total / (1024.0 * 1024.0), 2)
    elif Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                toks = line.split()
                if len(toks) >= 2 and toks[1].isdigit():
                    ram_total_mb = round(int(toks[1]) / 1024.0, 2)
                break
    return {
        "timestamp_utc": _utc_now_iso(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "host_ram_total_mb": ram_total_mb,
        "gpu": gpu_info["gpus"][0] if gpu_info["gpus"] else None,
        "python_version": platform.python_version(),
        "git": _git_metadata(),
        "model": model_info,
        "inference_config": inference_config,
        "dependencies": {
            "pydantic": _pkg_version("pydantic"),
            "tree_sitter": _pkg_version("tree-sitter"),
            "tree_sitter_language_pack": _pkg_version("tree-sitter-language-pack"),
            "llama_cpp_python": _pkg_version("llama-cpp-python"),
            "psutil": _pkg_version("psutil"),
            "pytest": _pkg_version("pytest"),
        },
    }


def _build_subprocess_env(
    *,
    runtime_backend: str,
    model_path: str | None,
    n_ctx: int | None,
    n_gpu_layers: int | None,
    n_threads: int | None,
    n_batch: int | None,
    flash_attn: str | None,
) -> dict[str, str]:
    env = os.environ.copy()
    parts = [str(STARTER_KIT_DIR), str(SRC_DIR)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["AUTHENTIQ_RUNTIME_BACKEND"] = runtime_backend
    if model_path:
        env["AUTHENTIQ_MODEL_PATH"] = model_path
    elif runtime_backend == "mock":
        env.pop("AUTHENTIQ_MODEL_PATH", None)
    if n_ctx is not None:
        env["AUTHENTIQ_N_CTX"] = str(n_ctx)
    if n_gpu_layers is not None:
        env["AUTHENTIQ_N_GPU_LAYERS"] = str(n_gpu_layers)
    if n_threads is not None:
        env["AUTHENTIQ_N_THREADS"] = str(n_threads)
    if n_batch is not None:
        env["AUTHENTIQ_N_BATCH"] = str(n_batch)
    if flash_attn is not None:
        env["AUTHENTIQ_FLASH_ATTN"] = flash_attn
    return env


def _run_monitored_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    log_path: Path,
    sample_interval_s: float,
) -> tuple[int, float, dict[str, Any]]:
    """Run *cmd* while monitoring RAM and VRAM non-blockingly; write logs to *log_path*."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log_handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        monitor = ResourceMonitor(proc.pid, sample_interval_s=sample_interval_s)
        monitor.start()
        exit_code = proc.wait()
        resources = monitor.stop()
    wall_seconds = round(time.perf_counter() - started, 6)
    return exit_code, wall_seconds, resources


def _parse_gpu_offload_from_logs(log_paths: list[Path]) -> tuple[int | str, int | str]:
    """Parse actual offloaded/total layers from llama.cpp logs if verbose output was emitted."""
    pattern = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)
    for lp in log_paths:
        if not lp.is_file():
            continue
        text = lp.read_text(encoding="utf-8", errors="ignore")
        match = pattern.search(text)
        if match:
            return int(match.group(1)), int(match.group(2))
    return "unknown", "unknown"


def _resolve_effective_inference_config(
    *,
    sub_env: dict[str, str],
    n_ctx: int | None,
    n_gpu_layers: int | None,
    n_threads: int | None,
    n_batch: int | None,
    flash_attn: str | None,
) -> dict[str, Any]:
    """Resolve effective RuntimeConfig using the exact runtime_config_from_environment() flow."""
    effective_cfg = runtime_config_from_environment(sub_env)
    explicit_n_batch = n_batch if n_batch is not None else sub_env.get("AUTHENTIQ_N_BATCH")
    if effective_cfg.n_batch is not None:
        n_batch_value: int | str = effective_cfg.n_batch
        n_batch_source = (
            "explicit_cli_or_env"
            if explicit_n_batch is not None
            else "runtime_config_llama_cpp_default"
        )
        n_batch_note = (
            "Explicitly set via CLI/AUTHENTIQ_N_BATCH."
            if explicit_n_batch is not None
            else "Resolved by RuntimeConfig._validate_runtime_config() default for backend='llama_cpp'."
        )
    else:
        n_batch_value = "unknown"
        n_batch_source = "unset"
        n_batch_note = (
            f"n_batch is not set for backend='{effective_cfg.backend}' "
            "(RuntimeConfig only defaults n_batch when backend='llama_cpp')."
        )

    probe = probe_llama_cpp_environment() if effective_cfg.backend == "llama_cpp" else {}
    return {
        "n_ctx": effective_cfg.n_ctx,
        "n_gpu_layers": effective_cfg.n_gpu_layers,
        "n_threads": effective_cfg.n_threads,
        "n_batch": n_batch_value,
        "n_batch_source": n_batch_source,
        "n_batch_note": n_batch_note,
        "flash_attn": effective_cfg.flash_attn,
        "raw_cli_or_env": {
            "n_ctx": n_ctx if n_ctx is not None else sub_env.get("AUTHENTIQ_N_CTX"),
            "n_gpu_layers": n_gpu_layers if n_gpu_layers is not None else sub_env.get("AUTHENTIQ_N_GPU_LAYERS"),
            "n_threads": n_threads if n_threads is not None else sub_env.get("AUTHENTIQ_N_THREADS"),
            "n_batch": explicit_n_batch,
            "flash_attn": flash_attn if flash_attn is not None else sub_env.get("AUTHENTIQ_FLASH_ATTN"),
        },
        "gpu_offload": {
            "requested_n_gpu_layers": effective_cfg.n_gpu_layers,
            "supports_gpu_offload": probe.get("supports_gpu_offload"),
            "offloaded_layers": "unknown",
            "total_layers": "unknown",
            "offload_status_note": (
                "n_gpu_layers=-1 requests offloading all layers, and llama_supports_gpu_offload() "
                "reports CUDA capability, but actual offloaded/total layer counts are 'unknown' "
                "because LlamaCppRuntime initializes Llama(..., verbose=False) and does not emit "
                "tensor-load layer counts."
                if effective_cfg.backend == "llama_cpp"
                else "Not applicable for mock backend."
            ),
        },
    }


def _extract_scripted_turn_count(script_path: Path) -> int | None:
    try:
        data = json.loads(script_path.read_text(encoding="utf-8"))
        turns = data.get("turns")
        if isinstance(turns, list):
            return len(turns)
    except (OSError, ValueError):
        pass
    return None


def _extract_calls_from_transcript(transcript_path: Path) -> list[dict[str, Any]]:
    if not transcript_path.is_file():
        return []
    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    calls = data.get("calls", [])
    return [c for c in calls if isinstance(c, dict)]


def run_benchmark(
    *,
    candidates: list[str],
    runtime_backend: str,
    model_path: str | None,
    mode: str,
    script_path: Path,
    job_description_path: Path,
    out_dir: Path,
    n_ctx: int | None,
    n_gpu_layers: int | None,
    n_threads: int | None,
    n_batch: int | None,
    flash_attn: str | None,
    sample_interval_s: float,
) -> dict[str, Any]:
    """Execute full 7-method harness efficiency benchmark and persist JSON + Markdown."""
    if runtime_backend == "llama_cpp" and not model_path:
        raise ValueError("--model-path is required when --runtime llama_cpp is selected.")

    out_dir.mkdir(parents=True, exist_ok=True)
    harness_runs_dir = out_dir / "harness_runs"
    logs_dir = out_dir / "logs"
    harness_runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    sub_env = _build_subprocess_env(
        runtime_backend=runtime_backend,
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        n_batch=n_batch,
        flash_attn=flash_attn,
    )
    inference_config = _resolve_effective_inference_config(
        sub_env=sub_env,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        n_batch=n_batch,
        flash_attn=flash_attn,
    )
    env_meta = collect_environment_metadata(
        runtime_backend=runtime_backend,
        model_path=model_path,
        inference_config=inference_config,
    )
    class_spec = f"{COPILOT_PATH}:AuthentIQCopilot"

    method_timings: dict[str, list[float]] = {m: [] for m in ALL_SEVEN_METHODS}
    candidate_records: list[dict[str, Any]] = []
    valid_run_dirs_for_rank: list[Path] = []

    for cand_id in candidates:
        cand_dir = STARTER_KIT_DIR / "candidates" / cand_id
        if not cand_dir.is_dir():
            raise FileNotFoundError(f"Candidate directory not found: {cand_dir}")
        run_out = harness_runs_dir / cand_id
        log_path = logs_dir / f"{cand_id}_run.log"
        cmd = [
            sys.executable,
            "-m",
            "harness",
            "run",
            "--class",
            class_spec,
            "--candidate",
            str(cand_dir),
            "--mode",
            mode,
            "--script",
            str(script_path),
            "--job-description",
            str(job_description_path),
            "--out",
            str(run_out),
        ]
        _log(f"Running harness interview for {cand_id} ({runtime_backend})...")
        exit_code, wall_s, resources = _run_monitored_subprocess(
            cmd, env=sub_env, log_path=log_path, sample_interval_s=sample_interval_s
        )
        calls = _extract_calls_from_transcript(run_out / "transcript.json")
        per_method_calls: dict[str, list[float]] = {m: [] for m in ALL_SEVEN_METHODS if m != "rank"}
        call_errors: list[dict[str, Any]] = []
        for call in calls:
            m_name = str(call.get("method", ""))
            sec = call.get("seconds")
            if m_name in per_method_calls and isinstance(sec, (int, float)):
                per_method_calls[m_name].append(float(sec))
                method_timings[m_name].append(float(sec))
            if call.get("error") is not None:
                call_errors.append({"method": m_name, "error": call.get("error")})

        validation = {}
        val_path = run_out / "validation.json"
        if val_path.is_file():
            validation = json.loads(val_path.read_text(encoding="utf-8"))
        latency_file = {}
        lat_path = run_out / "latency.json"
        if lat_path.is_file():
            latency_file = json.loads(lat_path.read_text(encoding="utf-8"))

        if (run_out / "report.json").is_file() and exit_code == 0:
            valid_run_dirs_for_rank.append(run_out)

        candidate_records.append(
            {
                "candidate_id": cand_id,
                "exit_code": exit_code,
                "wall_seconds": wall_s,
                "valid": bool(validation.get("valid", False)),
                "violations": latency_file.get("violations", []),
                "call_errors": call_errors,
                "preparation_start_seconds": per_method_calls["start"][0] if per_method_calls["start"] else None,
                "suggest_calls_seconds": per_method_calls["suggest"],
                "record_calls_seconds": per_method_calls["record"],
                "method_stats": {m: compute_latency_stats(vals) for m, vals in per_method_calls.items()},
                "resources": resources,
                "run_dir": str(run_out),
                "log_path": str(log_path),
            }
        )

    # Measure 7th method: rank() using multiple valid candidate reports.
    rank_record: dict[str, Any] = {
        "executed": False,
        "candidate_count": len(valid_run_dirs_for_rank),
        "reason": None,
    }
    if len(valid_run_dirs_for_rank) >= 2:
        rank_out = harness_runs_dir / "ranking"
        rank_log = logs_dir / "ranking.log"
        cmd_rank = [
            sys.executable,
            "-m",
            "harness",
            "rank",
            "--class",
            class_spec,
            "--out",
            str(rank_out),
            "--runs",
            *[str(p) for p in valid_run_dirs_for_rank],
        ]
        _log(f"Running harness rank across {len(valid_run_dirs_for_rank)} candidate reports...")
        rank_exit, rank_wall_s, rank_resources = _run_monitored_subprocess(
            cmd_rank, env=sub_env, log_path=rank_log, sample_interval_s=sample_interval_s
        )
        rank_calls = _extract_calls_from_transcript(rank_out / "transcript.json")
        rank_secs = [
            float(c["seconds"])
            for c in rank_calls
            if c.get("method") == "rank" and isinstance(c.get("seconds"), (int, float))
        ]
        method_timings["rank"].extend(rank_secs)
        rank_val = {}
        if (rank_out / "validation.json").is_file():
            rank_val = json.loads((rank_out / "validation.json").read_text(encoding="utf-8"))
        rank_record = {
            "executed": True,
            "exit_code": rank_exit,
            "valid": bool(rank_val.get("valid", False)),
            "wall_seconds": rank_wall_s,
            "rank_call_seconds": rank_secs,
            "candidate_count": len(valid_run_dirs_for_rank),
            "candidates_ranked": [p.name for p in valid_run_dirs_for_rank],
            "resources": rank_resources,
            "run_dir": str(rank_out),
            "log_path": str(rank_log),
        }
    else:
        rank_record["reason"] = "fewer_than_2_valid_candidate_reports"

    all_peak_rss = [
        r["resources"]["ram"]["peak_rss_mb"]
        for r in candidate_records
        if r["resources"]["ram"]["peak_rss_mb"] is not None
    ]
    if rank_record.get("executed") and rank_record["resources"]["ram"]["peak_rss_mb"] is not None:
        all_peak_rss.append(rank_record["resources"]["ram"]["peak_rss_mb"])

    all_peak_vram = [
        r["resources"]["vram"]["peak_used_vram_mb"]
        for r in candidate_records
        if r["resources"]["vram"]["peak_used_vram_mb"] is not None
    ]
    if rank_record.get("executed") and rank_record["resources"]["vram"]["peak_used_vram_mb"] is not None:
        all_peak_vram.append(rank_record["resources"]["vram"]["peak_used_vram_mb"])

    # Update GPU offload layer counts if any run log emitted llama.cpp tensor-load details.
    if runtime_backend == "llama_cpp":
        offloaded, total = _parse_gpu_offload_from_logs(
            [Path(r["log_path"]) for r in candidate_records if r.get("log_path")]
        )
        env_meta["inference_config"]["gpu_offload"]["offloaded_layers"] = offloaded
        env_meta["inference_config"]["gpu_offload"]["total_layers"] = total
        if isinstance(offloaded, int) and isinstance(total, int):
            env_meta["inference_config"]["gpu_offload"]["offload_status_note"] = (
                f"Observed {offloaded}/{total} layers offloaded to GPU in runtime logs."
            )

    scripted_turns = _extract_scripted_turn_count(script_path)
    summary_payload: dict[str, Any] = {
        "benchmark_version": "1.1",
        "environment": env_meta,
        "harness_config": {
            "mode": mode,
            "script_path": str(script_path),
            "job_description_path": str(job_description_path),
            "candidates": candidates,
            "sample_interval_s": sample_interval_s,
            "interview_scope": {
                "scripted_turns_per_candidate": scripted_turns,
                "max_protocol_turns": 10,
                "is_full_10_turn_interview": scripted_turns == 10 if scripted_turns is not None else False,
                "note": (
                    f"Each candidate executed {scripted_turns} scripted interview turns "
                    f"({script_path.name}); this is not a complete 10-question interview benchmark."
                    if scripted_turns is not None and scripted_turns < 10
                    else f"Scripted turns per candidate: {scripted_turns}."
                ),
            },
        },
        "aggregate_methods": {m: compute_latency_stats(method_timings[m]) for m in ALL_SEVEN_METHODS},
        "preparation_start_per_candidate": {
            r["candidate_id"]: r["preparation_start_seconds"] for r in candidate_records
        },
        "suggestion_calls_per_candidate": {
            r["candidate_id"]: r["suggest_calls_seconds"] for r in candidate_records
        },
        "answer_evaluation_record_per_candidate": {
            r["candidate_id"]: r["record_calls_seconds"] for r in candidate_records
        },
        "aggregate_resources": {
            "peak_rss_mb": max(all_peak_rss) if all_peak_rss else None,
            "peak_used_vram_mb": max(all_peak_vram) if all_peak_vram else None,
            "vram_scope": "total_gpu_device_used" if all_peak_vram else "unavailable",
            "vram_scope_note": (
                "Measured via nvidia-smi memory.used (device-wide total GPU memory in use, "
                "not isolated per-process VRAM)."
                if all_peak_vram
                else "No NVIDIA GPU VRAM samples recorded."
            ),
        },
        "candidates": candidate_records,
        "ranking": rank_record,
        "prior_reference_notes": {
            "verified_e2e_20270101_211642": (
                "Not present in local workspace; prior T4 numbers (commit 9839c65) "
                "cannot be verified from local transcripts and are not merged into measured results."
            ),
            "e04_deadline_overruns": (
                "This benchmark measures full-harness method latency and resource usage; "
                "it does not claim the 32/200 E-04 isolated inference deadline overruns disappeared."
            ),
        },
    }

    json_path = out_dir / "efficiency_benchmark.json"
    md_path = out_dir / "EFFICIENCY_REPORT.md"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(summary_payload), encoding="utf-8")
    return summary_payload


def _fmt_num(val: float | int | None, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return f"{val}{suffix}"
    return f"{val:.4f}{suffix}"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a submission-ready Markdown efficiency report from *payload*."""
    env = payload["environment"]
    model = env["model"]
    cfg = env["inference_config"]
    deps = env["dependencies"]
    git_info = env["git"]
    agg = payload["aggregate_methods"]
    res_agg = payload["aggregate_resources"]
    rank_rec = payload["ranking"]

    gpu_offload = cfg.get("gpu_offload", {})
    scope_info = payload.get("harness_config", {}).get("interview_scope", {})
    lines: list[str] = [
        "# AuthentIQ — Complete 7-Method Harness Efficiency Report",
        "",
        f"> **Runtime Classification:** `{model['runtime_label']}` (`runtime_backend={model['runtime_backend']}`). "
        + (
            "Executed with real local GGUF inference."
            if model["runtime_backend"] == "llama_cpp"
            else "Executed with `MockLLMRuntime` on CPU (local baseline; not a real T4 GGUF measurement)."
        ),
        "",
        f"> **Interview Scope:** {scope_info.get('note', 'Scripted turn scope not recorded.')}",
        "",
        "## 1. Environment, Model & Configuration",
        "",
        f"- **Timestamp (UTC):** `{env['timestamp_utc']}`",
        f"- **Git Commit:** `{git_info.get('commit')}` (dirty=`{git_info.get('dirty')}`)",
        f"- **OS / Platform:** `{env['platform']}` (`{env['machine']}`, CPUs=`{env['cpu_count']}`)",
        f"- **Host Total RAM:** `{env.get('host_ram_total_mb')}` MiB",
        f"- **GPU:** `{env['gpu']['name']}` (`{env['gpu']['total_vram_mb']}` MiB)" if env.get("gpu") else "- **GPU:** `None detected (CPU-only)`",
        f"- **Python:** `{env['python_version']}`",
        f"- **Model Path / Size:** `{model.get('model_path')}` (`{model.get('model_size_bytes')}` bytes)",
        f"- **Effective Inference Config:** `n_ctx={cfg.get('n_ctx')}`, `n_gpu_layers={cfg.get('n_gpu_layers')}`, `n_threads={cfg.get('n_threads')}`, `n_batch={cfg.get('n_batch')}` (`source={cfg.get('n_batch_source')}`), `flash_attn={cfg.get('flash_attn')}`",
        f"- **`n_batch` Note:** {cfg.get('n_batch_note')}",
        f"- **GPU Offload Status:** `requested_n_gpu_layers={gpu_offload.get('requested_n_gpu_layers')}`, `supports_gpu_offload={gpu_offload.get('supports_gpu_offload')}`, `offloaded_layers={gpu_offload.get('offloaded_layers')}`, `total_layers={gpu_offload.get('total_layers')}` — {gpu_offload.get('offload_status_note')}",
        f"- **Dependencies:** `pydantic={deps.get('pydantic')}`, `tree-sitter={deps.get('tree_sitter')}`, `llama-cpp-python={deps.get('llama_cpp_python')}`, `psutil={deps.get('psutil')}`",
        "",
        "## 2. Aggregate Latency Across All Seven Harness Methods",
        "",
        "| Method | Calls | Mean (s) | Median (s) | p95 (s) | Max (s) | Min (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ALL_SEVEN_METHODS:
        st = agg[method]
        lines.append(
            f"| `{method}` | {st['count']} | {_fmt_num(st['mean_seconds'])} | {_fmt_num(st['median_seconds'])} | "
            f"{_fmt_num(st['p95_seconds'])} | {_fmt_num(st['max_seconds'])} | {_fmt_num(st['min_seconds'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Preparation (`start()`), Suggestion (`suggest()`), Answer Evaluation (`record()`), and Ranking (`rank()`)",
            "",
            "| Candidate | Exit | Valid | `start()` (s) | `suggest()` calls (s) | `record()` calls (s) | Peak RSS (MiB) | Peak VRAM (MiB) |",
            "|---|---:|---|---:|---|---|---:|---:|",
        ]
    )
    for rec in payload["candidates"]:
        sugg_str = ", ".join(f"{v:.4f}" for v in rec["suggest_calls_seconds"]) or "N/A"
        rec_str = ", ".join(f"{v:.4f}" for v in rec["record_calls_seconds"]) or "N/A"
        ram_pk = rec["resources"]["ram"]["peak_rss_mb"]
        vram_pk = rec["resources"]["vram"]["peak_used_vram_mb"]
        lines.append(
            f"| `{rec['candidate_id']}` | {rec['exit_code']} | `{rec['valid']}` | "
            f"{_fmt_num(rec['preparation_start_seconds'])} | `{sugg_str}` | `{rec_str}` | "
            f"{_fmt_num(ram_pk)} | {_fmt_num(vram_pk)} |"
        )

    lines.extend(["", "### Standalone Ranking (`rank()`)", ""])
    if rank_rec.get("executed"):
        rk_ram = rank_rec["resources"]["ram"]
        rk_vram = rank_rec["resources"]["vram"]
        lines.extend(
            [
                f"- **Executed:** `True` (`exit_code={rank_rec['exit_code']}`, `valid={rank_rec['valid']}`)",
                f"- **Candidates Ranked ({rank_rec['candidate_count']}):** `{', '.join(rank_rec['candidates_ranked'])}`",
                f"- **`rank()` Call Latency (s):** `{rank_rec['rank_call_seconds']}` (wall={_fmt_num(rank_rec['wall_seconds'], 's')})",
                f"- **RAM (RSS MiB):** baseline={_fmt_num(rk_ram['baseline_rss_mb'])}, peak={_fmt_num(rk_ram['peak_rss_mb'])}, final={_fmt_num(rk_ram['final_rss_mb'])} (`sampler={rk_ram['sampler']}`)",
                f"- **VRAM (MiB):** baseline={_fmt_num(rk_vram['baseline_used_vram_mb'])}, peak={_fmt_num(rk_vram['peak_used_vram_mb'])}, final={_fmt_num(rk_vram['final_used_vram_mb'])}",
            ]
        )
    else:
        lines.append(f"- **Executed:** `False` (`reason={rank_rec.get('reason')}`)")

    lines.extend(
        [
            "",
            "## 4. Memory & VRAM Summary",
            "",
            f"- **Peak Process RSS across all runs:** `{_fmt_num(res_agg['peak_rss_mb'], ' MiB')}`",
            f"- **Peak Observed Total GPU Used VRAM across all runs (`{res_agg.get('vram_scope')}`):** `{_fmt_num(res_agg['peak_used_vram_mb'], ' MiB')}`",
            f"- **VRAM Measurement Scope:** {res_agg.get('vram_scope_note')}",
            "",
            "## 5. Verification & Scope Notes",
            "",
            f"- **Prior T4 E2E Reference (`verified_e2e_20270101_211642`):** {payload['prior_reference_notes']['verified_e2e_20270101_211642']}",
            f"- **E-04 Deadline Overruns:** {payload['prior_reference_notes']['e04_deadline_overruns']}",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AuthentIQ 7-method harness efficiency benchmark.")
    parser.add_argument(
        "--runtime",
        choices=["llama_cpp", "mock"],
        default="llama_cpp",
        help="Runtime backend (default: llama_cpp for real T4 GGUF; use mock only for local CPU baselines).",
    )
    parser.add_argument("--model-path", default=os.environ.get("AUTHENTIQ_MODEL_PATH"), help="Local GGUF path.")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=[f"candidate_0{i}" for i in range(1, 7)],
        help="Starter-kit candidate folder names (default: candidate_01..candidate_06).",
    )
    parser.add_argument("--mode", choices=["copilot", "ai_only"], default="copilot")
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT_PATH)
    parser.add_argument("--job-description", type=Path, default=DEFAULT_JOB_DESCRIPTION)
    parser.add_argument("--out-dir", type=Path, default=None, help="Fresh output directory (default: runs/efficiency_bench_<ts>).")
    parser.add_argument("--n-ctx", type=int, default=None)
    parser.add_argument("--n-gpu-layers", type=int, default=None)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--n-batch", type=int, default=None)
    parser.add_argument("--flash-attn", default=None)
    parser.add_argument("--sample-interval", type=float, default=0.25, help="RAM/VRAM sampling interval in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (REPO_ROOT / "runs" / f"efficiency_bench_{ts}")
    payload = run_benchmark(
        candidates=list(args.candidates),
        runtime_backend=args.runtime,
        model_path=args.model_path,
        mode=args.mode,
        script_path=args.script,
        job_description_path=args.job_description,
        out_dir=out_dir,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_threads=args.n_threads,
        n_batch=args.n_batch,
        flash_attn=args.flash_attn,
        sample_interval_s=args.sample_interval,
    )
    print(json.dumps({"out_dir": str(out_dir), "aggregate_methods": payload["aggregate_methods"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
