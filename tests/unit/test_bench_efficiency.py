"""Focused tests for scripts/bench_efficiency.py instrumentation and reporting."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import bench_efficiency as be  # noqa: E402


def test_compute_latency_stats_edge_and_normal_cases() -> None:
    empty = be.compute_latency_stats([])
    assert empty["count"] == 0
    assert empty["mean_seconds"] is None
    assert empty["p95_seconds"] is None

    single = be.compute_latency_stats([1.25])
    assert single["count"] == 1
    assert single["mean_seconds"] == 1.25
    assert single["median_seconds"] == 1.25
    assert single["p95_seconds"] is None
    assert single["min_seconds"] == 1.25
    assert single["max_seconds"] == 1.25

    multi = be.compute_latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert multi["count"] == 5
    assert multi["mean_seconds"] == 3.0
    assert multi["median_seconds"] == 3.0
    assert multi["min_seconds"] == 1.0
    assert multi["max_seconds"] == 5.0
    assert multi["p95_seconds"] == pytest.approx(4.8, rel=1e-6)


def test_resource_monitor_samples_continuously_and_non_blockingly(monkeypatch: pytest.MonkeyPatch) -> None:
    rss_values = iter([100.0, 150.0, 225.5, 190.0])
    vram_values = iter([512.0, 1024.0, 4096.0, 2048.0])

    def _fake_rss(_pid: int) -> tuple[float | None, str]:
        try:
            return next(rss_values), "psutil"
        except StopIteration:
            return 190.0, "psutil"

    def _fake_smi() -> dict[str, object]:
        try:
            used = next(vram_values)
        except StopIteration:
            used = 2048.0
        return {
            "gpu_available": True,
            "gpus": [{"name": "Tesla T4", "total_vram_mb": 15360.0, "used_vram_mb": used}],
        }

    monkeypatch.setattr(be, "sample_process_tree_rss_mb", _fake_rss)
    monkeypatch.setattr(be, "query_nvidia_smi", _fake_smi)

    monitor = be.ResourceMonitor(pid=12345, sample_interval_s=0.05)
    monitor.start()
    time.sleep(0.18)
    result = monitor.stop()

    assert result["ram"]["sampler"] == "psutil"
    assert result["ram"]["sample_count"] >= 2
    assert result["ram"]["baseline_rss_mb"] == 100.0
    assert result["ram"]["peak_rss_mb"] == 225.5
    assert result["ram"]["final_rss_mb"] == 190.0

    assert result["vram"]["gpu_available"] is True
    assert result["vram"]["gpu_name"] == "Tesla T4"
    assert result["vram"]["total_vram_mb"] == 15360.0
    assert result["vram"]["baseline_used_vram_mb"] == 512.0
    assert result["vram"]["peak_used_vram_mb"] == 4096.0
    assert result["vram"]["final_used_vram_mb"] == 2048.0


def test_real_llama_cpp_requires_model_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--model-path is required"):
        be.run_benchmark(
            candidates=["candidate_01"],
            runtime_backend="llama_cpp",
            model_path=None,
            mode="copilot",
            script_path=be.DEFAULT_SCRIPT_PATH,
            job_description_path=be.DEFAULT_JOB_DESCRIPTION,
            out_dir=tmp_path / "out",
            n_ctx=None,
            n_gpu_layers=None,
            n_threads=None,
            n_batch=None,
            flash_attn=None,
            sample_interval_s=0.25,
        )


def test_run_benchmark_records_all_seven_methods_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 7-method aggregation, separate rank(), log isolation, and report rendering."""

    def _fake_monitored(
        cmd: list[str], *, env: dict[str, str], log_path: Path, sample_interval_s: float
    ) -> tuple[int, float, dict[str, object]]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("stderr log\n", encoding="utf-8")
        out_idx = cmd.index("--out") + 1
        out_dir = Path(cmd[out_idx])
        out_dir.mkdir(parents=True, exist_ok=True)
        if "run" in cmd:
            calls = [
                {"method": "start", "seconds": 10.0, "error": None},
                {"method": "suggest", "seconds": 0.1, "error": None},
                {"method": "asked", "seconds": 0.2, "error": None},
                {"method": "record", "seconds": 1.5, "error": None},
                {"method": "notes", "seconds": 0.3, "error": None},
                {"method": "report", "seconds": 0.08, "error": None},
            ]
            (out_dir / "report.json").write_text("{}", encoding="utf-8")
            (out_dir / "latency.json").write_text(json.dumps({"violations": []}), encoding="utf-8")
        else:
            assert "rank" in cmd
            calls = [{"method": "rank", "seconds": 0.04, "error": None}]
            (out_dir / "ranking.json").write_text("{}", encoding="utf-8")
        (out_dir / "transcript.json").write_text(json.dumps({"calls": calls}), encoding="utf-8")
        (out_dir / "validation.json").write_text(json.dumps({"valid": True}), encoding="utf-8")
        resources = {
            "ram": {
                "sampler": "psutil",
                "sample_count": 4,
                "baseline_rss_mb": 120.0,
                "peak_rss_mb": 340.0,
                "final_rss_mb": 200.0,
            },
            "vram": {
                "sampler": "nvidia-smi",
                "gpu_available": True,
                "gpu_name": "Tesla T4",
                "total_vram_mb": 15360.0,
                "sample_count": 4,
                "baseline_used_vram_mb": 100.0,
                "peak_used_vram_mb": 5200.0,
                "final_used_vram_mb": 256.0,
            },
        }
        return 0, 12.2, resources

    monkeypatch.setattr(be, "_run_monitored_subprocess", _fake_monitored)

    out_dir = tmp_path / "bench_out"
    payload = be.run_benchmark(
        candidates=["candidate_01", "candidate_02"],
        runtime_backend="mock",
        model_path=None,
        mode="copilot",
        script_path=be.DEFAULT_SCRIPT_PATH,
        job_description_path=be.DEFAULT_JOB_DESCRIPTION,
        out_dir=out_dir,
        n_ctx=8192,
        n_gpu_layers=-1,
        n_threads=4,
        n_batch=512,
        flash_attn="true",
        sample_interval_s=0.1,
    )

    for method in be.ALL_SEVEN_METHODS:
        assert payload["aggregate_methods"][method]["count"] >= 1
    assert payload["ranking"]["executed"] is True
    assert payload["ranking"]["candidate_count"] == 2
    assert payload["aggregate_resources"]["peak_rss_mb"] == 340.0
    assert payload["aggregate_resources"]["peak_used_vram_mb"] == 5200.0
    assert payload["aggregate_resources"]["vram_scope"] == "total_gpu_device_used"
    assert payload["harness_config"]["interview_scope"]["scripted_turns_per_candidate"] == 3
    assert payload["harness_config"]["interview_scope"]["is_full_10_turn_interview"] is False
    assert (out_dir / "efficiency_benchmark.json").is_file()
    report_md = (out_dir / "EFFICIENCY_REPORT.md").read_text(encoding="utf-8")
    assert "`rank`" in report_md
    assert "mock_cpu_baseline" in report_md
    assert "total_gpu_device_used" in report_md
    assert "3 scripted interview turns" in report_md
    assert (out_dir / "logs" / "candidate_01_run.log").is_file()
    assert not (out_dir / "harness_runs" / "candidate_01" / "candidate_01_run.log").exists()


def test_effective_inference_config_resolves_n_batch_and_offload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(be, "probe_llama_cpp_environment", lambda: {"supports_gpu_offload": True})
    sub_env_llama = be._build_subprocess_env(  # noqa: SLF001
        runtime_backend="llama_cpp",
        model_path="/tmp/fake.gguf",
        n_ctx=4096,
        n_gpu_layers=-1,
        n_threads=None,
        n_batch=None,
        flash_attn="true",
    )
    cfg_llama = be._resolve_effective_inference_config(  # noqa: SLF001
        sub_env=sub_env_llama,
        n_ctx=4096,
        n_gpu_layers=-1,
        n_threads=None,
        n_batch=None,
        flash_attn="true",
    )
    assert cfg_llama["n_batch"] == 512
    assert cfg_llama["n_batch_source"] == "runtime_config_llama_cpp_default"
    assert cfg_llama["gpu_offload"]["requested_n_gpu_layers"] == -1
    assert cfg_llama["gpu_offload"]["supports_gpu_offload"] is True
    assert cfg_llama["gpu_offload"]["offloaded_layers"] == "unknown"
    assert cfg_llama["gpu_offload"]["total_layers"] == "unknown"

    sub_env_mock = be._build_subprocess_env(  # noqa: SLF001
        runtime_backend="mock",
        model_path=None,
        n_ctx=None,
        n_gpu_layers=None,
        n_threads=None,
        n_batch=None,
        flash_attn=None,
    )
    cfg_mock = be._resolve_effective_inference_config(  # noqa: SLF001
        sub_env=sub_env_mock,
        n_ctx=None,
        n_gpu_layers=None,
        n_threads=None,
        n_batch=None,
        flash_attn=None,
    )
    assert cfg_mock["n_batch"] == "unknown"
    assert cfg_mock["n_batch_source"] == "unset"

    log_file = tmp_path / "run.log"
    log_file.write_text("llm_load_tensors: offloaded 29/29 layers to GPU\n", encoding="utf-8")
    assert be._parse_gpu_offload_from_logs([log_file]) == (29, 29)  # noqa: SLF001
    assert be._parse_gpu_offload_from_logs([tmp_path / "missing.log"]) == ("unknown", "unknown")  # noqa: SLF001
