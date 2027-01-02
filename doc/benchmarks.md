# AuthentIQ — Real Tesla T4 Benchmark Report (Priority 1 / DEL-2)

## 1. Benchmark Objective and Execution Environment

This report is the canonical benchmark record for `AuthentIQCopilot` across all seven official `starter-kit/harness` methods using real quantized local GGUF inference on an NVIDIA Tesla T4 GPU. All six starter-kit candidates (`candidate_01`–`candidate_06`) were executed end-to-end in `copilot` mode with a 3-turn scripted interview workload (`starter-kit/examples/scripts/demo_script.json`), followed by standalone multi-candidate ranking (`harness rank`) against the shared job description (`starter-kit/ranking/job_description.md`).

- **Benchmark Run ID:** `efficiency_t4_20270102_074504`
- **Timestamp (UTC):** `2027-01-02T07:45:05.645980+00:00`
- **Benchmark Version:** `1.1` (`scripts/bench_efficiency.py`)
- **Git Commit:** `905c8a80abaa1d8b36b1884df2f542ecebe0066a` (`dirty=True`)
- **Hardware:** NVIDIA Tesla T4 (`15,360 MiB` VRAM), `x86_64`, 4 CPUs, `32,098.8 MiB` Host RAM
- **Python & Dependencies:** `Python 3.12.3`, `pydantic=2.14.4`, `tree-sitter=0.27.0`, `llama-cpp-python=0.3.38`, `psutil=7.2.2`, `pytest=9.2.0`
- **Workload Scope:** `6` candidates × `3` scripted interview turns (`copilot` mode) + `1` standalone `rank()` call *(3-turn scripted workload, not a 10-question interview)*

**Supporting Raw Evidence:**
- Machine-readable JSON: [efficiency_benchmark.json](../artifacts/validation/priority1/efficiency_benchmark.json)
- Console execution log: [benchmark_console.log](../artifacts/validation/priority1/benchmark_console.log)
- Auto-generated tool report: [EFFICIENCY_REPORT.md](../artifacts/validation/priority1/EFFICIENCY_REPORT.md)

---

## 2. Real Model and Inference Configuration

- **Model:** `Qwen2.5-7B-Instruct` (`Q4_K_M` GGUF, `3,993,201,344` bytes)
- **Backend:** `llama.cpp` / `llama-cpp-python==0.3.38` (`runtime_label="real_gguf"`)
- **Effective Inference Configuration (resolved via `runtime_config_from_environment()`):**
  - `n_ctx = 4096`
  - `n_gpu_layers = -1` (all layers requested for GPU offload)
  - `n_batch = 512` (`n_batch_source = runtime_config_llama_cpp_default`)
  - `flash_attn = true`
  - `supports_gpu_offload = true` (`llama_supports_gpu_offload()`)

*(Note: `LlamaCppRuntime` initializes `Llama(..., verbose=False)`, so exact per-layer tensor offload counts are recorded as `"unknown"` rather than inferred.)*

---

## 3. All Seven Harness Method Measurements

All seven official harness methods were measured directly from `transcript.json` across the 6 candidate runs and standalone ranking:

| Harness Method | Calls | Mean (s) | Median (s) | P95 (s) | Max (s) | Min (s) | Official Limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `start` | 6 | 127.7748 | 133.4807 | 138.4474 | 139.0025 | 103.5000 | 600 s |
| `suggest` | 18 | 0.0005 | 0.0005 | 0.0007 | 0.0009 | 0.0003 | 20 s |
| `asked` | 18 | 0.0006 | 0.0006 | 0.0007 | 0.0009 | 0.0005 | 20 s |
| `record` | 18 | 4.1445 | 3.7833 | 5.0539 | 5.2020 | 3.0397 | 20 s |
| `notes` | 18 | 0.0088 | 0.0092 | 0.0121 | 0.0193 | 0.0038 | 20 s |
| `report` | 6 | 0.0960 | 0.0899 | 0.1128 | 0.1144 | 0.0862 | 20 s |
| `rank` | 1 | 0.4442 | 0.4442 | N/A | 0.4442 | 0.4442 | 600 s |

---

## 4. Per-Candidate Preparation, Turn Latency & Resources

| Candidate | Exit | Valid | `start()` (s) | `record()` Calls (s) | Peak RSS (MiB) | Peak Device VRAM (MiB) |
|---|---:|---|---:|---|---:|---:|
| `candidate_01` | 0 | `True` | 134.2593 | `5.0265, 5.2020, 3.6611` | 4935.2150 | 2485.0000 |
| `candidate_02` | 0 | `True` | 132.7021 | `3.7560, 3.5406, 5.0277` | 4935.2930 | 2485.0000 |
| `candidate_03` | 0 | `True` | 136.7821 | `4.9256, 3.4810, 4.7464` | 4935.3790 | 2485.0000 |
| `candidate_04` | 0 | `True` | 103.5000 | `3.8106, 3.6397, 5.0277` | 4935.1880 | 2485.0000 |
| `candidate_05` | 0 | `True` | 120.4031 | `3.0397, 3.1493, 4.6196` | 4935.2580 | 2485.0000 |
| `candidate_06` | 0 | `True` | 139.0025 | `3.6867, 3.2352, 5.0255` | 4935.2300 | 2485.0000 |

- **Preparation (`start()`):** Mean **127.775 s** (max **139.002 s**), completing within **23.2%** of the `600 s` limit.
- **Interactive Turn (`record()`):** Mean **4.144 s** (max **5.202 s**), completing within **26.0%** of the `20 s` limit.
- **Standalone Ranking (`rank()`):** `0.444212 s` (`wall=0.5828 s`), `0` LLM calls, `36.602 MiB` peak RSS, `3.0 MiB` device VRAM.

---

## 5. RAM and VRAM Summary

- **Peak Process RSS (`psutil`):** **4,935.379 MiB** (`~4.82 GiB`), well within the `30 GB` host RAM budget.
- **Peak Device-Wide Used VRAM (`nvidia-smi`):** **2,485.0 MiB** (`~2.43 GiB`) out of `15,360 MiB` total T4 VRAM (`~16.2%` utilization; `vram_scope = "total_gpu_device_used"`).

---

## 6. Historical Isolated `MT-05` Optimization Benchmarks (Stage 4E)

Prior to Priority 1, isolated `MT-05` (`decision_label`) benchmarks on Kaggle Tesla T4 (`Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`) established the `n_batch=512` / `flash_attn=true` and compact-schema settings (`12/12` schema-valid, `3` decisions/call, `2` calls reported per config):

| Repository | `B128 / Flash Attn OFF` | `B512 / Flash Attn OFF` | `B128 / Flash Attn ON` |
|---|---:|---:|---:|
| **`Selfchat`** | `7.59 s` avg | `7.24 s` avg | `7.20 s` avg |
| **`Tlawng Raft`** | `7.89 s` avg | `7.47 s` avg | `7.50 s` avg |

*(Raw Stage 4E Kaggle logs are not stored locally; see [engineering_log.md](archive/engineering_log.md) Entry `L-0036`.)*

---

## 7. Summary & Verification Boundaries

On real NVIDIA Tesla T4 hardware with `Qwen2.5-7B-Instruct Q4_K_M` (`n_ctx=4096`, `n_batch=512`, `flash_attn=true`), AuthentIQ executed all seven official harness methods across all six sample candidates with **zero errors**, **zero latency violations**, sub-second deterministic ranking (`0.444 s`), `record()` under `5.21 s`, `start()` under `139.01 s`, peak RSS `~4.82 GiB`, and peak device VRAM `~2.43 GiB`. As noted in `efficiency_benchmark.json`, this benchmark measures full-harness latency and resource usage on a 3-turn scripted workload and does not override earlier isolated `E-04` (`32/200`) deadline-overrun notes.
