# AuthentIQ — Complete 7-Method Harness Efficiency Report

> **Runtime Classification:** `real_gguf` (`runtime_backend=llama_cpp`). Executed with real local GGUF inference.

> **Interview Scope:** Each candidate executed 3 scripted interview turns (demo_script.json); this is not a complete 10-question interview benchmark.

## 1. Environment, Model & Configuration

- **Timestamp (UTC):** `2027-01-02T07:45:05.645980+00:00`
- **Git Commit:** `905c8a80abaa1d8b36b1884df2f542ecebe0066a` (dirty=`True`)
- **OS / Platform:** `Linux-6.18.67+-x86_64-with-glibc2.39` (`x86_64`, CPUs=`4`)
- **Host Total RAM:** `32098.8` MiB
- **GPU:** `Tesla T4` (`15360.0` MiB)
- **Python:** `3.12.3`
- **Model Path / Size:** `/kaggle/working/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` (`3993201344` bytes)
- **Effective Inference Config:** `n_ctx=4096`, `n_gpu_layers=-1`, `n_threads=None`, `n_batch=512` (`source=runtime_config_llama_cpp_default`), `flash_attn=True`
- **`n_batch` Note:** Resolved by RuntimeConfig._validate_runtime_config() default for backend='llama_cpp'.
- **GPU Offload Status:** `requested_n_gpu_layers=-1`, `supports_gpu_offload=True`, `offloaded_layers=unknown`, `total_layers=unknown` — n_gpu_layers=-1 requests offloading all layers, and llama_supports_gpu_offload() reports CUDA capability, but actual offloaded/total layer counts are 'unknown' because LlamaCppRuntime initializes Llama(..., verbose=False) and does not emit tensor-load layer counts.
- **Dependencies:** `pydantic=2.14.4`, `tree-sitter=0.27.0`, `llama-cpp-python=0.3.38`, `psutil=7.2.2`

## 2. Aggregate Latency Across All Seven Harness Methods

| Method | Calls | Mean (s) | Median (s) | p95 (s) | Max (s) | Min (s) |
|---|---:|---:|---:|---:|---:|---:|
| `start` | 6 | 127.7748 | 133.4807 | 138.4474 | 139.0025 | 103.5000 |
| `suggest` | 18 | 0.0005 | 0.0005 | 0.0007 | 0.0009 | 0.0003 |
| `asked` | 18 | 0.0006 | 0.0006 | 0.0007 | 0.0009 | 0.0005 |
| `record` | 18 | 4.1445 | 3.7833 | 5.0539 | 5.2020 | 3.0397 |
| `notes` | 18 | 0.0088 | 0.0092 | 0.0121 | 0.0193 | 0.0038 |
| `report` | 6 | 0.0960 | 0.0899 | 0.1128 | 0.1144 | 0.0862 |
| `rank` | 1 | 0.4442 | 0.4442 | N/A | 0.4442 | 0.4442 |

## 3. Preparation (`start()`), Suggestion (`suggest()`), Answer Evaluation (`record()`), and Ranking (`rank()`)

| Candidate | Exit | Valid | `start()` (s) | `suggest()` calls (s) | `record()` calls (s) | Peak RSS (MiB) | Peak VRAM (MiB) |
|---|---:|---|---:|---|---|---:|---:|
| `candidate_01` | 0 | `True` | 134.2593 | `0.0005, 0.0009, 0.0003` | `5.0265, 5.2020, 3.6611` | 4935.2150 | 2485.0000 |
| `candidate_02` | 0 | `True` | 132.7021 | `0.0005, 0.0003, 0.0005` | `3.7560, 3.5406, 5.0277` | 4935.2930 | 2485.0000 |
| `candidate_03` | 0 | `True` | 136.7821 | `0.0007, 0.0003, 0.0005` | `4.9256, 3.4810, 4.7464` | 4935.3790 | 2485.0000 |
| `candidate_04` | 0 | `True` | 103.5000 | `0.0006, 0.0004, 0.0006` | `3.8106, 3.6397, 5.0277` | 4935.1880 | 2485.0000 |
| `candidate_05` | 0 | `True` | 120.4031 | `0.0005, 0.0003, 0.0005` | `3.0397, 3.1493, 4.6196` | 4935.2580 | 2485.0000 |
| `candidate_06` | 0 | `True` | 139.0025 | `0.0006, 0.0003, 0.0005` | `3.6867, 3.2352, 5.0255` | 4935.2300 | 2485.0000 |

### Standalone Ranking (`rank()`)

- **Executed:** `True` (`exit_code=0`, `valid=True`)
- **Candidates Ranked (6):** `candidate_01, candidate_02, candidate_03, candidate_04, candidate_05, candidate_06`
- **`rank()` Call Latency (s):** `[0.444212]` (wall=0.5828s)
- **RAM (RSS MiB):** baseline=12.2070, peak=36.6020, final=36.6020 (`sampler=psutil`)
- **VRAM (MiB):** baseline=3.0000, peak=3.0000, final=3.0000

## 4. Memory & VRAM Summary

- **Peak Process RSS across all runs:** `4935.3790 MiB`
- **Peak Observed Total GPU Used VRAM across all runs (`total_gpu_device_used`):** `2485.0000 MiB`
- **VRAM Measurement Scope:** Measured via nvidia-smi memory.used (device-wide total GPU memory in use, not isolated per-process VRAM).

## 5. Verification & Scope Notes

- **Prior T4 E2E Reference (`verified_e2e_20270101_211642`):** Not present in local workspace; prior T4 numbers (commit 9839c65) cannot be verified from local transcripts and are not merged into measured results.
- **E-04 Deadline Overruns:** This benchmark measures full-harness method latency and resource usage; it does not claim the 32/200 E-04 isolated inference deadline overruns disappeared.
