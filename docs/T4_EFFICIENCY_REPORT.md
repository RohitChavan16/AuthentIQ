# AuthentIQ — Real Tesla T4 7-Method Efficiency Benchmark Report (Priority 1 / DEL-2)

## 1. Benchmark Objective and Execution Environment

This report documents the full seven-method `starter-kit/harness` efficiency benchmark of `AuthentIQCopilot` using real quantized local GGUF inference on an NVIDIA Tesla T4 GPU. All six starter-kit candidates (`candidate_01`–`candidate_06`) were executed end-to-end in `copilot` mode with a 3-turn scripted interview workload (`starter-kit/examples/scripts/demo_script.json`), followed by standalone multi-candidate ranking (`harness rank`) against the shared job description (`starter-kit/ranking/job_description.md`).

- **Benchmark Run ID:** `efficiency_t4_20270102_074504`
- **Kaggle Output Directory:** `/kaggle/working/authentiq_results/efficiency_t4_20270102_074504`
- **Benchmark Version:** `1.1` (`scripts/bench_efficiency.py`)
- **Git Commit:** `905c8a80abaa1d8b36b1884df2f542ecebe0066a`
- **Hardware:** NVIDIA Tesla T4 (`15,360 MiB` VRAM)
- **Python:** `3.12.3`
- **Workload:** `6` candidates × `3` scripted interview turns (`copilot` mode) + `1` standalone `rank()` call (3-turn scripted benchmark, not a 10-question interview)

---

## 2. Real Model and Inference Configuration

- **Model:** `Qwen2.5-7B-Instruct` (`Q4_K_M` GGUF)
- **Backend:** `llama.cpp` / `llama-cpp-python==0.3.38`
- **Effective Inference Configuration:**
  - `n_ctx = 4096`
  - `n_gpu_layers = -1` (all layers requested for GPU offload)
  - `n_batch = 512` (`n_batch_source = runtime_config_llama_cpp_default`, resolved via `runtime_config_from_environment()`)
  - `flash_attn = true`
  - `supports_gpu_offload = true` (`llama_supports_gpu_offload()`)

*(Note: `LlamaCppRuntime` initializes `Llama(..., verbose=False)`, so exact per-layer tensor offload counts are not emitted in runtime logs.)*

---

## 3. All Seven Harness Method Measurements

All seven official harness methods were measured directly from `transcript.json` across the 6 candidate runs and standalone ranking:

| Harness Method | Calls | Mean (s) | P95 (s) | Maximum (s) | Official Limit |
|---|---:|---:|---:|---:|---:|
| `start` | 6 | 127.775 | 138.447 | 139.002 | 600 s |
| `suggest` | 18 | 0.000490 | 0.000711 | 0.000893 | 20 s |
| `asked` | 18 | 0.000592 | 0.000686 | 0.000942 | 20 s |
| `record` | 18 | 4.144 | 5.054 | 5.202 | 20 s |
| `notes` | 18 | 0.008767 | 0.012098 | 0.019261 | 20 s |
| `report` | 6 | 0.096039 | 0.112797 | 0.114378 | 20 s |
| `rank` | 1 | 0.444212 | N/A | 0.444212 | 600 s |

---

## 4. Candidate Preparation Performance (`start()`)

Preparation includes model initialization, static repository/Git intelligence (`GitBatchBlobReader` + Tree-sitter + `MT-05`), resume claim extraction/verification (`MT-01`–`MT-03`), JD extraction (`MT-04`), and anchored question-pool construction:

| Candidate | `start()` Duration (s) |
|---|---:|
| `candidate_01` | 134.259 |
| `candidate_02` | 132.702 |
| `candidate_03` | 136.782 |
| `candidate_04` | 103.500 |
| `candidate_05` | 120.403 |
| `candidate_06` | 139.002 |

Mean preparation time is **127.775 s** (max **139.002 s**), completing within **23.2%** of the `600 s` `start()` limit.

---

## 5. Interactive Turn & Report-Generation Performance

- **Answer Evaluation (`record()`):** Across `18` calls (`6` candidates × `3` turns), mean latency was **4.144 s**, P95 **5.054 s**, and maximum **5.202 s** — well within the `20 s` per-call limit (~`26%` of budget at max).
- **Suggestion (`suggest()`):** `18` calls, mean **0.000490 s** (max **0.000893 s**).
- **Question Classification (`asked()`):** `18` calls, mean **0.000592 s** (max **0.000942 s**).
- **Notes (`notes()`):** `18` calls, mean **0.008767 s** (max **0.019261 s**).
- **Report Generation (`report()`):** `6` calls, mean **0.096039 s** (max **0.114378 s**).

---

## 6. Candidate Ranking Performance (`rank()`)

- **Executed:** Standalone `harness rank` across all `6` completed candidate reports against `starter-kit/ranking/job_description.md`.
- **Ranking Latency:** **0.444212 s** (`< 0.1%` of the `600 s` limit), using AuthentIQ's zero-LLM deterministic Pareto + Tarjan SCC + Kahn topological sort ranker.

---

## 7. RAM and VRAM Measurements

Resource usage was sampled continuously in a non-blocking background thread throughout execution:

- **Peak Process RSS (`psutil`):** **4,935.379 MiB** (`~4.82 GiB`), well within the `30 GB` host RAM budget.
- **Peak Observed GPU Used VRAM (`nvidia-smi`):** **2,485 MiB** (`~2.43 GiB`) out of `15,360 MiB` total T4 VRAM (`~16.2%` utilization). This measurement represents device-wide GPU memory usage reported by `nvidia-smi`.

---

## 8. Candidate Execution Results

- **Completed Candidates:** `6 / 6` (`candidate_01`–`candidate_06`)
- **Harness Exit Code:** `0` for all `6` runs
- **Transcript & Schema Validation:** `valid = true` for all `6` runs
- **Latency Violations:** `0`
- **Call Errors:** `0`
- **Standalone Ranking:** Completed cleanly in `0.444212 s`

---

## 9. Summary & Environment Separation

On real NVIDIA Tesla T4 hardware with `Qwen2.5-7B-Instruct Q4_K_M` (`n_ctx=4096`, `n_batch=512`, `flash_attn=true`), AuthentIQ executed all seven official harness methods across all six sample candidates with zero errors, zero latency violations, sub-second deterministic ranking (`0.444 s`), interactive `record()` latency under `5.21 s` (vs. `20 s` limit), `start()` under `139.01 s` (vs. `600 s` limit), peak process RSS of `~4.82 GiB`, and peak device-wide GPU VRAM of `~2.43 GiB`.

*(Local mock CPU baseline runs—such as `runs/efficiency_bench_20270102_044302`—are maintained separately for offline regression testing and are not mixed with these real Tesla T4 measurements.)*
