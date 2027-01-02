# AuthentIQ — Kaggle T4 Execution Guide

This guide explains how an external organiser can run AuthentIQ's real-model tests, 7-method efficiency benchmark, and Priority 2 / Priority 3B validations on Kaggle using `Qwen2.5-7B-Instruct Q4_K_M`.

---

## A. Kaggle Notebook Preparation

1. **Accelerator:** Enable **GPU T4** (1x Tesla T4, 16 GB VRAM, ~30 GB RAM) — our target competition constraint is **one visible Tesla T4**.
   - If Kaggle assigns **GPU T4 x2**, set `CUDA_VISIBLE_DEVICES=0` before importing `torch` or `llama_cpp` so only one GPU is visible. Do **not** treat an unconstrained two-GPU run as equivalent to a single-T4 validation.
2. **Model Dataset:** Attach the `Qwen2.5-7B-Instruct Q4_K_M` GGUF dataset in Kaggle's **Add Input** panel (under `/kaggle/input/...`).
3. **Offline Runtime:** Competition runs are offline. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and `LLAMA_CPP_OFFLINE=1` (the Priority 2 and 3B runner scripts set these automatically).

---

## B. Repository and Model Setup

1. **Clone or unpack the repository** and verify the commit hash:
   ```bash
   cd /kaggle/working
   git clone https://github.com/RohitChavan16/AuthentIQ.git
   cd /kaggle/working/AuthentIQ
   git rev-parse HEAD
   ```
2. **Locate the GGUF model (including sharded GGUFs):**
   `Qwen2.5-7B-Instruct Q4_K_M` may be split into two shards (`*-00001-of-00002.gguf` and `*-00002-of-00002.gguf`). Pass shard 1 (`00001-of-00002.gguf`) as `--model-path` / `AUTHENTIQ_MODEL_PATH`, and keep both shards in the same directory so `llama.cpp` loads the full model:
   ```bash
   find /kaggle/input /kaggle/working/models -name "*Qwen2.5-7B-Instruct*Q4_K_M*.gguf" 2>/dev/null | sort
   ```
3. **Python environment:**
   - If your notebook already has a prebuilt venv with CUDA `llama-cpp-python==0.3.38` (for example `/kaggle/working/authentiq-venv/bin/python` from our prior Kaggle setup), reuse it — do **not** recompile `llama-cpp-python` unnecessarily.
   - Otherwise, create a Python `>= 3.10` venv (Kaggle T4 runs used Python `3.12.3`), install `requirements.txt`, install `ai-interviewer` editable, and install `psutil` + CUDA-enabled `llama-cpp-python==0.3.38`:
   ```bash
   python3 -m venv /kaggle/working/venv
   source /kaggle/working/venv/bin/activate
   pip install -r requirements.txt
   pip install --no-deps --no-build-isolation -e .
   pip install psutil
   # Install CUDA-enabled llama-cpp-python==0.3.38 per your Kaggle CUDA wheel
   ```

---

## C. Runtime Verification

Verify Python, `llama-cpp-python`, GPU visibility, GPU-offload support, model path, and effective `RuntimeConfig` before running benchmarks:

```bash
export CUDA_VISIBLE_DEVICES=0
export AUTHENTIQ_RUNTIME_BACKEND=llama_cpp
export AUTHENTIQ_MODEL_PATH=/path/to/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
export AUTHENTIQ_N_CTX=4096
export AUTHENTIQ_N_BATCH=512
export AUTHENTIQ_N_GPU_LAYERS=-1
export AUTHENTIQ_FLASH_ATTN=true

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
python -c "import sys, torch, llama_cpp, os; from ai_interviewer.llm_gateway.runtime import runtime_config_from_environment; print('python:', sys.version.split()[0]); print('llama_cpp:', llama_cpp.__version__, 'gpu_offload:', llama_cpp.llama_supports_gpu_offload()); print('cuda_visible:', torch.cuda.device_count()); print('model_exists:', os.path.isfile(os.environ['AUTHENTIQ_MODEL_PATH'])); print('config:', runtime_config_from_environment())"
```

- **Important:** `nvidia-smi` / `torch.cuda.device_count()` only proves GPU visibility, and `llama_supports_gpu_offload()` only proves library support. Actual inference GPU allocation is confirmed when `LlamaCppRuntime` loads the `.gguf` and executes inference (`scripts/validate_local_model.py`).

---

## D. Real-Model Test Procedures

1. **Single-Call Smoke Check (`scripts/validate_local_model.py`):**
   - Runs one offline `MT-06` (question classifier) inference through `LlamaCppRuntime`.
   ```bash
   python scripts/validate_local_model.py "$AUTHENTIQ_MODEL_PATH" --n-ctx 4096 --n-batch 512
   ```
   - **Success:** Exits `0` and prints JSON with `"runtime_initialized": true`, `"inference_completed": true`, `"schema_validated": true`, `"fallback_used": false`.
2. **Real-Model Checklist & Fact-Grounding Suites:**
   - `tests/unit/test_atomic_checklists_real_model.py`: validates `MT-07` atomic checklist extraction + `EV-01` grounding (`5` parametrized cases).
   - `tests/unit/test_fact_grounding_real_model.py`: validates `EV-01` semantic grounding (`supported`, `partially_supported`, `unsupported`, `contradicted`, truncated, injection; `8` parametrized cases).
   ```bash
   python -m pytest -v -s --tb=short \
     tests/unit/test_atomic_checklists_real_model.py \
     tests/unit/test_fact_grounding_real_model.py
   ```
   - **Interpreting results:** Both suites skip if `llama_cpp` or `AUTHENTIQ_MODEL_PATH` is missing. A real-model pass shows `0 skipped` and `llama_cpp` runtime logs (never `MockLLMRuntime`).

---

## E. Priority Validation Workflows

Keep these five validation modes distinct:

1. **Targeted unit tests (mocked):** Fast deterministic checks (`test_ownership_evidence_routing.py`, `test_priority3b_assessment_reliability.py`).
   ```bash
   python -m pytest tests/unit/test_ownership_evidence_routing.py tests/unit/test_priority3b_assessment_reliability.py -v --tb=short
   ```
2. **Full test suite (mocked + real-model):** Runs all collected tests (~50–60 min; not recommended on Kaggle unless needed): `python -m pytest -q`.
3. **Priority 1 — 7-Method T4 Efficiency Benchmark (`scripts/bench_efficiency.py`):** Measures all 7 harness methods across `candidate_01`–`06` + `rank()` (see Section F).
4. **Priority 2 — Real-Model Functional Validation (`scripts/validate_priority2.py`):** Runs 6 functional/safety areas (`ai_only`, grounding, repo/answer injection, `harness repro`, `rank` consistency, 10-question cap):
   ```bash
   python scripts/validate_priority2.py \
     --runtime llama_cpp \
     --model-path "$AUTHENTIQ_MODEL_PATH" \
     --n-ctx 4096 --n-batch 512 --n-gpu-layers -1 --flash-attn true
   ```
5. **Priority 3B — Real-Model Assessment Quality Validation (`scripts/validate_priority3b_t4.py`):** Runs all 14 controlled scenarios (`S1`–`S6`) end-to-end through `AuthentIQCopilot`:
   ```bash
   python scripts/validate_priority3b_t4.py \
     --runtime llama_cpp \
     --model-path "$AUTHENTIQ_MODEL_PATH" \
     --n-ctx 4096 --n-batch 512 --n-gpu-layers -1 --flash-attn true --zip
   ```
   - **Historical Priority 3B T4 Evidence (commit `44147260552da5a16275edd18394c8a718e7aebf`):** `13/14` passed, `1` inconclusive (`S5_a_planned_qt5_ownership`), `0` failed, `0` protocol failures, `0` `MT-08` timeouts, `record()` max `15.2372s` (`0` `>20s`), `fallback_count=0` (`fallback_used=True` count; `S6_b` used `checklist_mode="adhoc_lexical_fallback"` with `fallback_reason="mt07_empty_or_fallback"` because Kubernetes does not exist in `selfchat`). Note: `nvidia-smi` in that Kaggle session reported `Tesla T4` with `visible=2`. See [Priority 3B Validation Report](validation/PRIORITY_3B_VALIDATION.md).

---

## F. Efficiency Benchmark (`scripts/bench_efficiency.py`)

Measures all 7 official `starter-kit/harness` methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) across `candidate_01`–`candidate_06` (`3` scripted turns per candidate using `demo_script.json`) plus standalone `rank()`:

```bash
python scripts/bench_efficiency.py \
  --runtime llama_cpp \
  --model-path "$AUTHENTIQ_MODEL_PATH" \
  --n-ctx 4096 \
  --n-batch 512 \
  --n-gpu-layers -1 \
  --flash-attn true \
  --out-dir /kaggle/working/authentiq_results/efficiency_t4_$(date -u +%Y%m%d_%H%M%S)
```

- **Latency metrics:** Reports individual call timings and aggregate stats (`count`, `mean`, `median`, `p95`, `max`, `min`) per method.
- **Memory metrics:** `psutil` measures **process RSS** (`baseline`, `peak`, `final`). `nvidia-smi` measures **device-wide GPU VRAM** (`vram_scope="total_gpu_device_used"`), which does **not** prove isolated per-process GPU memory allocation.
- See [Benchmark Report](benchmarks.md) for recorded Priority 1 results.

---

## G. Result Preservation

1. **Locate outputs:** By default, `validate_priority3b_t4.py` writes to `/kaggle/working/authentiq_results/priority3b_t4_<UTC_TS>/` (`--zip` creates a `.zip` alongside it); `bench_efficiency.py` writes to `--out-dir` (or `runs/efficiency_bench_<ts>`).
2. **Inspect key files:**
   - Efficiency: `EFFICIENCY_REPORT.md`, `efficiency_benchmark.json`, `harness_runs/`, `logs/`.
   - Priority 3B: `VALIDATION_REPORT.md`, `validation_summary.json`, `scenarios/*.json`, `logs/*.log`.
3. **Download & archive:** Download the `.zip` from Kaggle's `/kaggle/working/authentiq_results/` output panel and store extracted reports, summaries, logs, and scenario JSONs under `artifacts/validation/priority1/`, `priority2/`, or `priority3/` (excluding temporary `staged/` copies if redundant).

---

## H. Reproducibility Checklist

Record these fields for every Kaggle validation run:
- Git commit hash (`git rev-parse HEAD`) and validation timestamp (UTC)
- Model identity, quantization, and shard paths
- Python version and `llama-cpp-python` version
- GPU identity and visible GPU count (`CUDA_VISIBLE_DEVICES`)
- Effective `RuntimeConfig` (`n_ctx`, `n_batch`, `n_gpu_layers`, `flash_attn`)
- Exact command executed and output directory / archive path
