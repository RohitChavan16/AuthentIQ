# AuthentIQ — Kaggle T4 Efficiency & Ownership Validation Guide

This guide runs the complete 7-method harness efficiency benchmark (`DEL-2`) and ownership routing validation on a Kaggle Tesla T4 (`16 GB VRAM`, `30 GB RAM`) using the prebuilt Python 3.12 virtual environment (`/kaggle/working/authentiq-venv/bin/python`) without modifying any source files or recompiling CUDA.

## 1. Prerequisites on Kaggle T4

1. Enable **GPU T4 x2** (or **GPU T4**) in the Kaggle notebook settings.
2. Attach your local `.gguf` model dataset (e.g., `/kaggle/input/.../qwen2.5-7b-instruct-q4_k_m.gguf`).
3. Ensure the repository is cloned/unpacked and `cd` into the repository root:

```bash
cd /kaggle/working/AuthentIQ
```

## 2. Verify Prebuilt Python 3.12 Environment (`llama-cpp-python==0.3.38`)

Do **not** recompile `llama-cpp-python`. Verify `psutil`, `llama-cpp-python==0.3.38` GPU offload, and `nvidia-smi` inside `/kaggle/working/authentiq-venv`:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
/kaggle/working/authentiq-venv/bin/python -c "import psutil, llama_cpp; print('psutil:', psutil.__version__, 'llama_cpp:', llama_cpp.__version__, 'gpu_offload:', llama_cpp.llama_supports_gpu_offload())"
```

If `psutil` is missing in the venv, install only `psutil` (without touching `llama-cpp-python`):

```bash
/kaggle/working/authentiq-venv/bin/pip install -q psutil
```

## 3. Run the Complete 7-Method Efficiency Benchmark (Verified T4 Config)

Run across all 6 sample candidates (`candidate_01`–`candidate_06`) plus standalone `rank()` with the verified T4 settings (`n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`, `llama-cpp-python==0.3.38`):

```bash
/kaggle/working/authentiq-venv/bin/python scripts/bench_efficiency.py \
  --runtime llama_cpp \
  --model-path /kaggle/input/YOUR_DATASET/YOUR_MODEL.gguf \
  --n-ctx 4096 \
  --n-batch 512 \
  --n-gpu-layers -1 \
  --flash-attn true \
  --out-dir /kaggle/working/authentiq_results/efficiency_t4_$(date -u +%Y%m%d_%H%M%S)
```

Outputs generated in `--out-dir`:
- `efficiency_benchmark.json` — machine-readable per-call latencies, aggregate stats (`count`, `mean`, `median`, `p95`, `max`, `min`) for all 7 methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`), resolved effective `RuntimeConfig` (`n_batch` via `runtime_config_from_environment()`, GPU offload capability and layer counts or `"unknown"`), interview scope (`3` scripted turns vs `10`-turn max), continuous `psutil` RSS (`baseline`, `peak`, `final`), continuous `nvidia-smi` device-wide VRAM (`vram_scope=total_gpu_device_used`), hardware, model, dependency versions, and git commit.
- `EFFICIENCY_REPORT.md` — human-readable submission-ready Markdown report.
- `harness_runs/` — official `starter-kit/harness` outputs (`transcript.json`, `latency.json`, `validation.json`, `report.json`, `ranking.json`).
- `logs/` — subprocess stdout/stderr logs kept strictly outside `harness_runs/`.

## 4. Run Ownership Evidence Routing & Focused Verification Tests

```bash
/kaggle/working/authentiq-venv/bin/python -m pytest \
  tests/unit/test_bench_efficiency.py \
  tests/unit/test_ownership_evidence_routing.py \
  tests/unit/test_validators.py \
  tests/unit/test_claims_verify.py \
  -v --tb=short
```
