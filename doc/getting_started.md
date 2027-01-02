# AuthentIQ — Getting Started Guide

## 1. Prerequisites

- **Python:** `>= 3.10` (`pyproject.toml`; target container is Python `3.11`, Kaggle T4 verified on Python `3.12.3`, local Windows verified on Python `3.13.7`).
- **Git:** `git` CLI available on `PATH` (used read-only on `main` branches).
- **OS for Starter-Kit Harness:** Linux, macOS, WSL2, Docker, Kaggle, or Colab. Running `starter-kit/harness` directly in Windows PowerShell/CMD is not supported by the organiser (`starter-kit/README.md`).

---

## 2. Environment Setup

### Windows PowerShell (Local Development & Mock Testing)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### Linux / macOS / WSL2

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Optional local GPU inference extra (requires CUDA-capable `llama-cpp-python==0.3.38` build and a local `.gguf` file):

```bash
pip install -e ".[t4]"
```

---

## 3. Model & Runtime Configuration

Environment variables read by `runtime_config_from_environment()` (`src/ai_interviewer/llm_gateway/runtime.py`) and `stdio_server.py`:

| Variable | Allowed Values | Default | Purpose |
|---|---|---|---|
| `AUTHENTIQ_RUNTIME_BACKEND` | `mock` \| `llama_cpp` | `mock` | Selects `MockLLMRuntime` or `LlamaCppRuntime`. |
| `AUTHENTIQ_MODEL_PATH` | Local `.gguf` path | Unset | Required when `AUTHENTIQ_RUNTIME_BACKEND=llama_cpp`. |
| `AUTHENTIQ_N_CTX` | Integer `>= 256` | Unset (512 lib default) | Context window tokens; set explicitly (e.g. `4096`) in real mode. |
| `AUTHENTIQ_N_GPU_LAYERS` | Integer `>= -1` | `-1` | GPU offload layers (`-1` = all layers). |
| `AUTHENTIQ_N_THREADS` | Integer `>= 1` | Unset | CPU thread count. |
| `AUTHENTIQ_N_BATCH` | Integer `>= 1` | Unset (`512` for `llama_cpp`) | Prompt-processing batch size; `RuntimeConfig` defaults to `512` when `backend="llama_cpp"`. |
| `AUTHENTIQ_FLASH_ATTN` | `true/false`, `yes/no`, `on/off`, `1/0` | Unset (`True` for `llama_cpp`) | Flash-attention toggle; `RuntimeConfig` defaults to `True` when `backend="llama_cpp"`. |

**Fallback & Failure Behavior:**
- **When `mock` (default):** Runs deterministically without a GPU or `.gguf` file. `AuthentIQCopilot.record()` returns simulation-only feedback (`follow_up=None`) and does not fabricate assessment evidence.
- **When `llama_cpp` is requested without a valid `.gguf` or GPU:** `start()` fails closed with `RuntimeUnavailableError` (never silently falls back to `mock`).

---

## 4. Running Tests

All unit, integration, security, fairness, robustness, and scripted adaptive tests run locally without a `.gguf` model (`716` tests currently collected; `13` real-model tests skip cleanly when `llama_cpp` / `.gguf` weights are absent):

```powershell
# 1. Targeted adaptive follow-up & LLM gateway tests
.\.venv\Scripts\python.exe -m pytest tests/unit/test_llm_gateway.py tests/unit/test_llm_gateway_stage_a.py tests/unit/test_adaptive_decision.py tests/unit/test_interview_memory.py tests/unit/test_mt10_followup.py tests/unit/test_copilot_adaptive_followup.py -v

# 2. Full local test suite (716 tests collected; 13 real-model tests skip without local GGUF)
.\.venv\Scripts\python.exe -m pytest -q

# 3. Focused real-model tests (Kaggle T4 / Linux with AUTHENTIQ_MODEL_PATH set)
python -m pytest -v -s --tb=short tests/unit/test_atomic_checklists_real_model.py tests/unit/test_fact_grounding_real_model.py
```

For recorded test results and evidence links, see [Testing & Validation Overview](testing_and_validation.md).

---

## 5. Running the Organiser Harness (WSL2 / Linux / Docker / Colab / Kaggle)

*(Requires a POSIX environment supported by `starter-kit/harness`.)*

```bash
cd starter-kit

# Copilot mode on sample candidate_01
PYTHONPATH=../src python3 -m harness run \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --candidate candidates/candidate_01 \
  --script examples/scripts/demo_script.json \
  --out ../runs/demo_c01

# AI-only mode
PYTHONPATH=../src python3 -m harness run \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --candidate candidates/candidate_02 \
  --mode ai_only \
  --out ../runs/demo_c02

# Reproducibility check
PYTHONPATH=../src python3 -m harness repro \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --candidate candidates/candidate_01 \
  --script examples/scripts/demo_script.json

# Standalone ranking across completed runs
PYTHONPATH=../src python3 -m harness rank \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --runs ../runs/demo_c01 ../runs/demo_c02 \
  --job-description ranking/job_description.md \
  --out ../runs/demo_ranking
```

For running the full 7-method efficiency benchmark on Kaggle Tesla T4, see [Kaggle T4 Execution Guide](kaggle_guide.md).
