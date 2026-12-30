# AuthentIQ — Startup & Testing Guide

## 1. Prerequisites

- **Python:** `>= 3.10` (`pyproject.toml`; target container is Python `3.11`, locally verified on Windows Python `3.13.7`).
- **Git:** `git` CLI available on `PATH` (used read-only on `main` branches).
- **OS for Starter-Kit Harness:** Linux, macOS, WSL2, Docker, Kaggle, or Colab. Running `starter-kit/harness` directly in Windows PowerShell/CMD is not supported by the organiser (`starter-kit/README.md`).

---

## 2. Environment Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

For Linux / macOS / WSL2:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Optional local GPU inference extra (requires CUDA-capable `llama-cpp-python` build and a local `.gguf` file):

```bash
pip install -e ".[t4]"
```

---

## 3. Model & Runtime Configuration

Environment variables read by `stdio_server.py` (`runtime_config_from_environment()`):

| Variable | Allowed Values | Default | Purpose |
|---|---|---|---|
| `AUTHENTIQ_RUNTIME_BACKEND` | `mock` \| `llama_cpp` | `mock` | Selects `MockLLMRuntime` or `LlamaCppRuntime`. |
| `AUTHENTIQ_MODEL_PATH` | Local `.gguf` path | Unset | Required when `AUTHENTIQ_RUNTIME_BACKEND=llama_cpp`. |
| `AUTHENTIQ_N_CTX` | Integer `>= 256` | Unset (512 lib default) | Context window tokens; set explicitly (e.g. `4096`) in real mode. |
| `AUTHENTIQ_N_GPU_LAYERS` | Integer `>= -1` | `-1` | GPU offload layers (`-1` = all layers). |
| `AUTHENTIQ_N_THREADS` | Integer `>= 1` | Unset | CPU thread count. |
| `AUTHENTIQ_N_BATCH` | Integer `>= 1` | Unset | Prompt-processing batch size. |
| `AUTHENTIQ_FLASH_ATTN` | `true/false`, `yes/no`, `on/off`, `1/0` | Unset | Flash-attention toggle. |

**Fallback & Failure Behavior:**
- **When unset (`mock`):** Runs deterministically without a GPU or `.gguf` file. `AuthentIQCopilot.record()` returns simulation-only feedback (`follow_up=None`) and does not fabricate assessment evidence.
- **When `llama_cpp` is requested without a valid `.gguf` or GPU:** `start()` fails closed with `RuntimeUnavailableError` (never silently falls back to `mock`).

---

## 4. Running Tests

All unit, integration, security, fairness, robustness, and scripted adaptive tests run locally without a `.gguf` model:

```powershell
# 1. Targeted adaptive follow-up & LLM gateway tests (87 tests)
.\.venv\Scripts\python.exe -m pytest tests/unit/test_llm_gateway.py tests/unit/test_llm_gateway_stage_a.py tests/unit/test_adaptive_decision.py tests/unit/test_interview_memory.py tests/unit/test_mt10_followup.py tests/unit/test_copilot_adaptive_followup.py -v

# 2. Full test suite (580 passed, 0 failed, 13 real-model tests skipped without GGUF)
.\.venv\Scripts\python.exe -m pytest -q
```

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

---

## 6. Verification Boundaries

- **Locally verified (`580 passed, 13 skipped`):** Deterministic core, `EvidenceLedger`, `JudgmentEngine`, Pareto `rank()`, `MockLLMRuntime`, scripted `MT-10` adaptive follow-ups, and fake-binding `LlamaCppRuntime` (`12` tests).
- **Previously reported Kaggle T4 (`E-04`):** `Qwen2.5-7B-Instruct Q4_K_M` with `llama-cpp-python==0.3.38` was recorded as **PASS** on `json_schema` reliability (`200/200`, 100%; raw E-04 logs are not committed in this repository).
- **`E-05` & End-to-End T4 Harness:** Tooling (`scripts/bench_e05_probe.py`) and fixtures exist, but no `E-05` execution logs or acceptance status are committed in this repository.
