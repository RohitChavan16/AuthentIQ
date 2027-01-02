# AuthentIQ — Getting Started Guide

## A. Project Overview

AuthentIQ is an offline, evidence-driven AI technical interviewer. Unlike a conventional chatbot that scores fluent text, AuthentIQ verifies candidate answers against committed `main`-branch code, Git history, and build logs before recording evidence:

- **Four assessment dimensions:** `ownership`, `understanding`, `design_reasoning`, and `job_fit`.
- **Skill levels (Understanding & Design Reasoning):** `L1` (describe), `L2` (explain how), `L3` (explain why and trade-offs), and `L4` (extend or adapt).
- **State machine:** `INIT` → `READY` → `SUGGESTED` → `AWAITING_ANSWER` → `FINISHED`.
- **Evidence lifecycle:** question/checklist resolution → expected-fact extraction (`MT-07`) → semantic grounding (`EV-01`) → answer grading (`MT-08`) → `EvidenceItem` → append-only `EvidenceLedger` → `JudgmentEngine` and final `Report`. (`MT-09` runs observationally and never creates `EvidenceItem`s on its own; unsupported or insufficient evidence stays `Inconclusive` / `null` rather than fabricating positive or negative ownership conclusions.)

See [Architecture Reference](architecture.md) for module details.

---

## B. Prerequisites

- **Python:** `>= 3.10` (`pyproject.toml`, `requirements.txt`). Target container is Python `3.11`; Kaggle T4 runs used Python `3.12`; local Windows runs used Python `3.13.7`.
- **Git:** `git` CLI on `PATH` (used read-only on `main` branches; candidate code is never executed).
- **Operating System:**
  - **Unit / mock tests:** Windows, Linux, macOS, or WSL2.
  - **Organiser harness (`starter-kit/harness`):** POSIX environment required (**Linux, macOS, WSL2, Docker, Kaggle, or Colab**). Running `starter-kit/harness` directly in Windows PowerShell or CMD is **not supported** (`starter-kit/README.md`).

---

## C. Installation

### 1. Windows PowerShell (Local Development & Mock Testing)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### 2. Linux / macOS / WSL2 (Tests & Organiser Harness)

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

- `pip install -r requirements.txt` installs pinned `pydantic`, `tree-sitter`, `tree-sitter-language-pack`, and `pytest`.
- `pip install --no-deps --no-build-isolation -e .` registers `ai_interviewer` in editable mode and installs the `authentiq` CLI entry point (`pyproject.toml`).
- **Optional real-model GGUF extra** (requires a CUDA-capable build environment or prebuilt wheel for `llama-cpp-python==0.3.38`):

```bash
pip install -e ".[t4]"
```

---

## D. Runtime Configuration

`runtime_config_from_environment()` (`src/ai_interviewer/llm_gateway/runtime.py`) and `stdio_server.py` read these `AUTHENTIQ_*` environment variables (see also `.env.example`):

| Variable | Values | Default | Notes |
|---|---|---|---|
| `AUTHENTIQ_RUNTIME_BACKEND` | `mock` \| `llama_cpp` | `mock` | Selects `MockLLMRuntime` or `LlamaCppRuntime`. |
| `AUTHENTIQ_MODEL_PATH` | Local `.gguf` path | Unset | Required when `AUTHENTIQ_RUNTIME_BACKEND=llama_cpp` (no remote URIs). |
| `AUTHENTIQ_N_CTX` | Integer `>= 256` | `512` (unset) | Set `4096` for real-model T4 inference. |
| `AUTHENTIQ_N_GPU_LAYERS` | Integer `>= -1` | `-1` | `-1` requests offloading all layers to GPU. |
| `AUTHENTIQ_N_THREADS` | Integer `>= 1` | Unset | Optional CPU thread count. |
| `AUTHENTIQ_N_BATCH` | Integer `>= 1` | Unset (`512` in `llama_cpp`) | Prompt-processing batch size. |
| `AUTHENTIQ_FLASH_ATTN` | `true/false`, `yes/no`, `on/off`, `1/0` | Unset (`True` in `llama_cpp`) | Flash-attention toggle. |

- **Mock mode (`mock`, default):** Deterministic offline testing without a GPU or `.gguf` file. `record()` returns simulation-only feedback and never fabricates assessment evidence.
- **Real GGUF mode (`llama_cpp`):** Requires `llama-cpp-python==0.3.38` and a valid local `AUTHENTIQ_MODEL_PATH`.
- **Fail-closed behaviour:** If `llama_cpp` is selected without `llama-cpp-python` or a valid `.gguf` file, `start()` raises `RuntimeUnavailableError` and never silently falls back to `mock`.

---

## E. Testing Paths

> Running unit tests verifies code logic under mocks; it is **not** equivalent to running a full interview through `starter-kit/harness` or real `Qwen2.5-7B` inference.

### 1. Targeted Unit Tests
- **Purpose:** Fast feedback on evaluator, evidence ledger, ownership routing, and report rendering.
- **Environment:** Windows or Linux/macOS/WSL2 (`MockLLMRuntime`, no `.gguf` needed).
- **Command:**
  ```bash
  python -m pytest tests/unit/test_evaluator.py tests/unit/test_evidence_ledger.py tests/unit/test_ownership_evidence_routing.py tests/unit/test_notes_report.py tests/unit/test_priority3b_assessment_reliability.py -q
  ```
- **Success criteria:** All executed tests pass (`0` failed).
- **Artifacts:** Console output only (unless redirected).
- **Proves / Does not prove:** Proves deterministic grading/routing/report invariants under mocks; does **not** prove real-model accuracy or harness transport.

### 2. Full Local Test Suite
- **Purpose:** Full regression check across unit, integration, security, fairness, and robustness suites.
- **Environment:** Windows or Linux/macOS/WSL2 (sequential run recommended; takes ~50–60 min on Windows).
- **Command:**
  ```bash
  python -m pytest -q
  ```
- **Success criteria:** `0` failed, `0` errors. Real-model tests in `test_atomic_checklists_real_model.py` and `test_fact_grounding_real_model.py` skip cleanly when `llama_cpp` or `AUTHENTIQ_MODEL_PATH` is absent.
- **Artifacts:** Historical and Priority 3B logs saved under [`../artifacts/test_results/`](../artifacts/test_results/).
- **Proves / Does not prove:** Proves full codebase regression safety under mocks; does **not** test real GGUF inference.

### 3. Mock-Mode Tests (Scenario & Reliability)
- **Purpose:** Verify Priority 3B reliability scenarios (`S1`–`S6`), timeout/fallback diagnostics, and `MT-08` fact-ID validation under deterministic mocks.
- **Environment:** Windows or Linux/macOS/WSL2 (`MockLLMRuntime`).
- **Command:**
  ```bash
  python -m pytest tests/unit/test_priority3b_assessment_reliability.py -v
  ```
- **Success criteria:** All tests pass (`0` failed).
- **Proves / Does not prove:** Proves pipeline mechanics and fail-closed gates; does **not** prove real Qwen semantic grading.

### 4. Real-Model Tests
- **Purpose:** Validate `MT-07` checklist generation and `EV-01` semantic grounding against a real `.gguf` model.
- **Environment:** Linux / Kaggle T4 with `llama-cpp-python==0.3.38`, `AUTHENTIQ_RUNTIME_BACKEND=llama_cpp`, and `AUTHENTIQ_MODEL_PATH` set.
- **Command:**
  ```bash
  AUTHENTIQ_RUNTIME_BACKEND=llama_cpp AUTHENTIQ_MODEL_PATH=/path/to/model.gguf \
    python -m pytest -v -s --tb=short tests/unit/test_atomic_checklists_real_model.py tests/unit/test_fact_grounding_real_model.py
  ```
- **Success criteria:** `0` failed, `0` skipped.
- **Proves / Does not prove:** Proves real `LlamaCppRuntime` initialization, `MT-07`, and `EV-01` schema/grounding behaviour; does **not** cover full 7-method harness interviews.

### 5. Security, Robustness, and Fairness Tests
- **Purpose:** Verify prompt-injection isolation (`E-09`), edge cases, and fluency/identity fairness (`E-10`, `P22`).
- **Environment:** Windows or Linux/macOS/WSL2 (`MockLLMRuntime`).
- **Command:**
  ```bash
  python -m pytest tests/security/ tests/robustness/ tests/fairness/ -v
  ```
- **Success criteria:** All tests pass (`0` failed).
- **Proves / Does not prove:** Proves deterministic injection/fairness invariants under mocks.

### 6. Organiser Harness — Copilot Mode
- **Purpose:** Run a full 7-method interview (`start`, `suggest`, `asked`, `record`, `notes`, `report`) with interviewer script or interactive input.
- **Environment:** Linux, macOS, WSL2, Docker, Kaggle, or Colab (`git` on `PATH`).
- **Command (from repo root):**
  ```bash
  cd starter-kit
  PYTHONPATH=../src python3 -m harness run \
    --class ai_interviewer.copilot:AuthentIQCopilot \
    --candidate candidates/candidate_01 \
    --script examples/scripts/demo_script.json \
    --out ../runs/demo_c01
  ```
- **Success criteria:** Exit code `0` (`No problems found in the replies.`).
- **Artifacts:** `../runs/demo_c01/` (`report.json`, `transcript.json`, `latency.json`, `validation.json`).
- **Proves / Does not prove:** Proves wire-schema validity, anchor resolution, and `<20s` interactive time limits; does **not** score hiring accuracy (`starter-kit/README.md`).

### 7. Organiser Harness — AI-Only Mode
- **Purpose:** Run an autonomous interview where `AuthentIQCopilot.suggest()` selects every question and ends with `question: null`.
- **Environment:** Linux, macOS, WSL2, Docker, Kaggle, or Colab.
- **Command (from `starter-kit/`):**
  ```bash
  PYTHONPATH=../src python3 -m harness run \
    --class ai_interviewer.copilot:AuthentIQCopilot \
    --candidate candidates/candidate_02 \
    --mode ai_only \
    --script examples/scripts/demo_script.json \
    --out ../runs/demo_c02
  ```
- **Success criteria:** Exit code `0` and `validation.json` `"valid": true`.
- **Artifacts:** `../runs/demo_c02/`.

### 8. Reproducibility Checks
- **Purpose:** Verify identical `brief`, suggestions, feedback, `notes`, and `report` across two identical runs.
- **Environment:** Linux, macOS, WSL2, Docker, Kaggle, or Colab.
- **Command (from `starter-kit/`):**
  ```bash
  PYTHONPATH=../src python3 -m harness repro \
    --class ai_interviewer.copilot:AuthentIQCopilot \
    --candidate candidates/candidate_01 \
    --script examples/scripts/demo_script.json
  ```
  *(Optional batch mock suite: `python3 tests/scenarios/run_repro_suite.py`.)*
- **Success criteria:** Exit code `0` (identical replies across both runs).

### 9. Candidate Ranking
- **Purpose:** Rank two or more completed interview runs against a shared job description.
- **Environment:** Linux, macOS, WSL2, Docker, Kaggle, or Colab.
- **Command (from `starter-kit/`):**
  ```bash
  PYTHONPATH=../src python3 -m harness rank \
    --class ai_interviewer.copilot:AuthentIQCopilot \
    --runs ../runs/demo_c01 ../runs/demo_c02 \
    --job-description ranking/job_description.md \
    --out ../runs/demo_ranking
  ```
- **Success criteria:** Exit code `0` and valid `../runs/demo_ranking/ranking.json`.

---

## F. Organiser Harness Workflow

1. **Candidate input:** `starter-kit/candidates/candidate_01`..`06` provide `resume.txt`, `resume.pdf`, `job_description.md`, `repos/*.bundle`, and `build_results/`.
2. **Preparation (`start`):** The harness unpacks git bundles and calls `AuthentIQCopilot.start(...)`, returning `Brief`.
3. **Interview (`suggest`, `asked`, `record`, `notes`):**
   - **Copilot mode (default):** Interviewer can ask the suggested question, modify it, or ask their own (`--script` automates turns; omit `--script` for interactive CLI).
   - **AI-only mode (`--mode ai_only`):** System asks its own `suggest()` questions until `question: null` or the 10-question cap.
4. **Outputs & validation:** Every run folder receives `transcript.json`, `latency.json`, `report.json`, and `validation.json`. Re-check any folder with `python3 -m harness check --run <DIR>`.
5. **Mock vs. Real-model harness runs:** By default `AUTHENTIQ_RUNTIME_BACKEND=mock`. To run the harness with a real `.gguf` model on Linux/Kaggle, export `AUTHENTIQ_RUNTIME_BACKEND=llama_cpp`, `AUTHENTIQ_MODEL_PATH=/path/to/model.gguf`, `AUTHENTIQ_N_CTX=4096`, `AUTHENTIQ_N_BATCH=512`, `AUTHENTIQ_N_GPU_LAYERS=-1`, `AUTHENTIQ_FLASH_ATTN=true` before running `python3 -m harness run ...`.

---

## G. Troubleshooting

- **`starter-kit/harness` fails on Windows:** Running the harness directly in PowerShell/CMD is unsupported (`starter-kit/README.md`). Use WSL2, Linux, Docker, or Kaggle.
- **`RuntimeUnavailableError` in `llama_cpp` mode:** Confirm `llama-cpp-python==0.3.38` is installed and `AUTHENTIQ_MODEL_PATH` points to an existing local `.gguf` file.
- **13 tests skipped during `pytest`:** Expected when `llama_cpp` or `AUTHENTIQ_MODEL_PATH` is not configured (`test_atomic_checklists_real_model.py` and `test_fact_grounding_real_model.py`).
- **CUDA / GPU offload issues:** Check `nvidia-smi` and `python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"`.
- **Timeout / fallback in `record()`:** Interactive methods have a 20s harness limit (`MT-07` `8.5s`, `MT-08` `7.5s`, `MT-09` `4.0s`). Timeouts fail closed (`fallback_used=True`) and withhold unverified evidence.
- **Next steps:** See [Testing & Validation Overview](testing_and_validation.md) and [Kaggle T4 Execution Guide](kaggle_guide.md).
