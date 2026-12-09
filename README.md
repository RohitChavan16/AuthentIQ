# AuthentIQ

An AI-powered technical interviewer built around a deterministic, evidence-backed core and the organiser's seven-method text harness (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`).

> **Current Status (Phase 0 / T-0.2):** Repository foundation and package scaffold only. The local development status entry point and smoke tests are implemented; candidate ingestion, repository intelligence, claim verification, interview planning, answer evaluation, judgment, ranking, and local LLM runtime modules are **not yet implemented**.

---

## 1. Problem Being Solved

Technical resume screening and take-home/project interviews often fail to distinguish genuine code authorship from superficial code reading or AI-assisted summaries, while free-form LLM grading suffers from verbosity/fluency bias, non-reproducibility, prompt injection from repository or answer text, and unverified citations.

AuthentIQ addresses this by separating **narrow, quarantined local model tasks** from a **deterministic Python core** backed by an append-only, anchor-verified evidence ledger (`main`-branch git blobs/commits, build logs, resume quotes, job-description quotes, and recorded interview turns).

---

## 2. Implemented vs. Planned Capabilities

### Currently Implemented (T-0.2)

- Package scaffold under `src/ai_interviewer/` and test scaffold under `tests/`.
- Minimal local development CLI (`ai_interviewer.cli` / `python -m ai_interviewer`) reporting package version and development status (separate from `harness_adapter`).
- Pinned minimal test environment (`requirements.txt`, `pyproject.toml`) and `pytest` smoke tests (`tests/unit/test_smoke.py`).
- Append-only engineering log initialized at [docs/engineering_log.md](docs/engineering_log.md).

### Planned Capabilities (Not Yet Implemented)

- **Preparation (`start`):** Read-only resume/JD/build ingestion with identity scrubbing, static tree-sitter + git history analysis on `main` (without executing candidate code), 1-to-1 project-to-repo matching, claim verification (`verified` / `contradicted` / `unverifiable`), JD relevance ordering, and 4-area interview planning (`ownership`, `understanding`, `design_reasoning`, `job_fit`).
- **Interviewing (`suggest`, `asked`):** Single-line project-specific question suggestions within the 10-question limit, supporting both `copilot` (human-in-the-loop, including edited or interviewer-authored questions) and `ai_only` (autonomous `question: null` termination).
- **Evaluation & Notes (`record`, `notes`):** Content-only checklist grading against the question passed to `asked()`, manipulation neutrality, and live `verified` / `contradicted` / `unclear` notes.
- **Reporting & Ranking (`report`, `rank`):** Conservative `Author` / `Not Author` / `Inconclusive` verdicts, `1`–`4` or `null` skill and `job_fit` levels, mandatory declared `heuristics[]`, validated evidence objects, and standalone deterministic `rank()` across candidates.

---

## 3. Architecture Overview

AuthentIQ follows an 11-module architecture ([docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md](docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md)):

- **`harness_adapter`**: External starter-kit schema translation (`ClassSystem` and stdio JSON-lines), thread safety, and single-line text enforcement.
- **`ingest`**: Read-only input loading, UTF-8 normalization, and identity scrubbing before model calls.
- **`repo_intel`**: Read-only `git -c safe.directory=*` inspection on `main`, tree-sitter symbol/import indexing with lexical fallback, and `build_results` parsing.
- **`claims`**: Resume project extraction, 1-to-1 repository matching, and atomic claim verification.
- **`job`**: Concrete JD requirement extraction and project relevance ranking.
- **`planner`**: Coverage matrix, anchored question pool, adaptive `suggest()`, and `ai_only` stopping.
- **`evaluator`**: `asked()` classification, expected-fact checklist grading, assertion checking, and `record()` feedback.
- **`state_evidence`**: Interview state machine, append-only evidence ledger, and `reference.py`-compatible anchor validators.
- **`judgment`**: Pure deterministic aggregation of skill levels, `job_fit`, verdicts, and declared heuristics.
- **`report_rank`**: Deterministic rendering (`Brief`, `Notes`, `Feedback`, `Report`) and standalone model-free `rank()`.
- **`llm_gateway`**: Sole boundary to local model inference with closed schemas, greedy decoding, and deterministic fallbacks.
- **`registry` & `data`**: Centralized heuristics registry and static question templates.

---

## 4. Repository Structure

```text
AuthentIQ/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── docs/
│   ├── 00_MASTER_OVERVIEW.md
│   ├── ...
│   ├── 16_IMPLEMENTATION_TASK_REGISTER.md
│   └── engineering_log.md
├── src/
│   └── ai_interviewer/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── harness_adapter/
│       ├── ingest/
│       ├── repo_intel/
│       ├── claims/
│       ├── job/
│       ├── planner/
│       ├── evaluator/
│       ├── state_evidence/
│       ├── judgment/
│       ├── report_rank/
│       ├── llm_gateway/
│       ├── registry/
│       └── data/
├── tests/
│   ├── __init__.py
│   ├── unit/
│   ├── integration/
│   ├── security/
│   ├── fairness/
│   ├── robustness/
│   └── fixtures/
├── scripts/
└── starter-kit/                # Read-only organiser starter kit (unmodified)
```

---

## 5. Technology Stack

### Confirmed Choices

- **Language & Core:** Python `>= 3.9` (target container Python `3.11` matching `starter-kit/examples/docker/Dockerfile`; locally verified on Windows with Python `3.13.7`). Core `T-0.2` scaffold uses the Python standard library only.
- **Test Runner:** `pytest==9.2.0` (note: `pytest==9.2.0` requires Python `>= 3.10`, compatible with Python `3.11` and `3.13.7`).
- **Source Control / Repo Inspection:** `git` CLI (`git -c safe.directory=*`).
- **Rejected Components (`D-016`):** Hosted model APIs, runtime network clients, vector databases / RAG frameworks, multi-agent orchestration frameworks, microservices, and candidate code execution.

### Pending Choices (`Open` until T4 Benchmarks `E-01`–`E-05`)

- **Local Inference Runtime (`D-M1`):** Undecided (`llama.cpp` / `llama-cpp-python` primary hypothesis; `vLLM` challenger).
- **Model Family, Size & Quantisation (`D-M2`–`D-M4`):** Undecided (compact 4B–9B local GGUF candidates to be benchmarked on 1 NVIDIA T4 16 GB VRAM / 30 GB RAM).
- **Structured Output & Determinism Config (`D-M5`, `D-M6`):** Undecided (GBNF/JSON-schema decoding and cache behavior to be verified in `E-03`/`E-04`).
- **Submission Packaging (`D-M7`):** Undecided (root `Dockerfile` vs Kaggle/Colab notebook).

---

## 6. Setup & Activation

### Windows (PowerShell)

Tested on Windows with Python `3.13.7` and `pip`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional editable package install inside `.venv`:

```powershell
pip install --no-deps --no-build-isolation -e .
```

To reactivate the virtual environment in a new PowerShell session:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS (bash / zsh)

*(For future WSL2/Linux/Docker/T4 environments — not executed in this Windows-only T-0.2 setup):*

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on `starter-kit/harness/`:** Running `starter-kit` harness commands directly in Windows PowerShell/CMD is not supported by the organiser (`starter-kit/README.md`). Harness execution (`T-0.1`, `M1`+) requires WSL2, Linux, Docker, Kaggle, or Colab.

---

## 7. Running the Local Development Entry Point & Tests

### Verify Package Import

```powershell
$env:PYTHONPATH = "src"
python -c "import ai_interviewer; print('AuthentIQ package import successful')"
```

### Launch Local Development Entry Point

```powershell
$env:PYTHONPATH = "src"
python -m ai_interviewer
```

*(If installed in editable mode inside `.venv`, `python -m ai_interviewer` also works directly without setting `PYTHONPATH`.)*

### Run Tests

```powershell
python -m pytest
```

`pyproject.toml` configures `pythonpath = ["src"]` and `testpaths = ["tests"]`.

---

## 8. Implementation Roadmap

Detailed plan and task tracking live in [docs/15_PHASE_WISE_IMPLEMENTATION_PLAN.md](docs/15_PHASE_WISE_IMPLEMENTATION_PLAN.md) and [docs/16_IMPLEMENTATION_TASK_REGISTER.md](docs/16_IMPLEMENTATION_TASK_REGISTER.md):

- **Phase 0 (`M0`):** Toolchain verification (`T-0.1` blocked on WSL2/Linux), repository foundation (`T-0.2`, current), and T4 GPU runtime/model gating (`T-0.3`–`T-0.5`, blocked on T4 access).
- **Phase 1 (`M1`):** Domain models, heuristics registry, `llm_gateway`, `state_evidence`, and `harness_adapter` skeleton.
- **Phases 2–3 (`M2`):** `ingest`, `repo_intel`, `claims`, `job`, and `Brief` rendering.
- **Phases 4–5 (`M3`–`M4`):** `planner`, `evaluator`, `judgment`, `notes`/`report`, and standalone `rank()`.
- **Phases 6–8 (`M5`–`M7`):** Synthetic persona/attack/fairness/repro suites, T4 profiling/optimization, offline packaging, and human-authored deliverables (`RESEARCH.md`, `SOLUTION.md`).

---

## 9. Important Constraints

- **Local models only:** No hosted model APIs (`CON-1`).
- **No network access at runtime:** Runtime execution is strictly offline (`--network none` in Docker; zero network calls after notebook setup).
- **Never execute candidate code:** Candidate repositories are read read-only from `main` via `git` and supplied `build_results` (`D-007`).
- **Maximum 10 interview questions:** Hard cap across suggested and interviewer-authored questions (`INT-1`).
- **Preserve the organiser's harness contract:** `starter-kit/` remains completely unmodified; AuthentIQ implements the seven-method contract (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) without altering external schemas or protocols.
- **Human-only deliverables:** `RESEARCH.md` and `SOLUTION.md` are authored solely by the human candidate (`DOC-1`).

---

## 10. Project Documentation Links

- [Master Overview](docs/00_MASTER_OVERVIEW.md)
- [Requirements & Constraints](docs/02_REQUIREMENTS_AND_CONSTRAINTS.md)
- [Local Model & Hardware Strategy](docs/04_LOCAL_MODEL_AND_HARDWARE.md)
- [System Architecture & Modules](docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md)
- [Data Models & Harness Contracts](docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md)
- [Decision Records](docs/07_DECISION_RECORDS.md)
- [Trust, Fairness & Evidence Policy](docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md)
- [Engineering Log](docs/engineering_log.md)
- [Antigravity Implementation Guide](docs/13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md)
- [Phase-Wise Implementation Plan](docs/15_PHASE_WISE_IMPLEMENTATION_PLAN.md)
- [Implementation Task Register](docs/16_IMPLEMENTATION_TASK_REGISTER.md)
- [Starter-Kit README](starter-kit/README.md)
