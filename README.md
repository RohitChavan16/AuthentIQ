# AuthentIQ

An offline, evidence-backed AI technical interviewer that verifies resume project claims against committed `main`-branch code, Git history, and build outputs, conducts structured adaptive interviews (`copilot` and `ai_only`), and produces reproducible reports and Pareto-optimal candidate rankings.

> **Verification Highlights:** **6/6** candidates passed **Priority 1 — 7-Method T4 Efficiency Benchmark** (`efficiency_t4_20270102_074504`, commit `905c8a8`, `Qwen2.5-7B-Instruct Q4_K_M`, `start` mean `127.78s`, `record` mean `4.14s`, `rank` `0.444s`, peak RSS `4.82 GiB`, peak device VRAM `2.43 GiB`), **6/6** areas passed **Priority 2 — Real-Model Functional Validation** (`priority2_t4_20270102_083735`, `ai_only`, grounding, repo/answer injection resistance, `repro` determinism, `rank` consistency, 10-question cap), and **13/14** scenarios passed **Priority 3B — Real-Model Assessment Quality Validation** (commit `4414726`, `13` passed, `1` inconclusive, `0` failed, `0` protocol failures, `record()` max `15.24s` vs `20s` limit). Local `MockLLMRuntime` full regression achieved **718 passed, 0 failed, 13 skipped** (`733` tests currently collected; `70/70` targeted regression passed on `4414726`), plus **13/13** on the Kaggle T4 `MT-07` + `EV-01` real-model milestone. See [doc/INDEX.md](doc/INDEX.md) and [doc/testing_and_validation.md](doc/testing_and_validation.md) for full evidence links.

---

## 1. Problem Being Solved

Traditional resume screening and technical interviews suffer from four failure modes:
- **Unverified project claims:** Resumes and READMEs can overstate authorship or describe copied/"vibe-coded" repositories.
- **Fluency & verbosity bias:** Free-form LLM grading rewards polished English over technical accuracy and penalizes brief or non-native answers.
- **Prompt injection & hallucinated citations:** Untrusted repository text or candidate answers can hijack LLM prompts or fabricate file paths and quotes.
- **Non-deterministic scoring:** Unconstrained LLM rankings and weighted averages hide trade-offs and vary across runs.

AuthentIQ separates **narrow, quarantined local LLM tasks** (`MT-01`–`MT-10`, `EV-01`) from a **deterministic Python core** backed by an append-only, anchor-verified `EvidenceLedger`.

---

## 2. Implemented Capabilities

- **Preparation (`start`):**
  - Read-only ingestion of `resume.txt`/`resume.pdf`, `job_description.md`, `repos`, and `build_results` with PII/identity scrubbing (`ingest/`).
  - Static `main`-branch Git history inspection (`GitBatchBlobReader`), Tree-sitter AST parsing with lexical fallback, dependency graph + PageRank prioritization, and build-log parsing with **zero candidate code execution** (`repo_intel/`).
  - 1-to-1 project-to-repository bipartite matching and atomic claim verification (`verified` / `contradicted` / `unverifiable`) (`claims/`).
  - Job-description requirement extraction and equal-weight project relevance ranking (`job/`).
  - 4-area × 4-level `CoverageMatrix` and anchored `QuestionPool` capped at 10 questions (`planner/pool_builder.py`).
- **Adaptive Interviewing (`suggest`, `asked`, `record`, `notes`):**
  - Supports `copilot` (human-in-the-loop, including reworded or interviewer-authored questions) and `ai_only` (autonomous termination with `question: null`) within the 10-turn limit.
  - `InterviewMemory` lineage/depth tracking (`DEFAULT_MAX_FOLLOWUP_DEPTH = 2`), deterministic `QT-9` probes, and `MT-10` (`followup_generate`) with `validate_mt10_output()` (rejecting echoes, duplicates, injections, and ungrounded paths/hashes) (`planner/selector.py`, `evaluator/followup_validator.py`).
  - Content-only checklist grading (`MT-08`), diagnostic assertion extraction (`MT-09`), manipulation neutrality (`answer_guard.py`), and append-only `EvidenceLedger` (`state_evidence/`).
- **Assessment & Ranking (`report`, `rank`):**
  - Conservative `JudgmentEngine` separating ownership from understanding (`judgment/`), template-rendered `Brief`/`Notes`/`Report`, and standalone model-free `rank()` using Pareto dominance, Tarjan's SCC condensation, and Kahn topological sorting (`report_rank/ranker.py`).

---

## 3. Architecture Overview

```text
starter-kit/harness (ClassSystem / JSON-lines stdio)
  └─► harness_adapter (schema mapping, state machine, stdout isolation)
        └─► AuthentIQCopilot (copilot.py)
              ├── Preparation: ingest ─► repo_intel ─► claims + job ─► planner (pool_builder) ─► Brief
              ├── Interview:   planner (selector + InterviewMemory) ─► evaluator (asked_handler, grader, followup_validator)
              ├── Evidence:    state_evidence (grounding, ValidationContext, append-only EvidenceLedger)
              ├── Assessment:  judgment (JudgmentEngine) ─► report_rank (Notes, Report, Pareto rank())
              └── LLM Boundary: llm_gateway (MT-01..MT-10, EV-01) ─► MockLLMRuntime | LlamaCppRuntime
```

See [doc/architecture.md](doc/architecture.md) for module responsibilities, LLM vs. deterministic boundaries, and data flows.

![High Level](doc/images/high_level.png)

---

## 4. Technology Stack

- **Language:** Python `>= 3.10` (`3.11` target container; verified on Windows Python `3.13.7`)
- **Core Dependencies:** `pydantic==2.14.4`, `tree-sitter==0.27.0`, `tree-sitter-language-pack==0.13.0`
- **Local Inference (optional `[t4]` extra):** `llama-cpp-python==0.3.38` with local `.gguf` weights (default backend is deterministic `MockLLMRuntime`)
- **Repository Analysis:** Read-only `git -c safe.directory=*` CLI (no candidate code execution)
- **Testing:** `pytest==9.2.0`

---

## 5. Repository Structure

```text
AuthentIQ/
├── README.md                  # Project overview, setup, commands, and status
├── LICENSE                    # MIT License
├── RESEARCH.md                # Candidate-authored research deliverable
├── SOLUTION.md                # Candidate-authored technical solution deliverable
├── pyproject.toml             # Package metadata, dependencies, pytest config
├── requirements.txt           # Pinned runtime and test dependencies
├── .gitignore                 # Ignores .venv/, runs/, dist/, caches, weights, .env
├── .env.example               # Documented AUTHENTIQ_* runtime environment variables
├── doc/
│   ├── INDEX.md               # Central documentation hub
│   ├── getting_started.md     # Setup, env config, testing, and harness commands
│   ├── architecture.md        # Concise system architecture & module reference
│   ├── testing_and_validation.md # Unified local, mock, real-model, E2E, P1/P2 summary
│   ├── benchmarks.md          # Canonical Priority 1 T4 efficiency report & Stage 4E results
│   ├── kaggle_guide.md        # Kaggle T4 efficiency & ownership validation guide
│   ├── validation/            # Priority 2 & Priority 3B validation reports
│   └── images/                # Architecture & flow diagrams
├── artifacts/
│   ├── test_results/          # Full pytest reports (Priority 3B 718 passed; historical 619 baseline)
│   └── validation/            # Raw Priority 1, Priority 2 & Priority 3B Kaggle JSONs and logs
├── src/ai_interviewer/        # Core 11-module Python package (detailed below)
├── tests/                     # Unit, integration, security, fairness, robustness, benchmark & scenario suites
├── scripts/                   # T4 runtime/structured-output/E-05 benchmark & synthetic fixture scripts
└── starter-kit/               # Unmodified organiser harness, JSON schemas, and 6 sample candidates
```

### Core Package Layout (`src/ai_interviewer/`)

All core application modules and entry points live inside `src/ai_interviewer/`:

```text
src/ai_interviewer/
├── copilot.py                 # Central 7-method orchestrator (AuthentIQCopilot), deadlines & Phase B loop
├── models.py                  # Core Pydantic domain models (anchors, claims, questions, verdicts, heuristics)
├── cli.py / __main__.py       # Local status CLI (python -m ai_interviewer)
├── harness_adapter/           # External harness protocol bridge (adapter.py, stdio_server.py, mapper.py)
├── ingest/                    # Bounded read-only file loading, resume sectioning, PII & injection scrubbing
├── repo_intel/                # Static main-branch Git inspection (git cat-file --batch), AST, PageRank, build logs
├── claims/                    # 1-to-1 bipartite project-to-repo matching (matcher.py) & claim verification (verifier.py)
├── job/                       # Concrete JD requirement extraction (extractor.py) & equal-weight relevance (relevance.py)
├── planner/                   # 4x4 CoverageMatrix, QuestionPool, QT-1..QT-10 templates, InterviewMemory & selector
├── evaluator/                 # Turn classification (asked_handler.py), checklist grading (MT-08/MT-09), MT-10 validator
├── state_evidence/            # Append-only EvidenceLedger, ValidationContext anchor resolution, EV-01 fact grounding
├── judgment/                  # JudgmentEngine, repo+answer evidence linking, understanding/design_reasoning levels, [OPEN] gates
├── report_rank/               # Brief/Notes/Report renderers & model-free Pareto + Tarjan SCC + Kahn rank() (ranker.py)
├── llm_gateway/               # Quarantined LLM boundary: MT-01..MT-10 & EV-01 schemas, prompts, cache, Mock/LlamaCpp runtimes
├── registry/                  # Centralized heuristics registry (heuristics.py; exported as unmeasured placeholders)
└── utils/                     # Non-substantive/manipulation answer guard, canonical hashing, text & wire-contract helpers
```

---

## 6. Setup, Running & Testing

Full step-by-step instructions are in [doc/getting_started.md](doc/getting_started.md).

### Quick Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### Run Tests

```powershell
# Targeted adaptive follow-up & LLM gateway suite (87 tests)
.\.venv\Scripts\python.exe -m pytest tests/unit/test_llm_gateway.py tests/unit/test_llm_gateway_stage_a.py tests/unit/test_adaptive_decision.py tests/unit/test_interview_memory.py tests/unit/test_mt10_followup.py tests/unit/test_copilot_adaptive_followup.py -v

# Complete test suite (733 tests currently collected; 13 real-model tests skip without local GGUF)
.\.venv\Scripts\python.exe -m pytest -q

# Focused real-model suite (Linux / Kaggle T4 with local GGUF)
python -m pytest -v -s --tb=short tests/unit/test_atomic_checklists_real_model.py tests/unit/test_fact_grounding_real_model.py
```

### Run Organiser Harness (WSL2 / Linux / macOS / Docker / Kaggle / Colab)

> **Note:** Running `starter-kit/harness` directly in Windows PowerShell/CMD is unsupported by the organiser (`starter-kit/README.md`).

```bash
cd starter-kit
PYTHONPATH=../src python3 -m harness run --class ai_interviewer.copilot:AuthentIQCopilot --candidate candidates/candidate_01 --script examples/scripts/demo_script.json --out ../runs/demo_c01
```

---

## 7. Benchmark & Test Summary

| Scope | Environment | Result | Notes |
|---|---|---|---|
| **Priority 1 — 7-Method T4 Efficiency Benchmark (`efficiency_t4_20270102_074504`, commit `905c8a8`)** | Kaggle Tesla T4 (`15,360 MiB` VRAM), Python 3.12.3, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true` | **`6/6` candidates `exit 0`, `valid=true`, `0` violations; `start` mean `127.78s` (max `139.00s`); `record` mean `4.14s` (max `5.20s`); `rank` `0.444s`** | All 7 harness methods measured (`6` candidates × `3` scripted turns + standalone `rank`). Peak process RSS: `4,935.379 MiB` (`~4.82 GiB`); peak device-wide GPU VRAM (`nvidia-smi`): `2,485 MiB` (`~2.43 GiB`). Report: [doc/benchmarks.md](doc/benchmarks.md); raw JSON: [efficiency_benchmark.json](artifacts/validation/priority1/efficiency_benchmark.json). |
| **Priority 2 — Real-Model Functional Validation (`priority2_t4_20270102_083735`)** | Kaggle Tesla T4, Python 3.12.3, `Qwen2.5-7B-Instruct Q4_K_M`, `llama.cpp`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true` | **`6/6` areas PASSED (`all_passed=true`)** | Validated `ai_only` lifecycle, evidence grounding (`4` understanding items), repo/answer injection resistance (`Inconclusive`, Turn 3 `MT-08` timeout cleanly withheld), `harness repro` determinism (`identical=true`), repeated `rank()` consistency, and `10`-question cap (`2 passed in 1.29s`). Report: [doc/validation/PRIORITY_2_VALIDATION.md](doc/validation/PRIORITY_2_VALIDATION.md); evidence: [priority2_validation.json](artifacts/validation/priority2/priority2_validation.json). |
| **Priority 3B — Real-Model Assessment Quality Validation (commit `4414726`)** | Kaggle Tesla T4 (`2` visible devices), `Qwen2.5-7B-Instruct Q4_K_M`, `llama_cpp`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true` | **`13/14` passed, `1` inconclusive, `0` failed, `0` protocol failures; `record()` max `15.24s` (`0` > `20s`)** | Validated understanding (`S1`), `QT-3` (design rationale, L3, `S2`), `QT-4` (hypothetical adaptation, L4, `S3`), ad-hoc routing (`S4`), `QT-6`/`QT-7` (planned ownership, `S5_b`/`S5_c`), and contradiction/unsupported-claim isolation (`S6`); `S5_a` (`QT-5`, planned ownership) remained `inconclusive` (`0` `MT-08` answer-grader timeouts; aggregate `fallback_count=0`, while `S6_b` logs `mt07_empty_or_fallback` due to empty `MT-07` checklist). Report: [doc/validation/PRIORITY_3B_VALIDATION.md](doc/validation/PRIORITY_3B_VALIDATION.md); summary: [validation_summary.json](artifacts/validation/priority3/validation_summary.json). |
| **Full `pytest` suite (mocked/local, `18a039c`, `2027-01-02`)** | Windows Python 3.13.7 (`MockLLMRuntime` + scripted runtimes) | **718 passed, 0 failed, 13 skipped** (`3677.72s`) | Priority 3B sequential full regression (`731` collected); `70/70` targeted regression passed after `4414726`. Report: [artifacts/test_results/priority3b_full_regression/TEST_REPORT.md](artifacts/test_results/priority3b_full_regression/TEST_REPORT.md). |
| **Full `pytest` suite (mocked/local, historical baseline)** | Windows Python 3.13.7 (`MockLLMRuntime` + scripted runtimes) | **619 passed, 0 failed, 13 skipped** | Pre-Stage 1–4E baseline preserved in [artifacts/test_results/TEST_REPORT.md](artifacts/test_results/TEST_REPORT.md). |
| **Kaggle T4 Real-Model Milestone (`MT-07` + `EV-01`)** | Kaggle Linux, Python 3.12.3, pytest 9.2.0, NVIDIA Tesla T4 (`14,911 MiB` visible, `CUDA_VISIBLE_DEVICES=0`), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python 0.3.38`, `n_ctx=4096` | **13 passed, 0 failed (`67.49s`, exit `0`)** | `MT-07` (`5/5`: simple understanding, multi-step implementation, security middleware, design reasoning, ambiguous evidence) + `EV-01` (`8/8`: direct, partial, unrelated, contradictory, ambiguous, multiple excerpts, truncated, prompt injection). Note: 2 `MT-07` cases (`multi_step_impl` ~1.26s, `security_middleware` ~1.30s) logged `EV-01` gateway timeout fallbacks and passed via accepted fallback behavior. Verified improvements: status-conditioned `EV-01` union JSON schema, deterministic claim-completeness safeguard for ungrounded named technologies, bounded `EV-01` truncated-excerpt payload, concise structured output, and preserved injection/citation safeguards. Does not constitute full end-to-end harness validation. |
| **Adaptive & Gateway suite** | Windows Python 3.13.7 | **87 passed, 0 failed** | Covers `MT-01`–`MT-10`, Stage A lifecycle, `InterviewMemory`, `validate_mt10_output()`, deadline & timeout fallbacks. |
| **Kaggle T4 Real-Model E2E (`runs/verified_e2e_20270101_211642`, commit `9839c65`)** | Kaggle Tesla T4 `16 GB`, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_batch=512`, `flash_attn=true`, `n_gpu_layers=-1`, `require_gpu_offload=true` | **Exit `0`; `3/3` `record()` `< 20s` (`12.30s`, `15.04s`, `12.13s`); `Understanding L1` (`4` evidence entries)** | All `3` turns generated grounded `ExpectedFact` (`MT-07` `1`-fact/`800`-char excerpt bound), `EV-01` `supported`, `MT-08` `covered`, `EvidenceItem` (`ledger 33→36`). Turns `1`–`2` (`understanding L2`) produced `2` answer/code pairs (`4` entries) in `skills.understanding.evidence`. Turn `3` (`ownership L2`, `interviewer_own`) was intentionally unassigned (`interviewer_own_not_ownership_evidence`). `verdict: Inconclusive`, `skills.ownership: null`, `skills.design_reasoning: null`, `projects[].evidence: []`, `report.evidence: []`. |
| **Kaggle T4 `E-04` (previously reported)** | Kaggle Tesla T4 16 GB, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38` | **PASS (`200/200` schema-valid)** | `356 ms` load, `44.70 tok/s`, `3.29s` total, `2391 ms` mean (`p50=2063.62 ms`), `5297.82 ms` P95, `7876.97 ms` max, `32/200` overruns vs. `PRODUCTION_TASK_TIMEOUTS_SECONDS`. Raw E-04 logs are not committed in this repo. |
| **Kaggle T4 Runtime Optimization (Stages 1–3B)** | Kaggle Tesla T4 (~16 GB VRAM), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_batch=128`, `flash_attn=False`, `n_gpu_layers=-1`, `MT-05` budget `1800` | **Harness exit `0`; `Verdict: Inconclusive` (`0` evidence items)** | **Stage 1 (Telemetry, `99` unit passed):** `MT-05` 4 timeouts (~3,371–3,783 toks), `MT-07` 2/3 timeouts (`1` pass: 1,028 prompt/86 gen toks in 6,063 ms), `MT-01` 6,861 ms decode, `EV-01`/`MT-09` timeouts. **Stage 2 (Grammar Cache, `109` unit passed):** cache hits confirmed, no meaningful T4 latency gain. **Stage 3 (`MT-05` 1800-tok Budget, `28` repo_intel passed):** `Tlawng Raft` (40→11 packed, 2 batches: 1,662 & 1,764 toks, 29 truncated) & `Selfchat` (40→15 packed, 2 batches: 1,657 & 1,783 toks, 25 truncated) enforced deterministically, but all 4 `MT-05` batches timed out at ~9s; 3 turns, understanding/design reasoning not assessed. **Stage 3B (`MT-05` Observability, `9+4` unit passed):** dynamic `stderr` batch/token/duration logging added. Harness exit `0` validates protocol/schema only, not assessment quality. |
| **Kaggle T4 `MT-05` Optimization (Stages 4A–4E)** | Kaggle Tesla T4 (~16 GB VRAM), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_gpu_layers=-1` | **Isolated `MT-05` Stage 4E: `12/12` schema-valid (`7.20s–7.89s`); E2E `runs/final_e2e_20270101_140708`: exit `0`, `Understanding L1`, `1` answer `EvidenceItem`** | **Stages 4A–4D (`scripts/bench_stage4_mt05.py`):** Identified decode (`12.1–12.6s` at `224` toks) as dominant bottleneck (`4A`); validated `max_length=3, max_tokens=128` (`~7.44s`, `3/3` valid on `Tlawng Raft`, `4C`) and priority prompt (`~7.10s`, `3/3` valid, `0` duplicate/unknown IDs on `Selfchat`, `4D`). **Stage 4E isolated `MT-05` (`3` decisions/call, grammar cache hits):** `Selfchat` `7.59s` (`B128/FA-OFF`), `7.24s` (`B512/FA-OFF`), `7.20s` (`B128/FA-ON`); `Tlawng Raft` `7.89s` (`B128/FA-OFF`), `7.47s` (`B512/FA-OFF`), `7.50s` (`B128/FA-ON`). **E2E `runs/final_e2e_20270101_140708`:** `1` verified answer `EvidenceItem`, `Understanding` Level 1, Turn 1 matched `find_tags`, `2` Q&A mismatches (Turns 2–3), `MT-04` `1` timeout (`9s`, `548` toks, `runtime_busy=True`), `MT-09` `3` timeouts (`4s`, `218`/`249`/`238` toks; 1st `runtime_busy=False`, 3rd `runtime_busy=True`), `Verdict: Inconclusive`, no harness latency violations. **Follow-up fixes:** explicit Q&A script (`candidate_01_grounded_script.json`), dynamic `suggest()` test (`test_e2e_evidence_pipeline.py`), `MT-04` (`max_length=6`, `max_tokens=144`), `MT-09` (`max_length=4`, `max_tokens=64`) -> `108 passed` targeted local mock/unit suite; Kaggle T4 rerun pending. |
| **Kaggle T4 `E-05` & End-to-End Harness** | Target T4 + `.gguf` | **No logs committed** | Tooling (`scripts/bench_e05_probe.py`) and fixtures ready; no `E-05` execution logs or acceptance status committed in this repo. |

---

## 8. Design Boundaries & Scope Notes

- **Policy-gated judgment:** `NotAuthorVerdictGate` and `QT-10` (contradiction probe) are disabled by policy, and `D5` (ownership aggregation), `B-01` (external ownership level mapping), `UQ-5` (`Author` promotion sufficiency), `D6` (`Not Author` contradiction gate), and `D7` (`job_fit` numeric level) remain open, so `verdict` is `"Inconclusive"`, `report.evidence` and `projects[].evidence` are `[]`, `skills.ownership.level` and `job_fit[].level` are `null`, and `heuristics[]` exports `"unmeasured"`.
- **PDF resume extraction:** `ingest/loader.py` validates `%PDF-` header/size only and relies on `resume.txt` for text extraction.
- **Native C++ cancellation:** `CancellationToken` cancels streaming in Python without native `llama_set_abort_callback`.

---

## 9. Documentation Links

- [Documentation Index](doc/INDEX.md)
- [Getting Started Guide](doc/getting_started.md)
- [Testing & Validation Overview](doc/testing_and_validation.md)
- [Priority 1 — 7-Method T4 Efficiency Benchmark](doc/benchmarks.md)
- [Priority 2 — Real-Model Functional Validation](doc/validation/PRIORITY_2_VALIDATION.md)
- [Priority 3B — Real-Model Assessment Quality Validation](doc/validation/PRIORITY_3B_VALIDATION.md)
- [Kaggle T4 Execution Guide](doc/kaggle_guide.md)
- [Architecture Reference](doc/architecture.md)
- [Candidate Research](RESEARCH.md)
- [Candidate Technical Solution](SOLUTION.md)
- [Starter-Kit README](starter-kit/README.md)
