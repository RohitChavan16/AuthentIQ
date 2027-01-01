# AuthentIQ

An offline, evidence-backed AI technical interviewer that verifies resume project claims against committed `main`-branch code, Git history, and build outputs, conducts structured adaptive interviews (`copilot` and `ai_only`), and produces reproducible reports and Pareto-optimal candidate rankings.

> **Verification Status:** **619 passed, 0 failed, 13 skipped** across the full local `pytest` suite (`632` collected on Windows Python 3.13.7 under `MockLLMRuntime` and scripted runtimes; the `13` real-model tests skip when local `.gguf` weights / `llama-cpp-python` are absent). **Kaggle Real-Model Validation Milestone (`MT-07` + `EV-01`):** **13 passed, 0 failed in 67.49s** (exit code `0`) on Kaggle Linux (`Python 3.12.3`, `pytest 9.2.0`, NVIDIA Tesla T4 `14,911 MiB` visible VRAM, `CUDA_VISIBLE_DEVICES=0`, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python 0.3.38`, `n_ctx=4096`); two `MT-07` scenarios (`multi_step_impl` ~1.26s, `security_middleware` ~1.30s) logged `EV-01` gateway timeout fallbacks and passed via accepted fallback behavior. Prior **Kaggle NVIDIA T4 (`E-04`)** structured-output benchmarking with `Qwen2.5-7B-Instruct Q4_K_M` (`llama-cpp-python==0.3.38`) was recorded as **PASS** on `json_schema` reliability (**200/200**, 100%; `356 ms` load, `44.70 tok/s`, `3.29s` total inference, `2391 ms` mean, `5297.82 ms` P95, `7876.97 ms` max, `32/200` per-task timeout overruns; raw E-04 logs are not committed in this repository). **Kaggle NVIDIA T4 (`E-05`)** quality probe **PASSED** after the `MT-03` empty-evidence prompt fix (`E-01`: **PASS**, `E-05`: **PASS**; raw Kaggle logs are not committed in this repository).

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

See [docs/architecture.md](docs/architecture.md) for module responsibilities, LLM vs. deterministic boundaries, and data flows.

![High Level](docs/images/high_level.png)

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
├── docs/
│   ├── architecture.md        # Concise system architecture & module reference
│   ├── startup_guide.md       # Judge setup, harness execution, and testing guide
│   └── archive/               # Historical planning specs and engineering logs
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

Full step-by-step instructions are in [docs/startup_guide.md](docs/startup_guide.md).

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

# Complete test suite (619 passed, 13 real-model tests skipped without local GGUF)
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
| **Full `pytest` suite (mocked/local, latest `2027-01-01`)** | Windows Python 3.13.7 (`MockLLMRuntime` + scripted runtimes) | **675 passed, 0 failed, 13 skipped** (`2955.34s`) | Post-Stage 4E regression run; skipped tests are the 13 real-model `.gguf` tests (`llama_cpp` not installed locally). |
| **Full `pytest` suite (mocked/local, historical baseline)** | Windows Python 3.13.7 (`MockLLMRuntime` + scripted runtimes) | **619 passed, 0 failed, 13 skipped** | Pre-Stage 1–4E baseline preserved in [artifacts/test_results/TEST_REPORT.md](artifacts/test_results/TEST_REPORT.md). |
| **Kaggle T4 Real-Model Milestone (`MT-07` + `EV-01`)** | Kaggle Linux, Python 3.12.3, pytest 9.2.0, NVIDIA Tesla T4 (`14,911 MiB` visible, `CUDA_VISIBLE_DEVICES=0`), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python 0.3.38`, `n_ctx=4096` | **13 passed, 0 failed (`67.49s`, exit `0`)** | `MT-07` (`5/5`: simple understanding, multi-step implementation, security middleware, design reasoning, ambiguous evidence) + `EV-01` (`8/8`: direct, partial, unrelated, contradictory, ambiguous, multiple excerpts, truncated, prompt injection). Note: 2 `MT-07` cases (`multi_step_impl` ~1.26s, `security_middleware` ~1.30s) logged `EV-01` gateway timeout fallbacks and passed via accepted fallback behavior. Verified improvements: status-conditioned `EV-01` union JSON schema, deterministic claim-completeness safeguard for ungrounded named technologies, bounded `EV-01` truncated-excerpt payload, concise structured output, and preserved injection/citation safeguards. Does not constitute full end-to-end harness validation. |
| **Adaptive & Gateway suite** | Windows Python 3.13.7 | **87 passed, 0 failed** | Covers `MT-01`–`MT-10`, Stage A lifecycle, `InterviewMemory`, `validate_mt10_output()`, deadline & timeout fallbacks. |
| **Kaggle T4 `E-04` (previously reported)** | Kaggle Tesla T4 16 GB, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38` | **PASS (`200/200` schema-valid)** | `356 ms` load, `44.70 tok/s`, `3.29s` total, `2391 ms` mean, `5297.82 ms` P95, `7876.97 ms` max, `32/200` overruns vs. `PRODUCTION_TASK_TIMEOUTS_SECONDS`. Raw E-04 logs are not committed in this repo. |
| **Kaggle T4 Runtime Optimization (Stages 1–3B)** | Kaggle Tesla T4 (~16 GB VRAM), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_batch=128`, `flash_attn=False`, `n_gpu_layers=-1`, `MT-05` budget `1800` | **Harness exit `0`; `Verdict: Inconclusive` (`0` evidence items)** | **Stage 1 (Telemetry, `99` unit passed):** `MT-05` 4 timeouts (~3,371–3,783 toks), `MT-07` 2/3 timeouts (`1` pass: 1,028 prompt/86 gen toks in 6,063 ms), `MT-01` 6,861 ms decode, `EV-01`/`MT-09` timeouts. **Stage 2 (Grammar Cache, `109` unit passed):** cache hits confirmed, no meaningful T4 latency gain. **Stage 3 (`MT-05` 1800-tok Budget, `28` repo_intel passed):** `Tlawng Raft` (40→11 packed, 2 batches: 1,662 & 1,764 toks, 29 truncated) & `Selfchat` (40→15 packed, 2 batches: 1,657 & 1,783 toks, 25 truncated) enforced deterministically, but all 4 `MT-05` batches timed out at ~9s; 3 turns, understanding/design reasoning not assessed. **Stage 3B (`MT-05` Observability, `9+4` unit passed):** dynamic `stderr` batch/token/duration logging added. Harness exit `0` validates protocol/schema only, not assessment quality. |
| **Kaggle T4 `MT-05` Optimization (Stages 4A–4E)** | Kaggle Tesla T4 (~16 GB VRAM), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_gpu_layers=-1` | **Isolated `MT-05` Stage 4E: `12/12` schema-valid (`7.20s–7.89s`); Full E2E rerun pending** | **Stages 4A–4D (`scripts/bench_stage4_mt05.py`):** Identified decode (`12.1–12.6s` at `224` toks) as dominant bottleneck (`4A`); validated `max_length=3, max_tokens=128` (`~7.44s`, `3/3` valid on `Tlawng Raft`, `4C`) and priority prompt (`~7.10s`, `3/3` valid, `0` duplicate/unknown IDs on `Selfchat`, `4D`). **Stage 4E production changes:** `MT05Output.decisions` `max_length=3`, `MT-05` `max_tokens=128`, priority prompt, and `n_batch=512`/`flash_attn=True` defaults for `llama_cpp`. **Stage 4E isolated `MT-05` T4 results (`3` decisions/call, grammar cache hits):** `Selfchat` `7.59s` (`B128/FA-OFF`), `7.24s` (`B512/FA-OFF`), `7.20s` (`B128/FA-ON`); `Tlawng Raft` `7.89s` (`B128/FA-OFF`), `7.47s` (`B512/FA-OFF`), `7.50s` (`B128/FA-ON`). Qualifications: `2` calls reported/config (`--repeats 3` requested); combined `B512 + FA-ON` not yet directly benchmarked. **Stage 4E E2E (`runs/stage4e_direct_e2e_20270101_131754`):** `4/4` `MT-05` calls succeeded (per-call latencies not committed locally), `0` verified evidence items (`Verdict: Inconclusive`) due to 3 scripted Q&A mismatches (`find_tags`, corruption handling, commit `54e5c04a`), plus `MT-04` (`9s`, `526` toks) and `MT-09` (`4s`, `198` toks, after 2 passes) timeouts. Follow-up fixes (`candidate_01_grounded_script.json`, `test_e2e_evidence_pipeline.py`, `MT-04` `max_tokens=192`/`max_length=10`, `MT-09` `max_tokens=96`/`max_length=6`) verified locally (`107 passed` targeted mock/unit); Kaggle E2E rerun pending. |
| **Kaggle T4 `E-05` & End-to-End Harness** | Target T4 + `.gguf` | **No logs committed** | Tooling (`scripts/bench_e05_probe.py`) and fixtures ready; no `E-05` execution logs or acceptance status committed in this repo. |

---

## 8. Known Limitations

- **End-to-end T4 interview validation pending after Stage 4E:** In Stages 1–3B (`n_batch=128`, `flash_attn=False`, `MT-05` `max_tokens=224`), all 4 `MT-05` batches timed out at ~9s, producing `Verdict: Inconclusive` with `0` evidence items. Stage 4E isolated `MT-05` benchmarks (`max_length=3`, `max_tokens=128`, priority prompt) achieved `12/12` schema-valid calls in `7.20s–7.89s` on `Selfchat` and `Tlawng Raft`, but only `2` calls per config were reported, combined `n_batch=512` + `flash_attn=True` has not yet been directly benchmarked, and **full end-to-end real-model interview validation remains pending** (see [docs/archive/engineering_log.md](docs/archive/engineering_log.md)).
- **Policy-gated judgment:** `NotAuthorVerdictGate` and `QT-10` contradiction probes are disabled by policy, so `verdict` is `"Inconclusive"`, `skills.ownership.level` and `job_fit[].level` are `null`, and `heuristics[]` exports `"unmeasured"`.
- **PDF resume extraction:** `ingest/loader.py` validates `%PDF-` header/size only and relies on `resume.txt` for text extraction.
- **Native C++ cancellation:** `CancellationToken` cancels streaming in Python without native `llama_set_abort_callback`.

---

## 9. Documentation Links

- [Architecture Reference](docs/architecture.md)
- [Startup & Testing Guide](docs/startup_guide.md)
- [Candidate Research](RESEARCH.md)
- [Candidate Technical Solution](SOLUTION.md)
- [Starter-Kit README](starter-kit/README.md)
