# AuthentIQ — Repository, Documentation & Testing Evidence Audit

**Audit Date:** 2027-01-02  
**Audit Scope:** Complete local repository (`E:\AIML_Projects\AuthentIQ`) — directory structure, documentation, test suites, benchmark/validation artifacts, conflicts, missing evidence, and cleanup plan.  
**Environment Boundary:** Local repository inspection only. Kaggle notebook filesystems, Kaggle GPU runtime, and un-downloaded Kaggle `runs/` directories are **not** accessible and are explicitly marked as missing from the local workspace where absent.  
**Protected Files:** `RESEARCH.md`, `SOLUTION.md`, `starter-kit/`, and all `src/` production files were inspected read-only and **not** modified.

---

## Section A — Repository Overview

### A.1 Top-Level Directory Structure

```text
AuthentIQ/
├── .env.example                 # Sample AUTHENTIQ_* environment variables
├── .gitignore                   # Ignores .venv/, runs/, dist/, caches, weights, .env
├── LICENSE                      # MIT License
├── pyproject.toml               # Package metadata, pinned deps, pytest config (testpaths=["tests"])
├── requirements.txt             # Pinned runtime & test dependencies (pydantic 2.14.4, tree-sitter 0.27.0, pytest 9.2.0)
├── README.md                    # Primary repository entry point (has uncommitted Priority 2 diff)
├── RESEARCH.md                  # Candidate-authored research deliverable (DO NOT EDIT)
├── SOLUTION.md                  # Candidate-authored technical solution deliverable (DO NOT EDIT)
├── src/ai_interviewer/          # Core 14-module/file Python package (zero modifications during audit)
├── docs/                        # Active docs, images, validation report, and archive/
│   ├── architecture.md          # Concise module, LLM task, and flow reference
│   ├── startup_guide.md         # Setup, env vars, test commands, harness usage, verification boundaries
│   ├── kaggle_efficiency_guide.md # Kaggle T4 execution guide for Priority 1 & ownership routing
│   ├── T4_EFFICIENCY_REPORT.md  # Rewritten Priority 1 T4 efficiency report (efficiency_t4_20270102_074504)
│   ├── validation/              # [UNTRACKED] PRIORITY_2_VALIDATION.md
│   ├── images/                  # flow.jpg, high_level.png
│   └── archive/                 # 17 numbered planning docs (00–16), DOCUMENTATION_CHANGELOG.md, engineering_log.md, engineering/
├── artifacts/                   # Local test and downloaded Kaggle validation evidence
│   ├── test_results/            # Historical full pytest baseline (619 passed, 13 skipped)
│   └── validation/              # [UNTRACKED] Downloaded Kaggle Priority 1 & Priority 2 evidence
├── scripts/                     # 13 benchmark, validation, diagnostic, Kaggle runner, and synthetic data scripts
├── tests/                       # 60 test/benchmark/runner files (716 collected pytest items)
│   ├── unit/                    # 49 unit/regression/real-model test files + real_model_helpers.py
│   ├── integration/             # 4 integration pipeline test files
│   ├── security/                # 1 prompt-injection test file
│   ├── fairness/                # 1 paired-fairness test file
│   ├── robustness/              # 1 edge-case robustness test file
│   ├── benchmarks/              # 2 T-4.4 benchmark scripts + Dockerfile.python311
│   ├── scenarios/               # T-0.5 / T-6.2 / T-6.3 reports, JSON results, and suite runners
│   └── fixtures/                # e05_probe_cases.json + synthetic_candidates/ (dev/ and held_out/ bundles)
└── starter-kit/                 # Organiser-provided harness, JSON schemas, ranking JD, 6 sample candidates
```

> **CI Workflows:** No `.github/` directory or CI workflow files exist in the repository.

### A.2 Uncommitted Working-Tree State at Audit Time

`git status` shows:
- **Modified (unstaged):** `README.md` (Priority 2 row + link), `docs/archive/DOCUMENTATION_CHANGELOG.md` (Entry 22 for Priority 2).
- **Untracked:** `docs/validation/PRIORITY_2_VALIDATION.md`, `artifacts/validation/priority1/` (3 files), `artifacts/validation/priority2/` (37 files: `priority2_validation.json`, 27 harness run JSONs, 9 logs).

### A.3 Core Package Components (`src/ai_interviewer/`)

- `copilot.py` (`AuthentIQCopilot` 7-method orchestrator: `start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`), `models.py`, `cli.py`, `__main__.py`
- `harness_adapter/` (`adapter.py`, `mapper.py`, `stdio_server.py`)
- `ingest/` (`loader.py`, `resume_segmenter.py`, `scrubber.py`)
- `repo_intel/` (`profiler.py`, `git_inspector.py`, `parser.py`, `graph_ranker.py`, `relationships.py`, `build_inspector.py`, `scanner.py`)
- `claims/` (`matcher.py`, `verifier.py`) & `job/` (`extractor.py`, `relevance.py`)
- `planner/` (`pool_builder.py`, `selector.py`, `templates.py`)
- `evaluator/` (`asked_handler.py`, `grader.py`, `followup_validator.py`, `feedback_renderer.py`)
- `state_evidence/` (`state.py`, `validators.py`, `grounding.py`, `ledger.py`)
- `judgment/` (`engine.py`, `levels.py`, `job_fit.py`, `verdicts.py`, `evidence_linker.py`, `models.py`)
- `report_rank/` (`brief_renderer.py`, `notes_renderer.py`, `report_renderer.py`, `ranker.py`)
- `llm_gateway/` (`gateway.py`, `prompts.py`, `tasks.py`, `runtime.py`)
- `registry/` (`heuristics.py`) & `utils/` (`answer_guard.py`, `hashing.py`, `text.py`, `wire_contracts.py`)

---

## Section B — Documentation Inventory

### B.1 Root & Active Documentation (`README.md`, `RESEARCH.md`, `SOLUTION.md`, `docs/*.md`)

| File Path | Purpose | Type | Status | Overlaps With | Supporting Evidence | Recommended Action |
|---|---|---|---|---|---|---|
| [`README.md`](README.md) | Main project overview, setup, test commands, benchmark summary, limitations, doc links | Entry Point / Overview | **Partially Outdated** (mentions `619 passed` in setup examples, omits `docs/validation/`, `artifacts/`, and `T4_EFFICIENCY_REPORT.md` from §5 tree) | `docs/startup_guide.md`, `docs/architecture.md` | Partial (P1/P2 backed by `artifacts/validation/`; `675 passed` & `9839c65` E2E lack local raw logs) | **Rewrite / Update** (§5 tree, test counts, links) |
| [`RESEARCH.md`](RESEARCH.md) | Candidate-authored research deliverable (6 topics + Q&As) | Hackathon Deliverable | **Protected** (candidate-authored) | `docs/archive/03_RESEARCH_PLAN_AND_READING_LIST.md` | Literature references | **Retain untouched** (DO NOT EDIT) |
| [`SOLUTION.md`](SOLUTION.md) | Candidate-authored technical solution (~4,400 words) | Hackathon Deliverable | **Protected / Outdated vs. T4 runs** (§7.4/§8/§9 still state real `.gguf`/T4 benchmarks are "Not Verified" / "Pending"; §7.2 cites `64–512` `max_tokens`; §8A cites `398 passed`) | `docs/architecture.md`, `README.md` | Mock claims backed by `T-6.2`/`T-6.3`; T4 section predates P1/P2 | **Retain untouched** (flag inconsistencies to user only) |
| [`docs/architecture.md`](docs/architecture.md) | Module responsibilities, 11 LLM tasks (`MT-01`–`MT-10`, `EV-01`), E2E adaptive flow, diagrams | Architecture | **Current** (verified `max_tokens` 64–384 match `tasks.py`) | `README.md` §3, `docs/archive/05_*` | Verified against `src/ai_interviewer/llm_gateway/tasks.py` | **Retain** (link from doc index) |
| [`docs/startup_guide.md`](docs/startup_guide.md) | Setup, `AUTHENTIQ_*` env vars, pytest commands, harness CLI, verification boundaries | Guide / Testing | **Partially Outdated** (L66 cites `619 passed`; L117 says E2E rerun "remains pending" despite L120 `9839c65` and P1/P2; omits Priority 1 & Priority 2) | `README.md` §6–§7, `docs/kaggle_efficiency_guide.md` | Partial (`artifacts/test_results/`, `artifacts/validation/`) | **Consolidate / Update** (split verification history into Testing doc) |
| [`docs/kaggle_efficiency_guide.md`](docs/kaggle_efficiency_guide.md) | Kaggle T4 setup and execution commands for `bench_efficiency.py` & ownership tests | Guide | **Current** | `docs/startup_guide.md` | `scripts/bench_efficiency.py` | **Retain** (group under Testing/Guides) |
| [`docs/T4_EFFICIENCY_REPORT.md`](docs/T4_EFFICIENCY_REPORT.md) | Submission-formatted Priority 1 T4 7-method efficiency report (`efficiency_t4_20270102_074504`) | Benchmark Report | **Current / Duplicated** | `artifacts/validation/priority1/EFFICIENCY_REPORT.md` | `artifacts/validation/priority1/efficiency_benchmark.json`, `benchmark_console.log` | **Consolidate** (keep one canonical report + link raw JSON/log) |
| [`docs/validation/PRIORITY_2_VALIDATION.md`](docs/validation/PRIORITY_2_VALIDATION.md) | Priority 2 6-area functional validation report (`priority2_t4_20270102_083735`) | Validation Report | **Current** (untracked in git) | `README.md` §7 | `artifacts/validation/priority2/priority2_validation.json` + 27 JSONs + 9 logs | **Retain** (move/link cleanly in doc index) |

### B.2 Artifact & Scenario Reports (`artifacts/` & `tests/scenarios/`)

| File Path | Purpose | Type | Status | Overlaps With | Supporting Evidence | Recommended Action |
|---|---|---|---|---|---|---|
| [`artifacts/test_results/TEST_REPORT.md`](artifacts/test_results/TEST_REPORT.md) | Historical full local `pytest` report (`619 passed, 13 skipped`, `3302.71s`, `2027-01-01`) | Test Report | **Historical** (superseded by `675 passed` post-Stage 4E and current `716` collected) | `README.md` §7, `docs/startup_guide.md` §6 | `full_test_output.txt`, `test_summary.json` | **Retain as historical baseline** (label clearly as pre-Stage 1–4E baseline) |
| [`artifacts/validation/priority1/EFFICIENCY_REPORT.md`](artifacts/validation/priority1/EFFICIENCY_REPORT.md) | Auto-generated report from `bench_efficiency.py` (`efficiency_t4_20270102_074504`) | Benchmark Report | **Current / Duplicated** | `docs/T4_EFFICIENCY_REPORT.md` | `efficiency_benchmark.json`, `benchmark_console.log` | **Archive or keep as raw generated artifact** linked from canonical report |
| [`tests/scenarios/T-0.5_BLOCKER_RESOLUTION_PLAN.md`](tests/scenarios/T-0.5_BLOCKER_RESOLUTION_PLAN.md) | T-0.5 local-vs-T4 gap analysis & Stage A–D implementation plan | Historical Plan | **Historical / Superseded** (Stages A–D & `LlamaCppRuntime` subsequently implemented on Kaggle T4) | `T-0.5_READINESS_VALIDATION_REPORT.md`, `T-0.5_STAGE_A_IMPLEMENTATION_REPORT.md` | `t05_readiness_results.json` | **Archive** (move/link under Development History) |
| [`tests/scenarios/T-0.5_READINESS_VALIDATION_REPORT.md`](tests/scenarios/T-0.5_READINESS_VALIDATION_REPORT.md) | T-0.5 Stage 1–4 readiness audit (`BLOCKED` locally due to no T4/GGUF) | Historical Report | **Historical / Superseded** (`LlamaCppRuntime` later built & run on T4) | `T-0.5_BLOCKER_RESOLUTION_PLAN.md` | `t05_readiness_results.json` | **Archive** |
| [`tests/scenarios/T-0.5_STAGE_A_IMPLEMENTATION_REPORT.md`](tests/scenarios/T-0.5_STAGE_A_IMPLEMENTATION_REPORT.md) | T-0.5 Stage A hardware-independent runtime lifecycle implementation (`349 passed`) | Historical Report | **Historical** (Stage A complete; Stage B+ later done on T4) | `docs/archive/engineering_log.md` | `t05_stage_a_results.json` | **Archive** |
| [`tests/scenarios/T-6.2_DEV_EVALUATION_REPORT.md`](tests/scenarios/T-6.2_DEV_EVALUATION_REPORT.md) | T-6.2 dev suite evaluation (`63/63` runs under `MockLLMRuntime`, `E-09`/`E-10`/`P22`) | Test Report | **Current (Mock Scope)** | `SOLUTION.md` §8A–B | `t62_dev_results.json` | **Retain & link** from Testing & Validation |
| [`tests/scenarios/T-6.3_REPRO_ROBUSTNESS_REPORT.md`](tests/scenarios/T-6.3_REPRO_ROBUSTNESS_REPORT.md) | T-6.3 `harness repro` determinism (`46/46` `identical: true`) & robustness report | Test Report | **Current (Mock Scope)** | `SOLUTION.md` §8A | `t63_repro_results.json` | **Retain & link** from Testing & Validation |
| [`tests/fixtures/synthetic_candidates/README.md`](tests/fixtures/synthetic_candidates/README.md) | Documentation for T-6.1 synthetic `dev/` and `held_out/` bundles | Fixture Guide | **Current** | `docs/archive/09_*` | `scripts/build_synthetic_bundles.py` | **Retain** |

### B.3 Archived Planning & Engineering Documents (`docs/archive/`)

| File Path | Purpose | Type | Status | Overlaps With | Supporting Evidence | Recommended Action |
|---|---|---|---|---|---|---|
| [`docs/archive/00_MASTER_OVERVIEW.md`](docs/archive/00_MASTER_OVERVIEW.md) | Pre-implementation master overview ("no implementation code exists") | Historical Spec | **Historical / Obsolete as current** | `README.md`, `docs/architecture.md` | N/A (pre-code) | **Keep in `archive/`** (add clear archive banner if needed) |
| [`docs/archive/01_PROBLEM_ANALYSIS.md`](docs/archive/01_PROBLEM_ANALYSIS.md) | Initial problem framing & 7-method breakdown | Historical Spec | **Historical** | `README.md` §1, `RESEARCH.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/02_REQUIREMENTS_AND_CONSTRAINTS.md`](docs/archive/02_REQUIREMENTS_AND_CONSTRAINTS.md) | Requirement register (`PREP-*`, `JDG-*`, `CON-*`, `OQ-*`) | Historical Spec | **Historical** | `SOLUTION.md` §1.2–1.3 | `14_TRACEABILITY_MATRIX.md` | **Keep in `archive/`** |
| [`docs/archive/03_RESEARCH_PLAN_AND_READING_LIST.md`](docs/archive/03_RESEARCH_PLAN_AND_READING_LIST.md) | Research plan & reading list for `RESEARCH.md` | Historical Plan | **Historical** | `RESEARCH.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/04_LOCAL_MODEL_AND_HARDWARE.md`](docs/archive/04_LOCAL_MODEL_AND_HARDWARE.md) | Pre-execution T4 strategy; §8 Results table says `*None run yet*` and `D-M1`–`D-M7` `Open` | Historical Plan | **Historical / Outdated** vs. P1/P2 T4 runs | `docs/T4_EFFICIENCY_REPORT.md`, `docs/validation/PRIORITY_2_VALIDATION.md` | Superseded by P1/P2 | **Keep in `archive/`** |
| [`docs/archive/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](docs/archive/05_SYSTEM_ARCHITECTURE_AND_MODULES.md) | Detailed pre-implementation 11-module design | Historical Spec | **Historical** (superseded by `docs/architecture.md` + `src/`) | `docs/architecture.md` | `src/ai_interviewer/` | **Keep in `archive/`** |
| [`docs/archive/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](docs/archive/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md) | Harness contracts & early internal model specs | Historical Spec | **Historical** | `starter-kit/docs/`, `models.py` | `src/ai_interviewer/models.py` | **Keep in `archive/`** |
| [`docs/archive/07_DECISION_RECORDS.md`](docs/archive/07_DECISION_RECORDS.md) | Architectural decision records (`D-001`–`D-019`, `D-M1`–`D-M7`) | Decision Record | **Mixed** (historical + active `T-5.1` / `D-M*` context) | `engineering/CHANGE_REGISTER.md` | `src/` | **Review / Extract active ADRs** or keep in `archive/` with summary |
| [`docs/archive/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](docs/archive/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md) | Threat model, fairness, evidence & heuristics policy | Historical Spec | **Historical** | `SOLUTION.md` §5, `engineering/policies/*` | `tests/security/`, `tests/fairness/` | **Keep in `archive/`** |
| [`docs/archive/09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`](docs/archive/09_TESTING_BENCHMARKS_AND_EDGE_CASES.md) | Pre-implementation test plan (`No tests run`) | Historical Plan | **Historical / Outdated** | `README.md` §7, `tests/scenarios/` | Superseded by actual tests | **Keep in `archive/`** |
| [`docs/archive/10_DIFFERENTIATING_FEATURE.md`](docs/archive/10_DIFFERENTIATING_FEATURE.md) | Deferred counterfactual challenge spec (`T-6.5`) | Historical Spec | **Deferred / Historical** | `16_IMPLEMENTATION_TASK_REGISTER.md` | Not implemented | **Keep in `archive/`** |
| [`docs/archive/11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](docs/archive/11_ROADMAP_ACCEPTANCE_AND_RISKS.md) | Initial 21-day roadmap & risk register | Historical Plan | **Historical** | `15_PHASE_WISE_IMPLEMENTATION_PLAN.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/12_ENGINEERING_LOG_TEMPLATE.md`](docs/archive/12_ENGINEERING_LOG_TEMPLATE.md) | Blank template for `engineering_log.md` | Template | **Historical** | `engineering_log.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](docs/archive/13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md) | Coding-agent rules & `WP-01`–`WP-24` | Historical Guide | **Historical** | `15_PHASE_WISE_IMPLEMENTATION_PLAN.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/14_TRACEABILITY_MATRIX.md`](docs/archive/14_TRACEABILITY_MATRIX.md) | Requirement-to-module-to-test traceability matrix | Historical Spec | **Historical / Incomplete** (pre-Stage 4E/P1/P2) | `02_REQUIREMENTS_AND_CONSTRAINTS.md` | Partial | **Keep in `archive/`** |
| [`docs/archive/15_PHASE_WISE_IMPLEMENTATION_PLAN.md`](docs/archive/15_PHASE_WISE_IMPLEMENTATION_PLAN.md) | 690-line Phase 0–8 implementation plan | Historical Plan | **Historical** | `16_IMPLEMENTATION_TASK_REGISTER.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/16_IMPLEMENTATION_TASK_REGISTER.md`](docs/archive/16_IMPLEMENTATION_TASK_REGISTER.md) | Task register mixing `Not Started` (`T-6.1`–`T-6.3`) with `2027-01-01` T4 optimization notes | Mixed Plan / Tracking | **Outdated / Conflicting** (mixes historical `Not Started` with recent T4 notes) | `engineering_log.md`, `tests/scenarios/` | Partial | **Keep in `archive/`** (label historical status clearly) |
| [`docs/archive/DOCUMENTATION_CHANGELOG.md`](docs/archive/DOCUMENTATION_CHANGELOG.md) | 22-entry chronological log of doc updates (has uncommitted Entry 22) | Changelog | **Current (in `archive/`!)** | `engineering_log.md` | Matches repo history | **Move out of `archive/`** or link as active changelog |
| [`docs/archive/engineering_log.md`](docs/archive/engineering_log.md) | 1,567-line engineering log (`L-0001`–`L-0038`, header still says `# 12 — Engineering Log Template`) | Engineering Log | **Current-ish / Misnamed Header** (stops at `L-0038` before P1/P2) | `16_IMPLEMENTATION_TASK_REGISTER.md`, `DOCUMENTATION_CHANGELOG.md` | Detailed per-entry logs | **Keep in `archive/` / History** (fix header title) |
| [`docs/archive/engineering/CHANGE_REGISTER.md`](docs/archive/engineering/CHANGE_REGISTER.md) | Policy change register (`CHG-T51A-01`..`CHG-T53-01`) | Policy Register | **Historical / Policy** | `07_DECISION_RECORDS.md` | N/A | **Keep in `archive/`** |
| [`docs/archive/engineering/designs/T-5.1_JUDGMENT_ENGINE_DESIGN.md`](docs/archive/engineering/designs/T-5.1_JUDGMENT_ENGINE_DESIGN.md) | 708-line Judgment Engine design & readiness review | Design Doc | **Historical / Reference** | `src/ai_interviewer/judgment/` | `test_judgment.py` | **Keep in `archive/`** |
| `docs/archive/engineering/policies/` (`T-5.1A`, `T-5.1B`, `T-5.3`) | Judgment, ownership (`B-01`–`B-21`), and ranking (`RNK-P1`–`RNK-P4`) policy specs | Policy Specs | **Reference / Active Policy** | `07_DECISION_RECORDS.md` | `test_judgment.py`, `test_ranker.py` | **Keep in `archive/`** (link from Architecture/Decisions) |
| `docs/archive/engineering/reports/` (`AUD01_AUD05`, `INDEPENDENT_AUDIT_F01_F06`, `P1_REMEDIATION_F01_F06`) | Earlier internal code audit & remediation reports | Historical Audit | **Historical** | N/A | Historical fixes | **Keep in `archive/`** |

---

## Section C — Testing Inventory

### C.1 `pytest` Suites (`pytest --collect-only -q` → **716 tests collected**)

- **Unit & Regression (`tests/unit/`, 49 test files + `real_model_helpers.py`):**
  - Core & Models: `test_smoke.py`, `test_models.py`, `test_hashing.py`, `test_registry.py`, `test_state.py`, `test_validators.py`, `test_evidence_ledger.py`
  - Harness & Adapter: `test_adapter_schemas.py`, `test_stdio_server.py`
  - Ingest & Repo Intel: `test_ingest.py`, `test_repo_git_build.py`, `test_repo_parser.py`, `test_repo_relationships.py`
  - Claims, Job & Brief: `test_claims_match.py`, `test_claims_verify.py`, `test_job.py`, `test_brief.py`
  - Planner & Adaptive Follow-up: `test_planner.py`, `test_planner_select.py`, `test_adaptive_decision.py`, `test_interview_memory.py`, `test_mt10_followup.py`, `test_copilot_adaptive_followup.py`
  - Evaluator & Evidence: `test_asked_handler.py`, `test_evaluator.py`, `test_answer_guard.py`, `test_atomic_checklists.py`, `test_fact_grounding.py`, `test_fix03_evaluation_quality.py`, `test_e05_checklist_and_metadata_regressions.py`, `test_e2e_evidence_pipeline.py`, `test_ownership_evidence_routing.py`
  - Judgment, Notes, Report & Rank: `test_judgment.py`, `test_notes_report.py`, `test_ranker.py`
  - LLM Gateway & Runtime: `test_llm_gateway.py`, `test_llm_gateway_stage_a.py`, `test_llama_cpp_runtime.py`, `test_inference_efficiency_configs.py`, `test_real_model_helpers.py`
  - Real-Model (skip without `.gguf` + `llama_cpp`): `test_atomic_checklists_real_model.py` (`5` tests), `test_fact_grounding_real_model.py` (`8` tests) — **13 real-model tests total**
  - Tooling & Validation Unit Tests: `test_bench_e05_probe.py`, `test_bench_efficiency.py`, `test_bench_structured_output.py`, `test_diagnose_context_budgets.py`, `test_kaggle_runner.py`, `test_priority2_functional_validation.py`, `test_synthetic_bundles.py`
- **Integration (`tests/integration/`, 4 files):** `test_atomic_checklist_pipeline.py`, `test_fact_grounding_pipeline.py`, `test_relationship_question_pipeline.py`, `test_repo_intel_samples.py`
- **Security (`tests/security/`, 1 file):** `test_injections.py`
- **Fairness (`tests/fairness/`, 1 file):** `test_paired.py`
- **Robustness (`tests/robustness/`, 1 file):** `test_edge_cases.py`

### C.2 Scenario, Benchmark & Validation Scripts (`tests/benchmarks/`, `tests/scenarios/`, `scripts/`)

- **Scenario Suites (`tests/scenarios/`):** `run_dev_suite.py` (`T-6.2`), `run_repro_suite.py` (`T-6.3`)
- **Benchmark Scripts (`tests/benchmarks/`):** `bench_record_t44.py`, `run_harness_t44.py`, `Dockerfile.python311`
- **Kaggle & Benchmark Scripts (`scripts/`):**
  - `bench_efficiency.py` (Priority 1 7-method harness benchmark + `psutil` RSS + `nvidia-smi` VRAM)
  - `validate_priority2.py` (Priority 2 6-area functional validation runner)
  - `kaggle_runner.py` (Kaggle T4 validation orchestrator)
  - `bench_runtime.py` (`E-01`), `bench_structured_output.py` (`E-04`), `bench_e05_probe.py` (`E-05`), `bench_stage4_mt05.py` (Stage 4A–4D `MT-05` sweep)
  - `diagnose_context_budgets.py`, `validate_local_model.py`
  - `build_synthetic_bundles.py`, `synthetic_data_dev.py`, `synthetic_data_held_out.py`, `synthetic_spec_types.py`

### C.3 Available Result & Evidence Files (`artifacts/` & `tests/scenarios/`)

- **Local Full-Suite Baseline (`artifacts/test_results/`):** `TEST_REPORT.md`, `full_test_output.txt`, `test_summary.json` (`2027-01-01T08:05:23+05:30`, `619 passed, 0 failed, 13 skipped` in `3302.71s`)
- **Scenario Results (`tests/scenarios/`):** `t05_readiness_results.json`, `t05_stage_a_results.json`, `t62_dev_results.json`, `t63_repro_results.json`
- **Priority 1 Kaggle T4 (`artifacts/validation/priority1/`):** `efficiency_benchmark.json`, `EFFICIENCY_REPORT.md`, `benchmark_console.log`
- **Priority 2 Kaggle T4 (`artifacts/validation/priority2/`):** `priority2_validation.json`, 9 logs under `logs/`, and 27 harness JSONs (`report.json`, `transcript.json`, `validation.json`, `ranking.json`) under `harness_runs/`

---

## Section D — Testing Evidence Matrix

| Test Category | Test / Run | Environment | Evidence Available | Result | Confidence / Status |
|---|---|---|---|---|---|
| **Local (Mock)** | Full `pytest` baseline (`2027-01-01`) | Windows 11, Python 3.13.7, `MockLLMRuntime` | `artifacts/test_results/{TEST_REPORT.md, test_summary.json, full_test_output.txt}` | `619 passed, 0 failed, 13 skipped` (`3302.71s`) | **Verified Historical** (superseded; `716` tests now collected) |
| **Local (Mock)** | Post-Stage 4E full `pytest` (`2027-01-01`) | Windows 11, Python 3.13.7, `MockLLMRuntime` | Reported in `README.md`, `startup_guide.md`, `engineering_log.md` (`L-0036`) — **no raw log/JSON committed** | `675 passed, 0 failed, 13 skipped` (`2955.34s`) | **Reported / Unarchived Raw Output** (predates `213a17d`, `905c8a8`, `311b07c`) |
| **Local (Mock)** | Targeted suites (`L-0037`, `L-0038`, `9839c65` docs) | Windows 11, Python 3.13.7, `MockLLMRuntime` | Reported in `engineering_log.md` & `startup_guide.md` (`107`, `108`, `81`, `17`, `43` passed) — **no raw logs committed** | All reported targeted suites passed (`0` failed) | **Reported / Targeted** |
| **Mock-LLM (`T-6.2`)** | Dev persona, injection (`E-09`), fairness (`E-10`, `P22`) | Windows, `MockLLMRuntime` | `tests/scenarios/T-6.2_DEV_EVALUATION_REPORT.md`, `t62_dev_results.json` | `63/63` runs exit `0`; `0` problems/warnings; `0/43` false `Not Author` (gate off) | **Verified (Mock Only)** |
| **Mock-LLM (`T-6.3`)** | `harness repro` determinism & cross-mode | Windows, `MockLLMRuntime` | `tests/scenarios/T-6.3_REPRO_ROBUSTNESS_REPORT.md`, `t63_repro_results.json` | `46/46` repro runs `identical: true` (`92` interviews); `rank` determinism passed | **Verified (Mock Only)** |
| **Mock-LLM (`T-0.5`)** | Stage A runtime lifecycle & fake bindings | Windows, `FakeNativeRuntime` + `MockLLMRuntime` | `tests/scenarios/T-0.5_STAGE_A_IMPLEMENTATION_REPORT.md`, `t05_stage_a_results.json` | `54 passed` focused; `18 passed` RSF; `349 passed` full suite | **Verified Historical** |
| **Real-Model (Kaggle T4)** | Focused `MT-07` + `EV-01` milestone | Kaggle Linux, Python 3.12.3, Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python 0.3.38` | Reported in `README.md` & `startup_guide.md` — **no raw pytest log committed** | `13 passed, 0 failed` (`67.49s`); 2 `MT-07` cases logged `EV-01` timeout fallbacks | **Reported / Raw Log Missing Locally** |
| **Real-Model E2E (Kaggle T4)** | `verified_e2e_20270101_211642` (commit `9839c65`, 3 scripted turns) | Kaggle Tesla T4 `16 GB`, `Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`, `n_batch=512`, `flash_attn=true` | Reported in `README.md` & `startup_guide.md` — **not in local workspace** (confirmed by `efficiency_benchmark.json`) | Exit `0`; `3/3` `record()` `< 20s` (`12.30s`, `15.04s`, `12.13s`); `Understanding L1` (`4` evidence entries); `verdict: Inconclusive` | **Reported / Raw Transcripts Missing Locally** |
| **Real-Model E2E (Kaggle T4)** | Early E2E & Stages 1–4E (`stage4e_direct_e2e_*`, `final_e2e_*`, `final_validation_*`, `cd62292_e2e_*`) | Kaggle Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M` | Documented in `startup_guide.md` & `engineering_log.md` (`L-0035`–`L-0038`) — **no raw `runs/` logs locally** | Early runs had `0` evidence / `MT-04`/`MT-09` timeouts / Q&A mismatches; fixed iteratively through `9839c65` | **Historical Progression / Raw Logs Missing** |
| **Priority 1 (Kaggle T4)** | `efficiency_t4_20270102_074504` (commit `905c8a8`, `dirty=True`) | Kaggle Tesla T4 (`15,360 MiB`), Python 3.12.3, `Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true` | `artifacts/validation/priority1/{efficiency_benchmark.json, EFFICIENCY_REPORT.md, benchmark_console.log}`, `docs/T4_EFFICIENCY_REPORT.md` | `6/6` candidates `exit 0`, `valid=true`, `0` violations; `start` mean `127.775s` (max `139.002s`); `record` mean `4.144s` (max `5.202s`); `report` mean `0.096s`; `rank` `0.444s`; peak RSS `4935.379 MiB`; peak device VRAM `2485.0 MiB` | **Verified Locally (3-turn scripted workload, not 10-turn)** |
| **Priority 2 (Kaggle T4)** | `priority2_t4_20270102_083735` | Kaggle Tesla T4, Python 3.12.3, `Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true` | `artifacts/validation/priority2/priority2_validation.json`, 27 JSONs in `harness_runs/`, 9 logs in `logs/`, `docs/validation/PRIORITY_2_VALIDATION.md` | `6/6` areas PASSED (`all_passed=true`): `ai_only`, grounding (`4` understanding entries), repo/answer injection (`Inconclusive`, Turn 3 `MT-08` `5.0s` timeout withheld), `repro` (`identical=true`), `rank` consistency, `10`-question cap (`2 passed in 1.29s`) | **Verified Locally (protocol/safety/determinism; not hiring accuracy)** |
| **Kaggle T4 (`E-04`, `E-05`)** | `E-04` (`json_schema`), `E-05` (`MT-03` probe) | Kaggle Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M` | Mentioned in `README.md` (`E-04` `200/200`, `32/200` overruns; `E-05` PASSED) — **no raw logs committed** | Reported PASS (`E-04` `200/200`, `32/200` timeout overruns) | **Reported / Unverified Locally** |

---

## Section E — Conflicts and Outdated Statements

1. **Test count drift across active docs:**
   - [`README.md`](README.md#L5) (L5, L134) and [`docs/startup_guide.md`](docs/startup_guide.md#L66) (L66) show `619 passed, 13 skipped` in command comments/banner alongside `675 passed` in the summary table, while `pytest --collect-only -q` now collects **716 tests** after commits `213a17d`, `905c8a8`, and `311b07c`.
2. **Stale "rerun pending" statement in [`docs/startup_guide.md`](docs/startup_guide.md#L117):**
   - Line 117 states `"full end-to-end real-model interview rerun remains pending"` (from Stage 4E), directly contradicting lines 120–126 (`verified_e2e_20270101_211642` at `9839c65`) and Priority 1/Priority 2 T4 runs.
3. **`.env.example` outdated `n_batch` comment:**
   - [`.env.example`](.env.example#L14) lists `# AUTHENTIQ_N_BATCH=128`, whereas the verified `llama_cpp` default in `RuntimeConfig` and Priority 1/Priority 2 T4 runs is `n_batch=512`.
4. **Repository structure & navigation omissions in [`README.md`](README.md#L79-L87):**
   - Section 5 tree omits `docs/T4_EFFICIENCY_REPORT.md`, `docs/kaggle_efficiency_guide.md`, `docs/validation/PRIORITY_2_VALIDATION.md`, `docs/images/`, and the entire `artifacts/` directory.
5. **Duplicate Priority 1 reports:**
   - [`docs/T4_EFFICIENCY_REPORT.md`](docs/T4_EFFICIENCY_REPORT.md) and [`artifacts/validation/priority1/EFFICIENCY_REPORT.md`](artifacts/validation/priority1/EFFICIENCY_REPORT.md) both document `efficiency_t4_20270102_074504` with slightly different formatting/tables.
6. **Candidate-authored [`SOLUTION.md`](SOLUTION.md#L316-L385) (REPORT-ONLY — DO NOT EDIT):**
   - §7.4 (L318), §8 Layer C/D (L347–366), and §9 (L373, L382) still state that real `.gguf` loading, live inference, and T4 benchmarks are `"Not Verified"` / `"Pending T4 measurement"`, which predates the Kaggle T4 E2E (`9839c65`), Priority 1 (`efficiency_t4_20270102_074504`), and Priority 2 (`priority2_t4_20270102_083735`) runs.
   - §7.2 (L269) cites `max_tokens` `64–512`, whereas `src/ai_interviewer/llm_gateway/tasks.py` and `docs/architecture.md` use `64–384`.
   - §8 Layer A (L329) cites `398 passed` (historical count).
7. **Task register & archive status conflicts (`docs/archive/`):**
   - [`docs/archive/16_IMPLEMENTATION_TASK_REGISTER.md`](docs/archive/16_IMPLEMENTATION_TASK_REGISTER.md#L40-L43) marks `T-6.1`, `T-6.2`, `T-6.3` as `Not Started` even though `T-6.2` and `T-6.3` have completed reports/JSONs in `tests/scenarios/`, while lines 60–77 append `2027-01-01` T4 optimization notes.
   - [`docs/archive/engineering_log.md`](docs/archive/engineering_log.md#L1) still has the title `# 12 — Engineering Log Template` and stops at `L-0038` (missing Priority 1 and Priority 2 entries), while `L-0038` cites `MT-04` `max_tokens=144` / `MT-09` `max_tokens=64` (later tuned to `160` / `96` in `tasks.py`).
   - [`docs/archive/DOCUMENTATION_CHANGELOG.md`](docs/archive/DOCUMENTATION_CHANGELOG.md) is an active changelog (updated `2027-01-02`) stored inside `docs/archive/`.
   - [`docs/archive/04_LOCAL_MODEL_AND_HARDWARE.md`](docs/archive/04_LOCAL_MODEL_AND_HARDWARE.md#L129-L137) and [`docs/archive/09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`](docs/archive/09_TESTING_BENCHMARKS_AND_EDGE_CASES.md) are pre-implementation ("No tests run", "*None run yet*") and need clear historical framing if linked.
8. **Python version note consistency:**
   - `pyproject.toml`, `docs/architecture.md`, and `docs/startup_guide.md` cite target container Python `3.11` (`tests/benchmarks/Dockerfile.python311`), while all Kaggle T4 runs executed on Python `3.12.3` and local Windows runs on Python `3.13.7`.

---

## Section F — Missing Evidence (Mentioned in Docs, Absent Locally)

1. **`verified_e2e_20270101_211642` (commit `9839c65`):** Mentioned in `README.md` and `docs/startup_guide.md`; explicitly noted as `"Not present in local workspace"` in `artifacts/validation/priority1/efficiency_benchmark.json`.
2. **Earlier Kaggle T4 E2E & Stage 1–4E logs:** `runs/stage4e_direct_e2e_20270101_131754`, `runs/final_e2e_20270101_140708`, `runs/final_validation_20270101_170611`, `runs/cd62292_e2e_20270101_174551`, and Stage 4A–4E raw outputs (`runs/` is gitignored).
3. **`E-04` (`200/200` `json_schema`, `32/200` overruns) & `E-05` (`MT-03` probe) raw logs:** Referenced in `README.md` and `docs/startup_guide.md`; no raw logs or JSONs exist locally.
4. **Kaggle `MT-07` + `EV-01` (`13 passed in 67.49s`) raw pytest log:** Referenced in `README.md` and `docs/startup_guide.md`; no raw log file exists locally.
5. **Post-Stage 4E (`675 passed`) and targeted (`107`/`108`/`81`/`17`/`43` passed) local pytest logs:** No raw output/JSON files committed; only `619 passed` has `artifacts/test_results/`.
6. **Current full-suite local pytest run (`716` collected):** No full-suite run exists after commits `cd62292`–`311b07c`.
7. **Unvalidated real-model scope:** `design_reasoning` L3/L4 real-model E2E, full 10-turn real-model T4 latency benchmark (Priority 1 used 3 scripted turns), `held_out/` benchmark execution (`T-7.3`), and active `T-5.1` ownership/verdict gates (`verdict` remains `Inconclusive`).

---

## Section G — Proposed Documentation Structure

```text
AuthentIQ/
├── README.md                          # Concise entry point, quickstart, current status, nav links
├── RESEARCH.md                        # Candidate-authored (untouched)
├── SOLUTION.md                        # Candidate-authored (untouched)
├── docs/
│   ├── INDEX.md                       # Central documentation map (Getting Started -> History)
│   ├── getting_started.md             # Setup, AUTHENTIQ_* env vars, running tests & harness (from startup_guide.md)
│   ├── architecture.md                # System architecture, modules, 11 LLM tasks, E2E flow
│   ├── kaggle_guide.md                # Kaggle T4 execution guide (from kaggle_efficiency_guide.md)
│   ├── testing_and_validation.md      # Unified testing strategy, local/mock/real/E2E/P2 summary & matrix
│   ├── benchmarks.md                  # Priority 1 T4 efficiency benchmark & hardware/runtime configs
│   ├── validation/
│   │   └── PRIORITY_2_VALIDATION.md   # Detailed Priority 2 6-area validation report
│   ├── images/                        # Architecture & flow diagrams
│   └── archive/                       # Historical planning (00–16), engineering_log.md, engineering/, CHANGELOG.md
└── artifacts/
    ├── test_results/                  # Local full-suite pytest reports & JSON summaries
    └── validation/
        ├── priority1/                 # Raw efficiency_benchmark.json, benchmark_console.log, generated report
        └── priority2/                 # Raw priority2_validation.json, harness_runs/, logs/
```

**Navigation Design:** Every benchmark/validation claim in `README.md` or `docs/testing_and_validation.md` links in a 4-hop chain:  
`Summary (README / INDEX) → Detailed Report (docs/) → Raw JSON (artifacts/) → Execution Log (artifacts/.../logs/)`.

---

## Section H — Recommended Cleanup Plan

- **P0 — Correctness & Serious Contradictions:**
  1. Fix stale `"remains pending"` E2E contradiction in `docs/startup_guide.md` and update `619` vs `675` vs `716` test counts across `README.md` and `docs/startup_guide.md` (after running or clearly labeling the latest suite scope).
  2. Update `.env.example` `# AUTHENTIQ_N_BATCH=128` → `512` to match `RuntimeConfig` and T4 runs.
  3. Reconcile `README.md` §5 repository tree so `docs/T4_EFFICIENCY_REPORT.md`, `docs/kaggle_efficiency_guide.md`, `docs/validation/PRIORITY_2_VALIDATION.md`, and `artifacts/` are accurately listed.
  4. Explicitly label `E-04`, `E-05`, `verified_e2e_20270101_211642`, and `MT-07+EV-01` as *"reported from Kaggle; raw logs not stored locally"*, and separate `3`-turn scripted benchmarks from `10`-turn coverage.
- **P1 — Navigation & Structural Improvements:**
  1. Create `docs/INDEX.md` as the single documentation hub.
  2. Split `docs/startup_guide.md` §6 ("Verification Boundaries") into a dedicated `docs/testing_and_validation.md` linked to `tests/scenarios/T-6.2_*`, `T-6.3_*`, `artifacts/test_results/`, and `artifacts/validation/`.
  3. Consolidate `docs/T4_EFFICIENCY_REPORT.md` and `artifacts/validation/priority1/EFFICIENCY_REPORT.md` (keep `docs/T4_EFFICIENCY_REPORT.md` or `docs/benchmarks.md` as the human report and reference raw JSON/log in `artifacts/validation/priority1/`).
  4. Move `docs/archive/DOCUMENTATION_CHANGELOG.md` to `docs/CHANGELOG.md` (or clearly mark `archive/` as historical-only) and archive `tests/scenarios/T-0.5_*.md` into `docs/archive/reports/` (or link clearly as historical).
- **P2 — Wording, Duplication & Formatting:**
  1. Fix `# 12 — Engineering Log Template` title at top of `docs/archive/engineering_log.md` and add a short archive header note to `docs/archive/00_MASTER_OVERVIEW.md`, `04_*`, `09_*`, and `16_*`.
  2. Standardize Python version wording across `README.md`, `docs/architecture.md`, and `docs/startup_guide.md` (`>=3.10`, target `3.11`/`3.12`, locally tested `3.13.7`).
- **P3 — Optional Improvements:**
  1. Add a brief `artifacts/README.md` explaining the layout of `test_results/` and `validation/`.
  2. Add a `Makefile` or PowerShell helper note for regenerating `artifacts/test_results/` cleanly.

---

## Section I — Questions Requiring Your Decision

1. **`docs/` vs `doc/` packaging (`OQ-10` / `T-8.3`):** The problem statement PDF p.5 mentions `doc/`, while the repository uses `docs/`. Should we keep `docs/` or rename/mirror to `doc/` before final packaging?
2. **`SOLUTION.md` updates:** Because `SOLUTION.md` is candidate-authored, I did not edit it. Do you want to update `SOLUTION.md` §7.2, §7.4, §8, and §9 yourself to reflect the completed Kaggle T4 Priority 1, Priority 2, and E2E results?
3. **Uncommitted Priority 2 & Priority 1 artifacts:** `artifacts/validation/priority1/`, `artifacts/validation/priority2/`, and `docs/validation/PRIORITY_2_VALIDATION.md` are currently untracked, and `README.md` / `DOCUMENTATION_CHANGELOG.md` have unstaged edits. Should the cleanup phase commit all of these into the proposed structure?
4. **Full 716-test local `pytest` run:** Should we run the full local `pytest` suite once (expect ~50 min on Windows) during cleanup so `artifacts/test_results/` reflects the current `716` tests rather than the historical `619` baseline?
5. **Duplicate `EFFICIENCY_REPORT.md`:** Should `artifacts/validation/priority1/EFFICIENCY_REPORT.md` be kept alongside `docs/T4_EFFICIENCY_REPORT.md` as raw tool output, or removed in favor of one canonical report?
