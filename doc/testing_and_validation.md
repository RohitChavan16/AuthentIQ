# AuthentIQ — Testing & Validation Overview

AuthentIQ's verification strategy separates **deterministic local core tests**, **mock-LLM scenario suites**, **focused real-model tests**, and **real NVIDIA Tesla T4 (`Qwen2.5-7B-Instruct Q4_K_M`) harness validations**. Every result below identifies its exact scope, environment, and supporting evidence.

---

## 1. Seven-Method Harness Coverage

| Harness Method | Unit / Mock Coverage | Real Tesla T4 Coverage (`Qwen2.5-7B-Instruct Q4_K_M`) | Evidence Links |
|---|---|---|---|
| `start()` | Full pipeline (`ingest`, `repo_intel`, `claims`, `job`, `planner`, `Brief`) verified across unit, integration, `T-6.2` (`63/63`), and `T-6.3` (`46/46`) | **6/6** candidates (`candidate_01`–`06`) `exit 0`, `valid=true` in Priority 1 (mean `127.775s`, max `139.002s` vs `600s` limit); `ai_only` & injection cases in Priority 2 | [doc/benchmarks.md](benchmarks.md), [PRIORITY_2_VALIDATION.md](validation/PRIORITY_2_VALIDATION.md) |
| `suggest()` | Deterministic `CoverageMatrix` selection, `ai_only` stop (`question: null`), 10-question cap, Phase B follow-ups | **18/18** calls in Priority 1 (mean `0.00049s`); autonomous `ai_only` selection & `10`-question cap (`2 passed in 1.29s`) in Priority 2 | [benchmarks.md](benchmarks.md), [priority2_validation.json](../artifacts/validation/priority2/priority2_validation.json) |
| `asked()` | Question classification (`suggested_verbatim`, `suggested_modified`, `interviewer_own`), `P21` neutrality, `MT-06` | **18/18** calls in Priority 1 (mean `0.00059s`); `asked()` area/level rubric verified in E2E (`9839c65`) and Priority 2 | [benchmarks.md](benchmarks.md), [area2_grounded_cand01/transcript.json](../artifacts/validation/priority2/harness_runs/area2_grounded_cand01/transcript.json) |
| `record()` | `MT-07` (ad-hoc checklist), `MT-08` (answer grader), `MT-09` (diagnostic assertions), `EV-01` (fact grounding), `answer_guard`, `EvidenceLedger`, `MT-10` (follow-up) validation | **18/18** calls in Priority 1 (mean `4.144s`, max `5.202s` vs `20s` limit); `4` grounded `understanding` evidence entries in Priority 2 & `9839c65` E2E; `14/14` scenarios `<= 15.24s` in Priority 3B (`0` `MT-08` timeouts) | [benchmarks.md](benchmarks.md), [PRIORITY_3B_VALIDATION.md](validation/PRIORITY_3B_VALIDATION.md), [area2_grounded_cand01/report.json](../artifacts/validation/priority2/harness_runs/area2_grounded_cand01/report.json) |
| `notes()` | Rolling `verified` / `contradicted` / `unclear` snapshots & anchor revalidation | **18/18** calls in Priority 1 (mean `0.00877s`); identical `notes` across `harness repro` in Priority 2 Area 4 | [benchmarks.md](benchmarks.md), [area4_repro.log](../artifacts/validation/priority2/logs/area4_repro.log) |
| `report()` | Conservative `JudgmentEngine` aggregation, `Inconclusive` gates, template rendering | **6/6** `report.json` valid in Priority 1 (mean `0.0960s`); all Priority 2 reports `valid=true`, `identical: true` in `repro` | [benchmarks.md](benchmarks.md), [PRIORITY_2_VALIDATION.md](validation/PRIORITY_2_VALIDATION.md) |
| `rank()` | Model-free Pareto dominance + Tarjan SCC + Kahn topological sort (`RNK-P1`–`RNK-P4`) | Standalone `harness rank` across `6` candidates (`0.444s` vs `600s` limit) in Priority 1; repeated `rank()` consistency (`ranking_identical: true`) in Priority 2 Area 5 | [benchmarks.md](benchmarks.md), [area5_rank1/ranking.json](../artifacts/validation/priority2/harness_runs/area5_rank1/ranking.json) |

> **Method Execution vs. Assessment Quality:** Passing all seven harness methods with `exit 0` and `valid=true` proves protocol compliance, schema validity, bounded latency, grounding provenance, injection isolation, and determinism. It does **not** claim statistical classification accuracy against unseen human hiring labels while `[OPEN]` `T-5.1` policy gates (`NotAuthorVerdictGate`, `skills.ownership.level`, `job_fit[].level`) remain conservatively set to `Inconclusive` / `null`.

---

## 2. Testing Evidence by Category

### A. Local Unit, Integration & Regression Tests
- **Current Suite Size:** **733 tests collected** (`pytest --collect-only -q` across `tests/unit/`, `tests/integration/`, `tests/security/`, `tests/fairness/`, and `tests/robustness/`).
- **Priority 3B Full Sequential Run (`18a039c`, `2027-01-02`):** **718 passed, 0 failed, 13 skipped** in `3677.72s` (`731` collected at that commit) on Windows Python `3.13.7` under `MockLLMRuntime` — preserved in [artifacts/test_results/priority3b_full_regression/TEST_REPORT.md](../artifacts/test_results/priority3b_full_regression/TEST_REPORT.md) and [test_summary.json](../artifacts/test_results/priority3b_full_regression/test_summary.json).
- **Priority 3B Targeted Post-Calibration Run (`4414726`, `2027-01-02`):** **70 passed, 0 failed, 0 skipped** in `1074.72s` (`test_evaluator.py`, `test_priority3b_assessment_reliability.py`, `test_evidence_ledger.py`, `test_ownership_evidence_routing.py`, `test_notes_report.py`, `test_e2e_evidence_pipeline.py`).
- **Pre-Stage 1–4E Full Baseline (Verified Historical, `2027-01-01`):** **619 passed, 0 failed, 13 skipped** in `3302.71s` on Windows Python `3.13.7` — preserved in [TEST_REPORT.md](../artifacts/test_results/TEST_REPORT.md).

### B. Mock-LLM Scenarios (`MockLLMRuntime`)
- **`T-6.2` Development Suite (Personas, Injection `E-09`, Fairness `E-10` & `P22`):** **63/63** applicable runs (`32` synthetic cases × `2` modes) exited `0` with `0` validation problems/warnings, `0` `V-12` output-echo leaks, `0/4` assessment/question diffs on `E-10` fluency pairs, and `0/2` assessment diffs on `P22` identity swaps. Evidence: [T-6.2_DEV_EVALUATION_REPORT.md](../tests/scenarios/T-6.2_DEV_EVALUATION_REPORT.md), [t62_dev_results.json](../tests/scenarios/t62_dev_results.json).
- **`T-6.3` Reproducibility & Robustness Suite:** **46/46** `harness repro` runs (`92` individual interviews across `--class` and `--cmd stdio_server`) achieved `identical: true` (`0` nondeterministic runs), and repeated `harness rank` passed (`ranking_identical=True`). Evidence: [T-6.3_REPRO_ROBUSTNESS_REPORT.md](../tests/scenarios/T-6.3_REPRO_ROBUSTNESS_REPORT.md), [t63_repro_results.json](../tests/scenarios/t63_repro_results.json).
- **`T-0.5` Stage A Runtime Engineering (Historical):** Verified single-flight exclusion, `busy_timed_out` isolation, `owns_runtime`, and `n_ctx` preflight using `FakeNativeRuntime` (`54 passed` focused; `349 passed` full suite at that milestone).

### C. Real-Model Tests (Kaggle Tesla T4)
- **Focused `MT-07` + `EV-01` Milestone:** **13 passed, 0 failed in `67.49s`** (`exit 0`) on Kaggle Linux (`Python 3.12.3`, `pytest 9.2.0`, NVIDIA Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python 0.3.38`, `n_ctx=4096`). Covered `5/5` `MT-07` checklist generation cases and `8/8` `EV-01` semantic fact-grounding cases (including prompt-injection and truncated-excerpt bounds; 2 `MT-07` cases logged `EV-01` timeout fallbacks and passed via accepted fallback behavior). *(Raw pytest log from Kaggle is not stored locally.)*

### D. Kaggle Tesla T4 End-to-End Runs
- **Verified Grounded E2E Milestone (`runs/verified_e2e_20270101_211642`, commit `9839c65`):** Executed on Kaggle Tesla T4 (`16 GB`, `Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`, `n_batch=512`, `flash_attn=true`, `n_gpu_layers=-1`). All `3/3` `record()` calls completed under `20s` (`12.30s`, `15.04s`, `12.13s`), producing `skills.understanding.level=1` with `4` grounded evidence entries (`2` answer/code pairs), while `verdict` stayed `"Inconclusive"` under `[OPEN]` policy gates (`interviewer_own` Turn 3 intentionally unassigned). *(Raw Kaggle `runs/` transcripts are not stored locally; noted in `efficiency_benchmark.json`.)*
- **Earlier E2E Diagnostic Progression (Historical):** Stages 1–3B (`MT-05` 1800-tok budget, telemetry, grammar cache) and Stage 4E E2E runs (`stage4e_direct_e2e_20270101_131754` → `final_e2e_20270101_140708` → `final_validation_20270101_170611` → `cd62292_e2e_20270101_174551`) diagnosed and resolved Q&A script alignment, `ExtractedRequirement.skills` bounds, `MT-04` (JD requirements) / `MT-09` (diagnostic assertions) token budgets, and `MT-07` (ad-hoc checklist) fact extraction, culminating in `9839c65`.

### E. Priority 1 — 7-Method T4 Efficiency Benchmark (Kaggle Tesla T4)
- **Run ID:** `efficiency_t4_20270102_074504` (commit `905c8a80abaa1d8b36b1884df2f542ecebe0066a`, `dirty=True`, `6` candidates × `3` scripted turns + standalone `rank()`).
- **Result:** `6/6` candidates `exit 0`, `valid=true`, `0` violations; `start` mean `127.775s`, `record` mean `4.144s`, `report` mean `0.096s`, `rank` `0.444s`; peak RSS `4,935.379 MiB`; peak device-wide GPU VRAM `2,485.0 MiB`.
- **Report & Raw Evidence:** [doc/benchmarks.md](benchmarks.md), [efficiency_benchmark.json](../artifacts/validation/priority1/efficiency_benchmark.json), [benchmark_console.log](../artifacts/validation/priority1/benchmark_console.log).

### F. Priority 2 — Real-Model Functional Validation (Kaggle Tesla T4)
- **Run ID:** `priority2_t4_20270102_083735` (`Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`).
- **Result:** **6/6 areas PASSED (`all_passed=true`)** — (1) `ai_only` lifecycle, (2) evidence grounding (`4` `skills.understanding.evidence` entries), (3) repo & answer prompt-injection resistance (`Inconclusive`, Turn 3 `MT-08` `5.0s` timeout cleanly withheld), (4) `harness repro` determinism (`identical: true`), (5) repeated `harness rank` consistency (`['candidate_02', 'candidate_01']`), and (6) 10-question maximum (`2 passed in 1.29s`).
- **Report & Raw Evidence:** [PRIORITY_2_VALIDATION.md](validation/PRIORITY_2_VALIDATION.md), [priority2_validation.json](../artifacts/validation/priority2/priority2_validation.json), [harness_runs/](../artifacts/validation/priority2/harness_runs/), [logs/](../artifacts/validation/priority2/logs/).

### G. Priority 3B — Real-Model Assessment Quality Validation (Kaggle Tesla T4)
- **Commit:** `44147260552da5a16275edd18394c8a718e7aebf` (`Qwen2.5-7B-Instruct Q4_K_M`, `llama_cpp`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`, `Tesla T4`).
- **Result:** **`13/14` scenarios PASSED, `1` inconclusive (`S5_a_planned_qt5_ownership`), `0` failed, `0` not_executed, `0` protocol failures, `0` `MT-08` (answer grader) timeouts, `record()` max `15.2372s` (`0` > `20s`)**. Demonstrated understanding (`S1`), `QT-3` (design rationale) L3 (`S2`), `QT-4` (hypothetical adaptation) L4 (`S3`), ad-hoc routing (`S4`), `QT-6`/`QT-7` (planned ownership) (`S5_b`/`S5_c`), and contradiction/unsupported-claim isolation (`S6`). *(Aggregate `fallback_count=0`, while `S6_b` logs `mt07_empty_or_fallback` due to an empty `MT-07` checklist; run reported `2` visible Tesla T4 devices.)*
- **Report & Raw Evidence:** [PRIORITY_3B_VALIDATION.md](validation/PRIORITY_3B_VALIDATION.md), [validation_summary.json](../artifacts/validation/priority3/validation_summary.json), [scenarios/](../artifacts/validation/priority3/scenarios/), [logs/](../artifacts/validation/priority3/logs/).

### H. Deferred / Policy-Gated Scope
- **Full 10-turn real-model T4 latency benchmark:** Priority 1 measured 3 scripted turns per candidate (`demo_script.json`).
- **Real-model `held_out/` (`T-7.3`) evaluation:** Held-out candidate set not yet executed on T4.
- **Active `T-5.1` ownership/verdict gates:** `NotAuthorVerdictGate` and `QT-10` remain disabled by policy (`verdict` remains `Inconclusive`, `skills.ownership.level` remains `null`).
- **Unarchived historical Kaggle logs:** Raw logs for `E-04`, `E-05`, `MT-07+EV-01` (`13 passed`), and `verified_e2e_20270101_211642` remain on Kaggle and are not stored in this local repository.
