# AuthentIQ — Documentation Index

Central navigation hub for AuthentIQ's architecture, setup, testing evidence, Kaggle Tesla T4 benchmarks, and development history.

---

## 1. Getting Started
- [Project Overview & Quickstart](../README.md) — Core capabilities, architecture summary, and achievement highlights.
- [Getting Started Guide](getting_started.md) — Prerequisites, environment setup, `AUTHENTIQ_*` configuration, running tests, and organiser harness commands.
- [Kaggle T4 Execution Guide](kaggle_guide.md) — Running the 7-method efficiency benchmark and ownership routing validation on Kaggle Tesla T4.

## 2. Architecture & Design
- [Architecture Reference](architecture.md) — Module responsibilities (`src/ai_interviewer/`), 11 closed-schema LLM tasks (`MT-01`–`MT-10`, `EV-01`), and end-to-end adaptive flow.
- [Architecture & Flow Diagrams](images/high_level.png) — High-level system diagram and [Adaptive Interview Flow](images/flow.jpg).

## 3. Testing & Validation
- [Testing & Validation Overview](testing_and_validation.md) — Complete evidence separation across local unit/integration tests, Mock-LLM scenarios, real-model tests, Kaggle T4 E2E runs, Priority 1, Priority 2, and deferred evaluations, plus the 7-method coverage table.
- [Priority 2 Functional Validation Report](validation/PRIORITY_2_VALIDATION.md) — Real Tesla T4 validation of `ai_only` lifecycle, evidence grounding, prompt-injection resistance, `harness repro` determinism, ranking consistency, and 10-question cap (`priority2_t4_20270102_083735`).
- [T-6.2 Dev Evaluation Report (Mock)](../tests/scenarios/T-6.2_DEV_EVALUATION_REPORT.md) — 63/63 dev-suite runs covering personas, injection (`E-09`), and fairness (`E-10`, `P22`).
- [T-6.3 Repro & Robustness Report (Mock)](../tests/scenarios/T-6.3_REPRO_ROBUSTNESS_REPORT.md) — 46/46 `harness repro` determinism runs across `class` and `stdio` transports.
- [Historical Local Baseline Test Report](../artifacts/test_results/TEST_REPORT.md) — Pre-Stage 1–4E full `pytest` baseline (`619 passed, 13 skipped`).

## 4. Benchmark Results
- [Tesla T4 Benchmark Report](benchmarks.md) — Canonical Priority 1 real Tesla T4 7-method efficiency benchmark (`efficiency_t4_20270102_074504`) and Stage 4A–4E `MT-05` optimization results.
- [Raw Priority 1 JSON](../artifacts/validation/priority1/efficiency_benchmark.json) & [Console Log](../artifacts/validation/priority1/benchmark_console.log).
- [Raw Priority 2 JSON](../artifacts/validation/priority2/priority2_validation.json) & [Validation Logs](../artifacts/validation/priority2/logs/).

## 5. Hackathon Deliverables (Candidate-Authored)
- [RESEARCH.md](../RESEARCH.md) — Problem scope, repository intelligence, adaptive interviewing, evidence-based assessment, security/fairness, and local LLM inference.
- [SOLUTION.md](../SOLUTION.md) — Complete technical solution, architecture, reliability, and 4-layer verification methodology.

## 6. Development History & Archives
- [Documentation Changelog](CHANGELOG.md) — Chronological record of documentation and validation updates.
- [Repository Documentation Audit](REPOSITORY_DOCUMENTATION_AUDIT.md) — Phase 1 audit of documentation, testing evidence, and cleanup plan.
- [Historical Planning & Architecture Specs](archive/00_MASTER_OVERVIEW.md) — Pre-implementation specs (`00`–`16`), [Engineering Log](archive/engineering_log.md), [Decision Records](archive/07_DECISION_RECORDS.md), [Policy Specs](archive/engineering/CHANGE_REGISTER.md), and [T-0.5 Historical Reports](archive/reports/T-0.5_READINESS_VALIDATION_REPORT.md).
