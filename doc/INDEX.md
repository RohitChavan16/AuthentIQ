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
- [Testing & Validation Overview](testing_and_validation.md) — Complete evidence separation across local unit/integration tests, Mock-LLM scenarios, real-model tests, Priority 1, Priority 2, and Priority 3B, plus the 7-method coverage table.
- [Priority 1 — 7-Method T4 Efficiency Benchmark](benchmarks.md) — Real Tesla T4 7-method harness efficiency benchmark (`efficiency_t4_20270102_074504`) and Stage 4A–4E `MT-05` optimization results.
- [Priority 2 — Real-Model Functional Validation](validation/PRIORITY_2_VALIDATION.md) — Real Tesla T4 validation of `ai_only` lifecycle, evidence grounding, prompt-injection resistance, `harness repro` determinism, ranking consistency, and 10-question cap (`priority2_t4_20270102_083735`).
- [Priority 3B — Real-Model Assessment Quality Validation](validation/PRIORITY_3B_VALIDATION.md) — Real Tesla T4 validation of understanding (`S1`), `QT-3` L3 (`S2`), `QT-4` L4 (`S3`), ad-hoc routing (`S4`), `QT-5`–`QT-7` ownership (`S5`), and contradiction/unsupported-claim isolation (`S6`) on commit `4414726` (`13/14` passed, `1` inconclusive, `0` failed).
- [Priority 3B Full Local Regression Report](../artifacts/test_results/priority3b_full_regression/TEST_REPORT.md) — Sequential `pytest` run (`718 passed, 13 skipped` on `18a039c`; `70/70` targeted on `4414726`).
- [T-6.2 Dev Evaluation Report (Mock)](../tests/scenarios/T-6.2_DEV_EVALUATION_REPORT.md) — 63/63 dev-suite runs covering personas, injection (`E-09`), and fairness (`E-10`, `P22`).
- [T-6.3 Repro & Robustness Report (Mock)](../tests/scenarios/T-6.3_REPRO_ROBUSTNESS_REPORT.md) — 46/46 `harness repro` determinism runs across `class` and `stdio` transports.
- [Historical Local Baseline Test Report](../artifacts/test_results/TEST_REPORT.md) — Pre-Stage 1–4E full `pytest` baseline (`619 passed, 13 skipped`).

## 4. Raw Validation Artifacts
- [Priority 1 — Efficiency Benchmark JSON](../artifacts/validation/priority1/efficiency_benchmark.json) & [Console Log](../artifacts/validation/priority1/benchmark_console.log).
- [Priority 2 — Functional Validation JSON](../artifacts/validation/priority2/priority2_validation.json) & [Validation Logs](../artifacts/validation/priority2/logs/).
- [Priority 3B — Assessment Quality Summary JSON](../artifacts/validation/priority3/validation_summary.json), [Scenarios](../artifacts/validation/priority3/scenarios/), & [Logs](../artifacts/validation/priority3/logs/).

## 5. Hackathon Deliverables (Candidate-Authored)
- [RESEARCH.md](../RESEARCH.md) — Problem scope, repository intelligence, adaptive interviewing, evidence-based assessment, security/fairness, and local LLM inference.
- [SOLUTION.md](../SOLUTION.md) — Complete technical solution, architecture, reliability, and 4-layer verification methodology.

## 6. Validation Reports & Audits
- [Priority 2 — Real-Model Functional Validation](validation/PRIORITY_2_VALIDATION.md) — AI-only mode, grounding, injection isolation, determinism, ranking consistency, and 10-question cap.
- [Priority 3B — Real-Model Assessment Quality Validation](validation/PRIORITY_3B_VALIDATION.md) — Controlled real-model (`Qwen2.5-7B-Instruct Q4_K_M`) assessment scenarios on Tesla T4.
- [Priority 3B — Assessment Pipeline Audit](validation/PRIORITY_3B_ASSESSMENT_PIPELINE_AUDIT.md) — End-to-end trace of answer grading, evidence grounding, and policy gates.
