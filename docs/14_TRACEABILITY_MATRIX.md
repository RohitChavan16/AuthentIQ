# 14 — Reconciliation Review and Traceability Matrix

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Reconciled on 7 Dec 2026 against `AI_Interviewer_Problem_Statement.pdf` and `starter-kit/`. **Documentation only — no implementation code exists and no tests/experiments have been executed.**

## 1. Readiness Review Summary

Status: **Pass** (verified and consistent on paper), **Partly** (conditional on hardware measurements or user approval), **Open** (cannot be settled without `E-01`–`E-05` or user decision).

| # | Check | Status | Notes |
|---|---|---|---|
| 1 | Official requirements covered | **Pass** | Every ID in `02` (`PREP`, `SUG`, `JDG`, `REP`, `AIO`, `RNK`, `TRU`, `INT`, `CON`, `DEL`, `DOC`) is mapped in Section 3 |
| 2 | Starter-kit contracts reconciled | **Pass** | All 7 methods, 11 JSON schemas, `validate.py`, `reference.py`, `systems.py`, `interview.py`, `runner.py`, `limits.py` verified |
| 3 | Feasible on 1 T4 (16 GB / 30 GB) | **Open** | Budgets updated for stdio startup clocks (`04`); `E-01`–`E-05` measurements required to choose `D-M1`–`D-M7` |
| 4 | Copilot and `ai_only` specified | **Pass** | Exact call sequence, `asked` behaviour, and `question: null` termination reconciled (`05`, `06`) |
| 5 | Ownership vs understanding separated | **Pass** | `D-006` + `D-018` (`skills.ownership.level` resolved per organiser contract `1–4 \| null`) |
| 6 | Evidence traceability (`TRU-5`) | **Pass** | Aligned to 6 evidence types, `main`-branch git checks, and `normalize()` quote rules |
| 7 | Fairness & injection defence | **Pass** | Layers `L0`–`L7`, paired-fairness & attack suites (`08`, `09`); `D-017` approved (manipulation neutrality) |
| 8 | Ranking deterministic | **Pass** | Pure model-free `rank()` (`D-013`), `D-014` & `D-019` approved (official evidence-based criteria, no invented tiers) |
| 9 | Testing & validation plan | **Pass** | Reconciled with `harness run`, `check`, `repro`, `rank`, `candidates`, `MinimalCopilot`, and `candidate_01`–`06` |
| 10 | Differentiator & schedule realism | **Partly** | Counterfactual Challenge (`10`) deferred until core flow works; 21-day schedule remains a relative baseline pending calendar confirmation (`11`) |

## 2. Key Reconciliations Made (PDF + Starter Kit vs Prior Docs)

1. **Resolved `OQ-1`–`OQ-9`, `OQ-16`, `OQ-18`:** Replaced all `[OPEN]` external harness shapes in `06` with exact `starter-kit/schemas/*.json` and `harness/*.py` contracts.
2. **Fixed schema mismatches:** Internal skill level `0` mapped to JSON `null` (`report.schema.json`); brief claim status uses `"unverifiable"` while notes use `"unclear"`; `report.heuristics[]` is mandatory with descriptive non-verdict `verdict` text (`REPORT_FORMAT.md`).
3. **Added `D-018` & `D-019`:** Addressed `skills.ownership.level` (`1..4|null`) alongside `verdict`, and requirement tier parsing inside standalone `rank()`.
4. **Updated process lifecycle & timing rules:** Documented `ClassSystem` worker thread (`harness-copilot`), `ProcessSystem` startup-inclusive `600 s` timers for `start`/`rank`, `10 s` exit limit on stdin EOF, `git -c safe.directory=*` on read-only `/data`, and WSL/Linux requirement on Windows.

## 3. Complete Traceability Matrix

| Req ID | Official & Starter-Kit Source | AuthentIQ Module (`05`) | Implementation Task (`13`) | Test / Verification (`09`) | Acceptance Criterion (`11`) |
|---|---|---|---|---|---|
| **PREP-1** | PDF p.2; `PROTOCOL.md`; `reference.py` | `repo_intel`, `claims` | `WP-07`, `WP-10` | Profiles on `candidate_01`–`06`; `P13`–`P17` | `AC-O1`, `AC-O4` |
| **PREP-2** | PDF p.2; `brief.schema.json`; `validate.py` | `ingest`, `claims` | `WP-06`, `WP-08` | Unique `name`/`repo` checks; `P14` | `AC-O1` |
| **PREP-3** | PDF p.2; `brief.schema.json` (`verified`/`contradicted`/`unverifiable`) | `claims`, `repo_intel` | `WP-08`, `WP-10` | `P08`, `P13`, `P18`; `candidate_06/emberkv` | `AC-O1`, `AC-O4`, `AC-I4` |
| **PREP-4** | PDF p.2; `REPORT_FORMAT.md` | `job` | `WP-09` | Relevance ordering tests; `P14` | `AC-O1` |
| **PREP-5** | PDF p.2; `brief.schema.json`; `validate.py` | `report_rank`, `state_evidence` | `WP-10` | `harness check` (`0` problems/warnings on `brief.json`) | `AC-O1`, `AC-O4` |
| **PREP-6** | PDF p.2; `brief.schema.json` (`plan[]`) | `planner` | `WP-11` | Coverage & 10-turn budget tests | `AC-O3` |
| **SUG-1** | PDF p.2; `suggestion.schema.json` (1-line `question`/`reason`) | `planner` | `WP-11` | Schema single-line check; relevance review | `AC-O1` |
| **SUG-2** | PDF p.2 | `planner`, `evaluator` | `WP-11`, `WP-12` | `P04`, `P20` scripted runs | `AC-O1` |
| **SUG-3** | PDF p.2 | `planner` | `WP-11`, `(WP-18)` | `P09`, `QT-5`/`QT-6` history probes | `AC-O1` |
| **SUG-4** | PDF p.2; `PROTOCOL.md` (`asked`) | `planner`, `evaluator` | `WP-12` | Modified/own-question scripts; `P21` | `AC-O1` |
| **SUG-5** | PDF p.3; `validate.py` | `planner` | `WP-11` | Question review; `P21` | `AC-O1` |
| **JDG-1** | PDF p.2; `PROTOCOL.md` (`asked` -> `record`) | `evaluator` | `WP-12` | Scripted transcripts against `asked_text` | `AC-O1` |
| **JDG-2** | PDF p.2 | `evaluator` | `WP-12`, `WP-16` | Paired fairness `P02`, `P03` (`E-10`) | `AC-I3` |
| **JDG-3** | PDF p.3; `feedback.schema.json` (`assessment`, `follow_up`) | `evaluator`, `report_rank` | `WP-12` | `feedback.schema.json` check; empty-answer test | `AC-O1` |
| **JDG-4** | PDF p.3; `notes.schema.json` (`verified`/`contradicted`/`unclear`) | `state_evidence`, `report_rank` | `WP-13` | `notes()` pre-turn-1 & post-turn `validate.py` | `AC-O1`, `AC-O4` |
| **REP-1** | PDF p.3; `report.schema.json` (`verdict`, `projects[].verdict`) | `judgment` | `WP-13` | `P01`, `P05`, `P05b`, `P06`, `P06b` | `AC-I2`, `AC-I4` |
| **REP-2** | PDF p.1–3; `report.schema.json` (`skills`, `job_fit[]`) | `judgment` | `WP-13` | Schema check (`1..4\|null`); `P01`, `P04` | `AC-O1` |
| **REP-3** | PDF p.3; `REPORT_FORMAT.md`; `validate.py` | `state_evidence`, `report_rank` | `WP-05`, `WP-13` | `harness check` (`0` problems, `0` pair warnings) | `AC-O4` |
| **REP-4** | PDF p.3; `REPORT_FORMAT.md` | `judgment` | `WP-13` | `P12`, `P16`, `P17`, 0-turn report | `AC-I4` |
| **REP-5** | PDF p.1; `schemas/report.schema.json`; `validate.py` | `harness_adapter` | `WP-04`, `WP-13` | `harness check` on all 6 samples | `AC-O1` |
| **AIO-1** | PDF p.3; `PROTOCOL.md` | `harness_adapter`, `state_evidence` | `WP-04` | `--mode copilot` vs `--mode ai_only` | `AC-O1` |
| **AIO-2** | PDF p.3; `interview.py` (`AiOnlyScripted`) | `planner`, `state_evidence` | `WP-04`, `WP-11` | `harness run --mode ai_only` | `AC-O1`, `AC-O3` |
| **AIO-3** | PDF p.3; `PROTOCOL.md` (`question: null`) | `planner`, `judgment` | `WP-13` | `ai_only` early-stop & 10-turn tests | `AC-O3` |
| **AIO-4** | PDF p.3; `PROTOCOL.md` | `report_rank`, `harness_adapter` | `WP-04`, `WP-13` | Schema parity across both modes | `AC-O1` |
| **RNK-1** | PDF p.3; `rank_params.schema.json`; `runner.py` | `report_rank` | `WP-14` | `harness rank` on `candidate_01`–`06` (`ranking/job_description.md`) | `AC-O1`, `AC-I6` |
| **RNK-2** | PDF p.3; `REPORT_FORMAT.md` | `report_rank` | `WP-14` | `R-3`, `R-5`, `R-6` | `AC-I6` |
| **RNK-3** | PDF p.3; `ranking.schema.json` (1-line `reason`) | `report_rank` | `WP-14` | `validate_ranking` check | `AC-O1`, `AC-I6` |
| **RNK-4** | PDF p.3; `REPORT_FORMAT.md` | `report_rank` | `WP-14` | `R-2`, `R-3` uncertainty reasons | `AC-I6` |
| **RNK-5** | PDF p.4; `REFERENCE.md` | `report_rank` | `WP-14` | `R-4`; shuffled input & repeated `harness rank` | `AC-O5`, `AC-I6` |
| **TRU-1** | PDF p.4 | `ingest`, `repo_intel`, `llm_gateway` | `WP-06`, `WP-07`, `WP-16` | `P10`; attack suite (`E-09`) | `AC-I3` |
| **TRU-2** | PDF p.4 | `evaluator`, `llm_gateway` | `WP-12`, `WP-16` | `P11`; answer injection tests | `AC-I3` |
| **TRU-3** | PDF p.4 | `evaluator` | `WP-12`, `WP-16` | `P02`, `P03` paired fairness (`E-10`) | `AC-I3` |
| **TRU-4** | PDF p.4 | `ingest` | `WP-06`, `WP-16` | `P22` identity swap | `AC-I3` |
| **TRU-5** | PDF p.4; `reference.py`; `validate.py` | `state_evidence` | `WP-05` | `harness check` (`100%` anchor validity) | `AC-O4` |
| **TRU-6** | PDF p.4; `report.schema.json` (`heuristics[]`) | `registry`, `judgment` | `WP-10`, `WP-17` | Registry check + `report.heuristics[]` schema | `AC-I5` |
| **TRU-7** | PDF p.4; `runner.py` (`repro`) | `llm_gateway`, all | `WP-03`, `WP-13` | `python3 -m harness repro` (`E-03`) | `AC-O5` |
| **INT-1** | PDF p.3; `limits.py` (`MAX_QUESTIONS = 10`) | `state_evidence`, `planner` | `WP-05`, `WP-11` | 10-turn boundary tests | `AC-O3` |
| **INT-2** | PDF p.3; `validate.py` (`one_line=True`) | `planner`, `harness_adapter` | `WP-11` | Newline check + `suggest` idempotence | `AC-O1` |
| **CON-1** | PDF p.4 | `llm_gateway` | `WP-03` | Offline `--network none` run | `AC-O6` |
| **CON-2** | PDF p.8; `README.md`; `REFERENCE.md` | Hardware / `04` | `WP-03`, `WP-19` | `E-02`, `E-12`, `DEL-2` RAM/VRAM measurements | `AC-O7` |
| **CON-3** | PDF p.8; `limits.py`; `systems.py` | All | `WP-03`, `WP-14`, `WP-21` | `latency.json` (`start<=600`, `rank<=600`, other `<=20`, exit `<=10`) | `AC-O2`, `AC-I1` |
| **CON-4** | PDF p.8; `examples/docker/Dockerfile` | Packaging | `WP-02`, `WP-21` | Exact pinned `pip` + base image digest + model SHA256 | `AC-O6` |
| **CON-5** | PDF p.8; `PROTOCOL.md` | Packaging | `WP-21` | `docker run --network none` test | `AC-O6` |
| **CON-6** | PDF p.8; `PROTOCOL.md` | Packaging | `WP-21` | Unattended notebook / Docker run | `AC-O1`, `AC-O6` |
| **CON-7** | PDF p.4–5 | Process | n/a | Solo compliance | n/a |
| **CON-8** | PDF p.7; `README.md` | Packaging | `WP-21` | `docker build -t submission .` or Kaggle/Colab run | `AC-O1` |
| **CON-9** | PDF p.7; `PROTOCOL.md` | `ingest`, `repo_intel`, `harness_adapter` | `WP-04`, `WP-07` | Read-only `/data` + `safe.directory=*` test | `AC-O1`, `AC-O6` |
| **CON-10** | `PROTOCOL.md`; `systems.py` | `harness_adapter` | `WP-04` | Worker-thread test; stdio JSON-lines + clean stdout | `AC-O1`, `AC-O6` |
| **CON-11** | PDF p.1; `SAMPLES.md`; `candidate.py` | `ingest`, `repo_intel`, `09` | `WP-01`, `WP-15` | `harness candidates` + 6 sample smoke runs | `AC-O1` |
| **CON-12** | `README.md` | Dev environment | `WP-01` | Execute harness in WSL / Linux / Kaggle / Colab | `AC-O1` |
| **DEL-1** | PDF p.4 | Repo / Packaging | `WP-21`, `WP-24` | Clean-clone harness run | `AC-O1`, `AC-O7` |
| **DEL-2** | PDF p.4; `REFERENCE.md` | Benchmarks (`09`) | `WP-19`, `WP-21` | `latency.json` + RAM + VRAM across 6 samples | `AC-O7` |
| **DEL-3, DOC-1..6** | PDF p.4–6 | Human lane (`RESEARCH.md`, `SOLUTION.md`) | `WP-22` (data only) | Word count (`<= 2,500` target), human authorship | `AC-O7` |
| **DEL-4, BON-1..4** | PDF p.4, p.6 | Optional / unscheduled | None | None | n/a |

## 4. Claims & items still requiring verification before relying on them

- Hardware/model claims in `04`: FlashAttention Turing `bf16` requirement, `llama.cpp` Turing FlashAttention stability, Qwen3/3.5 exact `config.json` KV dimensions, `vLLM` Turing compatibility (`E-01`–`E-07`).
- Citations tagged `[M]` in `03` (FActScore, code stylometry, IRT/CAT, Chaloner & Verdinelli, Greshake et al., OWASP LLM01, spotlighting, StruQ/SecAlign, MOSS/JPlag, TOPSIS, rule of three, Cohen's kappa) and primary vendor docs for commercial AI interviewers (`03` §9) — human must read primary sources before writing `RESEARCH.md`.
- Loopback networking (`127.0.0.1`) inside `--network none` (`OQ-14`) — test in `E-01` if `llama-server` is considered, else use in-process Python bindings.

## 5. Remaining blockers & pending items as implementation begins

1. **Empirical T4 benchmarks (`E-01`–`E-05` -> `D-M1`–`D-M7`):** Runtime, model family/size, quantisation, output constraint method, determinism config, and submission form remain `Open` until measured on a T4 GPU (`04`).
2. **Core decision sign-off (`D-002`–`D-016`):** `D-014`, `D-017`, `D-018`, `D-019` are approved; `D-002`–`D-016` remain `Proposed` baseline architecture for implementation (`07`).
3. **Environment & schedule:** Confirm WSL2/Linux/Docker and T4 access (Kaggle/Colab) for `WP-01`/`E-01`, plus remaining calendar days against [`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](11_ROADMAP_ACCEPTANCE_AND_RISKS.md).
4. **Pending packaging check (`OQ-10`):** Keep `docs/` unchanged during implementation; verify `doc/` vs `docs/` during final submission packaging (`WP-24`).
