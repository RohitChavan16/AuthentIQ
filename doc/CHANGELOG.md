# Documentation Changelog — Starter-Kit & PDF Reconciliation

Date: 2026-12-07
Sources reconciled:
1. `AI_Interviewer_Problem_Statement.pdf` (8 pages)
2. `starter-kit/` (`README.md`, `docs/*.md`, `schemas/*.json`, `harness/*.py`, `examples/`, `candidates/`, `ranking/job_description.md`)
3. Existing `docs/00`–`docs/14`

**Zero code was implemented. `starter-kit/` was not modified. `RESEARCH.md` and `SOLUTION.md` were not created or drafted.**

---

## 1. Files Changed

Updated all 15 existing files in `docs/` (`00`–`14`) while preserving exact filenames:
- [`00_MASTER_OVERVIEW.md`](archive/00_MASTER_OVERVIEW.md)
- [`01_PROBLEM_ANALYSIS.md`](archive/01_PROBLEM_ANALYSIS.md)
- [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](archive/02_REQUIREMENTS_AND_CONSTRAINTS.md)
- [`03_RESEARCH_PLAN_AND_READING_LIST.md`](archive/03_RESEARCH_PLAN_AND_READING_LIST.md)
- [`04_LOCAL_MODEL_AND_HARDWARE.md`](archive/04_LOCAL_MODEL_AND_HARDWARE.md)
- [`05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](archive/05_SYSTEM_ARCHITECTURE_AND_MODULES.md)
- [`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](archive/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md)
- [`07_DECISION_RECORDS.md`](archive/07_DECISION_RECORDS.md)
- [`08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](archive/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md)
- [`09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`](archive/09_TESTING_BENCHMARKS_AND_EDGE_CASES.md)
- [`10_DIFFERENTIATING_FEATURE.md`](archive/10_DIFFERENTIATING_FEATURE.md)
- [`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](archive/11_ROADMAP_ACCEPTANCE_AND_RISKS.md)
- [`12_ENGINEERING_LOG_TEMPLATE.md`](archive/12_ENGINEERING_LOG_TEMPLATE.md)
- [`13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](archive/13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md)
- [`14_TRACEABILITY_MATRIX.md`](archive/14_TRACEABILITY_MATRIX.md)
- Added [`DOCUMENTATION_CHANGELOG.md`](CHANGELOG.md) (this file)

---

## 2. Important Corrections

1. **Skill & job-fit levels (`0` vs `null`):** `report.schema.json` requires `level` to be `1 | 2 | 3 | 4 | null`. Earlier docs (`05`, `06`, `08`) used `0` for uncovered/unattained levels, which would fail schema validation. Updated external mappings to emit `null` (`0` remains internal-only).
2. **Claim status vocabulary (`"unverifiable"` vs `"unclear"`):** `brief.schema.json` uses `"verified" | "contradicted" | "unverifiable"` for resume claims, whereas `notes.schema.json` uses `"verified" | "contradicted" | "unclear"`. Reconciled across `05`, `06`, `08`, `13`.
3. **Mandatory `report.heuristics[]` & free-text `verdict` (`OQ-8`):** `report.schema.json` requires `heuristics[]` inside `report()`, and `REPORT_FORMAT.md` specifies that `heuristic.verdict` must be free text (never `"Author"`, `"Not Author"`, or `"Inconclusive"`).
4. **Ownership on the 1–4 skill scale (`OQ-6`):** `report.schema.json` requires `skills.ownership.level` (`1..4 | null`) alongside `verdict` and `projects[].verdict`. Added `D-018` in `07` to define ownership-depth levels without violating `D-006`.
5. **Startup timer & standalone `rank()` (`OQ-5`, `OQ-9`):** Verified in `systems.py` and `PROTOCOL.md` that `rank()` runs in a **fresh object/process/container** (`start()` is not called first), and in stdio/Docker modes the `600 s` clock for `start` and `rank` begins at **process/container launch** (including model load). This strongly reinforces `D-013` (zero-LLM `rank()`).
6. **Git `main`-branch verification & Docker ownership:** `reference.py` validates `code` against blobs committed on `main` and `commit` via `merge-base --is-ancestor ... main`. Docker containers mounting `/data:ro` must configure `git -c safe.directory=*` (`PROTOCOL.md`).
7. **Harness OS support (`CON-12`):** `starter-kit/README.md` states Windows PowerShell/CMD is unsupported for running the harness; must run in WSL2, Linux, macOS, Kaggle, or Colab.
8. **21-day schedule disclaimer:** Marked the 21-day roadmap in `00` and `11` as a relative phase plan pending confirmation of actual remaining calendar days.

---

## 3. Starter-Kit Contracts Verified

Verified directly from `starter-kit/docs/`, `schemas/*.json`, `harness/*.py`, `examples/`, `candidates/`, and `ranking/job_description.md`:
- **Seven methods & exact signatures (`PROTOCOL.md`):** `start(resume, repos, job_description, build_results, mode)`, `suggest()`, `asked(question)`, `record(candidate_answer)`, `notes()`, `report()`, `rank(job_description, reports)`.
- **All 11 JSON schemas:** `start_params`, `brief`, `suggestion`, `feedback`, `notes`, `report`, `rank_params`, `ranking`, `evidence`, `candidate`, `script`.
- **Call-order & mode rules (`interview.py`):** `asked` always follows `suggest` and is immediately followed by `record` (`notes` never called between `asked` and `record`). In `ai_only`, `asked` IS called with `suggest().question` verbatim, and `suggest().question == null` ends the interview. `turn` caps at `10` (`limits.py`).
- **Evidence validation (`validate.py`, `reference.py`):** 6 types (`code`, `commit`, `build`, `answer`, `resume`, `job_description`); whitespace normalisation (`re.sub(r"[ \t\r\n]+", " ", text).strip(" ")`, case-sensitive); empty `candidate_answer` cannot be quoted; `brief` cannot cite `answer`; pair warnings emitted when repo or conversation evidence is missing; single-line (`\n`/`\r`-free) rules for `suggest.question`, `suggest.reason`, and `rank.ranking[].reason`.
- **Wire protocol & thread model (`systems.py`, `REFERENCE.md`):** Stdio/Docker uses UTF-8 single-line JSON (`{"method": ..., "params": ...}` -> `{"result": ...}` or `{"error": {"message": ...}}`), `stdout` strictly reserved for replies, logs on `stderr`, exit `<= 10 s` on stdin EOF, `NaN`/`Inf` rejected, nesting `<= 100`. `ClassSystem` runs all calls on one daemon thread (`harness-copilot`) separate from `__init__`.
- **Limits (`limits.py`):** `start = 600 s`, `rank = 600 s`, other methods `= 20 s`, exit `= 10 s`, max questions `= 10`.
- **CLI & samples:** `harness run|check|repro|rank|candidates`; `MinimalCopilot` (`examples/docker/copilot.py`, `examples/notebook/minimal_copilot.ipynb`); `examples/sample_run/`; 6 sample candidates (`candidate_01`–`06`, including `candidate_06/emberkv` build failure); `ranking/job_description.md`.

---

## 4. Obsolete Assumptions Removed

- Removed `[OPEN]` status from `OQ-1`–`OQ-9`, `OQ-16`, `OQ-18` (all resolved by `starter-kit/`).
- Removed hypothetical out-of-order state transitions in `05` (`record` without `asked`, `asked` twice without `record`, `notes` between `asked` and `record`) from the verified harness state machine (kept only as defensive adapter notes if desired in unit tests).
- Removed assumption that `start()` could receive inline text instead of `/data` paths, or that `.git` might be absent in standard candidate bundles (`candidate.py` enforces valid `HEAD`/`main` git bundles).
- Removed assumption that `candidate_ref` had to be synthesised as an opaque content hash for `rank()` (`rank_params` explicitly passes `reports[].candidate` ID).
- Superseded `D-011` (budget counting ambiguity) with verified harness `turn` counter.
- Updated `10` (`OQ-1` note): full git history on `main` is confirmed present, so history-anchored probes (`Option B`) are viable on standard harness candidates.

---

## 5. Decisions Requiring Your Approval

Before Antigravity begins implementation, please approve or decide:
1. **`D-002`–`D-016` (`07_DECISION_RECORDS.md`):** Core architecture (`llm_gateway`, `harness_adapter`, ledger, conservative verdict policy, separate ownership channel, no code execution, tree-sitter index, precomputed pool/checklists, template rendering, model-free `rank`, heuristics registry).
2. **`D-014`:** Strict ownership-first ranking (`Author` > `Inconclusive` > `Not Author`, then `job_fit`) vs weighted/balanced ordering when an `Inconclusive` candidate has higher job fit than an `Author`.
3. **`D-017` (`OQ-17`):** Keep detected injection text completely neutral to scores (observation only) vs penalising answer-level injections.
4. **`D-018` (new):** Proposed definition of `skills.ownership.level` (`1..4 | null`) alongside `verdict` to satisfy `report.schema.json` without leaking understanding into `Author`.
5. **`D-019` (new):** Parsing `job_description.path` deterministically inside `rank()` (plus optional extra report metadata) to preserve `Must have` vs `Nice to have` requirement tiers.
6. **Differentiating feature (`10_DIFFERENTIATING_FEATURE.md`):** Keep bounded 4-template Counterfactual Challenge queued after `M3`/`M4` core passes, or defer it permanently.
7. **`OQ-10` & Schedule (`11`):** Confirm renaming `docs/` -> `doc/` (per PDF p.5) before submission, and confirm actual remaining calendar days vs the 21-day baseline.

---

## 6. Remaining Unresolved Questions

- **`OQ-10`:** Folder name `doc/` (PDF p.5) vs `docs/` (current repo).
- **`OQ-11`:** Single T4 (`16 GB VRAM`, `30 GB RAM` per PDF p.8 & `README.md`) vs `"T4 GPU or GPUs"` phrasing on Kaggle (PDF p.7).
- **`OQ-12`:** Docker image size and build-time limits during judging.
- **`OQ-13`:** Whether the `ai_only` judge is an LLM, script, or human.
- **`OQ-14`:** Whether loopback (`127.0.0.1`) works inside the evaluation `--network none` container (if `llama-server` were used instead of in-process bindings).
- **`OQ-15`:** Notebook setup-cell time and session limits on the grading platform.
- **`OQ-17`:** Scoring treatment of detected manipulation attempts (`D-017`).

---

## 7. Conflicts Between Official Materials (Documented, Not Silently Resolved)

1. **Kaggle GPU count:** PDF p.7 mentions *"set to a T4 GPU or GPUs"*, whereas PDF p.8 and `starter-kit/README.md` specify an evaluation machine equivalent to **1 NVIDIA T4 GPU (16 GB VRAM, 30 GB RAM)**. Strategy: design strictly for 1 T4.
2. **Ownership on the 1–4 skill scale:** PDF p.2 defines Levels 1–4 in terms of project comprehension/trade-offs/adaptation (*what/how/why/extend*), while `report.schema.json` enforces `skills.ownership.level: 1 | 2 | 3 | 4 | null` alongside `verdict` and `projects[].verdict`. Addressed explicitly in `D-018` for user approval.
3. **`doc` folder name:** PDF p.5 specifies `"inside the doc folder"`, whereas this workspace currently uses `docs/`. Flagged in `OQ-10` without silently renaming existing files during this reconciliation task.

---

## 8. Information That Could Not Be Verified

- **All runtime & model benchmarks (`04` §8):** No T4 GPU runs, `E-01`–`E-12` experiments, RAM/VRAM measurements, or `harness run`/`repro` executions have been performed in this documentation-only pass.
- **Third-party hardware claims (`04`):** `sm_75` FlashAttention behaviour, Qwen3/3.5 exact `config.json` KV dimensions, and `vLLM` Turing compatibility remain unverified until `E-01`–`E-07`.
- **Unverified `[M]` research citations & commercial tools (`03`):** Citations marked `[M]` and commercial AI-interviewer marketing claims (`03` §9) have not been verified against primary papers/vendor docs.
- **Hidden evaluation distribution & `ai_only` judge behaviour:** No ground truth exists on `candidate_01`–`06`, and unseen evaluation repos/judge inputs cannot be inspected beforehand.

---

## 9. Decision Update Applied (2026-12-07)

Applied user decisions across [`00_MASTER_OVERVIEW.md`](archive/00_MASTER_OVERVIEW.md), [`05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](archive/05_SYSTEM_ARCHITECTURE_AND_MODULES.md), [`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](archive/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md), [`07_DECISION_RECORDS.md`](archive/07_DECISION_RECORDS.md), [`08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](archive/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md), [`10_DIFFERENTIATING_FEATURE.md`](archive/10_DIFFERENTIATING_FEATURE.md), [`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](archive/11_ROADMAP_ACCEPTANCE_AND_RISKS.md), [`13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](archive/13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md), and [`14_TRACEABILITY_MATRIX.md`](archive/14_TRACEABILITY_MATRIX.md):

1. **`D-014` Approved:** Deterministic, evidence-based ranking where verified ownership (`verdict`, `projects[].verdict`) and `job_fit` levels carry the greatest importance, without arbitrary weights or rigid ownership-only ordering unless justified and tested.
2. **`D-017` Approved (`OQ-17` resolved):** Manipulation neutrality — detect and isolate prompt injection, never penalise candidates solely for malicious text in repos or answers, and evaluate substantive technical content normally.
3. **`D-018` Approved / Resolved by Contract:** `skills.ownership.level` follows `report.schema.json` (`1–4` or `null`) and `REPORT_FORMAT.md` (`null` means no level could be given; `summary` explains why).
4. **`D-019` Approved:** Do not invent `must-have` / `preferred` requirement tiers; `rank()` uses `job_description.path` and `reports[]` per official evidence-based criteria (`RNK-1`–`RNK-5`). Any future requirement categorisation must be documented explicitly as an optional AuthentIQ enhancement.
5. **Differentiating feature:** Counterfactual Engineering Challenge (`10_DIFFERENTIATING_FEATURE.md`) deferred until the core interview, reporting, and ranking flow works (`WP-18` adjusted in `11` and `13`).
6. **`docs/` directory kept unchanged:** Final `docs/` vs `doc/` submission packaging check (`OQ-10`) recorded as a pending task at `WP-24` (`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`).

---

## 10. T-5.1A Judgment Policy Documentation (2026-12-15)

- Added `docs/engineering/policies/T-5.1A_JUDGMENT_POLICY.md` as a separate supporting policy artifact for original task T-5.1.
- Added `docs/engineering/CHANGE_REGISTER.md` with entry `CHG-T51A-01` (a change ID, not a decision ID).
- Added references and status clarification to `docs/16_IMPLEMENTATION_TASK_REGISTER.md`; original Phase 5 task IDs and T-5.1 Not Started status remain unchanged.
- Recorded the documentation-only work in `docs/engineering_log.md` entry L-0029.
- Policy status is Under Review; no new decision was marked Approved and implementation authorization remains Not Granted. D-017 and D-018 remain approved.
- `docs/15_PHASE_WISE_IMPLEMENTATION_PLAN.md` and `docs/07_DECISION_RECORDS.md` were not changed. No source code, schema, test, prompt, or starter-kit file was changed.
- Verification: document references reviewed and `git diff --check` run; no implementation tests run for this documentation-only change.
- **Historical-list reconciliation:** Changelog §§5–6 retain the earlier pre-approval checklist and OQ-17 entry. The later decision update in §9 and current `docs/07_DECISION_RECORDS.md` supersede those entries for D-017 and D-018: both are approved, and OQ-17 is resolved. This T-5.1A documentation update does not approve any additional policy.

---

## 11. T-5.1B Owner-Approved Ownership Policy Decisions (2026-12-15)

- Added `docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`, recording owner-approved B-01 through B-08.
- Updated D-006 in `docs/07_DECISION_RECORDS.md` to **Approved**, with the B-06 clarification that ownership and understanding remain separate dimensions while shared evidence is allowed only when it independently meets each dimension's criteria.
- Updated the D-006 status table and reconciled T-5.1A cross-references/UQ-7 and B-07 null-reason status. Added change-register entry `CHG-T51B-01`.
- Implementation remains unauthorized. T-5.1, T-5.2, and T-5.3 task statuses, the original Phase 5 plan, source, schemas, prompts, and tests were not changed.
- B-01 leaves external ownership-level derivation open; B-05 leaves candidate-level aggregation open. Other remaining questions are listed in the B decision record.

---

## 12. T-5.1B Contribution Scope and Attribution Addendum (2026-12-15)

- Updated `docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md` with B-09 (contribution-specific assessment), B-10 (team contribution attribution), and B-11 (claimed versus demonstrated scope).
- Recorded B-09 through B-11 as owner-selected, pending formal consolidation. B-01 through B-08 remain owner-approved; D-006 remains approved with B-06 clarification.
- Added change-register entry `CHG-T51B-02`. D-006 and its status were not changed by this addendum.
- Remaining qualitative sufficiency, clarification procedure, external level derivation, and candidate-level aggregation questions remain open. No weights, thresholds, counts, or formulas were added.
- No task register, original Phase 5 plan, source code, schema, prompt, test, or runtime behavior was changed. T-5.1 remains Not Started.

## 13. T-5.1B Contribution Knowledge and Attribution Confidence (2026-12-15)

- Recorded B-12 as an owner-selected policy direction in `docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`.
- B-12 keeps contribution/process assessment distinct from attribution confidence: candidate explanations may support the former, while attribution requires independent corroboration beyond the explanation itself. Repository evidence is not mandatory, and absence of corroboration is not negative attribution.
- Updated `CHG-T51B-02` to reference B-12 and its remaining evidence and external-level questions. B-01, B-03, and B-07 are preserved; external `skills.ownership.level` derivation remains unresolved.
- No implementation, schema, test, prompt, task-register, or original Phase 5 plan changes were made. T-5.1 remains Not Started and implementation authorization remains Not Granted.

## 14. T-5.1B Final Policy Consolidation and Documentation Reconciliation (2026-12-15)

- Consolidated owner-approved B-01–B-21 and T-5.1B D1–D9 in `docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`, including the four-level rubric, evidence-specific same-scope cap, neutral clarification, project relevance, contradiction standard, evidence record requirements, and adaptive question-coverage constraints.
- Updated `docs/engineering/policies/T-5.1A_JUDGMENT_POLICY.md`, `docs/05_SYSTEM_ARCHITECTURE_AND_MODULES.md`, `docs/06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`, and `docs/07_DECISION_RECORDS.md` to distinguish approved policy from current implementation and proposals. D-005 remains Proposed; D-006, D-017, and D-018 remain approved.
- Corrected `docs/16_IMPLEMENTATION_TASK_REGISTER.md` so T-5.2 and T-5.3 verification commands are proposed future checks, not evidence that those unstarted tasks are implemented. Added only a supporting-policy/status reference in `docs/15_PHASE_WISE_IMPLEMENTATION_PLAN.md`; the original Phase 0–8 structure and task IDs remain unchanged. T-5.1, T-5.2, and T-5.3 remain Not Started.
- Reconciled `docs/engineering/CHANGE_REGISTER.md`; implementation remains unauthorized. External schemas, source, prompts, tests, starter-kit, `RESEARCH.md`, and `SOLUTION.md` were not changed.
- Audit found T-5.1 judgment aggregation absent; per-turn T-4.4 grading and selector coverage exist, but approved attribution state, atomic/cross-turn claim identity, full contradiction validation, QT-10 neutrality, and external ownership-level derivation are not implemented. See supporting records for detailed capability gaps and open decisions.
- Verification: documentation references and decision statuses reviewed; `git diff --check` run. No implementation tests were run.

## 15. T4 Runtime Optimization Stages 1–3B & Real-Model Benchmark Documentation (2027-01-01)

- Recorded chronological Stages 1 (Telemetry), 2 (Grammar Caching), 3 (`MT-05` 1800-token Prompt Budget), and 3B (`MT-05` Dynamic `stderr` Observability) along with actual Kaggle T4 benchmark results (`Tlawng Raft` & `Selfchat`), engineering conclusions, and pending Stage 4 items across:
  - [`engineering_log.md`](archive/engineering_log.md) (Entry `L-0035`)
  - [`16_IMPLEMENTATION_TASK_REGISTER.md`](archive/16_IMPLEMENTATION_TASK_REGISTER.md) (T4 Real-Model Runtime Optimization Tracking)
  - [`../../README.md`](../README.md) (`Benchmark & Test Summary` and `Known Limitations`)
  - [`../startup_guide.md`](getting_started.md) (`Verification Boundaries`)
- Preserved all historical records; clearly separated unit/integration test results from T4 real-model benchmark results; explicitly documented that harness exit code `0` with `Verdict: Inconclusive` (`0` evidence items) does not establish assessment quality.
- `RESEARCH.md`, `SOLUTION.md`, and application source code were not modified.

## 16. T4 Runtime Optimization Stages 4A–4E & Isolated MT-05 Benchmark Documentation (2027-01-01)

- Recorded chronological Stage 4A–4D diagnostic experiments (`scripts/bench_stage4_mt05.py`), Stage 4E production implementation (`MT05Output.decisions` `max_length=3`, `MT-05` `max_tokens=128`, priority prompt, `n_batch=512`/`flash_attn=True` defaults for `backend="llama_cpp"`), latest local full-suite results (`675 passed, 0 failed, 13 skipped` in `2955.34s`, preserving the `619 passed` historical baseline), and Stage 4E isolated Kaggle T4 `MT-05` benchmark results (`Selfchat` and `Tlawng Raft`: `12/12` schema-valid, `7.20s–7.89s`) across:
  - [`engineering_log.md`](archive/engineering_log.md) (Entry `L-0036`)
  - [`16_IMPLEMENTATION_TASK_REGISTER.md`](archive/16_IMPLEMENTATION_TASK_REGISTER.md) (T4 Real-Model Runtime Optimization Tracking)
  - [`../../README.md`](../README.md) (`Benchmark & Test Summary` and `Known Limitations`)
  - [`../startup_guide.md`](getting_started.md) (`Verification Boundaries`)
- Explicitly documented qualifications (`2` calls reported/config vs. `--repeats 3` requested; combined `B512 + FA-ON` not yet directly benchmarked; isolated `MT-05` only) and kept full end-to-end real-model validation marked pending.
- `RESEARCH.md`, `SOLUTION.md`, and application source code were not modified in this documentation update.

## 17. Stage 4E E2E Diagnosis, Grounded Script, Evidence Pipeline Tests & MT-04/MT-09 Optimization (2027-01-01)

- Recorded `runs/stage4e_direct_e2e_20270101_131754` observations (`4/4` `MT-05` calls succeeded, `0` verified evidence items due to 3 scripted Q&A mismatches, `MT-04` `9s` timeout at `526` prompt tokens, `MT-09` `4s` timeout at `198` prompt tokens after 2 earlier passes, `Verdict: Inconclusive`, ownership safeguards disabled), plus the implemented fixes (`starter-kit/examples/scripts/candidate_01_grounded_script.json`, `tests/unit/test_e2e_evidence_pipeline.py`, `MT-04` `max_length=10`/`max_tokens=192`, `MT-09` `max_length=6`/`max_tokens=96`) and local targeted mock/unit verification (`107 passed, 0 failed` in `61.08s`) across:
  - [`engineering_log.md`](archive/engineering_log.md) (Entry `L-0037`)
  - [`16_IMPLEMENTATION_TASK_REGISTER.md`](archive/16_IMPLEMENTATION_TASK_REGISTER.md)
  - [`../../README.md`](../README.md)
  - [`../startup_guide.md`](getting_started.md)
- Preserved all historical Stage 1–4E records; did not invent missing per-call `MT-05` E2E latencies; kept Kaggle E2E rerun marked pending; `RESEARCH.md` and `SOLUTION.md` were not modified.

## 18. Final E2E Run (`runs/final_e2e_20270101_140708`), Explicit Script & MT-04/MT-09 Tightening (2027-01-01)

- Recorded `runs/final_e2e_20270101_140708` real-model Kaggle T4 results (`1` verified answer `EvidenceItem`, `Understanding` Level 1, Turn 1 matched `find_tags`, `2` Q&A mismatches on Turns 2–3, `MT-04` `1` timeout at `9s` with `548` prompt tokens and `runtime_busy=True`, `MT-09` `3` timeouts at `4s` with `218`/`249`/`238` prompt tokens, `Verdict: Inconclusive`, harness exit `0` with no latency violations), plus follow-up fixes (explicit Q&A script in `candidate_01_grounded_script.json`, `test_dynamic_question_generation_remains_supported`, `MT-04` `max_length=6`/`max_tokens=144`, `MT-09` `max_length=4`/`max_tokens=64`, targeted local suite `108 passed` in `93.45s`) across:
  - [`engineering_log.md`](archive/engineering_log.md) (Entry `L-0038`)
  - [`16_IMPLEMENTATION_TASK_REGISTER.md`](archive/16_IMPLEMENTATION_TASK_REGISTER.md)
  - [`../../README.md`](../README.md)
- Preserved all historical Stage 1–4E records; `RESEARCH.md` and `SOLUTION.md` were not modified.

## 19. 7-Method Efficiency Benchmark & Ownership Evidence Routing Validation (2027-01-02)

- Added [`../../scripts/bench_efficiency.py`](../scripts/bench_efficiency.py) to measure all seven official `starter-kit/harness` methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, and standalone `rank`) against `AuthentIQCopilot` with non-blocking `psutil` RSS and `nvidia-smi` VRAM sampling, fresh timestamped output directories (`runs/efficiency_bench_<timestamp>/`), isolated `logs/`, machine-readable `efficiency_benchmark.json`, and human-readable `EFFICIENCY_REPORT.md`.
- Added [`../../tests/unit/test_bench_efficiency.py`](../tests/unit/test_bench_efficiency.py) covering latency statistics, continuous non-blocking RAM/VRAM sampling, closed `llama_cpp` missing-model guard, and 7-method aggregation/report generation.
- Added [`../../tests/unit/test_ownership_evidence_routing.py`](../tests/unit/test_ownership_evidence_routing.py) validating end-to-end planned `QT-7` `suggested_verbatim` ownership claim routing, grounded `AnswerAnchor` evidence linkage without unrelated-claim leakage, and intact `interviewer_own_not_ownership_evidence` rejection.
- Added [`../kaggle_efficiency_guide.md`](kaggle_guide.md) with exact Kaggle T4 execution commands.
- `RESEARCH.md` and `SOLUTION.md` were not modified.

## 20. Benchmark Metadata Accuracy & Scope Clarifications (2027-01-02)

- Updated [`../../scripts/bench_efficiency.py`](../scripts/bench_efficiency.py) so `inference_config` resolves via `runtime_config_from_environment(sub_env)` instead of raw CLI/env lookups (fixing `n_batch=null` when `AUTHENTIQ_N_BATCH` is unset and reporting `"unknown"` with explanation when `n_batch` is unset).
- Added explicit `gpu_offload` reporting (`requested_n_gpu_layers`, `supports_gpu_offload`, `offloaded_layers`, `total_layers`, and `offload_status_note`) without claiming full offload from `n_gpu_layers=-1` alone.
- Clarified `vram_scope="total_gpu_device_used"` (`nvidia-smi memory.used` device-wide total VRAM, not isolated per-process VRAM) and `interview_scope` (`3` scripted turns per candidate vs a full `10`-question interview).
- Updated [`../../tests/unit/test_bench_efficiency.py`](../tests/unit/test_bench_efficiency.py) and [`../kaggle_efficiency_guide.md`](kaggle_guide.md).
- `src/`, `RESEARCH.md`, and `SOLUTION.md` were not modified.

## 21. Priority 1 Real Tesla T4 Efficiency Benchmark Report (2027-01-02)

- Added [`benchmarks.md`](benchmarks.md) (originally `T4_EFFICIENCY_REPORT.md`) documenting the completed Kaggle Tesla T4 7-method harness efficiency benchmark (`efficiency_t4_20270102_074504`, commit `905c8a80abaa1d8b36b1884df2f542ecebe0066a`, `Qwen2.5-7B-Instruct Q4_K_M`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`, `6/6` candidates `exit 0` / `valid=true`, `0` violations, peak RSS `4,935.379 MiB`, peak device-wide VRAM `2,485 MiB`).
- Added a summary row and documentation links in [`../README.md`](../README.md) while preserving all historical benchmark and test records.
- `src/`, `RESEARCH.md`, and `SOLUTION.md` were not modified.

## 22. Priority 2 Real Tesla T4 Functional Validation Archive (2027-01-02)

- Added [`validation/PRIORITY_2_VALIDATION.md`](validation/PRIORITY_2_VALIDATION.md) documenting the completed Kaggle Tesla T4 Priority 2 validation (`priority2_t4_20270102_083735`, `Qwen2.5-7B-Instruct Q4_K_M`, `llama.cpp`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`, `6/6` areas passed, `all_passed=true`, preserving `Inconclusive` verdicts and Turn 3 `MT-08` timeout withholding).
- Archived compact validation evidence under [`../artifacts/validation/priority2/`](../artifacts/validation/priority2/) (`28` JSON files + `9` logs).
- Added Priority 2 summary row and link in [`../README.md`](../README.md) while keeping Priority 1 and all historical records intact.
- `src/`, `RESEARCH.md`, and `SOLUTION.md` were not modified.

## 23. Phase 2 Documentation & Repository Cleanup (2027-01-02)

- Renamed `docs/` to `doc/` per `OQ-10` / `T-8.3` packaging convention and established [`INDEX.md`](INDEX.md) as the central navigation hub.
- Consolidated [`getting_started.md`](getting_started.md), [`testing_and_validation.md`](testing_and_validation.md) (including the 7-method coverage table and A–G evidence separation), and [`benchmarks.md`](benchmarks.md) (canonical Priority 1 T4 report + Stage 4E results, removing duplicate `T4_EFFICIENCY_REPORT.md` while preserving raw [`../artifacts/validation/priority1/EFFICIENCY_REPORT.md`](../artifacts/validation/priority1/EFFICIENCY_REPORT.md)).
- Moved this changelog to `doc/CHANGELOG.md` and archived `T-0.5_*.md` reports under `doc/archive/reports/`.
- Updated [`../README.md`](../README.md), [`../SOLUTION.md`](../SOLUTION.md), [`../.env.example`](../.env.example) (`AUTHENTIQ_N_BATCH=512`), and archive banners (`engineering_log.md`, `00_MASTER_OVERVIEW.md`, `04_LOCAL_MODEL_AND_HARDWARE.md`, `09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`, `16_IMPLEMENTATION_TASK_REGISTER.md` `T-6.1`–`T-6.3`).
- `src/` and `starter-kit/` were not modified.
