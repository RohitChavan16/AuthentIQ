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
- [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md)
- [`01_PROBLEM_ANALYSIS.md`](01_PROBLEM_ANALYSIS.md)
- [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md)
- [`03_RESEARCH_PLAN_AND_READING_LIST.md`](03_RESEARCH_PLAN_AND_READING_LIST.md)
- [`04_LOCAL_MODEL_AND_HARDWARE.md`](04_LOCAL_MODEL_AND_HARDWARE.md)
- [`05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](05_SYSTEM_ARCHITECTURE_AND_MODULES.md)
- [`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](06_DATA_MODELS_AND_HARNESS_CONTRACTS.md)
- [`07_DECISION_RECORDS.md`](07_DECISION_RECORDS.md)
- [`08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md)
- [`09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`](09_TESTING_BENCHMARKS_AND_EDGE_CASES.md)
- [`10_DIFFERENTIATING_FEATURE.md`](10_DIFFERENTIATING_FEATURE.md)
- [`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](11_ROADMAP_ACCEPTANCE_AND_RISKS.md)
- [`12_ENGINEERING_LOG_TEMPLATE.md`](12_ENGINEERING_LOG_TEMPLATE.md)
- [`13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md)
- [`14_TRACEABILITY_MATRIX.md`](14_TRACEABILITY_MATRIX.md)
- Added [`DOCUMENTATION_CHANGELOG.md`](DOCUMENTATION_CHANGELOG.md) (this file)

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

Applied user decisions across [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md), [`05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](05_SYSTEM_ARCHITECTURE_AND_MODULES.md), [`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](06_DATA_MODELS_AND_HARNESS_CONTRACTS.md), [`07_DECISION_RECORDS.md`](07_DECISION_RECORDS.md), [`08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md), [`10_DIFFERENTIATING_FEATURE.md`](10_DIFFERENTIATING_FEATURE.md), [`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](11_ROADMAP_ACCEPTANCE_AND_RISKS.md), [`13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md), and [`14_TRACEABILITY_MATRIX.md`](14_TRACEABILITY_MATRIX.md):

1. **`D-014` Approved:** Deterministic, evidence-based ranking where verified ownership (`verdict`, `projects[].verdict`) and `job_fit` levels carry the greatest importance, without arbitrary weights or rigid ownership-only ordering unless justified and tested.
2. **`D-017` Approved (`OQ-17` resolved):** Manipulation neutrality — detect and isolate prompt injection, never penalise candidates solely for malicious text in repos or answers, and evaluate substantive technical content normally.
3. **`D-018` Approved / Resolved by Contract:** `skills.ownership.level` follows `report.schema.json` (`1–4` or `null`) and `REPORT_FORMAT.md` (`null` means no level could be given; `summary` explains why).
4. **`D-019` Approved:** Do not invent `must-have` / `preferred` requirement tiers; `rank()` uses `job_description.path` and `reports[]` per official evidence-based criteria (`RNK-1`–`RNK-5`). Any future requirement categorisation must be documented explicitly as an optional AuthentIQ enhancement.
5. **Differentiating feature:** Counterfactual Engineering Challenge (`10_DIFFERENTIATING_FEATURE.md`) deferred until the core interview, reporting, and ranking flow works (`WP-18` adjusted in `11` and `13`).
6. **`docs/` directory kept unchanged:** Final `docs/` vs `doc/` submission packaging check (`OQ-10`) recorded as a pending task at `WP-24` (`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`).
