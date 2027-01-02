# 00 — Master Overview: AuthentIQ

> **Historical Planning Document (Pre-Implementation Archive):** Written before `src/ai_interviewer/` was implemented. For current architecture, setup, testing, and T4 benchmarks, see [doc/INDEX.md](../INDEX.md).

Planning and architecture package for **AuthentIQ**, an AI-powered technical interviewer for the Assessment AI Interviewer track (solo, 1 NVIDIA T4 16 GB VRAM / 30 GB RAM, local models only, no network at runtime).

**Status:** Reconciled against the official problem statement PDF (`AI_Interviewer_Problem_Statement.pdf`) and the organiser-provided `starter-kit/`. **Documentation only — no implementation code exists, and `starter-kit/` has not been modified.** Remaining blockers before implementation starts are listed in Section 6 and `14` Section 5.

## 1. What we are building

AuthentIQ is a system, executed through the starter-kit seven-method text harness (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`), that:

1. **Prepares (`start`).** Extracts the projects on a resume, matches each to its unpacked git repository, and verifies it against committed code on `main`, git history, build/run results, and the job description. Ranks projects by job relevance (every project still gets verified), returns an evidence-backed interviewer brief, and plans the interview across four areas within the 10-question limit.
2. **Interviews (`suggest`, `asked`).** Suggests one single-line project-specific question at a time with a one-line reason, within a hard cap of 10 asked questions. Works alongside a human interviewer (`copilot` mode) or autonomously (`ai_only` mode, ending by returning `question: null`).
3. **Judges & Notes (`record`, `notes`).** Evaluates each answer against the question actually passed to `asked(question)`, the repository code/history, and earlier answers. Judges what the candidate knows, not delivery fluency. Returns feedback (`assessment`, `follow_up`, `evidence`) and maintains live notes (`verified`, `contradicted`, `unclear`).
4. **Reports (`report`).** Produces an overall verdict (`Author` / `Not Author` / `Inconclusive`), per-project verdicts, skill levels (`1`–`4` or `null`) for `ownership`, `understanding`, and `design_reasoning`, per-requirement `job_fit` levels (`1`–`4` or `null`), declared `heuristics`, and validated evidence (`code`, `commit`, `build`, `answer`, `resume`, `job_description`).
5. **Ranks (`rank`).** Runs in a fresh process/object after interviews, ordering `N >= 2` candidates interviewed for the same job description from best fit to worst fit with a single-line reason per candidate pointing to the reports.

The four areas are `ownership`, `understanding`, `design_reasoning`, and `job_fit`. The four skill levels are: `1` (describe **what**), `2` (explain **how**), `3` (explain **why**), and `4` (extend or adapt to new constraints); `null` indicates no level could be given.

## 2. Conventions and Source-of-Truth Hierarchy

Strict source-of-truth order:

1. **Official problem statement PDF** (cited as `p.N`) — authoritative for requirements, judging criteria, rules, and limits.
2. **Original `starter-kit/`** — authoritative for harness methods, JSON schemas (`starter-kit/schemas/*.json`), execution lifecycle (`starter-kit/harness/*.py`), validation rules, sample candidates (`candidate_01`–`06`), and example baseline (`examples/`).
3. **AuthentIQ documentation (`docs/00–14`)** — our architecture, design decisions, testing strategy, and engineering plan.

Tags used across `docs/00–14`:

- **[OFFICIAL]** — verified requirement or constraint from the official PDF (`p.N`).
- **[VERIFIED-KIT]** — verified contract, schema, or behaviour observed directly in `starter-kit/` source files and docs.
- **[INFERENCE]** — logically follows from official sources, not stated verbatim.
- **[PROPOSED]** — AuthentIQ architectural or engineering decision awaiting or pending user approval (`07_DECISION_RECORDS.md`).
- **[OPTIONAL]** — not required for core scoring (e.g., Bonus candidate-discovery pipeline, Differentiating feature, explanation video).
- **[OPEN]** — unresolved question not answered by the PDF or `starter-kit/`.

Requirement IDs (`PREP-1`, `JDG-2`, etc.) are defined in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md) and traced in [`14_TRACEABILITY_MATRIX.md`](14_TRACEABILITY_MATRIX.md).

## 3. Ground rules

- **Do not modify `starter-kit/`.** Treat all organiser-provided files as read-only reference and runtime harness.
- **`RESEARCH.md` and `SOLUTION.md` are candidate-written only.** AI drafting, rewriting, or creating them is forbidden (`p.5`), and a submission without them is disqualified (`p.4`). `docs/` contains research plans, checklists, and log templates only—never drafts of those two files.
- **Keep complexity explainable.** `SOLUTION.md` is capped at 2,500 words (5,000 hard limit with a justification paragraph at the top). Every module and heuristic must solve a concrete problem.
- **No implementation code yet.** Wait for explicit approval of reconciled architecture and open decisions before starting implementation.

## 4. Document map and navigation

The PDF (`p.5`) instructs that AI-assisted documentation be organised inside the `doc` folder without inflating volume. Currently these planning files reside in `docs/` (`OQ-10` tracks confirming `doc/` vs `docs/` before submission).

| # | File | Purpose | Status |
|---|---|---|---|
| 00 | [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md) | Central navigation, source hierarchy, conventions, status, blockers | Reconciled |
| 01 | [`01_PROBLEM_ANALYSIS.md`](01_PROBLEM_ANALYSIS.md) | Problem framing, seven methods, key distinctions, core difficulties | Reconciled |
| 02 | [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md) | Requirement register, official constraints, resolved & open questions | Reconciled |
| 03 | [`03_RESEARCH_PLAN_AND_READING_LIST.md`](03_RESEARCH_PLAN_AND_READING_LIST.md) | Research areas A–H, source quality, candidate checklist for `RESEARCH.md` | Reconciled |
| 04 | [`04_LOCAL_MODEL_AND_HARDWARE.md`](04_LOCAL_MODEL_AND_HARDWARE.md) | T4 hardware limits, runtime/model candidates, E-01..E-12 plan (results empty) | Reconciled |
| 05 | [`05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](05_SYSTEM_ARCHITECTURE_AND_MODULES.md) | 11-module architecture, state machine, decision & ranking logic | Reconciled (Proposed) |
| 06 | [`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](06_DATA_MODELS_AND_HARNESS_CONTRACTS.md) | Exact starter-kit contracts, JSON schemas, internal AuthentIQ models, MT/QT catalogues | Reconciled |
| 07 | [`07_DECISION_RECORDS.md`](07_DECISION_RECORDS.md) | Architectural decision records (`D-001`–`D-019`, `D-M1`–`D-M7`) and approval status | Reconciled (Awaits approval) |
| 08 | [`08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md) | Threat model, defence in depth, fairness policy, evidence & heuristics registry | Reconciled (Proposed) |
| 09 | [`09_TESTING_BENCHMARKS_AND_EDGE_CASES.md`](09_TESTING_BENCHMARKS_AND_EDGE_CASES.md) | Harness validation, sample runs, synthetic personas, attack/fairness/ranking tests | Reconciled (No tests run) |
| 10 | [`10_DIFFERENTIATING_FEATURE.md`](10_DIFFERENTIATING_FEATURE.md) | Optional Counterfactual Engineering Challenge analysis, cost, and alternatives | Reconciled (Awaits decision) |
| 11 | [`11_ROADMAP_ACCEPTANCE_AND_RISKS.md`](11_ROADMAP_ACCEPTANCE_AND_RISKS.md) | Phase-based roadmap, acceptance criteria, cut order, risk register | Reconciled (Timeline unconfirmed) |
| 12 | [`12_ENGINEERING_LOG_TEMPLATE.md`](12_ENGINEERING_LOG_TEMPLATE.md) | Engineering log template for decisions, experiments, failures, and benchmarks | Reconciled |
| 13 | [`13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md) | Coding-agent rules, repo layout, starter-kit rules, work packages (`WP-01`–`WP-24`) | Reconciled |
| 14 | [`14_TRACEABILITY_MATRIX.md`](14_TRACEABILITY_MATRIX.md) | Requirement-to-module-to-test traceability, review ledger, unverified claims | Reconciled |
| — | [`DOCUMENTATION_CHANGELOG.md`](DOCUMENTATION_CHANGELOG.md) | Summary of starter-kit reconciliation changes and Documentation Readiness Assessment | Created |

## 5. Starter-kit reconciliation status (resolved vs remaining)

Previously, `OQ-1` through `OQ-18` were blocked on the starter kit. Inspecting `starter-kit/` has **resolved** all harness-interface, schema, call-order, evidence-format, and lifecycle questions (`OQ-1`–`OQ-9`, `OQ-18`, plus git layout and Windows/WSL support).

**Notable contract corrections uncovered during reconciliation:**

- `report` requires `skills.ownership.level` (`1..4 | null`) in addition to top-level `verdict` and per-project `projects[].verdict` (`report.schema.json`).
- Unassessed or below-level-1 skill/job-fit levels must be JSON `null` (not `0`, which fails `report.schema.json`).
- `brief` claims use `"unverifiable"` (not `"unclear"`), whereas `notes` uses `"unclear"`.
- `heuristics` is a mandatory array inside `report()`, and `heuristic.verdict` must be free text (not `"Author"`, `"Not Author"`, or `"Inconclusive"`).
- `rank()` runs on a **new object / fresh process / fresh container** without `start()` being called first, receiving `job_description: {path}` and `reports: [{candidate, report}]`.
- In stdin/stdout and Docker modes, `start` and `rank` timers begin at **process launch**, so model loading counts toward their 600 s limits.
- Running the harness directly in Windows PowerShell/CMD is not supported (`starter-kit/README.md`); development runs must use WSL, Linux, macOS, Kaggle, or Colab.

## 6. Remaining blockers and decisions before implementation

1. **Core baseline approval (`D-002`–`D-016`):** `D-014` (evidence-based ranking where verified ownership & `job_fit` count most), `D-017` (manipulation neutrality), `D-018` (`skills.ownership.level` resolved per organiser contract `1–4 | null`), `D-019` (official `rank` criteria, no invented requirement tiers), and deferral of [`10_DIFFERENTIATING_FEATURE.md`](10_DIFFERENTIATING_FEATURE.md) are **Approved**. Remaining `D-002`–`D-016` serve as the `Proposed` baseline for implementation (`07`).
2. **Hardware / runtime benchmarks (`D-M1`–`D-M7`, `OQ-11`–`OQ-15`):** Model, runtime, quantisation, output-constraint method, determinism config, and submission form remain `Open` until `E-01`–`E-05` run on a T4 GPU (`04`).
3. **Environment & schedule (`11`):** Confirm WSL2/Linux/Docker and T4 access (Kaggle/Colab) for `WP-01`/`E-01`, plus remaining calendar days against the 21-day baseline.
4. **Final submission packaging check (`OQ-10`):** Keep `docs/` unchanged during implementation; confirm `doc/` vs `docs/` before final packaging (`WP-24`).
5. **No code or experiments run yet:** Ready to begin implementation (`WP-01` onward).
