# 10 — Differentiating Feature

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Requirement IDs are in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md). Modules are in [`05_SYSTEM_ARCHITECTURE_AND_MODULES.md`](05_SYSTEM_ARCHITECTURE_AND_MODULES.md).

**Status: `[OPTIONAL]` & `[DEFERRED]` — Decision applied: deferred until the core interview and reporting flow (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) is working and validated.**

## 1. Proposal: Bounded Counterfactual Engineering Challenge

`repo_intel` detects a verified structural trigger on `main` (e.g., in-process mutable state, synchronous blocking I/O, or unretried external calls) and `planner` asks how the candidate's design would change under a concrete constraint shift (e.g., multiple instances, restart persistence, 10× concurrency). `evaluator` checks the answer against a code-anchored **aspect checklist** rather than a single "right" mechanism.

## 2. Critical assessment & starter-kit fit

### 2.1 Expected value vs judging rubric
- **Supports mandatory requirements (`SUG-3`, Level 4 of the skill scale):** Level 4 is officially *"Extend or adapt the project to new constraints"* (`p.2`). Generic code-reading or AI-summarisation struggles to produce repository-specific adaptation plans tied to actual file paths and symbols (`SUG-3`).
- **No separate novelty points:** Judging awards 80 system points across Preparation (15), Interview (25), Final report (10), Ranking (10), Trust (10), and Efficiency (10), plus 20 document points (`p.5–6`). The feature only helps if it improves Interview/Final Report quality *without* hurting latency (`< 20 s`/call), determinism (`harness repro`), or `SOLUTION.md`'s 2,500-word explanation budget.

### 2.2 Fit against actual `starter-kit/candidates/` (`SAMPLES.md`)
Inspecting the 6 sample candidates clarifies trigger applicability:
- Sample projects span diverse domains: JS browser game (`tlawng-raft`), Python CLI notes (`selfchat`), Java web/CLI apps (`campus-eats`, `splitkar`), Python backends (`parcel-tracker`, `roomsplit`, `jotter-api`, `logtally`), JS full-stack (`sprint-board`, `timetable-ics`), and C++ systems (`emberkv`, `pagesim`).
- **Implication:** Server-scaling triggers (`T1`) will naturally match web/backend/stateful projects (`selfchat`, `jotter-api`, `sprint-board`, `parcel-tracker`, `emberkv`), while purely single-user/algorithmic projects (`tlawng-raft`, `pagesim`) may trigger `T3`/`T4` or **zero** templates. If no template triggers, the feature MUST stay silently absent (`planner` uses standard L4 adaptation or moves on)—never force an artificial counterfactual.

### 2.3 Implementation cost & risk
- **Estimated effort:** ~1 day for templates `T1`–`T2` (2–3 days for `T1`–`T4` + test suites), reusing `repo_intel`, `planner`, `evaluator`, and `state_evidence`.
- **Main risk:** Small local models (4B–9B) are better at checking whether code facts were mentioned than judging novel distributed-systems soundness. Therefore, `feedback` and `report` label answers as *"code-consistent adaptation across aspects"* rather than claiming absolute architectural correctness, and if `E-05` shows unreliable aspect labelling, drop the feature cleanly via the cut order (`11` §6).

## 3. Bounded template catalogue (4 triggers)

| Template | Deterministic trigger on `main` | Counterfactual prompt slot |
|---|---|---|
| `T1` Scale out | Module-level mutable state / in-memory store used across handlers | `"If {project} ran across multiple instances behind a load balancer, what breaks around {component_id} and how would you change it?"` |
| `T2` Persistence | State stored only in memory or unguarded local files | `"If {project} had to survive abrupt process restarts without losing {component_id} state, what would you change?"` |
| `T3` Concurrency / Load | Blocking I/O or single-threaded loop on hot path | `"If load on {component_id} increased 10x concurrently, what bottlenecks first in {path} and how would you adapt it?"` |
| `T4` Failure & Retry | External/storage calls lacking timeout, retry, or idempotency | `"If the dependency called by {component_id} starts timing out or failing intermittently, how would {path} handle it?"` |

**Multi-solution aspect checklist:** `A1` identifies affected process-local/code state (code-anchored), `A2` proposes any coherent mechanism (open list), `A3` addresses ordering/idempotency/consistency, `A4` names a failure mode, `A5` states a trade-off, `A6` names where in code changes occur (code-anchored). Level 4 requires `A1` + coherent `A2` + (`A3` or `A4`) + code anchoring (`A1`/`A6`). Thresholds registered in `heuristics[]` (`TRU-6`).

## 4. Alternatives comparison

- **Option A — Bounded Counterfactual Engineering Challenge (above):** Works even when git history is thin; directly targets Level 4 and `SUG-3`; medium evaluation risk with small models.
- **Option B — Development Archaeology (commit-diff probing):** Now **confirmed viable** on `starter-kit/` because every candidate repo arrives as a full git clone on `main` (`PROTOCOL.md`). High ownership signal (`SUG-3`, `D-006`). Already part of core `planner` (`QT-5`, `QT-6`).
- **Recommendation:** Treat **Option B** (history-anchored ownership probing) as mandatory **core** work, and keep **Option A** (bounded 4-template Counterfactual Challenge) as the optional Level-4 differentiator implemented **only after** `M3`/`M4` core gates pass.

## 5. Tests required if enabled

1. `P01` reaches Level 4 on a triggered repo; `P04`/`P09` generic answers do not reach Level 4.
2. Three distinct valid mechanisms per template all pass aspect checks.
3. Code-contradicting adaptation is flagged `contradicted_by_code` with `code` + `answer` anchors.
4. Non-triggering repos (`tlawng-raft`, `pagesim` if unmatched) silently omit the feature.
5. Zero injection/stdout/newline/repro regressions (`harness repro` exit `0`).

## 6. Decision Status

**Deferred (`2026-12-07`):** Counterfactual Engineering Challenge (`Option A`) is deferred until the core interview, reporting, and ranking flow works end-to-end. Core implementation proceeds with `Option B` (history-anchored probing) and standard Level-4 questions.
