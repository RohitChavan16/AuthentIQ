# AuthentIQ — Architecture Reference

AuthentIQ separates **probabilistic local LLM tasks** behind a strict gateway from a **deterministic Python core** backed by an append-only, anchor-verified `EvidenceLedger`.

---



## 1. Module Responsibilities (`src/ai_interviewer/`)

| Module | Key Files | Responsibility |
|---|---|---|
| **`copilot.py`** | `AuthentIQCopilot` | Central 7-method orchestrator (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`), `240s` prep / `18s` turn deadlines, Phase B adaptive follow-up loop. |
| **`harness_adapter/`** | `adapter.py`, `stdio_server.py`, `mapper.py` | Starter-kit `ClassSystem` and UTF-8 JSON-lines stdio protocol, `InterviewStateMachine`, single-line enforcement, `AUTHENTIQ_*` env config, `stdout`-to-`stderr` isolation. |
| **`ingest/`** | `loader.py`, `resume_segmenter.py`, `scrubber.py` | Bounded read-only file loading, `%PDF-` check, resume sectioning, PII/identity scrubbing, and prompt-injection pattern detection. |
| **`repo_intel/`** | `profiler.py`, `git_inspector.py`, `parser.py`, `graph_ranker.py`, `relationships.py`, `build_inspector.py` | Read-only `git -c safe.directory=*` `main` inspection (`GitBatchBlobReader`), Tree-sitter AST + lexical fallback, PageRank file ranking, build-log parsing (no code execution). |
| **`claims/`** | `matcher.py`, `verifier.py` | 1-to-1 URL/title/README bipartite project-to-repo matching and atomic claim verification (`MT-01`–`MT-03`). |
| **`job/`** | `extractor.py`, `relevance.py` | Concrete JD requirement extraction (`MT-04`) and equal-weight project relevance scoring. |
| **`planner/`** | `pool_builder.py`, `selector.py`, `templates.py` | 4-area × 4-level `CoverageMatrix`, anchored `QuestionPool` (cap `10`), `InterviewMemory`, `decide_next_adaptive_action()`, `QT-1`–`QT-10` templates. |
| **`evaluator/`** | `asked_handler.py`, `grader.py`, `followup_validator.py`, `feedback_renderer.py` | `asked()` classification (`MT-06`), lazy ad-hoc checklists (`MT-07`), answer grading (`MT-08`), assertion extraction (`MT-09`), and `validate_mt10_output()` for `MT-10`. |
| **`state_evidence/`** | `state.py`, `validators.py`, `grounding.py`, `ledger.py` | `ValidationContext` anchor resolution against `main` git objects/quotes, `EV-01` fact grounding, and append-only `EvidenceLedger`. |
| **`judgment/`** | `engine.py`, `levels.py`, `job_fit.py`, `verdicts.py`, `evidence_linker.py` | Deterministic skill/job-fit/verdict aggregation, same-project repo+answer pairing, and conservative `Inconclusive` policy gates. |
| **`report_rank/`** | `brief_renderer.py`, `notes_renderer.py`, `report_renderer.py`, `ranker.py` | Template-based `Brief`/`Notes`/`Report` rendering and standalone model-free `rank()` (Pareto dominance + Tarjan SCC + Kahn topological sort). |
| **`llm_gateway/`** | `gateway.py`, `prompts.py`, `tasks.py`, `runtime.py` | Sole LLM boundary: `[UNTRUSTED_DATA]` escaping, SHA-256 prompt cache, greedy decoding (`temp=0`, `top_k=1`, `seed=0`), crash retry, `MockLLMRuntime`, and `LlamaCppRuntime`. |
| **`registry/` & `utils/`** | `heuristics.py`, `answer_guard.py`, `hashing.py`, `wire_contracts.py` | Centralized heuristics registry, non-substantive answer guard, canonical hashing, and wire-contract validators. |

---

## 2. LLM Tasks vs. Deterministic Control

`src/ai_interviewer/llm_gateway/tasks.py` registers **11 closed-schema tasks** (`MT-01`–`MT-10` and `EV-01`):

| Task ID | Name | Purpose | `max_tokens` | Fallback Behavior |
|---|---|---|---|---|
| `MT-01` | `resume_projects` | Extract project names, tech tokens, bullets | 256 | Heading/bullet/URL parser |
| `MT-02` | `claim_atomize` | Split one resume bullet into atomic claims | 256 | Single `feature` claim |
| `MT-03` | `claim_evidence_label` | Label claim vs. ranked excerpts | 128 | `not_found` (`unverifiable`) |
| `MT-04` | `jd_requirements` | Extract concrete JD requirements | 160 | Bullet split under Requirements |
| `MT-05` | `decision_label` | Label architectural decisions from excerpts | 128 | Import/pattern rule facts |
| `MT-06` | `question_classify` | Classify `asked()` area, level, identifiers | 128 | Keyword heuristic |
| `MT-07` | `expected_facts_adhoc` | Generate checklist for ad-hoc questions | 160 | Empty checklist + `fallback_used` |
| `MT-08` | `answer_grade` | Grade answer vs. checklist + `specificity` | 384 | No evidence appended + `fallback_used` |
| `MT-09` | `assertion_extract` | Extract exact-span diagnostic assertions | 96 | Empty assertions list |
| `MT-10` | `followup_generate` | Generate 1-line follow-up for unresolved facts | 64 | Discarded in `copilot.py`; falls back to `select_next_question()` |
| `EV-01` | `fact_grounding_validate` | Assess semantic support of an expected fact | 112 | Fail-closed `insufficient_evidence` |

---

## 3. End-to-End Assessment & Adaptive Follow-Up Flow

1. **Preparation (`start()`):** Ingests/scrubs inputs → profiles repos on `main` → matches projects 1-to-1 → verifies claims → ranks JD relevance → builds `CoverageMatrix` & `QuestionPool` → initializes `JudgmentSessionState` → renders `Brief`.
2. **Interview Turn (`suggest()` → `asked()` → `record()`):**
   - `suggest()` returns a cached Phase B follow-up (if `sm.turn < 10` and unused) or calls `select_next_question()`.
   - `asked()` reconciles the asked question, updates `InterviewMemory` lineage, and binds the turn.
   - `record()` short-circuits to simulation-only feedback if `runtime_identity == "mock"`. Otherwise it grades via `MT-08` + `MT-09`, validates `source_type="answer"` `EvidenceItem`s (requiring `grounding != None`), appends to `EvidenceLedger`, updates `CoverageMatrix` and `JudgmentEngine`, and runs **Phase B**:
     - `decide_next_adaptive_action()` checks `turn < 10`, `followup_depth < 2`, `runtime_declared` provenance, and unresolved required facts.
     - `update_memory_after_turn()` atomically updates `InterviewMemory`.
     - If `TARGETED_FOLLOWUP` and `turn_deadline - clock() >= 4.0s`, tries deterministic `QT-9` probe first, else invokes `MT-10` and validates via `validate_mt10_output()` (enforcing single-line, length, injection, duplicate, answer-echo, unresolved-fact-ID, and path/hash premise checks).
3. **Finalization (`notes()`, `report()`, `rank()`):** `notes()` and `report()` revalidate ledger items and render conservative outputs (`Inconclusive` under open policy gates). `rank()` runs in a fresh process with `0` LLM calls using Pareto dominance, Tarjan SCC, and Kahn topological sort.

---

## 4. Conservative Policy Gates (Why Verdicts May Stay `Inconclusive`)

AuthentIQ intentionally refuses to fabricate ownership conclusions or skill levels when evidence is missing, unverified, or governed by uncalibrated policy gates:

- **`D5` (Candidate & Project Ownership Aggregation):** No cross-project ownership rollup formula is enabled, so `report.evidence` and `projects[].evidence` stay empty (`[]`).
- **`B-01` (External Ownership Level Mapping):** Internal attribution records are tracked, while external `skills.ownership.level` stays `null`.
- **`UQ-5` (`Author` Promotion Sufficiency):** Qualitative criteria for promoting a candidate to `Author` remain gated (`AttributionSufficiencyStatus = "insufficient_or_open"`).
- **`D6` (`Not Author` Contradiction Gate):** `allow_not_author=False` is hard-enforced, so contradictions and unsupported resume claims do not automatically label a candidate `Not Author`; overall `verdict` remains `"Inconclusive"`.
- **`D7` (`job_fit` Numeric Level):** External `1..4` numeric levels for `job_fit[].level` remain `null` until calibrated.


### Interview Execution Flow

This diagram illustrates the adaptive interview process.

![Adaptive Interview Flow](images/flow.jpg)

### High Level

This diagram illustrates the high level architecture

![High Level](images/high_level.png)