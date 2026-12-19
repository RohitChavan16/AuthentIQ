# 06 — Data Models and Harness Contracts

Sources: `starter-kit/docs/PROTOCOL.md`, `starter-kit/docs/REPORT_FORMAT.md`, `starter-kit/docs/REFERENCE.md`, `starter-kit/schemas/*.json`, `starter-kit/harness/*.py`, and `starter-kit/examples/sample_run/`. Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md).

This document separates:
1. **Verified external starter-kit contracts** (Sections 1–3) — exact schemas, wire protocol, lifecycle, and validation rules enforced by `starter-kit/harness/`.
2. **Internal AuthentIQ data models** (Section 4) — our `[PROPOSED]` internal domain representation mapped by `harness_adapter`.
3. **Model task & question template catalogues** (Sections 5–6) — `[PROPOSED]` narrow model interfaces inside `llm_gateway` and `planner`.

---

## 1. Verified Harness Lifecycle & Wire Protocol `[VERIFIED-KIT]`

Verified directly from `starter-kit/harness/runner.py`, `interview.py`, `systems.py`, `limits.py`, `cli.py`, and `docs/PROTOCOL.md`.

### 1.1 Execution modes and process lifecycle

1. **Class mode (`--class FILE.py:ClassName` or `from harness import run; run(MyCopilot())` in notebooks):**
   - `ClassSystem` spawns a single daemon worker thread (`harness-copilot`) and dispatches all method calls via keyword arguments (`function(**params)`).
   - Because `__init__` runs on the caller/notebook thread while methods run on `harness-copilot`, thread-bound handles (e.g., SQLite connections) MUST be opened in `start()` / `rank()`, not `__init__`.
   - Every returned dict is round-tripped via `json.dumps(val, allow_nan=False)` -> `json.loads(...)` and checked for nesting `<= 100`.
   - `asked` may return `None` or `{}`. Every other method must return a `dict`.
   - In notebooks, `HARNESS_CANDIDATE`, `HARNESS_SCRIPT`, `HARNESS_MODE`, `HARNESS_OUT`, `HARNESS_JOB_DESCRIPTION`, and `HARNESS_RANK_RUNS` control execution externally. Last cell MUST be `run(MyCopilot())` with zero arguments; when `HARNESS_RANK_RUNS` is set, `run()` automatically dispatches to `rank()`.

2. **Standard input/output & Docker modes (`--cmd` / `--docker-image`):**
   - One fresh process/container per interview (`start`..`report`) and one fresh process/container per ranking (`rank`). `start` is **not** called before `rank`.
   - Docker invocation (`systems.py`):
     ```text
     docker run --rm -i --name skit-<hex> --network none --pull never -v <data_dir>:/data:ro [--gpus all] <image>
     ```
   - **JSON-lines protocol:** UTF-8, exactly one JSON object per line ending with `\n`, no pretty-printing, no `NaN`/`Infinity`, max nesting depth `100`, flush `stdout` after every reply.
   - Request format: `{"method": "<name>", "params": { ... }}` (`params` is `{}` for `suggest`, `notes`, `report`).
   - Reply format: `{"result": { ... }}` or `{"error": {"message": "<text>"}}` (returning `error` terminates the run with exit code `2`).
   - **Stdout hygiene:** Any non-empty line on `stdout` that is not a reply causes an immediate protocol failure (exit code `2`). All logs MUST go to `stderr` (saved by harness to `stderr.log`).
   - **Clean exit:** After `report` (or `rank`), harness closes `stdin`. Process MUST exit with code `0` within `10 s` (`EXIT_LIMIT_SECONDS`).
   - **Git safety on `/data`:** `/data` is read-only and owned by host UID; configure `RUN git config --system --add safe.directory '*'` in `Dockerfile` and/or pass `git -c safe.directory=*` on every git call.

### 1.2 Hard limits (`starter-kit/harness/limits.py`)

| Constant | Value | Enforcement |
|---|---|---|
| `START_LIMIT_SECONDS` | `600` s | Includes process/container startup in stdio/Docker mode; overrun -> exit code `2` |
| `RANK_LIMIT_SECONDS` | `600` s | Includes process/container startup in stdio/Docker mode; overrun -> exit code `2` |
| `CALL_LIMIT_SECONDS` | `20` s | Applies to `suggest`, `asked`, `record`, `notes`, `report`; overrun -> exit code `2` |
| `EXIT_LIMIT_SECONDS` | `10` s | Wait after `stdin` close following `report`/`rank`; overrun -> warning + kill |
| `MAX_QUESTIONS` | `10` | Enforced in `interview.py` (`while turn < 10`) and `script.py` (`len(turns) <= 10`) |
| `MAX_NESTING` | `100` | Enforced in `systems.py` on every JSON message |
| `INTERVIEW_MODES` | `("copilot", "ai_only")` | Validated in `runner.py` |

### 1.3 Guaranteed call order (`PROTOCOL.md`, `interview.py`)

1. `start(...)` called once first (never called before `rank`).
2. Loop while `turn < 10`:
   - `suggest()` called.
   - In `copilot`, interviewer may call `notes()` (`/notes`), end interview (`/end` -> exits loop directly to `report()`), or ask a question (suggested, edited, or own).
   - In `ai_only`, if `suggest().question is None`, exits loop directly to `report()`; otherwise harness uses `suggest().question` verbatim.
   - `asked(question)` called (`turn` increments `1..10`).
   - `record(candidate_answer)` called immediately after `asked` (no `notes()` allowed between `asked` and `record`).
   - Optional `notes()` after `record` (e.g., `notes_after_each_turn: true` in scripts).
3. `report()` called once (can be called with `0` turns). Nothing is called after `report()`.
4. `rank(job_description, reports)` called standalone on a fresh object/process/container after `N >= 2` interviews with identical `job_description.md`.

---

## 2. Verified External Method Schemas `[VERIFIED-KIT]`

All schemas below are verified against `starter-kit/schemas/*.json` and `starter-kit/docs/REPORT_FORMAT.md`. Note: `"text"` means a string matching `\S` (at least one non-whitespace character); integers reject booleans and floats like `3.0`; extra fields on reply objects are allowed and ignored by the harness.

### 2.1 `start` request & `Brief` reply

**Request (`schemas/start_params.schema.json`):**

| Param | Type / Fields | Notes |
|---|---|---|
| `resume` | `{"pdf_path": text, "text_path": text}` | Absolute read-only paths |
| `repos` | `[{"name": text, "url": text, "path": text}]` | `path` is full git clone on `main` (no tags/remote); `url` is fictional (`gitforge.example`) |
| `job_description` | `{"path": text}` | Absolute path to Markdown JD |
| `build_results` | `[{"repo": text, "status": "success"\|"failure", "environment": text, "build_command": text, "build_exit_code": int, "build_log_path": text, "run_command": text\|null, "run_exit_code": int\|null, "run_output_path": text\|null}]` | Exactly 1 entry per repo. `status == "success"` iff `build_exit_code == 0`. All 3 `run_*` fields non-null iff `status == "success"`, else all `null`. Note: `run_exit_code` can be non-zero even when `status == "success"` |
| `mode` | `"copilot" \| "ai_only"` | Fixed for the interview |

**Reply (`schemas/brief.schema.json`):**

| Field | Required | Type | Harness rules (`validate.py`) |
|---|---|---|---|
| `summary` | Yes | `text` | Plain-language interviewer brief |
| `projects` | Yes | `list[ProjectBrief]` | Every resume project appears once, ordered most relevant to JD first; unique `name`; each `repo` used at most once |
| `projects[].name` | Yes | `text` | Unique across `projects[]` |
| `projects[].repo` | Yes | `text \| null` | Must be in `start` `repos[].name`, or `null` if no repo |
| `projects[].overview` | Yes | `text` | What it does and how it is built |
| `projects[].relevance` | Yes | `text` | Relation to JD |
| `projects[].build_status` | Yes | `"success" \| "failure" \| "unknown"` | `"unknown"` iff `repo is null`; else equals `build_results[repo].status` |
| `projects[].claims` | Yes | `list[{claim, status, evidence}]` | `status` in `{"verified", "contradicted", "unverifiable"}`. `evidence` may be `[]` ONLY for `"unverifiable"` |
| `projects[].statements` | Yes | `list[{text, evidence}]` | `evidence` MUST be non-empty (`len >= 1`) |
| `plan` | Yes | `list[{"area", "focus"}]` | `area` in `{"ownership", "understanding", "design_reasoning", "job_fit"}`; may be `[]` |

*Constraint:* `Brief` cannot contain `"answer"` evidence (`0` answers recorded yet).

### 2.2 `suggest` request & `Suggestion` reply

- **Request:** `params: {}` (no arguments).
- **Reply (`schemas/suggestion.schema.json`):**

| Field | Required | Type | Rules |
|---|---|---|---|
| `question` | Yes | `text \| null` | **Must not contain `\n` or `\r`**. `null` ends `ai_only` interview |
| `reason` | Yes | `text` | **Must not contain `\n` or `\r`** |
| `area` | No | `"ownership" \| "understanding" \| "design_reasoning" \| "job_fit"` | Optional |
| `project` | No | `text` | Optional |
| `evidence` | No | `list[Evidence]` | Optional |

### 2.3 `asked` request & reply

- **Request:** `{"question": text}` (single-line string, no `\n` or `\r`).
- **Reply:** `{}` (or `None` in class mode).

### 2.4 `record` request & `Feedback` reply

- **Request:** `{"candidate_answer": string}` (may be empty `""`).
- **Reply (`schemas/feedback.schema.json`):**

| Field | Required | Type | Rules |
|---|---|---|---|
| `assessment` | Yes | `text` | Judged against `asked(question)` |
| `follow_up` | Yes | `text \| null` | Key MUST be present even when `null` |
| `evidence` | No | `list[Evidence]` | Optional |

### 2.5 `notes` request & `Notes` reply

- **Request:** `params: {}`.
- **Reply (`schemas/notes.schema.json`):**
  - Required keys (always present, even before turn 1): `verified`, `contradicted`, `unclear`.
  - Each is `list[{"text": text, "evidence": list[Evidence]}]`.
  - `evidence` may be empty ONLY inside `unclear`.

### 2.6 `report` request & `Report` reply

- **Request:** `params: {}`.
- **Reply (`schemas/report.schema.json`, `REPORT_FORMAT.md`):**

| Field | Required | Type | Rules |
|---|---|---|---|
| `verdict` | Yes | `"Author" \| "Not Author" \| "Inconclusive"` | Non-`Inconclusive` requires `len(evidence) >= 1` |
| `evidence` | Yes | `list[Evidence]` | Conversation + repository evidence |
| `summary` | Yes | `text` | State whether `null` levels mean uncovered or `< 1` |
| `projects` | Yes | `list[{"name": text, "repo": text\|null, "verdict": Verdict, "evidence": list[Evidence]}]` | Unique `name` & `repo`; non-`Inconclusive` needs `len(evidence) >= 1` |
| `skills` | Yes | `{"ownership": Skill, "understanding": Skill, "design_reasoning": Skill}` | `Skill = {"level": 1\|2\|3\|4\|null, "evidence": list[Evidence]}`. `level != null` requires `len(evidence) >= 1`. **`0` is invalid!** |
| `job_fit` | Yes | `list[{"requirement": text, "level": 1\|2\|3\|4\|null, "evidence": list[Evidence]}]` | One entry per concrete JD requirement; `level != null` requires `len(evidence) >= 1` |
| `heuristics` | Yes | `list[{"name": text, "raw_value": number\|text, "threshold": number\|text, "verdict": text, "source": text}]` | `verdict` is free text describing conclusion (e.g. `"single bulk commit"`), NOT one of the 3 verdict words |

### 2.7 `rank` request & `Ranking` reply

- **Request (`schemas/rank_params.schema.json`):** `{"job_description": {"path": text}, "reports": [{"candidate": text, "report": object}]}`.
- **Reply (`schemas/ranking.schema.json`):** `{"ranking": [{"candidate": text, "reason": text}]}` (`reason` single-line, no `\n` or `\r`; every candidate in `reports` appears once).

### 2.8 Evidence objects & Validation (`schemas/evidence.schema.json`, `validate.py`, `reference.py`)

| `type` | Required fields | Optional | Verification in `reference.py` / `validate.py` |
|---|---|---|---|
| `code` | `repo`, `path`, `start_line` (>=1), `end_line` (>= `start_line`) | — | Relative `/`-path (no leading `/`, `.`, `..`, NUL, <=4096 B); regular file (`100644`/`100755`) committed on `main`; `end_line <= line_count` (split on `\n`) |
| `commit` | `repo`, `commit` (`^[0-9a-f]{7,40}$`) | — | Valid commit in repo AND ancestor of `main` (`merge-base --is-ancestor`) |
| `build` | `repo` | `quote` (`text`) | If `quote` present, exact case-sensitive whitespace-normalised substring of `build.log` or `run_output.txt` |
| `answer` | `turn` (int >=1), `quote` (`text`) | — | `turn` must already be recorded before current call; answer non-empty; exact case-sensitive whitespace-normalised substring |
| `resume` | `quote` (`text`) | — | Exact case-sensitive whitespace-normalised substring of `resume.txt` |
| `job_description` | `quote` (`text`) | — | Exact case-sensitive whitespace-normalised substring of `job_description.md` |

**Hard problems (exit code `1`) vs Warnings (`validation.json`):**
- Missing/invalid fields, unresolvable evidence, empty evidence on `verified`/`contradicted` claims or notes, empty evidence on `Author`/`Not Author` verdicts or `1..4` levels -> **problem (exit code `1`)**.
- Missing repository evidence (`code`/`commit`/`build`) on claims, statements, notes, verdicts, or levels, OR missing `answer` evidence once any turn is answered, OR giving a non-`Inconclusive`/non-`null` score when `0` answers were recorded -> **warning** (does not fail harness exit code `0`, but `REPORT_FORMAT.md` states *"Your system is judged against the full rule"*).

---

## 3. Starter-Kit Validation & Sample Artefacts `[VERIFIED-KIT]`

- CLI commands (`cli.py`): `run`, `repro` (checks bit/JSON-identical determinism across 2 runs), `rank`, `check` (re-validates a finished run folder), `candidates` (checks candidate bundles).
- Sample run reference: `starter-kit/examples/sample_run/` (`transcript.json`, `brief.json`, `notes.json`, `report.json`, `latency.json`, `validation.json`).
- Example format baseline: `MinimalCopilot` in `examples/docker/copilot.py` and `examples/notebook/minimal_copilot.ipynb`.

---

## 4. Internal AuthentIQ Entities `[PROPOSED]`

Internal representations live inside `ai_interviewer` and are mapped to/from Section 2 schemas solely by `harness_adapter`.

### 4.1 Conventions

- **IDs:** Content-derived first 12 hex chars of SHA-256 over canonical JSON (sorted keys, no whitespace); turns use `t1`–`t10`.
- **Time:** Zero wall-clock timestamps in any output or ID (`TRU-7`).
- **Identity separation:** `candidate_name`, gender, college, and location are excluded from judging objects and prompts.
- **Internal `level`:** `0..4` (`0` = uncovered or below level 1), mapped by `harness_adapter` to `null` when `0` to satisfy `report.schema.json`.
- **Internal `claim_state`:** `verified | contradicted | unclear`, mapped by `harness_adapter` to `"unverifiable"` in `brief.projects[].claims[].status` and `"unclear"` in `notes.unclear`.

### 4.2 Core entities (condensed field specification)

- **`InterviewInput`:** `mode` (`copilot | ai_only`), `resume_text`, `resume_pdf_path`, `jd_text`, `repos` (`[{name, url, path}]`), `build_results` (`[{repo, status, environment, build_command, build_exit_code, build_log_path, run_command, run_exit_code, run_output_path}]`).
- **`Project`:** `project_id`, `name` (unique), `source_span` `(start, end)` in `resume.txt`, `technologies[]`, `repo_name` (`str | null`, unique), `match_score`, `match_reasons[]`, `match_status` (`matched | ambiguous | unmatched`), `relevance_score`, `relevance_rank`, `build_status` (`success | failure | unknown`).
- **`Repository`:** `repo_name`, `file_count`, `parsed_file_count`, `languages`, `limits[]` (`unsupported_language`, `truncated`, `timeout`, `no_git`, `limited_analysis`, `broken`), `git` (`GitFacts`: `available`, `commit_count`, `distinct_author_count`, `bulk_commit_ratio`, `path_commits`, `author_match`, `anomalies`), `build` (`BuildFacts`: `status`, `build_exit_code`, `run_exit_code`, `error_refs`, `run_output_ref`, `mapped_paths`).
- **`CodeSymbol`:** `symbol_id`, `repo_name`, `path`, `name`, `kind`, `start_line`, `end_line`, `content_hash`, `rank_score`.
- **`ResumeClaim`:** `claim_id`, `project_id`, `quote` (exact `resume.txt` span), `claim_type` (`feature | technology | metric | role | outcome`), `state` (`verified | contradicted | unclear`), `evidence_ids[]`, `reason_code`.
- **`JobRequirement`:** `req_id` (content hash), `text`, `jd_quote` (exact `job_description.md` line), `assessable` (`bool`), `skills[]`. *(No invented requirement tiers, per `D-019`.)*
- **`EvidenceItem`:** `evidence_id`, `source_type` (`code | commit | build | answer | resume | job_description`), `polarity` (`supports | contradicts | neutral`), `strength` (`strong | moderate | weak`), `strength_rule_id`, `target` (`(kind, id)`), `area` (`ownership | understanding | design_reasoning | job_fit`), `level` (`1..4`), `anchors[]` (validated against Section 2.8 rules), `produced_by`, `turn_index`.
- **`PlannedQuestion`:** `pq_id`, `project_id`, `area`, `level` (`1..4`), `question_type` (`explain | how | why | adapt | history | probe`), `text` (1 line), `reason` (1 line), `anchors[]`, `expected_facts[]` (`[{fact_id, text, anchors, required}]`), `targets[]`, `followup_of`, `status` (`pending | used | skipped`). *(T-4.1 `planner/pool_builder.py` adds `CoverageCell` with `grounding_mode: repo_grounded | resume_only_fallback | ineligible` where `assessable` is `True` only for `repo_grounded`, `CoverageMatrix`, and `QuestionPoolResult` with `grounding_modes_by_pq_id`, `fallback_pq_ids`, and `is_repo_grounded()`, stored on `PreparationSessionState.question_pool`.)*
- **`Turn` & `Evaluation`:** `turn_id` (`t1`–`t10`), `asked_text`, `source` (`suggested_verbatim | suggested_modified | interviewer_own`), `matched_pq_id`, `similarity`, `area`, `level`, `answer_text`, `answer_status` (`answered | empty`), `fact_results[]`, `specificity` (`generic | vague | specific_correct | specific_incorrect | no_answer`), `demonstrated[]`, `assertions[]`, `manipulation_flags[]`, `fallback_used`, `feedback` (`assessment`, `follow_up`).
- **`Judgment` & `HeuristicRecord`:** `AreaAssessment` (`area`, `project_id`, `internal_level` `0..4`, `evidence_ids`, `ceiling`, `uncertainty`), `JobFitScore` (`req_id`, `requirement`, `jd_quote`, `internal_level` `0..4`, `verified`, `evidence_ids`), `Verdict` (`Author | Not Author | Inconclusive`), `HeuristicRecord` (`heuristic_id`, `name`, `raw_value`, `threshold`, `verdict_text`, `source`).
- **`RankingEntry`:** `position`, `candidate_id`, `tier_keys` (`ownership_class`, `jobfit_lower`, `jobfit_upper`, `understanding`, `design_reasoning`), `uncertainty_note`, `reason` (1 line), `report_hash`.

---

## 5. Model Task Catalogue (`llm_gateway`) `[PROPOSED]`

| ID | Task | Untrusted inputs | Bounded output | Deterministic fallback | Used by |
|---|---|---|---|---|---|
| MT-01 | `resume_projects` | Project/experience sections (scrubbed) | Project names, tech tokens, bullet quotes | Heading/bullet/URL segmentation (`minimal_copilot` pattern) | `claims` |
| MT-02 | `claim_atomize` | One resume bullet | Atomic `(claim_type, quote)` spans | One `feature` claim per bullet | `claims` |
| MT-03 | `claim_evidence_label` | One claim + ranked excerpts | `supports \| contradicts \| not_found` + excerpt id | `not_found` (stays `unverifiable`) | `claims` |
| MT-04 | `jd_requirements` | `job_description.md` | `(quote, skills, assessable)` | Bullet split under `Requirements` heading | `job` |
| MT-05 | `decision_label` | Ranked `main` excerpts | `(decision_kind, excerpt_id, identifier_desc)` | Import/pattern rule facts | `repo_intel` |
| MT-06 | `question_classify` | `asked(question)` text | `area`, `level`, mentioned code identifiers | Keyword heuristic | `planner` |
| MT-07 | `expected_facts_adhoc` | `asked(question)` + retrieved excerpts | Short fact checklist + excerpt ids | No checklist; low weight + `fallback_used` | `evaluator` |
| MT-08 | `answer_grade` | `asked`, checklist, `candidate_answer`, turn summary | Per-fact `covered \| partial \| absent \| contradicted`, `specificity`, `manipulation_flags` | No evidence appended; `fallback_used` | `evaluator` |
| MT-09 | `assertion_extract` | `candidate_answer` | Exact-span assertions + kind enum | Skip assertion check | `evaluator` |
| MT-10 | `question_paraphrase` *(off by default)* | Template question | Smoother 1-line text, identifiers preserved | Original template text | `planner` |

---

## 6. Initial Question Template Catalogue `[PROPOSED]`

Slots use verified identifiers, relative repo paths, short commit hashes (`7–10` hex), enum words, and skill tokens only; never raw untrusted sentences (`08`). All `question` and `reason` strings are strictly single-line (`\n`/`\r`-free).

| Template | Type, level, area | Pattern | Anchor | One-line reason pattern |
|---|---|---|---|---|
| QT-1 | `explain`, 1, `understanding` | `"In {project}, what does {component_id} do and what problem does it solve?"` | `code` | `"Checks level 1 understanding on central component ({path})."` |
| QT-2 | `how`, 2, `understanding` | `"Walk me through what happens in {project} from {start_id} to {end_id}."` | `code` | `"Checks level 2 execution flow across {path}."` |
| QT-3 | `why`, 3, `design_reasoning` | `"In {project}, {pattern_or_tech} is used for {purpose_kind}. Why that choice, and what trade-off did it introduce?"` | `code` | `"Probes level 3 design trade-off at {path}."` |
| QT-4 | `adapt`, 4, `design_reasoning` | `"If {constraint_change}, what in {component_id} of {project} would you change and why?"` | `code` | `"Tests level 4 adaptation to a new constraint."` |
| QT-5 | `history`, 1, `ownership` | `"{path} in {project} changed significantly in commit {short_hash}. What problem were you solving and how did it differ before?"` | `commit` + `code` | `"Probes commit-anchored process history beyond static code."` |
| QT-6 | `history`, 1, `ownership` | `"In {project}, what did the initial working version do and what broke first while building it?"` | `commit` | `"Checks development process details not visible in final code."` |
| QT-7 | `explain`, 2, `ownership` | `"Your resume states {technology} in {project}. Where is it implemented and how did you set it up?"` | `resume` + `code` *(or `resume` only in 0-repo fallback)* | `"Verifies a specific resume claim against repository code."` |
| QT-8 | `explain`, 2, `job_fit` | `"This role requires {skill_token}. Where in {project} did you apply it and what would you improve?"` | `job_description` + `code` | `"Assesses concrete job requirement coverage."` |
| QT-9 | `probe`, same level, any | `"In {component_id} ({project}), what happens on {edge_kind}?"` | `code` | `"Follows up on vague answer for missing specifics."` |
| QT-10 | `probe`, same level, any | `"You mentioned {component_id} does {assertion_kind}, while {path} shows {anchor_fact_kind}. How do those reconcile?"` | `code` + `answer` | `"Allows candidate to clarify a factual contradiction."` |

**Policy reconciliation:** The QT-10 wording above documents the existing template contract/behavior, not approved neutral wording. T-5.1B D3 requires clarification not to reveal expected repository facts. Current implementation supplies repository fact/path slots, so QT-10 must be revised or gated before use under the judgment policy. See `engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md` and `engineering/policies/T-5.1A_JUDGMENT_POLICY.md`. This note does not change the template, prompt, schema, or runtime.

*Zero-repository fallback rule (T-4.1):* Normal `QT-7` (`resume` + `code`) and `QT-8` (`job_description` + `code`) strictly require a matching non-prose `CodeAnchor` (with no arbitrary fallback to unrelated files). Only when the candidate has **zero matched repositories** may `render_qt7_resume_fallback` emit a `ResumeAnchor`-only `QT-7` question (`grounding_mode="resume_only_fallback"`, `targets` containing `"grounding:resume_only_fallback"`, `CoverageCell.assessable=False`). Unmatched/ambiguous projects alongside a matched repository do not emit fallback questions, `QT-8` has no JD-only fallback, and resume-only answers must never independently establish repository implementation, verified ownership, or an `Author` verdict.
