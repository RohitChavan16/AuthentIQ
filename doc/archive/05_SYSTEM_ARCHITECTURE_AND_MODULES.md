# 05 — System Architecture and Modules

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Requirement IDs are in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md). Architecture here is **[PROPOSED]** and pending approval of the decision records in [`07_DECISION_RECORDS.md`](07_DECISION_RECORDS.md). External harness shapes live strictly in `harness_adapter` ([`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](06_DATA_MODELS_AND_HARNESS_CONTRACTS.md)). Model and runtime choices remain `Open` ([`04_LOCAL_MODEL_AND_HARDWARE.md`](04_LOCAL_MODEL_AND_HARDWARE.md)).

## 1. Design principles

| # | Principle | Reason |
|---|---|---|
| P1 | **Deterministic core, models at the edges.** Models emit typed labels and bounded extractions in narrow calls; Python code computes levels, verdicts, question selection, and ranking | `TRU-7`, `TRU-1`/`TRU-2`, 10 s call target (`04`) |
| P2 | **One evidence ledger is the source of truth.** Brief statements, notes, feedback, report, and ranking derive from validated ledger entries | `TRU-5`, `validate.py` |
| P3 | **Precompute in `start()`.** Keep `suggest`, `asked`, `record`, `notes`, and `report` fast (`< 20 s` hard limit) | `CON-3` |
| P4 | **Quarantine untrusted text.** Repository, resume, JD, build, and answer text enter models only in narrow quarantined calls and never reach decision code raw (`08`) | `TRU-1`, `TRU-2` |
| P5 | **Harness shapes live only in `harness_adapter`** | Clean separation between external `starter-kit/schemas/*.json` and internal models (`06`) |
| P6 | **Every failure degrades toward `unclear` / `unverifiable` / `Inconclusive` / `null` level**, never toward an accusation | `REP-4`, false-accusation penalty (`p.6`) |
| P7 | **No component without a defined problem** | Keep system explainable within `SOLUTION.md` word limits (`DOC-3`) |

## 2. Module decomposition

11 modules (trust/security is a cross-cutting policy in [`08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`](08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md)):

| Module | Responsibility |
|---|---|
| `harness_adapter` | Translates between `starter-kit` JSON-lines / class kwargs (`start_params`, `Brief`, `Suggestion`, `Feedback`, `Notes`, `Report`, `rank_params`, `Ranking`) and internal types. Enforces single-line text rules, non-stdout logging, and worker-thread / process lifecycle hygiene |
| `ingest` | Reads `/data` or run-dir paths from `start` (`resume.text_path` / `pdf_path`, `job_description.path`, `repos[].path`, `build_results[]`), normalises text, tags trust origins, segments resume sections, and scrubs identity attributes from model-bound inputs |
| `repo_intel` | Reads committed files and history on `main` via `git -c safe.directory=*` (never executes candidate code), builds tree-sitter symbol/import index (lexical fallback for unsupported languages), parses `build_results`, and extracts anchored decision candidates |
| `claims` | Segments resume project bullets into atomic claims, matches resume projects 1-to-1 to `repos[]` (or `null`), retrieves anchored code/build/git evidence, and labels claims (`verified`, `contradicted`, `unverifiable`) |
| `job` | Extracts concrete requirements (`must` / `good` tier, assessable flag) from `job_description.md` and ranks resume projects by JD relevance |
| `planner` | Builds the 4-area `plan[]` and precomputes an anchored `PlannedQuestion` pool with expected-fact checklists; selects next `suggest()` question or returns `question: null` (`ai_only` stop rule) |
| `evaluator` | Classifies `asked(question)` (verbatim, modified, interviewer's own), evaluates `record(candidate_answer)` against the asked question's checklist and repository facts, checks answer assertions, detects injection telemetry, and emits labels for feedback |
| `state_evidence` | Holds interview state machine, turn records, and the append-only `EvidenceItem` ledger; verifies all quotes (whitespace-normalised exact substring) and `main`-branch code/commit anchors before appending |
| `judgment` | Pure deterministic aggregation from the ledger into per-project verdicts, overall `verdict`, `skills` (`ownership`, `understanding`, `design_reasoning`) levels `1..4 | null`, per-requirement `job_fit` levels `1..4 | null`, `HeuristicRecord` emissions, and `ai_only` stop signal |
| `report_rank` | Deterministic template rendering of `Brief`, `Notes`, `Feedback`, and `Report` from ledger + `judgment`, plus standalone model-free `rank()` over `reports[]` and `job_description.path` |
| `llm_gateway` | Sole gateway to the local model runtime; enforces pinned config, greedy single-sequence decoding, escaped data blocks, schema constraints, timeouts, and deterministic fallbacks |

Rejected components (`07` `D-016`): multi-agent orchestration, vector database / RAG framework, microservices, learned IRT/DKT models, CodeQL/SCIP.

## 3. Diagrams

### 3.1 High-level architecture

```mermaid
flowchart LR
  H["Harness (Class or stdio/Docker)"] <--> A["harness_adapter"]
  A --> I["ingest"]
  I --> R["repo_intel"]
  I --> C["claims"]
  I --> J["job"]
  R --> C
  R --> P["planner"]
  C --> P
  J --> P
  P --> S["state_evidence"]
  A --> E["evaluator"]
  E --> S
  S --> G["judgment"]
  G --> O["report_rank"]
  O --> A
  L["llm_gateway"] -.-> I
  L -.-> C
  L -.-> J
  L -.-> P
  L -.-> E
```

### 3.2 Data flow and trust zones

```mermaid
flowchart TD
  subgraph U["Untrusted text zone"]
    RES["resume.txt / resume.pdf"]
    JDT["job_description.md"]
    REPO["main-branch README, comments, commits, code"]
    BLD["build.log, run_output.txt"]
    ANS["candidate answers"]
    IQ["interviewer questions"]
  end
  subgraph Q["Quarantined model calls: typed bounded outputs only"]
    EX["extraction and labelling tasks (MT-01..MT-09)"]
  end
  subgraph T["Trusted deterministic zone"]
    V["validators: schema, main-branch git anchors, normalised quotes"]
    LED["append-only evidence ledger"]
    DEC["levels (1..4|null), verdicts, question choice, ranking"]
  end
  RES --> EX
  JDT --> EX
  REPO --> EX
  BLD --> EX
  ANS --> EX
  IQ --> EX
  EX --> V
  V --> LED
  LED --> DEC
  DEC --> OUT["brief, suggestion, feedback, notes, report, ranking"]
```

### 3.3 Repository analysis pipeline

```mermaid
flowchart TD
  A["repo path on /data or run_dir"] --> B["git -c safe.directory=* ls-tree main: size caps, skip vendored/binary/lock/minified"]
  B --> C{"language supported by tree-sitter?"}
  C -->|yes| D["parse blobs from main: definitions and references"]
  C -->|no| E["lexical fallback, mark limited_analysis"]
  D --> F["symbol index and import graph"]
  E --> F
  F --> G["deterministic ranking of files and symbols"]
  A --> H["git log on main: history shape, per-path commits"]
  A --> K["build_results: status, build_exit_code, run_exit_code, logs"]
  G --> M["decision candidates: rules plus narrow model labelling of ranked excerpts"]
  H --> N["project profile"]
  K --> N
  M --> O["anchor verification against main blobs"]
  O --> N
```

### 3.4 Claim verification pipeline

```mermaid
flowchart TD
  A["resume.txt project sections"] --> B["project segmentation & URL matching"]
  B --> C["atomic claims: type, exact resume quote"]
  B --> D["match project to unique repo or null"]
  D --> E{"matched?"}
  E -->|no or ambiguous| F["claims stay unverifiable, flag in brief"]
  E -->|yes| G["retrieve candidate evidence: symbols, imports, lexical, build/run output"]
  C --> G
  G --> H["narrow label: supports, contradicts, not_found"]
  H --> I["validate main-branch anchors & quote substrings"]
  I --> J["claim status: verified, contradicted, unverifiable"]
  F --> J
```

### 3.5 Verified harness state machine

Verified against `starter-kit/docs/PROTOCOL.md` and `starter-kit/harness/interview.py`:

```mermaid
stateDiagram-v2
  [*] --> INIT
  INIT --> READY: start(resume, repos, jd, build_results, mode)
  READY --> SUGGESTED: suggest() [turn < 10]
  READY --> FINISHED: report() [0 turns]
  SUGGESTED --> FINISHED: report() [interviewer /end or script end]
  SUGGESTED --> AWAITING_ANSWER: asked(question) [turn += 1]
  AWAITING_ANSWER --> READY: record(candidate_answer)
  READY --> FINISHED: report() [after turn 10 or ai_only null question]
```

- `notes()` is guaranteed by `PROTOCOL.md` to be called only between `start` and `report` and **never** between `asked` and `record`.
- `rank()` runs in a **new object / new process / new container** (`start` is never called before `rank`).
- In class mode, `ClassSystem` runs all methods on a single daemon worker thread (`harness-copilot`), not the `__init__` thread, so any thread-affine resources must be created in `start()`.

### 3.6 Copilot sequence (`PROTOCOL.md`)

```mermaid
sequenceDiagram
  participant I as Interviewer
  participant H as Harness
  participant S as AuthentIQ
  participant C as Candidate
  H->>S: start(..., mode="copilot")
  S-->>H: brief (summary, projects, plan)
  loop while turn < 10
    H->>S: suggest()
    S-->>H: suggestion (question|null, reason, area, project, evidence)
    opt interviewer views notes
      H->>S: notes()
      S-->>H: verified, contradicted, unclear
    end
    alt interviewer ends (/end)
      Note over H: exits loop without calling asked()
    else interviewer asks suggestion, edited, or own question
      H->>S: asked(question)
      S-->>H: {}
      I->>C: asks question
      C->>I: answer
      H->>S: record(candidate_answer)
      S-->>H: feedback (assessment, follow_up|null, evidence)
    end
  end
  H->>S: report()
  S-->>H: final report
```

### 3.7 AI-only sequence (`PROTOCOL.md`)

```mermaid
sequenceDiagram
  participant H as Harness
  participant S as AuthentIQ
  participant J as Judge playing candidate
  H->>S: start(..., mode="ai_only")
  S-->>H: brief
  loop while turn < 10
    H->>S: suggest()
    S-->>H: suggestion
    alt suggestion.question is null
      Note over H: exits loop and calls report()
    else suggestion.question is non-null
      H->>S: asked(suggestion.question)
      S-->>H: {}
      H->>J: asks question verbatim
      J-->>H: candidate_answer
      H->>S: record(candidate_answer)
      S-->>H: feedback
    end
  end
  H->>S: report()
  S-->>H: final report (same schema)
```

### 3.8 Evidence lifecycle, Reporting/Ranking, and Local Inference

- **Evidence lifecycle:** Raw rule hit or model label -> candidate `EvidenceItem` -> validated against `main` blobs/commits, `build.log`/`run_output.txt`, `resume.txt`, `job_description.md`, or recorded `turn` answers -> assigned deterministic strength by rule -> appended to ledger -> rendered into `brief`, `notes`, `feedback`, `report` -> `report` emitted.
- **Ranking flow:** `rank(job_description, reports)` runs standalone -> parses `reports[]` (and `job_description.path` as reference if needed, per `D-019`) with **zero LLM calls** -> ranks deterministically using official evidence-based criteria (`D-014`: verified ownership & `job_fit` levels carry greatest weight, followed by understanding/design levels and canonical report JSON SHA-256 tie-break) -> emits single-line `reason` per candidate with `RNK-4` uncertainty notes where applicable.
- **Local inference:** All modules call `llm_gateway` -> fixed instruction template + escaped length-prefixed data block + closed schema/grammar + single-sequence greedy decode + in-process prompt-hash cache + Pydantic validation + deterministic fallback.

## 4. Module specifications (reconciled highlights)

**T-5.1 judgment status [INFERENCE from inspected source]:** The `src/ai_interviewer/judgment` package currently contains only its module docstring; T-5.1 remains Not Started. The `AreaAssessment` and external report model definitions are interfaces, not a judgment engine. Any judgment behavior described below is a future proposal unless explicitly labeled otherwise. Approved policy and the source audit are in [`engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`](engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md) and [`engineering/policies/T-5.1A_JUDGMENT_POLICY.md`](engineering/policies/T-5.1A_JUDGMENT_POLICY.md). External ownership-level derivation and candidate aggregation remain open; `Not Author` remains disabled pending validation.

Key updates to module contracts from `starter-kit/` reconciliation:

- **`harness_adapter`:** Handles both `ClassSystem` (Python kwargs/dicts, worker-thread safety) and `ProcessSystem` (UTF-8 JSON-lines on stdin/stdout, exit within 10 s on stdin EOF after `report`/`rank`, zero non-protocol stdout, no `NaN`/`Infinity`, integer-strict JSON, max nesting `<= 100`). Enforces single-line (`\n`/`\r`-free) `suggest.question`, `suggest.reason`, and `rank.ranking[].reason`. Converts `0` internal "no evidence" level to JSON `null` (`report.schema.json`). Maps internal claim `"unclear"` to `"unverifiable"` in `brief.projects[].claims[].status` and `"unclear"` in `notes`.
- **`ingest`:** Reads files via exact paths in `start_params` (`resume.text_path`, `job_description.path`, `repos[].path`, `build_results[].build_log_path` / `run_output_path`). Uses `resume.text_path` as primary text (matching `reference.py` which checks `resume` quotes against `resume.txt`!). Treats `/data` as strictly read-only (`CON-9`).
- **`repo_intel`:** Runs all git reads with `["git", "-c", "safe.directory=*", "-C", repo_path, ...]` (`PROTOCOL.md`). Reads files from `main` via `ls-tree -r -z main` and `cat-file blob main:<path>` so line counts and line numbers always match `harness/reference.py` (`\n`-delimited lines). Also verifies `build_results[].run_exit_code` separately from `build_results[].status` (`status == "success"` can still have `run_exit_code != 0`, per `PROTOCOL.md`).
- **`claims`:** Guarantees every resume project appears once in `brief.projects[]`, project `name` values are unique, each `repo` belongs to at most one project, unmatched projects get `repo: null` and `build_status: "unknown"`, and matched projects inherit exact `build_results[repo].status` (`validate.py`). Uses `git rev-parse` / `commit` + `code` + `build` + `resume` evidence.
- **`job`:** Parses `job_description.md` concrete requirements, matching how `report.job_fit[]` expects one entry per concrete requirement with `{"type": "job_description", "quote": ...}` evidence (without inventing requirement tiers, per `D-019`). Assigns deterministic content-hash `req_id`s.
- **`planner`:** Ensures `brief.plan[]` uses exact area enums (`"ownership"`, `"understanding"`, `"design_reasoning"`, `"job_fit"`). Emits at most 10 questions (`asked` count). In `suggest()`, includes `area`, `project`, and `evidence` (repository anchors) in addition to single-line `question` and `reason` so `suggestion` satisfies both schema and repository grounding.
- **`evaluator`:** Judges `record(candidate_answer)` strictly against the `question` received in `asked(question)`. Ensures `feedback` always includes `"follow_up"` (string or `null`) and quotes `{"type": "answer", "turn": n, "quote": ...}` cleanly when `candidate_answer` is non-empty (`minimal_copilot.ipynb` rule).
- **`state_evidence`:** Enforces exact substring matching using `reference.normalize()` (`re.sub(r"[ \t\r\n]+", " ", text).strip(" ")`, case-sensitive) so every `resume`, `job_description`, `build`, and `answer` quote passes `harness/validate.py` (`100%` anchor validity). Ensures `brief` contains zero `answer` evidence items and `notes`/`report` cite only `turn <= current_turn`.
- **`judgment` [PROPOSED]:** A future T-5.1 module is intended to produce the external verdict, per-project verdicts, skill levels/evidence, job-fit entries, and heuristics described by the report contract. This is not current behavior: the package currently contains only a module docstring and T-5.1 remains Not Started. D-018 specifies the external `1..4 | null` contract; it does not derive the ownership level from contribution/process and attribution assessments. Follow T-5.1B's approved policy, preserve unresolved aggregation/derivation, and keep `Not Author` disabled pending the contradiction validation gate. See the T-5.1B policy record.
- **`report_rank`:** Renders `Brief`, `Notes`, `Feedback`, `Report`, and `Ranking`. Runs `rank()` standalone with zero model calls.

## 5. `start()` pipeline and time allocation [PROPOSED]

Proposed budget inside the `300 s` internal target (official hard limit `600 s`, measured from process/container launch in stdio/Docker mode):

| Stage | Module | Proposed budget |
|---|---|---|
| Process startup & model load | `llm_gateway` | `<= 60 s` (measure in `E-02`) |
| Ingest & resume/JD parsing | `ingest`, `job` | `15 s` |
| Repository static & git analysis | `repo_intel` | `40 s`/repo (`90 s` cap) |
| Claim extraction & verification | `claims` | `75 s` |
| Question pool & brief rendering | `planner`, `report_rank` | `35 s` |
| Reserve / margin | — | `25 s` |

Soft deadline at `240 s`: skip remaining optional enrichment (extra repos fall back to shallow/lexical analysis, remaining claims stay `"unverifiable"`) and record caveat in `brief.summary` so `start()` finishes well inside 600 s.

## 6. Out-of-order and defensive edge handling

Guaranteed by `PROTOCOL.md`: `start` once -> loop (`suggest` -> `asked` -> `record`, with `notes` only outside `asked`..`record`, up to 10 turns) -> `report` once -> EOF; `rank` standalone.

For internal robustness (`harness_adapter` / unit tests):
- Duplicate `suggest()` before `asked()` is idempotent (returns the same suggestion).
- `record()` on empty `candidate_answer` (`""`) returns constructive feedback/follow-up without quoting empty answer (`validate.py` rejects `answer` evidence on empty answers!).
- Any internal exception in `harness_adapter` logs traceback to `stderr`, never `stdout`, and returns a valid conservative fallback (`Inconclusive` / `unclear` / `null` level) or `{"error": {"message": ...}}` only if unrecoverable.

## 7. Decision logic (levels and verdicts) [PROPOSED]

All threshold names live in the heuristics registry (`08` §5) and are emitted in `report.heuristics[]`.

- **Skill levels (`1..4` or `null` externally; `0` internally = unattained/uncovered):**
  - Supporting evidence at level `L` contributes rule-assigned weight (`strong > moderate > weak`).
  - Level `L` (`1..4`) is demonstrated when summed weight reaches `THETA_LEVEL` with no unresolved contradiction at `<= L`.
  - If `level == 0` internally (either uncovered or candidate did not reach level 1), `harness_adapter` emits `level: null` and `report.summary` states whether the area was uncovered or failed to reach level 1 (`REPORT_FORMAT.md`).
- **Job fit:** One entry per concrete JD requirement (`requirement`, `level: 1..4 | null`, `evidence`). Never emits a negative penalty for uncovered requirements (`level: null`, citing `job_description` quote if uncovered or `null`).
- **Ownership `skills.ownership.level` vs `verdict` (`D-018`, Approved):**
  - *Verdict (`Author` / `Not Author` / `Inconclusive`):* Separate ownership channel (`D-006`). Understanding evidence alone never yields `Author`. `Not Author` requires converging contradictions >= `THETA_NA` across `>= 2` source types (one must be `answer`), `>= Q_OWN_MIN` ownership questions asked, and zero mitigating flags (`no_git`, `limited_analysis`, `broken`, unspecified team role, only empty answers). `Author` requires support >= `THETA_A` including `>= 1` conversation process-detail item anchored to `commit` or `code`, and zero contradictions >= moderate. Otherwise `Inconclusive`.
  - *`skills.ownership.level` (`1..4 | null`):* Follows `report.schema.json` and `REPORT_FORMAT.md` directly (`1..4` when ownership/process evidence demonstrates that level, or `null` when no level could be given—either uncovered or did not reach level 1, with `summary` stating which).
- **Candidate-level `verdict`:** Derived deterministically from per-project verdicts: `Not Author` if any interviewed project is `Not Author` and the top-relevance interviewed project does not contradict; `Author` if the primary relevant project(s) are `Author` and no interviewed project is `Not Author`; `Inconclusive` otherwise (or if `0` turns were asked).

## 8. Question selection and AI-only stop rule [PROPOSED]

- **Next action after `record()`:**
  - `specific_correct` at level `L`: advance to `L+1` for same area/project if available; else next uncovered area.
  - `vague` or `generic`: one follow-up probe at same level `L` on missing fact; second failure marks ceiling at `L`.
  - `specific_incorrect` (contradicted by code/history): one clarification probe (`QT-10`) giving the candidate a chance to explain, then record contradiction if unresolved.
  - `no_answer` (empty / "I don't know"): record non-demonstration (`unclear`), move on.
- **Need priority order:** (1) `understanding` L1–L2 on top-relevance project, (2) `ownership` process/history probes across projects, (3) `design_reasoning` L3, (4) `job_fit` uncovered concrete requirements, (5) `design_reasoning` L4 adaptation (or optional `10` counterfactual challenge).
- **AI-only stop rule (`AIO-3`):** Return `question: null` from `suggest()` when: `turn == 10`, OR (`turn >= MIN_Q` AND every active project/area has reached ceiling or L4 AND ownership verdict is decided or no remaining planned question can resolve it).

## 9. Ranking (`D-013`, `D-014`, `D-019` — Approved)

`rank(job_description, reports)` runs standalone with **zero model calls** (`D-013`), receiving `job_description.path` and `reports[]`. Per `D-014` and `D-019`:
1. **Primary evidence (`RNK-2`):** Verified ownership (`verdict` and `projects[].verdict`: `Author` > `Inconclusive` > `Not Author`) and verified `job_fit` levels (`1..4 | null`) carry the greatest importance together. Do **not** apply arbitrary numeric weights or a rigid ownership-only cutoff that ignores large `job_fit` differences without explicit justification and test validation. (Do not invent `must-have`/`preferred` requirement tiers; evaluate concrete `job_fit[]` entries using the official evidence-based criteria.)
2. **Secondary skill evidence:** `understanding` and `design_reasoning` levels (`null` treated as unattained).
3. **Stable tie-break (`RNK-5`):** SHA-256 of canonical `report` JSON (independent of candidate ID or input list order).
4. **Uncertainty note (`RNK-4`):** `Inconclusive` is never treated as `Not Author`; the single-line `reason` explicitly notes where ownership or uncovered-requirement uncertainty affects adjacent placement.
