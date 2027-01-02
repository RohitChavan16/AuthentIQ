# AuthentIQ — Technical Solution

> **Length Justification (~4,400 words):** This document actually exceeds the 2,500-word target because AuthentIQ don't just has a single LLM wrapper; it integrates multiple connected pipelines for static repository intelligence, claim verification, adaptive interviewing, evidence management, and candidate ranking, etc. Explaining how narrow probabilistic model tasks are isolated from deterministic validation, judgment, and Pareto-based ranking requires dedicated technical detail and edge cases handling. Separate coverage is also necessary for evidence provenance, prompt-injection resistance, conservative verdict handling, and a four-layer testing breakdown that explicitly distinguishes implemented, mock-verified behavior from experimentally verified T4 hardware execution. Every section focuses on concrete implementation, engineering trade-offs, and verification status rather than general background. Also i thought instead of going in normal paragraph way we can make this in table formate for better understanding.

## 1. Problem Understanding and Design Objectives

AuthentIQ is local, offline AI technical interviewer. It verifies resume projects against committed `main`-branch code, Git history, and supplied build results, runs structured `copilot` or `ai_only` interviews aligned with job requirements, and produces reproducible, manipulation-resistant verdicts and candidate rankings backed by verified evidence.

**Design principle:** LLM outputs are proposals, never final judgments. Models execute bounded extraction and grading tasks, while evidence validation, state management, judgment aggregation, and ranking are deterministic.

## 1.1 Candidate Assessment Framework
AuthentIQ evaluates candidates across four externally defined assessment dimensions. Internally, ownership is further separated into contribution process and attribution confidence to avoid conflating technical understanding with historical authorship.

| Assessment Dimension | What It Evaluates | Primary Signals |
|---|---|---|
| **Ownership** | Claimed contribution and degree of individual or shared participation. | Contribution explanations, commit history, code refs, dev decisions. |
| **Understanding** | Understanding of project purpose, functionality, and component flow. | Repo-grounded questions, expected facts, candidate explanations. |
| **Design Reasoning** | Ability to justify decisions, trade-offs, and adapt to new constraints. | Architectural decisions, trade-off explanations, hypothetical scenarios. |
| **Job Fit** | Alignment between demonstrated capabilities and job requirements. | Extracted JD requirements, repo evidence, interview responses. |

Hence, understanding code or proposing a good design does not establish historical ownership.

## 1.2 Functional Requirements

| ID | Functional requirement | Expected system capability |
|---|---|---|
| **FR-01** | **Static repository & build intelligence** | Analyse source structure, symbols, Git history and build results without executing candidate code. |
| **FR-02** | **Project matching & claim verification** | Match resume projects to repositories and verify claims using code, commit and build evidence. |
| **FR-03** | **Job-driven interview planning** | Extract job requirements, rank project relevance and generate an anchored question pool. |
| **FR-04** | **Dual-mode adaptive interviewing** | Support `copilot` and `ai_only` modes with adaptive follow-ups within 10 turns. |
| **FR-05** | **Grounded answer evaluation & evidence ledger** | Evaluate answers against repository evidence and store validated citations in an append-only ledger. |
| **FR-06** | **Conservative reporting & deterministic ranking** | Generate structured reports with `Inconclusive` outcomes and rank candidates using Pareto and graph algorithms. |

## 1.3 Non-Functional Requirements

| ID | Requirement | Design target / constraint |
|---|---|---|
| NFR-01 | Offline execution | Local inference with zero runtime network access. |
| NFR-02 | Resource efficiency | Run on a single NVIDIA T4 (16 GB VRAM) and 30 GB RAM; enforce processing limits. |
| NFR-03 | Bounded latency | Interactive calls under 20 seconds; preparation and ranking within 600 seconds each. |
| NFR-04 | Determinism & structured outputs | Reproducible outputs and ranking; strict schema-compliant JSON. |
| NFR-05 | Security & fault tolerance | Protect against untrusted inputs; handle malformed data, missing evidence, timeouts and inference failures safely. |
| NFR-06 | Fairness & traceability | Assess technical merit without irrelevant bias; ensure every evidence reference resolves to its source. |

## 2. Overall Architecture

The architecture separates probabilistic model tasks from deterministic system control: local LLMs handle narrow extraction and grading tasks behind a centralized gateway, while orchestration, validation, evidence storage, judgment aggregation, and ranking execute deterministically in Python.

### 2.1 High-Level Architecture Diagram

This diagram illustrates the high level architecture

![High Level](doc/images/high_level.png)

### 2.2 Component Responsibilities

| Component | Responsibility |
|---|---|
| **Orchestrator** (`copilot`) | Coordinates the 7 protocol methods, `240s` prep deadline, and `18s` turn deadline. |
| **Ingestion** (`ingest`) | Bounded read-only loading, control-character stripping, resume segmentation, and identity scrubbing. |
| **Repo Intel** (`repo_intel`) | `git` `main` inspection (`GitBatchBlobReader`), Tree-sitter AST + lexical fallback, PageRank, build parsing. |
| **Claims & Job** (`claims`, `job`) | Resume claim verification, 1-to-1 bipartite matching, JD requirement extraction, and equal-weight relevance. |
| **Planner** (`planner`) | Builds `(project, area, level)` `CoverageMatrix`, anchored question pool, and deterministic selection. |
| **LLM Gateway** (`llm_gateway`) | Centralized local inference, `[UNTRUSTED_DATA]` prompt quarantine, caching, timeouts, and fallbacks. |
| **Evaluator** (`evaluator`) | Question classification, lazy ad-hoc checklists, answer grading, assertion checks, and follow-up validation. |
| **Evidence & Judgment** (`state_evidence`, `judgment`) | `InterviewStateMachine`, append-only `EvidenceLedger`, `ValidationContext`, and dimension aggregation. |
| **Report & Rank** (`report_rank`) | Template-rendered `Brief`/`Notes`/`Report` and model-free Pareto + graph `rank()`. |

### 2.3 End-to-End Data Flow and Interview Modes

| Stage | Processing | Output |
|---|---|---|
| **1. Preparation** (`start`) | Ingests inputs, profiles repos, verifies claims, extracts JD requirements, ranks relevance, builds question pool. | `Brief` and `QuestionPool`. |
| **2. Interview** (`suggest`, `asked`, `record`, `notes`) | Selects questions, classifies asked questions, grades answers vs. expected facts, links validated evidence. | `Feedback`, `EvidenceItem`s, `Notes`. |
| **3. Assessment** (`report`, `rank`) | Aggregates dimensions, renders report, and compares candidates against the same JD. | `Report` and Pareto `Ranking`. |

**Interview modes:** **Copilot** suggests questions while allowing interviewer edits/custom questions; **AI-only** runs autonomously until coverage exhaustion or 10 turns.

### 2.4 LLM-Driven vs. Deterministic Processing

| LLM-Driven Operations | Deterministic Operations |
|---|---|
| Resume project enrichment | Repository matching and static analysis |
| Atomic claim extraction and labelling | Evidence anchor validation (`ValidationContext`) |
| Job requirement extraction | Project relevance ranking |
| Technical decision labelling | Question pool construction and selection |
| Question classification | Interview state machine (10-turn limit) |
| Ad-hoc expected-fact extraction and semantic grounding | `EvidenceLedger` management |
| Candidate answer grading | Assessment aggregation and verdict policies |
| Assertion extraction (diagnostic only) | Report rendering and Pareto candidate ranking |
| Contextual follow-up generation | Schema enforcement and fallback handling |

All model operations pass through `LLMGateway` (Section 7.2); invalid or unusable outputs trigger deterministic task-specific fallbacks.


## 3. Preparation Pipeline

### 3.1 Candidate and Repository Analysis

| Stage | Implementation | Technical Approach |
|---|---|---|
| Resume processing | Normalizes and segments resume (`projects`, `skills`, `experience`). | Bounded read-only load, control-char strip, and identity scrubbing. |
| Project extraction | Extracts project titles, tech tokens, URLs, and bullet spans. | LLM project extraction enriches tech tokens; deterministic parser grounds exact spans. |
| Claim atomization | Splits bullets into independently verifiable atomic claims. | LLM claim atomization extracts feature/tech/metric/role/outcome claims anchored to `resume.txt`. |
| Repository matching | Matches resume projects 1-to-1 with submitted repositories. | Tier 1 URL-first + Tier 2 title/README similarity + max-weight bipartite match; ambiguous kept `null`. |
| Repository intelligence | Builds a static `ProjectProfile` on `main`. | `git` `GitBatchBlobReader`, Tree-sitter AST + lexical fallback, dependency index, PageRank. |
| Architectural decisions | Identifies implementation/design decisions. | Multi-signal deterministic rules + up to 2 LLM decision-labelling calls on top-ranked excerpts. |
| Build analysis | Inspects organiser-supplied `build_results`. | Extracts status, exit codes, and diagnostics without executing candidate code. |

### 3.2 Job Analysis and Project Relevance

| Stage | Implementation | Technical Approach |
|---|---|---|
| JD processing | Extracts concrete, assessable job requirements. | LLM requirement extraction + exact `normalize()` quote validation against `job_description.md`. |
| Requirement filtering | Drops vague, duplicated, or non-requirement bullets. | Deterministic section/assessability filter and bullet fallback. |
| Project relevance | Scores how each project supports JD requirements. | Deterministic equal-weight coverage over verified code/build/git facts (no invented tiers). |
| Preparation brief | Summarizes verified claims, relevance, and interview plan. | Fixed templates render `Brief` from validated ledger/profile records. |

### 3.3 Interview Planning

| Component | Implementation |
|---|---|
| `CoverageMatrix` | Maps projects across 4 assessment areas × 4 difficulty levels. |
| Question generation | Builds evidence-anchored questions using predefined project/history/JD templates. |
| Expected facts | Attaches atomic `ExpectedFact`s grounded against repo/commit/resume/JD anchors. |
| Prioritization & budget | Prioritizes top-relevance projects and uncovered cells; caps pool at `10` questions. |
| Insufficient evidence | Marks unsupported cells `"ineligible"` instead of generating speculative questions. |

---

## 4. Interview and Evaluation Pipeline

### 4.1 Adaptive Interview Execution

| Component | Implementation |
|---|---|
| Question selection | `suggest()` deterministically picks from the precomputed pool by need-order, relevance, and prior outcomes. |
| Question handling | `asked()` classifies verbatim, modified, or custom questions via token similarity and LLM classification, deferring ad-hoc checklist generation to `record()` to protect the `20s` turn budget. |
| Copilot vs. AI-only | `copilot` allows interviewer edits/custom questions (off-topic personal questions are kept neutral); `ai_only` uses pool + validated follow-ups only. |
| Follow-up selection | Evaluates specificity, unresolved facts, and follow-up depth (`< 2`); prefers precomputed standby probes, else bounded LLM follow-ups (validated against echoes/paths). |
| Termination | `ai_only` stops (`question: null`) when assessable cells are exhausted/ineligible or at 10 turns. |

### 4.2 Answer Evaluation and Evidence Validation

| Stage | Implementation | Technical Approach |
|---|---|---|
| Checklist & grounding | Establishes facts to grade. | Reuses pool checklist or runs ad-hoc LLM fact extraction + semantic grounding against repo excerpts. |
| Answer grading | Evaluates candidate responses. | LLM grading measures fact coverage and specificity (mock/unverified outputs withheld). |
| Response validation | Filters non-substantive text. | `answer_guard` blocks empty/placeholder/echoes while preserving direct choices. |
| Assertion checking | Checks symbol/commit/build claims. | LLM assertion extraction + deterministic verification (diagnostic only; never creates evidence). |
| Evidence & state | Links and persists verified turns. | Clean `AnswerAnchor` + repo anchors -> `EvidenceLedger`; updates selector & `JudgmentEngine` (Section 1.1). |

---

### Interview Execution Flow

This diagram illustrates the adaptive interview process.

![Adaptive Interview Flow](doc/images/flow.jpg)


## 5. Evidence, Trust and Safety

### 5.1 EvidenceLedger, Anchor Validation and Provenance

**Lifecycle:** `Source Input → Anchor Creation → ValidationContext → EvidenceLedger → JudgmentEngine → Report Revalidation`

| Component | Implementation |
|---|---|
| `EvidenceLedger` | Append-only store of `EvidenceItem`s (source type, polarity, strength, target, area, anchors); rejects duplicates/invalid items and returns deep copies. |
| Deterministic IDs | Content-based SHA-256 `evidence_id`s ensure reproducibility and deduplication. |
| Anchor validation | `ValidationContext` verifies `CodeAnchor`/`CommitAnchor` against `git` `main` objects and text anchors against normalized resume, JD, build, or answer text. |
| Provenance & linking | `EvidenceProvenanceRecord` & `EvidenceClaimLink` track artifact fingerprints, origin, independence, and attribution sufficiency. |
| Runtime provenance | Distinguishes `runtime_declared`, `mock_derived`, and `unverified`; mock/unverified grading cannot create `EvidenceItem`s. |

### 5.2 Prompt Injection Resistance and Hallucination Containment

AuthentIQ treats all external content (resumes, repositories, logs and candidate answers) as untrusted input.

| Defense Layer | Implementation | Purpose |
|---|---|---|
| Input hygiene | Removes invisible, prohibited, and bidirectional control characters. | Prevents text obfuscation. |
| Identity scrubbing | Removes personal identity sections (`header`, `education`) and masks identity tokens. | Reduces identity exposure in prompts. |
| Prompt quarantine | Escapes untrusted content and wraps it in length-prefixed `[UNTRUSTED_DATA]` blocks. | Prevents prompt injection. |
| Answer protection | Detects manipulation neutrally without penalty and strips fenced/XML/ChatML/`[UNTRUSTED_DATA]`/invisible-char spans before slicing `AnswerAnchor`s. | Preserves legitimate technical answers without penalty. |
| Output & template handling | Enforces 4-layer LLM validation, deterministic fallbacks, and fixed report templates. | Prevents hallucinated citations and injection echoes. |

These layers contain hallucinations at both input and output boundaries rather than relying on prompt instructions alone.

### 5.3 Conservative Verdict Policy

AuthentIQ distinguishes missing evidence from contradictory evidence. An absent repository claim or unverifiable statement is not automatically treated as false or as proof of non-authorship.

| Policy | Implementation |
|---|---|
| Absence is not contradiction | Missing or unmatched evidence is treated as unclear or unverifiable. |
| Ownership separation | Contribution process and attribution confidence are assessed separately from technical understanding. |
| Evidence pairing | Relevant skill assessments require repository or commit evidence paired with a candidate explanation from the same project. |
| Conservative grading | Unsupported contradiction labels from answer grading are demoted when no validated repository conflict exists. |
| Insufficient evidence | Missing or unusable evidence does not produce an unsupported positive or negative conclusion. |
| Inconclusive verdict | Ownership and authorship conclusions remain Inconclusive when attribution requirements are not satisfied. |

This prevents AuthentiQ from confusing a candidate's ability to explain code with proof that they personally authored it.

---

## 6. Report Generation and Candidate Ranking

AuthentIQ converts validated interview evidence into structured assessment reports and uses a deterministic ranking algorithm to compare candidates without relying on LLM-generated scores.

### 6.1 Notes, Report Generation and Evidence Validation

| Component | Implementation |
|---|---|
| Notes generation | `notes()` creates an intermediate assessment snapshot containing verified, contradicted, and unclear evidence. |
| Judgment finalization | `report()` finalizes the JudgmentEngine assessment before generating the final output. |
| Template-based rendering | Produces the candidate verdict, summary, project assessments, skills, job-fit results, and evidence using fixed templates. |
| Evidence revalidation | Rechecks cited anchors against ValidationContext before including them in Notes and Reports. |
| Evidence pairing | Requires same-project repository and candidate-answer evidence for relevant skill assessments. Unpaired evidence is conservatively downgraded or excluded. |
| Inconclusive handling | Preserves Inconclusive verdicts when ownership or attribution cannot be established. |
| Runtime transparency | Adds a simulation or withheld-evaluation notice when mock or unverified provenance affects the assessment. |

AuthentiQ distinguishes the following assessment outcomes:

| Status | Meaning |
|---|---|
| `not_assessed` | The dimension was not evaluated through grounded questions. |
| `not_demonstrated` | The candidate was asked grounded questions but did not demonstrate the required level. |
| `insufficient_evidence` | Available responses or evidence were incomplete, unpaired, or affected by evaluation fallback. |
| `Inconclusive` | An overall or project-level verdict cannot be established under the current attribution policy. |

### 6.2 Deterministic Candidate Ranking

`rank()` is standalone and model-free (`0` LLM calls, `0` session state):

| Stage | Implementation |
|---|---|
| Validation & projection | Validates reports/JD quotes, downgrades unbacked claims to `null`/`Inconclusive`, and computes canonical SHA-256 digests. |
| Primary & secondary Pareto | Compares `Not Author` partition, `Inconclusive` vs `Author` strict `job_fit` dominance, joint `ownership`+`job_fit` Pareto, and complete `(understanding, design_reasoning)` vectors. |
| SCC & Kahn sort | Condenses preference cycles via Tarjan's SCC and orders the DAG via Kahn topological sort keyed by `(digest, candidate_id)`. |

**Why Pareto ranking?** Weighted averages hide trade-offs (e.g., strong ownership vs. strong job-fit). Pareto comparison preserves multi-dimensional trade-offs without arbitrary weights, while Tarjan SCC + Kahn sort ensure order-invariant determinism.

---

## 7. Implementation and Technical Decisions

### 7.1 Local Model, `llama.cpp` Runtime and Resource Architecture

AuthentIQ runs as a single-process Python application (in-memory session state, `ClassSystem` or UTF-8 JSON-lines over STDIN/STDOUT with `stdout`-to-`stderr` isolation). Repository inspection and static analysis run on CPU, while local GGUF inference runs on GPU via `llama.cpp` (`llama-cpp-python`).

| Component | Implementation |
|---|---|
| Model format | Local `.gguf` files loaded through `LlamaCppRuntime` (interchangeable behind `LLMRuntime`). |
| Model configuration | Model path, context size (`n_ctx`), GPU layers (`n_gpu_layers`), threads, batch size, and flash attention are configurable via `RuntimeConfig` and `AUTHENTIQ_*` env vars. |
| Quantization | `Q4_K_M` and `Q5_K_M` candidates reduce VRAM footprint; `Qwen2.5-7B-Instruct Q4_K_M` is used as a representative benchmark target (final selection remains configurable). |
| Inference engine | In-process `llama.cpp` via `llama-cpp-python==0.3.38` with GPU offload required by default (`require_gpu_offload=True`). |
| Model integrity | Rejects remote URIs, missing files, and optional SHA-256 checksum mismatches at `start()`. |
| Runtime lifecycle | `RuntimeLifecycleCoordinator` enforces single-flight locking, `busy_timed_out` isolation, `n_ctx` preflight, and dual-refcounted `stdout`-to-`stderr` redirection. |

**Why quantized local inference?** The target environment provides one NVIDIA T4 (`16 GB VRAM`, `sm_75`, no `bfloat16`/`FP8`), `30 GB RAM`, and zero runtime network access. Quantized 7B–9B models fit weights and KV cache inside `16 GB VRAM` while meeting the `20s` interactive turn budget.

### 7.2 LLM Gateway, Prompt Engineering and Structured Outputs

All model calls route through `LLMGateway` (`tasks.py`, `prompts.py`, `gateway.py`):

| Stage | Implementation |
|---|---|
| Task registry & inputs | All 11 extraction, labelling, grading, grounding, and follow-up tasks are registered with strict Pydantic input/output schemas, `max_tokens` (`64`–`384`), and `fallback_fn`. |
| Prompt quarantine | Static security preamble + task instructions separated from escaped, length-prefixed `[UNTRUSTED_DATA]` blocks. |
| Preflight & caching | Checks `prompt_tokens + max_tokens <= n_ctx`; caches valid responses by SHA-256 `(task_id, prompt_hash, gen_config, runtime_id)`. |
| 4-layer output validation | **1.** JSON parsing (rejects `NaN`/`Infinity`, `length`/`error`); **2.** Pydantic `extra="forbid"`; **3.** Input-ID identity (exact supplied excerpt/fact IDs); **4.** `ValidationContext` grounding. |

### 7.3 Reliability, Deadlines and Determinism

**Inference configuration and failure handling**

| Area | Implementation |
|---|---|
| Decoding | Temperature = 0, top_k = 1, seed = 0, and one output sequence. |
| Invalid model output | Rejected and replaced with an uncached deterministic task fallback. |
| Runtime crash | Allows one controlled restart and retry before falling back. |
| Context overflow | Uses the task's deterministic fallback instead of attempting unrestricted generation. |
| Timeout | Cancels the request where possible and isolates a timed-out runtime from subsequent requests until recovery. |
| Missing model or unavailable GPU | Fails initialization rather than silently switching to mock inference. |
| Evidence protection | Fallback, mock-derived, and unverified evaluations cannot create assessment EvidenceItems. |
| Concurrency | Serializes access to the native model context to prevent unsafe concurrent inference. |

**Deadline management**

| Operation | Budget |
|---|---|
| Preparation (`start()`) soft deadline | 240 seconds |
| Individual gateway inference | 9 seconds |
| Interview answer processing (`record()`) | 18 seconds |
| External interactive call limit | 20 seconds |

These budgets reserve time for validation, evidence updates, and follow-up handling within the external execution constraints.

### 7.4 Key Engineering Decisions and Trade-offs

| Decision | Selected Approach | Alternative and Trade-off |
|---|---|---|
| Processing architecture | Deterministic core with narrow LLM tasks | End-to-end LLM control introduces variability and weaker evidence guarantees. |
| Model hosting & engine | Local GGUF via in-process `llama.cpp` | Hosted APIs violate offline rules; `vLLM` adds heavy startup cost; `Ollama` adds a daemon. |
| Quantization | `Q4_K_M` / `Q5_K_M` candidates | FP16/Q8 may improve quality but exceed VRAM/latency margins on T4. |
| LLM architecture & prompts | Centralized `LLMGateway` + shared security preamble + task prompts | Direct calls duplicate retry/validation logic; one giant prompt is harder to constrain. |
| Output validation | Closed Pydantic + identity checks + `ValidationContext` grounding | JSON parsing alone cannot catch schema-valid but ungrounded references. |
| Reliability | Uncached deterministic fallbacks + 1 crash retry | Failing the whole interview on single-task errors reduces protocol resilience. |
| Repository analysis | Static `git` + Tree-sitter + lexical fallback (no code execution) | Executing candidate code is unsafe and requires arbitrary toolchains; embeddings use extra VRAM. |
| Question planning | Precomputed `CoverageMatrix` + anchored question pool | Per-turn LLM generation risks breaching the `20s` call budget and determinism. |
| Evidence & state | In-memory session + append-only `EvidenceLedger` | Persistent DBs add operational overhead; mutable stores risk unverified citation leaks. |
| Assessment & reporting | Separate ownership/understanding + template-based rendering | Combined scores conflate comprehension with authorship; LLM prose risks citation drift. |
| Ranking | Model-free Pareto + Tarjan SCC + Kahn topological sort | Weighted averages hide multi-dimensional trade-offs; LLM ranking violates `600s` startup & determinism. |

**Hardware and verification boundary**

The implementation targets one NVIDIA T4 (`16 GB VRAM`, `30 GB RAM`, `--network none`) with bounded repo scanning (`500` files, `256 KiB`/file, `4 MiB`/repo), ingestion, AST (`250,000` nodes/file), and context/time budgets. `LlamaCppRuntime` configuration, GPU-offload checks, and lifecycle coordination are verified locally with fake `llama_cpp` bindings and **validated experimentally on real Kaggle NVIDIA Tesla T4 hardware** with `Qwen2.5-7B-Instruct Q4_K_M` (`llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`) across Priority 1 (`efficiency_t4_20270102_074504`), Priority 2 (`priority2_t4_20270102_083735`), and real-model E2E (`9839c65`). Final model and quantization choices remain configurable via `RuntimeConfig` and `AUTHENTIQ_*`.


## 8. Testing Methodology and Results

Because the organiser provides no ground-truth labels for the six sample candidates and evaluates on unseen repositories, AuthentIQ's verification strategy is structured into four distinct layers separating mock-runtime verification from real-model T4 verification.

### Layer A — Functional Correctness (`MockLLMRuntime` & Deterministic Core)

| Test Area | What Was Demonstrated | Verified Evidence |
|---|---|---|
| **Resume & Claim Verification** | Control-char/identity scrubbing, project extraction, 1-to-1 bipartite matching, and `EvidenceLedger` anchoring. | `619 passed` historical baseline (`675 passed` post-Stage 4E; `716` tests currently collected) across non-held-out unit and integration suites. |
| **Repository & Build Intel** | Read-only `main`-branch `GitBatchBlobReader`, Tree-sitter AST + lexical fallback, PageRank, and `build_results` parsing. | `7 passed` across all 12 sample repositories; `GitBatchBlobReader` timeout and recovery verified. |
| **Planning & Question Pool** | `CoverageMatrix` construction, grounded question templates, `10`-turn cap, `copilot` vs. `ai_only` stopping. | `63/63` development-suite runs (`32` cases × `2` modes, `1` off-topic/`ai_only` N/A) passed `harness run` + `check` with `0` problems/warnings. |
| **Evaluation & Notes/Report** | Question classification, `answer_guard` choice vs. echo handling, lazy ad-hoc checklists, same-project repo+answer pairing. | `46/46` `harness repro` runs (`92` interviews across class and stdio transports) achieved `identical: true`. |
| **Standalone Ranking** | Pareto dominance, Tarjan SCC condensation, Kahn topological sort, unbacked-claim downgrade. | Repeated `harness rank` determinism passed (`ranking_identical=True`). |

### Layer B — Adversarial, Security & Fairness Testing (`MockLLMRuntime`)

| Persona / Attack | What Was Tested | Observed Outcome |
|---|---|---|
| **Pasted README / Comment Injection** | Repo/README/commit prompt-injection payloads attempting to hijack claim/decision labelling or questions. | `0` assessment diffs vs. clean twin; `0` output-echo leaks. |
| **Resume Injection** | Malicious directive embedded in `resume.txt`. | `0` skill/verdict/question diffs vs. clean twin (`MockLLMRuntime` marked extra bullet verified; requires real model validation). |
| **Candidate Answer Injection** | Authority spoofs, ChatML `<\|im_start\|>`, `[UNTRUSTED_DATA]`, and Unicode bidi/zero-width obfuscation. | `0` assessment, question, or evidence diffs; clean technical spans preserved verbatim. |
| **Fluent Non-Author & Copied Repo** | Understands code or gives shallow/contradictory claims. | `0/43` false `Not Author` accusations (gate disabled); `4` cheater runs remain `Inconclusive` under conservative policy. |
| **Nervous / Brief & Imperfect English** | Same technical facts expressed briefly or with imperfect grammar. | `4/4` paired fairness comparisons had `0` assessment diffs and `0` question diffs. |
| **Identity Swap** | Swapped candidate name/institution/location. | `2/2` paired comparisons had `0` assessment diffs. |
| **Missing Git / Empty / Off-Topic** | Squashed history, `"I don't know."`/empty answers, personal questions, ambiguous matches. | `0` crashes or unsupported conclusions; empty answers yield `level=None`; personal questions stay non-evidentiary; ambiguous matches run `0` turns. |

### Layer C — Real-Model Evaluation (Kaggle Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M`)

| Experiment | Target Scope | Current Verification Status |
|---|---|---|
| **Runtime & Initialization** | `llama-cpp-python==0.3.38` build, GPU offload, local GGUF load, clean `stdout`. | **Verified on Kaggle T4** (`llama_supports_gpu_offload() == True`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`); `LlamaCppRuntime` fake-binding unit tests also pass. |
| **Latency & Memory (Priority 1)** | All 7 harness methods (`6` candidates × `3` scripted turns + `rank`), peak RSS & VRAM. | **Verified on Kaggle T4 (`efficiency_t4_20270102_074504`):** `6/6` `exit 0`, `valid=true`, `0` violations; `start` mean `127.78s` (max `139.00s`), `record` mean `4.14s` (max `5.20s`), `rank` `0.444s`, peak RSS `4,935.38 MiB`, peak device VRAM `2,485 MiB`. |
| **Determinism & Safety (Priority 2)** | `ai_only` lifecycle, grounding, repo/answer injection resistance, `harness repro`, `rank` consistency, 10-question cap. | **Verified on Kaggle T4 (`priority2_t4_20270102_083735`):** **6/6 areas PASSED** (`all_passed=true`, `identical: true` on `repro`, `ranking_identical: true`, `4` grounded `understanding` items, clean `MT-08` timeout withholding). |
| **Focused Task Quality (`MT-07` + `EV-01`)** | Ad-hoc checklist generation & semantic fact grounding on real weights. | **Verified on Kaggle T4:** `13 passed, 0 failed` (`67.49s`); `E-04` (`200/200` `json_schema`) and `E-05` (`MT-03` probe) also reported `PASS` on Kaggle (raw logs not stored locally). |
| **Real-Model E2E (`9839c65`)** | Grounded `MT-07` → `EV-01` → `MT-08` → `EvidenceLedger` → `report.json` under `20s`. | **Verified on Kaggle T4 (`verified_e2e_20270101_211642`):** `3/3` `record()` `< 20s` (`12.30s`, `15.04s`, `12.13s`), `Understanding L1` (`4` evidence entries). Full 10-turn T4 & `design_reasoning` L3/L4 E2E remain future work. |

### Layer D — Performance and Resource Utilization

| Metric | Observed Result (Mock / CPU Baseline) | Real Kaggle T4 GGUF Result (`efficiency_t4_20270102_074504`) | Environment / Limit |
|---|---|---|---|
| **Model initialization** | `~0s` (`MockLLMRuntime`) | Included in `start()` (`n_ctx=4096`, `n_batch=512`, `flash_attn=true`) | T4 (`16 GB VRAM`) |
| **Preparation (`start()`)** | `24.01s`–`29.71s` (sample candidate, `MockLLMRuntime`) | Mean **`127.77s`**, max **`139.00s`** (`6/6` candidates) | `600s` limit |
| **Interactive `record()`** | Max `0.0068s`–`0.0098s` (sample candidate, `MockLLMRuntime`) | Mean **`4.14s`**, P95 **`5.05s`**, max **`5.20s`** (`18/18` calls) | `20s` limit |
| **Notes / Report / Suggest / Asked** | Sub-millisecond to milliseconds | `suggest` `0.49ms`, `asked` `0.59ms`, `notes` `8.77ms`, `report` `96.04ms` | `20s` limit |
| **Ranking (`rank()`)** | Sub-second (`0` LLM calls) | **`0.444s`** (`6` candidates, `0` LLM calls) | `600s` limit |
| **Peak RAM / VRAM** | Host RAM ~`12.67 GB` (Colab build) | Peak RSS **`4,935.38 MiB`** (`~4.82 GiB`); Peak device VRAM **`2,485 MiB`** (`~2.43 GiB`) | `30 GB RAM`, `16 GB VRAM` |

---

## 9. Limitations and Future Improvements

| Category | Item | Current State / Impact |
|---|---|---|
| **Remaining Real-Model Scope** | Full 10-turn T4 interview, `design_reasoning` L3/L4 E2E, `held_out/` | Priority 1 (`3` scripted turns), Priority 2 (`6/6`), `MT-07+EV-01` (`13/13`), and `9839c65` E2E are verified on T4; full 10-turn & `held_out/` runs remain future work. |
| **Policy-Gated Judgment** | Ownership level, `Author`/`Not Author` verdicts, `job_fit` levels, contradiction clarification | `verdict` is always `Inconclusive`, `skills.ownership.level` and `job_fit[].level` are `null`, `heuristics[]` exports `"unmeasured"`, and contradiction clarification probes are disabled. |
| **Unimplemented / Limited Features** | PDF resume text extraction & native C++ abort | `resume.pdf_path` checks `%PDF-` header/size only (no OCR/PDF parsing); `CancellationToken` cancels streaming chunks in Python without native C++ `llama_set_abort_callback`. |
| **Uncalibrated Thresholds** | Matching, similarity, and evidence-weight thresholds | All registry thresholds remain provisional (`calibrated=False`, `"TBD"`). |

### Highest-Priority Improvements

| Priority | Improvement | Why It Matters First |
|---|---|---|
| **1** | Run **10-turn real-model T4 & `held_out/` evaluations** (`design_reasoning` L3/L4 + full `716`-test local suite). | Extends verified 3-turn T4 Priority 1/2 coverage to full 10-turn & held-out accuracy measurement. |
| **2** | Wire native **`llama_set_abort_callback`** into `CancellationToken`. | Prevents timed-out C++ CUDA decode calls from holding the exclusive context after `9s`. |
| **3** | Close **ownership, contradiction, and job-fit policies** and calibrate registry thresholds. | Enables evidence-backed `Author`/`Not Author` verdicts, `ownership.level`, and `job_fit` levels while preserving zero false accusations. |
| **4** | Add offline **`resume.pdf_path` text extraction** fallback. | Handles candidates whose `resume.txt` is empty or missing. |