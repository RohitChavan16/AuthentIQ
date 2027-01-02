# 07 — Decision Records

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Each record answers eight questions: decision, problem, why suitable, alternatives, why rejected, trade-offs, remaining risk, validation.

**Status values:**
- **Approved** — approved by the candidate/lead.
- **Proposed** — awaiting explicit candidate/lead approval before implementation relies on it.
- **Superseded** — replaced after starter-kit reconciliation.
- **Open** — awaits experimental measurements (`E-01`–`E-05`).

Implementation must not alter an `Approved` or `Proposed` record without following Section 2.

| ID | Decision | Status |
|---|---|---|
| D-001 | Consolidate planning docs to 14 files (+ changelog) | Approved |
| D-002 | Deterministic core, models only at the edges | Proposed |
| D-003 | Adapter layer (`harness_adapter`) isolates external starter-kit schemas & lifecycle | **Superseded / Reconciled** -> Approved scope updated to verified schemas; awaits sign-off |
| D-004 | One append-only evidence ledger verified against `main` & exact quotes | Proposed |
| D-005 | Conservative verdict policy (`Inconclusive` default) | Proposed |
| D-006 | Ownership and understanding are separate assessment dimensions | **Approved**
| D-007 | Never execute candidate code (use supplied `build_results` only) | Proposed |
| D-008 | Repository understanding by tree-sitter index + lexical fallback, no vector DB | **Approved** |
| D-009 | Planning by coverage matrix and precomputed question pool | Proposed |
| D-010 | Answer evaluation by expected-fact checklist | Proposed |
| D-011 | Question counting and budget semantics | **Superseded / Resolved by Kit** (harness counts `turn` on `asked` up to 10; `ai_only` ends on `question: null`) |
| D-012 | Brief, feedback, notes, and report rendered from ledger & templates | Proposed |
| D-013 | `rank` is a pure function with zero model calls | Proposed (strongly reinforced by starter-kit 600 s process-launch timer) |
| D-014 | Deterministic, evidence-based ranking policy (verified ownership & job-fit carry greatest weight) | **Approved** |
| D-015 | Heuristics registry is mandatory (mapped to `report.heuristics[]`) | Proposed |
| D-016 | Rejected components list | Proposed |
| D-017 | Manipulation neutrality (detect & isolate injection; evaluate technical content normally) | **Approved** (`OQ-17` resolved) |
| D-018 | `skills.ownership.level` resolved directly by organiser contract (`1–4` or `null`) | **Approved / Resolved by Contract** |
| D-019 | Rank using official evidence-based criteria (`job_description.path` + `reports`); no invented requirement tiers | **Approved** |
| D-020 | H-01 project-to-repository matching, assignment, ambiguity & explicit URL policy | **Approved** (2026-12-09 for T-3.1) |
| D-M1–D-M7 | Runtime, model family/size, quantisation, model count, output method, determinism config, submission form | **Open** (depends on `E-01`–`E-05`) |

---

## 1. Records

### D-001 — Consolidate to 14 documents (Approved)
1. **Decision:** Maintain 14 core planning files in `docs/` (`00`–`14`) with embedded Mermaid diagrams, plus `DOCUMENTATION_CHANGELOG.md` for reconciliation tracking.
2. **Problem:** PDF `p.5` requires AI docs in the `doc` folder without inflating volume.
3. **Why suitable:** Concise, modular, low duplication.
4. **Alternatives:** 27 separate files.
5. **Why rejected:** Bloated volume.
6. **Trade-offs:** Larger individual files; `doc/` vs `docs/` naming (`OQ-10`) still needs confirmation before final packaging.
7. **Risk:** Naming mismatch if `docs/` is not renamed to `doc/` before submission.
8. **Validation:** Approved in Batch 1; reconciled against `starter-kit/`.

### D-002 — Deterministic core, models only at the edges (Proposed)
1. **Decision:** Models perform narrow extraction/labelling tasks (`MT-01`–`MT-09`); deterministic Python computes levels (`1..4 | null`), verdicts, question selection, and ranking.
2. **Problem:** `TRU-7` reproducibility (`harness repro`), `TRU-1`/`TRU-2` injection resistance, `20 s` call budget.
3. **Why suitable:** System-level isolation (`03` §6) and zero variance in aggregation.
4. **Alternatives:** (a) Single end-to-end LLM judge; (b) multi-agent loop.
5. **Why rejected:** Non-reproducible, injectable, slow, hard to audit citations.
6. **Trade-offs:** More deterministic code rules to maintain.
7. **Risk:** Rules could be brittle on unseen repos; small-model labelling errors remain possible.
8. **Validation:** `harness repro`, attack suite, synthetic label agreement (`E-05`).

### D-003 — Adapter layer isolates external starter-kit schemas (Proposed — updated after kit inspection)
1. **Decision:** Only `harness_adapter` encodes/decodes starter-kit schemas (`start_params`, `Brief`, `Suggestion`, `Feedback`, `Notes`, `Report`, `rank_params`, `Ranking`), handles stdio JSON-lines vs `ClassSystem` worker-thread dispatch, enforces single-line text constraints, and maps internal `0` / `"unclear"` to external `null` / `"unverifiable"`.
2. **Problem:** Isolate internal domain logic from wire formats, stdout constraints, and integer/null strictness.
3. **Why suitable:** Keeps core modules testable independently of `ClassSystem` / `ProcessSystem` transport.
4. **Alternatives:** Embed external JSON dict construction inside every module.
5. **Why rejected:** Couples business logic to schema details and risks stdout/newline bugs.
6. **Trade-offs:** One translation boundary.
7. **Risk:** Schema drift if external helper doesn't validate against `starter-kit/schemas/*.json`.
8. **Validation:** Contract tests against `starter-kit/examples/sample_run/` and `python3 -m harness check`.

### D-004 — One append-only evidence ledger (Proposed)
1. **Decision:** All findings enter an append-only `EvidenceItem` ledger after verifying `main`-branch git anchors (`code`, `commit`) and whitespace-normalised substrings (`resume`, `job_description`, `build`, `answer`).
2. **Problem:** `TRU-5` and `harness/validate.py` reject any unresolvable citation (`exit_code = 1`) and warn if repo or conversation evidence is missing.
3. **Why suitable:** Guarantees 100% anchor validity by construction and prevents hallucinated citations.
4. **Alternatives:** Free-text citations added during report generation.
5. **Why rejected:** Fails `reference.py` strict resolution checks.
6. **Trade-offs:** Strict rejection can yield sparse evidence -> `Inconclusive`.
7. **Risk:** Line-number drift if files were read from working tree instead of `main` blobs (mitigated by `I-4`).
8. **Validation:** `100%` anchor validity via `harness validate` across all runs.

### D-005 — Conservative verdict policy (Proposed)
**T-5.1B consolidation status note:** D-005 remains Proposed. Its draft threshold symbols, source-count rule, question minimum, and verdict formula are not approved or operative; they must not be treated as policy or implementation criteria without separate approval.
1. **Decision:** `Not Author` requires converging contradictions >= `THETA_NA` from `>= 2` source types including `answer`, `>= Q_OWN_MIN` ownership questions, and zero mitigating flags. Default is `Inconclusive`.
2. **Problem:** `p.6`: false accusations cost more than missed cheaters.
3. **Why suitable:** Without an external code corpus, static repository anomalies alone cannot prove plagiarism.
4. **Alternatives:** Single-signal heuristics (e.g., bulk commit) or LLM-decided verdict.
5. **Why rejected:** Unacceptable false-accusation risk.
6. **Trade-offs:** Some non-authors remain `Inconclusive`.
7. **Risk:** Provisional thresholds until calibrated (`08` §5).
8. **Validation:** Zero false accusations on genuine-author synthetic personas.

### D-006 — Ownership and understanding are separate assessment dimensions (Approved; clarified by owner-approved B-06)
1. **Decision:** Keep ownership/contribution-process assessment distinct from technical-understanding assessment. The same evidence may inform both only when it independently satisfies each dimension's criteria. Understanding alone does not establish personal contribution or historical attribution. Ownership evidence can include candidate contribution/process knowledge without repository corroboration; attribution confidence is assessed separately and may be strengthened by independently corroborated non-repository evidence. Candidate explanation alone is insufficient to establish attribution. Missing repository or Git evidence is not automatically negative evidence. Preserve the evidence's provenance and link it to the specific contribution; duplicated information is not independent corroboration.
2. **Problem:** The official problem statement distinguishes whether the candidate built the project or their claimed part from how well they understand the project. The report also requires an ownership level separate from the authorship verdict.
3. **Why suitable:** Prevents technical familiarity from being mistaken for historical contribution while recognizing individual and shared work, including contributions whose corroboration is not present in the supplied repository.
4. **Alternatives:** A combined ownership/understanding score; treating repository or Git history as mandatory proof; treating a plausible candidate explanation as sufficient attribution.
5. **Why rejected:** Combining dimensions leaks understanding into ownership. Repository/Git absence is not proof against contribution. An explanation alone does not independently establish attribution.
6. **Trade-offs:** Requires separate internal contribution/process and attribution-confidence assessments, provenance-aware evidence, and a future approved policy for deriving the external ownership level. Project-level assessments must remain distinct; candidate-level aggregation is unresolved. See `docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md` for B-01–B-21 and T-5.1B D1–D9. These supporting decisions do not change D-017, D-018, or D-006 status and do not authorize implementation.
7. **Risk:** Correlated or duplicated evidence may be mistaken for independent corroboration; role boundaries in team work may be ambiguous. Preserve uncertainty rather than inventing numeric sufficiency rules.
8. **Validation:** Future tests must ensure understanding alone does not establish contribution; shared/team output is not assigned wholly to one candidate; missing repository/Git evidence is not adverse by itself; duplicated evidence is not counted as independent; and ownership remains separate from the verdict.
### D-007 — Never execute candidate code (Proposed)
1. **Decision:** Never build, compile, import, or execute candidate repo code; read `main` via `git` and use `start`'s `build_results` (`status`, `build_exit_code`, `run_exit_code`, logs).
2. **Problem:** Untrusted code security, runtime limits, and missing toolchains inside the inference container.
3. **Why suitable:** `starter-kit` already built and ran every repo in language-specific Docker images (`SAMPLES.md`).
4. **Alternatives:** Sandboxed execution.
5. **Why rejected:** Unnecessary, unsafe, unsupported across arbitrary languages.
6. **Trade-offs:** Trusts supplied `build_results` accuracy.
7. **Risk:** Stale or partial `run_output.txt` (handled by checking `run_exit_code` too).
8. **Validation:** Code review confirming zero execution of candidate paths.

### D-008 — Tree-sitter index + lexical fallback, no vector DB (Approved)
1. **Decision:** Parse committed `main` blobs with tree-sitter (definitions/references/imports) + lexical fallback; retrieve deterministically without embeddings/vector stores. Tree-sitter provides syntactic structure, not complete semantic resolution. Syntactic call expressions must not be represented as fully resolved symbol relationships unless resolution is actually established. Lexical fallback results must remain distinguishable from parsed results.
2. **Problem:** `PREP-1` repo comprehension within memory/VRAM and time limits.
3. **Why suitable:** Deterministic, zero extra model VRAM, proven pattern (`aider` repo map).
4. **Alternatives:** Local embedding model + vector DB, whole-repo prompting, CodeQL/SCIP.
5. **Why rejected:** Extra VRAM/latency, context overflow, or build-execution requirement.
6. **Trade-offs:** Lower semantic recall when terminology differs from code identifiers.
7. **Risk:** Synonym mismatch between resume claims and code symbols (revisit only if `E-05`/`E-08` fail).
8. **Validation:** Recall and latency across `candidate_01`–`06` (JS, Python, Java, C++). *(Approved 2026-12-09 for T-2.3 implementation.)*

### D-009 — Coverage matrix and precomputed question pool (Proposed)
1. **Decision:** Precompute anchored questions and checklists in `start()` across `(project, area, level)` and pick deterministically in `suggest()`.
2. **Problem:** `20 s` call budget (`10 s` internal target), `10`-question limit, `TRU-7` determinism.
3. **Why suitable:** Avoids slow per-turn generation and uncalibrated IRT/DKT assumptions.
4. **Alternatives:** Full LLM question generation every turn; IRT/DKT.
5. **Why rejected:** Latency risk, variance, no calibration dataset.
6. **Trade-offs:** Less ad-hoc conversational phrasing.
7. **Risk:** Interviewer tangents require ad-hoc handling (`MT-06`, `MT-07`).
8. **Validation:** `suggest` latency `<= 10 s` and question relevance review (`AC-20`).

### D-010 — Expected-fact checklist evaluation (Proposed)
1. **Decision:** Grade `candidate_answer` against code-anchored expected facts (`covered | partial | absent | contradicted`) + `specificity`, rather than holistic LLM scoring.
2. **Problem:** `TRU-3` fairness against verbosity/fluency bias (`Zheng et al.`).
3. **Why suitable:** Anchors grading in concrete code facts regardless of grammar or brevity.
4. **Alternatives:** Holistic 1–4 LLM scoring.
5. **Why rejected:** Strong verbosity/fluency bias in small local models.
6. **Trade-offs:** Requires constructing good checklists in `start()`.
7. **Risk:** Valid unexpected answer phrasing missed by checklist; small-model mislabelling.
8. **Validation:** Paired-fairness suite (`E-10`) and label agreement (`E-05`).

### D-011 — Question counting and budget semantics (Superseded / Resolved by Kit)
- **Previous:** Proposed counting `asked()` calls as budget pending `OQ-3`.
- **Verified kit behaviour (`interview.py`, `limits.py`, `script.py`):** Harness strictly tracks `turn` (`0..10`), incrementing on each `asked(question)` and ending the loop at `turn == 10`. Returning `question: null` from `suggest()` ends `ai_only` mode. Scripts with `> 10` turns are rejected (`exit_code = 3`). No decision needed—follow harness contract directly.

### D-012 — Brief, feedback, notes, and report rendered from ledger & templates (Proposed)
1. **Decision:** Render text outputs deterministically from validated ledger records and label templates rather than unvalidated free-form LLM prose.
2. **Problem:** `TRU-5` quote exactness, `TRU-7` determinism (`harness repro`), `V-12` output-echo injection.
3. **Why suitable:** Eliminates hallucinated citations and nondeterministic wording.
4. **Alternatives:** End-to-end LLM narrative generation.
5. **Why rejected:** Citation drift, variance, prompt-injection echo risk.
6. **Trade-offs:** More formulaic phrasing.
7. **Risk:** Stiff brief/feedback wording (mitigate via clear templates reviewed on `candidate_01`–`06`).
8. **Validation:** `harness repro` and qualitative readability review.

### D-013 — `rank` is a pure function with zero model calls (Proposed)
1. **Decision:** `rank(job_description, reports)` uses zero LLMs and deterministic template reasons.
2. **Problem:** `RNK-5` determinism and `RANK_LIMIT_SECONDS = 600 s` **including container/process startup** (`rank` runs in a fresh process/container without `start()`).
3. **Why suitable:** Instant startup (no model weights loaded), deterministic, reproducible.
4. **Alternatives:** Loading LLM in `rank()` to compare reports.
5. **Why rejected:** Wastes startup time/VRAM and introduces variance.
6. **Trade-offs:** Relies on structured report fields (plus JD parsing if needed, see `D-019`).
7. **Risk:** None if all reports come from AuthentIQ (or tolerant parser handles missing fields).
8. **Validation:** `harness rank` repeatability and permutation tests.

### D-014 — Deterministic, evidence-based ranking policy (Approved)
1. **Decision:** Rank candidates deterministically using verified evidence from `reports[]` and `job_description.path`, where **verified ownership (`verdict`, `projects[].verdict`) and `job_fit` levels carry the greatest importance** (`RNK-2`), followed by `understanding` and `design_reasoning` levels and a deterministic report-hash tie-break (`RNK-5`). Do **not** introduce arbitrary numeric weights or a rigid ownership-only ordering unless justified and validated by tests. Preserve `Inconclusive != Not Author` and emit one-line `reason` notes indicating where uncertainty affects placement (`RNK-4`).
2. **Problem:** `RNK-2` (verified ownership & job fit count most), `RNK-4` (`Inconclusive != Not Author`), `RNK-5`.
3. **Why suitable:** Aligns directly with the official ranking rules without uncalibrated weights or penalising `Inconclusive` strong-fit candidates via rigid ownership-only truncation.
4. **Alternatives:** (a) Rigid lexicographic ownership-first ordering; (b) arbitrary weighted sum across all dimensions.
5. **Why rejected:** Rigid ownership-only ordering can unfairly bury high-fit `Inconclusive` candidates below weak-fit `Author`s; arbitrary weights lack empirical justification (`TRU-6`).
6. **Trade-offs:** Requires explicit joint comparison rules between ownership status and `job_fit` levels backed by test cases (`R-1`–`R-7`).
7. **Risk:** Edge cases where ownership and job-fit signals conflict must be covered cleanly in `R-3` and explained in `reason`.
8. **Validation:** Ranking suite `R-1`–`R-7` (`09` §5) and `harness rank` repeatability tests.

### D-015 — Heuristics registry is mandatory (Proposed)
1. **Decision:** Every numeric threshold lives in one registry (`08` §5) and is emitted in `report.heuristics[]` (`name`, `raw_value`, `threshold`, `verdict` free text, `source`).
2. **Problem:** `TRU-6`, `report.schema.json`, and `DOC-6` (`SOLUTION.md`).
3. **Why suitable:** Single source of truth for calibration and mandatory report emission.
4. **Alternatives:** Inline constants in modules.
5. **Why rejected:** Undocumented magic numbers fail `TRU-6`.
6. **Trade-offs:** Slight indirection.
7. **Risk:** Thresholds remain `"provisional"` if synthetic calibration is incomplete (must be stated honestly).
8. **Validation:** Schema check on `report.heuristics[]` + unit test checking no un-registered numeric thresholds.

### D-016 — Rejected components (Proposed)
Multi-agent orchestration, vector DB / RAG frameworks, microservices, IRT/DKT models, CodeQL/SCIP, and hosted model APIs (`CON-1`).

### D-017 — Manipulation neutrality (Approved)
1. **Decision:** Detect and isolate prompt-injection attempts in repository files or candidate answers (`ai_only`), but do **not** penalise or reward candidates merely because malicious content exists. Evaluate their substantive technical responses normally against code and history facts.
2. **Problem:** `TRU-1` / `TRU-2` (`"must not influence the result"`, `p.4`).
3. **Why suitable:** Complies strictly with the official rule; prevents false penalties from inherited/forked repo text while still blocking injection payloads from hijacking outputs.
4. **Alternatives:** Penalise answers or repositories containing injection-like strings.
5. **Why rejected:** Violates the official non-influence rule and risks false accusations on innocent text.
6. **Trade-offs:** A candidate whose repo/answer contains injection text is still judged fairly on their actual technical answers.
7. **Risk:** Residual fact-labelling drift near injected text (mitigated by quarantine layers `L2`–`L4`).
8. **Validation:** Clean-twin vs injected-twin diff (`09` §5).

### D-018 — `skills.ownership.level` resolved by organiser contract (Approved / Resolved by Contract)
1. **Decision:** Follow `schemas/report.schema.json` and `docs/REPORT_FORMAT.md` directly: `skills.ownership.level` must be `1`, `2`, `3`, `4`, or `null`, where `null` means no level could be given (either the area was not covered well enough or the candidate was asked and did not reach level 1, with `summary` stating which). Keep `verdict` (`Author` / `Not Author` / `Inconclusive`) and `skills.ownership.level` grounded strictly in ownership/process evidence (`D-006`) rather than passive code-reading understanding.
2. **Problem:** Align `skills.ownership.level` with `report.schema.json` and `REPORT_FORMAT.md` without conflating understanding with ownership.
3. **Why suitable:** Uses the exact organiser-defined contract (`1–4` or `null`) without inventing non-standard values (like `0`) or leaking understanding scores into ownership.
4. **Alternatives:** Emit `0` or mirror `understanding.level` into `skills.ownership.level`.
5. **Why rejected:** `0` fails `report.schema.json`; mirroring conflates ownership with understanding (`D-006`).
6. **Trade-offs:** When ownership evidence only supports `Inconclusive` without level-1 demonstration, `skills.ownership.level` is `null` and `summary` states why.
7. **Risk:** None for schema compliance; `validate.py` verifies `level` and required evidence.
8. **Validation:** `harness check` (`0` problems, `0` warnings) and `P06` non-leakage check.

### D-019 — Rank using official evidence-based criteria; no invented requirement tiers (Approved)
1. **Decision:** Do **not** invent `must-have` / `preferred` requirement tiers. The actual `rank(job_description, reports)` contract provides `job_description.path` and `reports[]` (with `job_fit[]` containing `requirement`, `level`, `evidence`). Rank strictly using the official evidence-based criteria (`RNK-1`–`RNK-5`: verified ownership and `job_fit` levels, `Inconclusive != Not Author`, one-line report-grounded reasons). Any future JD-derived requirement categorisation must be explicitly documented as an optional AuthentIQ enhancement, not an organiser requirement.
2. **Problem:** Earlier planning assumed hidden `must` vs `good` requirement tiers in `report` and `rank`.
3. **Why suitable:** Matches `rank_params.schema.json` and `report.schema.json` verbatim without inventing unverified contract fields or heuristic tiers.
4. **Alternatives:** Infer or enforce synthetic `must-have`/`preferred` weights inside `rank()`.
5. **Why rejected:** Invents requirements not present in the official `rank` contract and risks arbitrary weighting (`D-014`).
6. **Trade-offs:** All concrete requirements in `job_fit[]` are evaluated uniformly unless an explicit optional AuthentIQ enhancement is later documented and tested.
7. **Risk:** None; stays 100% compliant with `rank_params.schema.json` and `ranking.schema.json`.
8. **Validation:** `harness rank` on `candidate_01`–`06` using `ranking/job_description.md` and `validate_ranking`.

### D-020 — H-01 project-to-repository matching, assignment, ambiguity & URL policy (Approved)
1. **Decision:** Implement T-3.1 (`claims/matcher.py`) using a two-tier deterministic policy while keeping all numeric gates and `delta` explicitly provisional and keeping `H-01` marked **`calibrated=False`** and **`threshold="TBD"`** in `registry/heuristics.py` until `T-6.4`:
   - **URL normalization & classification (Tier 1, hosting identity preserved):** Normalize `host/owner/repo` (lowercase host, strip `www.`, strip scheme, strip trailing `/` and `.git`; preserve host so `github.com/u/r != gitforge.example/u/r`). Classify each explicit project URL against `repos[].url`:
     - *Exact normalized match:* Lock `(project, repo)` (`match_status="matched"`, `match_score=1.0`) iff no other resume project claims that exact normalized URL. If multiple resume projects claim the same normalized URL, mark all contending projects `match_status="ambiguous"` (`repo_name=None`, `build_status="unknown"`).
     - *Valid unrelated URL* (clean `host/owner/repo` syntax matching no supplied `RepoInput.url`): Never fall back silently to an unrelated supplied repository; mark `unmatched` (`repo_name=None`, `build_status="unknown"`), without Tier 2 fallback.
     - *Broken/malformed URL* (fails `host/owner/repo` structural parsing) or *missing URL*: Eligible for Tier 2 structural matching.
   - **Hierarchical structural scoring (Tier 2, unlinked projects & unassigned repos):**
     - `name_sim`: compound/camelCase-aware token Jaccard (`1.0` on exact joined alphanumeric slug match, e.g., `SprintBoard` ↔ `sprint-board`).
     - `readme_sim`: `0.5 * Jaccard + 0.5 * project_token_containment` against meaningful `main:README*` title information only (read read-only via `git_inspector.read_main_blob`, never using arbitrary README body text). Ignore badges/image links, HTML/comment boilerplate, generic boilerplate headings (e.g., `Introduction`, `Overview`, `README`, `Setup`, `Course Project`), and suspicious/prompt-injected lines (`detect_injection_signals`). README similarity is strictly an identity signal, never proof of ownership or implementation.
     - `title_anchor = max(name_sim, readme_sim)` so renamed repositories with matching README titles are not penalized by 50%.
     - `tech_sim`: overlap over project-specific (non-generic) technology, import, and symbol tokens only; never sufficient alone without `title_anchor`.
     - **Identity vs. claim-verification separation:** Do **not** reject a strong identity match solely because claimed programming languages conflict with `Repository.languages` (`P18`). Preserve `language_mismatch` as a non-blocking diagnostic in `match_reasons` for T-3.2 while letting `tech_sim` disambiguate multi-repo candidates.
     - **Provisional edge eligibility (uncalibrated):** `title_anchor >= 0.50` and `score = 0.80 * title_anchor + 0.20 * tech_sim >= 0.45`.
   - **Exact 1-to-1 bipartite assignment, global ambiguity & tie-breaking:**
     - Solve exact maximum-weight bipartite matching over eligible Tier 2 `(project, repo)` edges (maximizing `(total_weight, matched_count)`).
     - Check symmetric per-project assignment stability: for each matched project `p -> r`, compute `gap = W* - max_{M: M(p) != r} W(M)`; for each unmatched project `p` with `>= 1` eligible edge, compute `gap = W* - max_{M: p matched} W(M)`. If `gap <= delta` (with provisional uncalibrated `delta = 0.05`), mark `p` **`ambiguous`** (`repo_name=None`, `build_status="unknown"`).
     - Break remaining exact ties deterministically by lexicographically smallest sorted tuple of `(repo_name, project_id)` pairs so outputs are independent of `repos[]` input order.
2. **Problem:** `H-01` in `08` §5 specifies signals and `TBD` threshold but lacked a scoring formula, URL edge-case rules, 1-to-1 assignment strategy, ambiguity definition, and tie-breaking policy.
3. **Why suitable:** URL-first locking preserves exact links; `max(name_sim, readme_sim)` handles renamed repos and subtitled READMEs; separating language mismatch from identity preserves `P18` contradiction evidence for T-3.2; exact bipartite matching + symmetric assignment stability avoids greedy order dependence and isolates ambiguity cleanly.
4. **Alternatives:** (a) Additive `0.50*name + 0.30*readme + 0.20*tech` (rejected: penalizes renamed repos by 50%, causing `SYN-03` false negative `0.4333`); (b) greedy assignment or local `top1 - top2` margin (rejected: order-dependent and misflags globally forced matches); (c) hard rejection on language mismatch (rejected: drops `P18` contradictions).
5. **Why rejected:** Alternatives fail documented edge cases (`P18`, renamed repos, competing projects) observed during pre-T-3.1 calibration experiments (`L-0013`).
6. **Trade-offs:** All `candidate_01`–`06` repos match on URL, name, and README simultaneously (`0.0424` vs `0.8178` unlinked gap), so numeric parameters (`0.50`, `0.45`, `0.05`) remain uncalibrated until `T-6.4`. **Known limitation:** generic short project titles that are strict subsets of a repository's README heading (e.g., `"Backend Service"` vs `"# Backend Service - Notes API"`) yield high containment (`1.0`, blended `0.75`) and can still trigger lexical matches unless disambiguated by a competing repository or richer project titles.
7. **Risk:** Uncalibrated `delta = 0.05` could mark a genuinely distinct pair ambiguous if an unrelated weaker edge falls within `0.05` of `W*`, or fail to flag an ambiguous pair separated by `0.06`.
8. **Validation:** Pre-T-3.1 calibration experiments (`L-0013`: 153 unlinked pairs, 100% separation on real+hard-negative suite), followed by T-3.1 unit tests (`test_claims_match.py`) and `T-6.4` synthetic dev calibration. *(Approved 2026-12-09 for T-3.1 implementation.)*

---

## 2. Change process

To modify any `Approved` or `Proposed` record: state the problem with evidence -> present alternatives -> describe trade-offs -> update this file -> obtain explicit user approval before implementing.

## 3. Open model & runtime decisions (from `04`)

`D-M1` (Runtime), `D-M2` (Model family/size), `D-M3` (Quantisation), `D-M4` (Single vs multi-model), `D-M5` (Output constraint method), `D-M6` (Determinism config), `D-M7` (Submission form) remain **`Open`** until `E-01`–`E-05` measurements are collected.
