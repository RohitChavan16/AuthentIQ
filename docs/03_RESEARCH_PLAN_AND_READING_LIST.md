# 03 — Research Plan and Reading List

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Requirement IDs are in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md). Research date: 5 Dec 2026 (reconciled against `starter-kit/` on 7 Dec 2026).

## 0. What this file is, and what it is not

- It records what was found while researching technical decisions, which sources back each finding, and what remains unverified.
- It is **not** a draft of `RESEARCH.md`. The PDF forbids AI drafting, rewriting, or creating `RESEARCH.md` (`p.5`). Section 11 lists questions you must answer in your own words from your own reading.
- Architectural decisions are governed by [`07_DECISION_RECORDS.md`](07_DECISION_RECORDS.md).

**Source quality legend**

- **[P]** primary: paper, official documentation, standard, datasheet
- **[S]** secondary: engineering blog, issue tracker, vendor documentation about a third party
- **[W]** weak: aggregator, marketing roundup, estimator site. Use only as a lead
- **[M]** cited from memory, **not re-verified** in this session. Verify before relying on it

## 1. Priorities

| Area | Drives a decision? | Effort |
|---|---|---|
| F Local models and inference | Yes, biggest risk. See [`04_LOCAL_MODEL_AND_HARDWARE.md`](04_LOCAL_MODEL_AND_HARDWARE.md) | Highest |
| E Security and trust | Yes, shapes isolation architecture | High |
| D Answer evaluation | Yes | High |
| A Repository intelligence | Yes, lightweight design sufficient | Medium |
| B Claim verification | Yes, defines the evidence model | Medium |
| C Adaptive interviewing | Yes, small practical algorithm | Medium |
| G Ranking | Yes, mostly design, little literature | Low–medium |
| H Existing solutions | Mainly for `RESEARCH.md` completeness | Medium, time-boxed |

Suggested must-read set (~10 hours): FEVER (B), Design Patterns for Securing LLM Agents (E), Let Me Speak Freely (D), Judging LLM-as-a-Judge (D), Defeating Nondeterminism (F), llama.cpp GBNF README (F), Aider's repo-map write-up (A), NDSS 2025 commit-spoofing paper (A/B), and Deep Knowledge Tracing introduction (C).

## 2. Area A — Repository intelligence

**Decision informed:** how to understand a repository without sending all files to the model (`PREP-1`, `PREP-5`, `TRU-5`).

**Findings**

- Aider builds its repository map with tree-sitter symbol extraction, replacing ctags **[P: Aider blog]**. Third-party reimplementations describe the ranking step as a definitions/references graph with PageRank trimmed to a token budget **[S: RepoMapper README; inspect `aider/repomap.py` directly]**.
- Some tree-sitter grammars capture definitions only; Aider falls back to lexical tokens for references **[S]**, and unsupported languages require lexical fallback (`I-8` / `candidate_01`–`06` use JS, Python, Java, C++).
- Git author, committer, and dates are freely forgeable; signed commits are rare **[P: NDSS 2025; P: arXiv 2504.19215; S: Checkmarx; S: MITRE CAPEC]**. Verified in `starter-kit/`: sample repositories are fabricated git bundles on `main` with no tags or remotes (`SAMPLES.md`), so commit metadata cannot prove authorship on its own.
- **[M]** CodeQL and SCIP require build-time observation or per-language indexers, conflicting with `D-007` (never execute candidate code) and the 600 s `start()` limit.

**Implications [PROPOSED]**

- Parse committed files on `main` (`git -c safe.directory=* ls-tree -r -z main` / `cat-file`) using tree-sitter + lexical fallback, build a symbol/import index, rank deterministically, and send bounded excerpts to narrow model calls.
- **[VERIFIED-KIT]** Line numbers in `code` evidence are validated against `main` blobs (not working-tree files) via `Reference.line_count()` in `harness/reference.py`. Reading from `git` guarantees 100% alignment.
- Commit history is corroborating evidence only (`commit` evidence verified as ancestor of `main`).

**Sources**

| Source | Type | Why it matters |
|---|---|---|
| https://aider.chat/2023/10/22/repomap.html | P | Tree-sitter repo map rationale |
| https://aider.chat/docs/repomap.html | P | Current repo-map description |
| https://github.com/Cryect/RepoMapper | S | Plain reimplementation of ranking |
| https://www.ndss-symposium.org/wp-content/uploads/2025-613-paper.pdf | P | Authorship metadata spoofing |
| https://arxiv.org/abs/2504.19215 | P | Prevalence of commit signing |
| https://checkmarx.com/blog/unverified-commits-are-you-unknowingly-trusting-attackers-code | S | Forged dates and identities |

## 3. Area B — Resume claim verification

**Decision informed:** the claim-evidence model (`PREP-3`, `REP-3`, `REP-4`, `TRU-5`).

**Findings**

- FEVER labels each claim `SUPPORTED`, `REFUTED`, or `NOTENOUGHINFO`, requiring evidence for the first two and allowing none for the third **[P]**. This maps directly onto `starter-kit/` brief claims (`verified`, `contradicted`, `unverifiable`) and live notes (`verified`, `contradicted`, `unclear`), where `validate.py` requires non-empty evidence for `verified`/`contradicted` and permits empty evidence for `unverifiable`/`unclear`.
- **[M]** FActScore (Min et al., 2023) decomposes text into atomic claims before checking each; useful for splitting multi-part resume bullets. Verify citation before citing in `RESEARCH.md`.
- **[M]** Closed-world code stylometry (Caliskan-Islam et al., 2015) and pairwise plagiarism tools (MOSS, JPlag) do not apply here because there is no offline reference corpus and `--network none` blocks external lookup.

**Structural limit:** Without an external code corpus, copied-repository detection cannot match against outside originals; repository-only analysis should rarely exceed `Inconclusive` unless paired with contradicting conversation evidence (`REP-4`, `p.6`).

**Sources**

| Source | Type | Why it matters |
|---|---|---|
| https://arxiv.org/abs/1803.05355 | P | FEVER dataset and three-way labels |
| https://aclanthology.org/W18-5501/ | P | Shared-task evidence requirements |

## 4. Area C — Adaptive interviewing

**Decision informed:** selecting the next question within 10 turns (`SUG-1`, `SUG-2`, `PREP-6`, `AIO-3`).

**Findings**

- Bayesian Knowledge Tracing models binary concept mastery; Deep Knowledge Tracing requires large student interaction logs **[P: DKT paper, arXiv:1506.05908]**.
- **[M]** Computerised adaptive testing (IRT) and Bayesian experimental design (Chaloner & Verdinelli, 1995) assume calibrated item parameters. Here, questions are generated per repository on the fly with at most 10 turns and no training logs.

**Implications [PROPOSED]**

- Maintain a deterministic coverage matrix over `(project, area, level)` with explicit uncertainty (`D-009`), plus deterministic go-deeper / move-on rules (`05` §8).
- Declare all selection/stopping thresholds in `report.heuristics[]` (`TRU-6`).
- Anchor `SUG-3` questions in history diffs, bug/debugging context, trade-offs, and constraint adaptation.

**Sources**

| Source | Type | Why it matters |
|---|---|---|
| https://arxiv.org/abs/1506.05908 | P | Knowledge tracing background; BKT definition |
| IRT and CAT textbook; Chaloner and Verdinelli (1995) | M | Information-based item selection (verify directly) |

## 5. Area D — Answer evaluation

**Decision informed:** judging answers fairly and reproducibly (`JDG-1`, `JDG-2`, `TRU-3`, `TRU-7`).

**Findings**

- LLM judges suffer from position, verbosity, and self-enhancement biases **[P: Zheng et al., arXiv:2306.05685]**. GPT-4 agreement numbers do not transfer to 4B–9B local models; verbosity bias directly threatens `TRU-3`.
- Strict output format constraints can hurt reasoning accuracy, whereas classification-style tasks can benefit from constrained decoding; generating a short rationale before the final label reduces degradation **[P: Tam et al., EMNLP 2024, arXiv:2408.02442]**.

**Implications [PROPOSED]**

- Use code-derived expected-fact checklists (`D-010`) rather than holistic scoring, and aggregate with deterministic Python code.
- Evaluate single-pass rationale-first vs two-step structured output in `E-04` and fairness in `E-10`.

## 6. Area E — Security and trust

**Decision informed:** defence in depth against repository and answer prompt injection (`TRU-1`, `TRU-2`, `TRU-7`).

**Findings**

- Prompt-injection design patterns **[P: Beurer-Kellner et al., arXiv:2506.08837]** and CaMeL **[S: Simon Willison summary; verify paper directly]** argue that once an LLM consumes untrusted text, system-level isolation—not prompt hardening alone—must prevent untrusted input from controlling consequential outputs.
- **[M]** Further primary reading to complete: Greshake et al. (2023) on indirect prompt injection, OWASP LLM01, Microsoft spotlighting, StruQ, and SecAlign.

**Implications [PROPOSED]**

- Models only see untrusted text inside narrow extraction/labelling calls returning bounded enums/identifiers; deterministic code decides verdicts, levels, notes, questions, and ranking (`08`).

## 7. Area F — Local models and inference (pointer)

Full hardware/runtime analysis is in [`04_LOCAL_MODEL_AND_HARDWARE.md`](04_LOCAL_MODEL_AND_HARDWARE.md). Key findings affecting architecture:
- Run-to-run nondeterminism arises largely from batch-size-dependent GPU kernels **[P: Thinking Machines blog; arXiv:2601.17768]** — single-sequence execution removes batch variance but requires empirical verification (`E-03`, `harness repro`).
- `llama.cpp` GBNF / JSON Schema decoding supports a subset of JSON Schema **[P: llama.cpp grammars README]** — keep internal model schemas flat and simple.

## 8. Area G — Candidate ranking

**Decision informed:** deterministic, evidence-based ordering (`RNK-1`–`RNK-5`).

**Research gap (still missing):** No primary ranking/multi-criteria aggregation literature has been reviewed yet beyond search leads (`lexicographic ordering`, `weighted-sum model`, `TOPSIS`, `interval dominance` **[M]**). Note that `rank()` runs in a fresh process/container with only `job_description.path` and `reports[]` (`PROTOCOL.md`). Read primary multi-criteria decision analysis sources before finalising `RESEARCH.md` and `D-014`.

## 9. Area H — Existing solutions (for `RESEARCH.md` completeness)

**Current status (needs primary verification):** Existing notes on HireVue, CodeSignal, HackerRank, Codility, and Karat come only from vendor marketing blogs **[W]** (`airecruiter.co`, `hackerearth.com`). No primary documentation has been read yet, and no primary practitioner interviews/sources on human project evaluation have been collected.

**Required action before `RESEARCH.md`:** Read primary documentation/whitepapers for 3–5 commercial AI interviewers and code-assessment platforms, and review engineering blog posts or interview practising engineers on how project interviews are conducted.

## 10. Experiments and starter-kit resolution

- **Resolved starter-kit dependency:** `OQ-1` (git history availability) is confirmed—all candidate repos arrive as full git clones on `main`.
- **Remaining unexecuted experiments:** `E-01`–`E-12` in [`04_LOCAL_MODEL_AND_HARDWARE.md`](04_LOCAL_MODEL_AND_HARDWARE.md) (hardware/runtime/determinism/quality/fairness/injection) and static-analysis timing on sample repos.

## 11. Questions you must answer yourself for `RESEARCH.md`

Mapped to `DOC-5` (`p.5–6`). Answer in your own words (~2,500 words total; justification paragraph required if `> 2,500`, hard cap `5,000`):

1. **How project evaluation and interviewing is done today:** What do experienced interviewers do when evaluating a candidate's project, and what can/cannot be checked in a 30-minute interview?
2. **Existing tools and AI interviewers:** Which tools did you inspect via primary docs, what does each do well, and where do they fail for project-grounded verification?
3. **Understanding code:** Why choose/reject whole-repo prompting, vector RAG, tree-sitter symbol graphs, call graphs, and heavyweight static analysis (CodeQL/SCIP)? What can and cannot git history prove?
4. **Choosing questions:** Why do IRT/DKT assumptions fail here, and what makes a question resistant to reading code or asking an AI?
5. **Judging answers:** What LLM-judge biases threaten fairness, and why choose expected-fact checklists over holistic scoring?
6. **Safety and trust:** Which prompt-injection defences did you study, and why are prompt delimiters alone insufficient?
7. *(Only if attempting Bonus)* Public services queried, Terms & Conditions limits, and verification signals (`BON-4`).
