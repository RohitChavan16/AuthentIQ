# 01 — Problem Analysis

Sources: `AI_Interviewer_Problem_Statement.pdf` (cited as `p.N`) and `starter-kit/` (`README.md`, `docs/PROTOCOL.md`, `docs/REPORT_FORMAT.md`, `docs/SAMPLES.md`, `harness/*.py`). Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Requirement IDs are in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md).

## 1. The problem

**[OFFICIAL p.1]** Projects listed on a candidate's resume give very little signal on their own, and current AI interviewers judge candidates without understanding their projects. An interviewer cannot thoroughly inspect every candidate's repositories, look for malpractice, and prepare code-grounded questions in advance.

AuthentIQ must:

- Screen and validate the projects listed on the resume against the repositories, git history, build results, and job description.
- Interview from that understanding: suggest project-grounded questions, report how each answer was, and propose follow-up questions.
- Back every judgment with real code and conversation evidence.
- Operate identically in two modes switched at `start()`: alongside a human interviewer (`copilot`) and autonomously (`ai_only`).
- Rank `N` candidates interviewed for the same job description from their final reports.

**[OFFICIAL p.1; VERIFIED-KIT]** The organiser provides a text harness (`starter-kit/harness/`), JSON schemas (`starter-kit/schemas/`), 6 fabricated sample candidates (`candidates/candidate_01`–`06`), and one shared ranking job description (`ranking/job_description.md`). No video or audio processing is required.

## 2. Mandatory requirements vs AuthentIQ enhancements

| Category | Official / Starter-Kit Requirement | AuthentIQ Proposed Enhancement |
|---|---|---|
| Preparation | Extract resume projects, match repos, verify against resume/JD/build status, rank projects by relevance (still verify all), output evidence-backed brief and 4-area plan within 10 questions (`p.2`, `brief.schema.json`) | Tree-sitter symbol & import graph (`repo_intel`), deterministic claim-evidence ledger (`claims`), identity scrubbing before model calls (`ingest`) |
| Interview | One single-line question + reason at a time (`suggest`); judge against `asked` question (`record`); live notes (`notes`); handle interviewer's own questions; AI-only stops via `question: null` (`p.2–3`, `PROTOCOL.md`) | Precomputed anchored question pool + expected-fact checklists (`D-009`, `D-010`), optional bounded Counterfactual Challenge (`10_DIFFERENTIATING_FEATURE.md`) |
| Reporting | Verdict (`Author`/`Not Author`/`Inconclusive`), per-project verdicts, `skills` (`ownership`, `understanding`, `design_reasoning`) levels `1..4|null`, per-requirement `job_fit` levels, declared `heuristics`, valid evidence (`p.3–4`, `report.schema.json`) | Deterministic rule-based aggregation from an append-only ledger (`D-002`, `D-004`), strict false-accusation safeguards (`D-005`) |
| Ranking | Order `N >= 2` candidates for the same JD in a fresh process/object, one-line reason pointing to reports, `Inconclusive != Not Author` + uncertainty notes, reproducible (`p.3–4`, `PROTOCOL.md`) | Model-free pure ranking function (`D-013`) with ordered tiers and canonical content-hash tie-break (`D-014`) |
| Trust | Resist repo & answer injection, content-only fairness, ignore protected attributes, real citations, declared heuristics, bit-identical reproducibility (`p.4`, `harness/validate.py`) | Defence-in-depth quarantine (`L0`–`L7`), paired-fairness and attack suites (`08`, `09`) |

## 3. The seven harness methods (verified)

Verified against `starter-kit/docs/PROTOCOL.md`, `starter-kit/harness/interview.py`, `starter-kit/harness/runner.py`, and `starter-kit/harness/limits.py`:

| Method | When called | Inputs | Output | Hard limit | Scored area (pts) |
|---|---|---|---|---|---|
| `start` | Once first per interview | `resume` (`pdf_path`, `text_path`), `repos` (`name`, `url`, `path`), `job_description` (`path`), `build_results` (1 per repo), `mode` (`copilot` \| `ai_only`) | Interviewer brief (`summary`, `projects`, `plan`) | 600 s (includes process startup in stdio/Docker) | Preparation (15) |
| `suggest` | Before each question (`< 10` asked) | none | `question` (`text \| null`, 1 line), `reason` (1 line), optional `area`, `project`, `evidence`. `question: null` ends `ai_only` | 20 s | Interview (25) |
| `asked` | After `suggest`, once a question is chosen | `question` (1-line string actually asked) | `{}` (or `None` in class mode) | 20 s | Interview |
| `record` | Immediately after `asked` | `candidate_answer` (string, may be `""`) | `assessment`, `follow_up` (`text \| null`), optional `evidence` | 20 s | Interview |
| `notes` | Any time after `start` and before `report`, except between `asked` and `record` | none | `verified`, `contradicted`, `unclear` note lists | 20 s | Interview |
| `report` | Once at end (even after 0 turns); nothing called after | none | `verdict`, `evidence`, `summary`, `projects`, `skills`, `job_fit`, `heuristics` | 20 s | Final report (10) |
| `rank` | Standalone in a **new object / process / container** (`start` not called) | `job_description` (`path`), `reports` (`[{candidate, report}]`, `N >= 2`) | `ranking` (`[{candidate, reason}]`, 1-line reason) | 600 s (includes process startup in stdio/Docker) | Candidate ranking (10) |

**[VERIFIED-KIT]** Verified call-order invariants (`PROTOCOL.md`):
- Every `asked` comes after a `suggest` for that turn and is followed immediately by `record` before any other call (including `notes`).
- `suggest` is not always followed by `asked`: in `copilot` mode the interviewer may end the interview (`/end`), producing `suggest` -> `report`.
- After turn 10, `suggest` is never called again; `report` runs directly.

## 4. Concepts that must not blur

### 4.1 Ownership is not understanding

**[OFFICIAL p.1]** Ownership asks whether the candidate built the project **or their claimed part of it**. Understanding asks how well they grasp how it works. Reading code or asking an AI produces understanding cheaply without proving authorship.

**[PROPOSED]** Understanding evidence must never raise an authorship verdict (`Author`) by itself (`D-006`). Note that `report.schema.json` requires a `1..4 | null` level on `skills.ownership` in addition to `verdict` and `projects[].verdict` — how AuthentIQ assigns `skills.ownership.level` distinctly from `understanding` is tracked in `D-018` (`07_DECISION_RECORDS.md`).

### 4.2 Three different questions

| Term | Meaning | Why it matters |
|---|---|---|
| Suggested | What `suggest()` returned | Planning and the one-line `reason` attach to it |
| Asked | What `asked(question)` received | **The answer in `record()` MUST be judged against this** (`p.2, p.7`, `PROTOCOL.md`) |
| Counted | Turns (`asked` calls) counted toward the 10-question limit | Harness enforces `turn < 10` across both suggested and interviewer-authored questions (`interview.py`) |

### 4.3 Verdict asymmetry

**[OFFICIAL p.6]** *"False accusations of genuine authors cost more than missed cheaters."* `Inconclusive` is required when evidence is insufficient (`p.3`, `REPORT_FORMAT.md`).

**[PROPOSED]** `Not Author` requires converging contradictions from multiple source types including at least one `answer` contradiction, sufficient ownership-targeted questions, and no mitigating flags (`D-005`). Under doubt, default to `Inconclusive`.

### 4.4 Knowledge, not delivery

**[OFFICIAL p.2, p.4]** Judge what the candidate knows, not how fluently they express it. Nervous, brief, or imperfect English answers with the same factual content must receive the same result. Name, gender, college, and location must not influence evaluation.

### 4.5 Copilot versus AI-only

| Aspect | `copilot` | `ai_only` |
|---|---|---|
| Who asks | Human interviewer (accepts, edits, replaces, `/notes`, `/end`) | Harness asks `suggest().question` verbatim |
| `asked(question)` | Suggestion, modified question, or interviewer's own question | Always called with the exact suggested question (`interview.py`) |
| Who answers | Candidate (typed/transcribed by interviewer) | Judge plays the candidate and types answers |
| End condition | Interviewer ends (`/end`), script ends, or turn 10 reached | `suggest()` returns `question: null`, script ends, or turn 10 reached |
| Injection surface | Repo text, resume, JD, build logs; answers treated as untrusted too | Repo text, resume, JD, build logs, and explicitly candidate answers (`p.4`) |
| Output formats | Identical brief, feedback, notes, and final report schemas (`p.3`, `PROTOCOL.md`) | |

## 5. Where the difficulty really is

1. **No ground truth on samples (`p.1`, `SAMPLES.md`).** The 6 sample candidates (12 repos across JS, Python, Java, C++, including 1 intentional build failure in `candidate_06/emberkv`) provide format and smoke testing only. Final evaluation uses unseen candidates and repos. We must build independently labelled synthetic test cases and avoid overfitting to the 6 samples.
2. **Git history is corroborating, never conclusive proof of authorship.** Git author/committer/dates can be forged, and sample repos are fabricated (`git clone` of bundles with `main` branch only, no tags, no remote). History can contradict (e.g., claims vs commit timeline) or support process probing, never prove authorship alone.
3. **Commit-anchored & non-trivial evidence rules (`validate.py`, `reference.py`).** `code` evidence is checked against files committed on `main` (not untracked working-tree files), `commit` must be an ancestor of `main`, `answer` quotes must be exact case-sensitive whitespace-normalized substrings of already-recorded turns, and `brief` cannot cite `answer`. Every validation failure yields exit code `1`.
4. **Questions must beat "read the code or ask an AI" (`p.2`).** Questions should probe design trade-offs, development bugs/evolution, commit changes, and constraint adaptation rather than superficial file summaries.
5. **Reproducibility (`p.4`, `repro` command).** `python3 -m harness repro` runs the same script twice and requires identical replies across `start`, `suggest`, `record`, `notes`, and `report`. GPU determinism and deterministic aggregation must be tested on the target T4 environment.
6. **Latency, startup, and memory budgets (`p.6, p.8`, `REFERENCE.md`).** In stdin/stdout and Docker modes, `start` (600 s) and `rank` (600 s) timers start at **process launch**, so model loading counts toward `start` and `rank`. Every other method has a hard 20 s limit. Missing any limit aborts judging (exit code `2`). Lower RAM/VRAM and faster runtime score higher on Efficiency (10 pts).
7. **Adversarial text across all candidate-controlled inputs.** READMEs, comments, commit messages, resumes, build logs, and candidate answers (`ai_only`) are all untrusted.
8. **10-question information bottleneck.** At most 10 turns must cover `ownership`, `understanding`, `design_reasoning`, per-requirement `job_fit`, and multiple projects.

## 6. Priorities implied by the scoring

Scoring weights (`p.5–6`, `02` §5): Preparation (15) + Interview (25) = 40/80 system points; Final report (10) + Ranking (10) + Trust (10) + Efficiency (10) = 40/80 system points; `RESEARCH.md` (10) + `SOLUTION.md` (10) = 20 document points; Bonus (up to 10 extra).

- **Preparation & Interview** carry half the system score and feed the evidence ledger used by Reporting and Ranking.
- **Pure deterministic `rank()`** (`D-013`) eliminates LLM load time inside `rank()`'s 600 s launch-to-reply budget and guarantees `RNK-5` reproducibility.
- **Efficiency (10 pts)** favours a compact, fast local model and deterministic precomputation in `start()`.

## 7. Non-goals

Audio/video processing (`p.1`), hosted model APIs (`p.4`), network access during interviews/ranking (`p.8`, enforced via `--network none` in Docker), executing candidate repo code (`D-007`), and unscheduled bonus candidate discovery (`BON-1`–`BON-4`, optional).
