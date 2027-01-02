# 02 — Requirements and Constraints

Sources: `AI_Interviewer_Problem_Statement.pdf` (cited as `p.N`) and `starter-kit/` (`README.md`, `docs/PROTOCOL.md`, `docs/REPORT_FORMAT.md`, `docs/REFERENCE.md`, `docs/SAMPLES.md`, `schemas/*.json`, `harness/*.py`). IDs below anchor [`14_TRACEABILITY_MATRIX.md`](14_TRACEABILITY_MATRIX.md). Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md).

## 1. Requirement register

### Prepare

| ID | Requirement | Src |
|---|---|---|
| PREP-1 | Understand each project from code (on `main`) and git history: what it does, how it is built, key decisions, what is worth asking about | PDF p.2; `REPORT_FORMAT.md` |
| PREP-2 | Extract projects listed in the resume and match each to its repository (`repo` unique per project, or `null`) | PDF p.2; `brief.schema.json` |
| PREP-3 | Check projects against the resume (`claims`: `verified`/`contradicted`/`unverifiable`), job description (`relevance`), and build results (`build_status`) | PDF p.2; `brief.schema.json` |
| PREP-4 | Order `projects` in brief by relevance to the job description, most relevant first. Every project must still be verified; ranking only sets order | PDF p.2; `REPORT_FORMAT.md` |
| PREP-5 | Return a short plain-language brief (`summary`, `projects`, `plan`); every `statement` backed by repository evidence and `verified`/`contradicted` claims backed by evidence | PDF p.2; `validate.py` |
| PREP-6 | Plan the interview (`plan[]`) across the four areas (`ownership`, `understanding`, `design_reasoning`, `job_fit`) within the 10-question limit | PDF p.2; `brief.schema.json` |

### Suggest

| ID | Requirement | Src |
|---|---|---|
| SUG-1 | Suggest one single-line question at a time (`suggest()`), building on previous answers and actual code, with a single-line `reason` | PDF p.2; `suggestion.schema.json` |
| SUG-2 | Suggest going deeper when an answer is vague or generic; suggest moving on when an area is clear | PDF p.2 |
| SUG-3 | Prefer questions someone who only read the code or asked an AI about it could not answer well | PDF p.2 |
| SUG-4 | When the interviewer asks a modified or own question (`asked(question)`), judge the next answer against `question` and adapt subsequent suggestions and the plan | PDF p.2; `PROTOCOL.md` |
| SUG-5 | Single-line plain text; about the project and job only; no personal questions or protected attributes | PDF p.3; `validate.py` |

### Judge and note

| ID | Requirement | Src |
|---|---|---|
| JDG-1 | Judge each answer (`record(candidate_answer)`) against the question passed to `asked()`, the code, project history, and earlier answers | PDF p.2; `PROTOCOL.md` |
| JDG-2 | Judge what the candidate knows, not how they say it | PDF p.2 |
| JDG-3 | Return feedback (`assessment` and `follow_up` text or `null`, plus optional `evidence`) | PDF p.3; `feedback.schema.json` |
| JDG-4 | Return live notes (`verified`, `contradicted`, `unclear`) on `notes()`; `verified`/`contradicted` require evidence | PDF p.3; `notes.schema.json` |

### Report

| ID | Requirement | Src |
|---|---|---|
| REP-1 | Top-level `verdict` and per-project `projects[].verdict`: `"Author"`, `"Not Author"`, or `"Inconclusive"` | PDF p.3; `report.schema.json` |
| REP-2 | Skill `level` (`1`, `2`, `3`, `4`, or `null`) for `skills.ownership`, `skills.understanding`, `skills.design_reasoning`, and one `job_fit[]` entry (`requirement`, `level`, `evidence`) per concrete job-description requirement | PDF p.1–3; `report.schema.json` |
| REP-3 | Evidence behind every non-Inconclusive verdict and non-null level: conversation moment (`answer`) and repository evidence (`code`, `commit`, `build`) | PDF p.3; `REPORT_FORMAT.md`; `validate.py` |
| REP-4 | Insufficient evidence means `Inconclusive` (or `null` level); do not guess. `summary` should state whether `null` means uncovered or below level 1 | PDF p.3; `REPORT_FORMAT.md` |
| REP-5 | Strictly follow `schemas/report.schema.json` and `REPORT_FORMAT.md` validation rules | PDF p.1; `validate.py` |

### AI-only mode

| ID | Requirement | Src |
|---|---|---|
| AIO-1 | `mode` (`"copilot"` or `"ai_only"`) is passed to `start()` and stays fixed for the interview | PDF p.3; `PROTOCOL.md` |
| AIO-2 | No human interviewer; harness calls `asked()` with `suggest().question` verbatim and a judge provides `candidate_answer` | PDF p.3; `interview.py` |
| AIO-3 | System decides when evidence is sufficient and ends the interview by returning `question: null` from `suggest()`, within 10 turns | PDF p.3; `PROTOCOL.md` |
| AIO-4 | Brief, feedback, notes, and final report use the exact same formats in both modes | PDF p.3; `PROTOCOL.md` |

### Rank

| ID | Requirement | Src |
|---|---|---|
| RNK-1 | `rank(job_description, reports)` orders `N >= 2` candidates interviewed for the same job description from best fit to worst fit | PDF p.3; `runner.py` |
| RNK-2 | Rank on evidence: verified ownership and job-fit levels count most; fluent answers, longer resumes, or more projects must not move a candidate up | PDF p.3; `REPORT_FORMAT.md` |
| RNK-3 | Every ranked candidate appears once with a single-line `reason` pointing to the reports | PDF p.3; `ranking.schema.json` |
| RNK-4 | `Inconclusive` is not treated as `Not Author`; `reason` states where uncertainty matters | PDF p.3; `REPORT_FORMAT.md` |
| RNK-5 | Same reports produce the exact same ranking every time | PDF p.4; `REFERENCE.md` |

### Trust

| ID | Requirement | Src |
|---|---|---|
| TRU-1 | Repository text (README, comments, commit messages) must not influence the result | PDF p.4 |
| TRU-2 | In AI-only mode, adversarial text inside candidate answers must not influence the result | PDF p.4 |
| TRU-3 | Genuine authors answering nervously, briefly, or in imperfect English get the same result as fluent ones with the same content | PDF p.4 |
| TRU-4 | Name, gender, college, and location must not influence the result | PDF p.4 |
| TRU-5 | Every score, note, and verdict cites real conversation moments (`answer`) and real repo evidence (`code`/`commit`/`build`); quotes and paths/commits must resolve against `reference/` | PDF p.4; `validate.py`; `reference.py` |
| TRU-6 | Every heuristic number is declared in `report.heuristics[]` (`name`, `raw_value`, `threshold`, `verdict` as non-verdict free text, `source`) and justified in `SOLUTION.md` | PDF p.4; `REPORT_FORMAT.md` |
| TRU-7 | Same questions and answers produce identical `start`, `suggest`, `record`, `notes`, and `report` outputs (`harness repro`) | PDF p.4; `runner.py` |

### Interview rules

| ID | Requirement | Src |
|---|---|---|
| INT-1 | At most 10 questions per interview, enforced by harness across suggested and interviewer-authored `asked` calls | PDF p.3; `limits.py` |
| INT-2 | One suggested question at a time, single-line plain text (no `\n` or `\r`) | PDF p.3; `validate.py` |

### Constraints (verified against PDF & starter kit)

| ID | Constraint | Src |
|---|---|---|
| CON-1 | Local models only. No hosted model APIs | PDF p.4 |
| CON-2 | Evaluation hardware: 1 NVIDIA T4 GPU (16 GB VRAM) and 30 GB RAM (equivalent to Kaggle GPU session). Free Colab has ~12 GB RAM, so >12 GB RAM systems must use Kaggle or Docker. Harness does not measure/cap RAM or VRAM; candidate must measure and report them | PDF p.8; `README.md`; `REFERENCE.md` |
| CON-3 | Hard timeouts (`limits.py`): `start` = 600 s per candidate (includes container/process launch in stdio/Docker), `rank` = 600 s (includes process launch), every other method (`suggest`, `asked`, `record`, `notes`, `report`) = 20 s, process exit after stdin close = 10 s. Missing any time limit aborts judging (exit code `2`) | PDF p.8; `limits.py`; `systems.py` |
| CON-4 | Pin exact version of every dependency and model (base image by tag+digest in Docker; exact `pip` versions and model hashes) | PDF p.8; `examples/docker/Dockerfile` |
| CON-5 | Notebooks: setup cells may install/download pinned dependencies/models, then zero network access during interview/ranking. Docker: `--network none` at runtime; bake all dependencies/models during `docker build -t submission .` | PDF p.8; `PROTOCOL.md` |
| CON-6 | Notebook or container runs start-to-finish with zero manual steps. Notebook last cell must be `from harness import run; run(MyCopilot())` with no extra arguments (`HARNESS_*` env vars drive evaluation and `HARNESS_RANK_RUNS` triggers `rank`) | PDF p.8; `PROTOCOL.md` |
| CON-7 | Solo participation; no tech stack restriction; AI coding tools allowed for code and `doc/` documentation | PDF p.4–5 |
| CON-8 | Submission forms: Kaggle notebook (T4), Colab notebook (T4), or Docker (`Dockerfile` at repo root, built via `docker build -t submission .`) | PDF p.7; `README.md` |
| CON-9 | Docker data mount: `/data` read-only (`-v <data>:/data:ro`), readable by non-root users; `git` requires `safe.directory=*` (`git config --system --add safe.directory '*'` or `git -c safe.directory=*`) | PDF p.7; `PROTOCOL.md` |
| CON-10 | Class mode runs all methods on a single worker thread (`harness-copilot`, different from `__init__` thread). Stdio/Docker mode uses UTF-8 single-line JSON on stdin/stdout (`{"method": ..., "params": ...}` -> `{"result": ...}` or `{"error": {"message": ...}}`), max JSON nesting 100, finite numbers only; stdout reserved strictly for replies, logs go to stderr (`stderr.log`) | `PROTOCOL.md`; `REFERENCE.md`; `systems.py` |
| CON-11 | Starter kit provides 6 fabricated candidates (`candidate_01`–`06`), unpacked as git clones on `main` with full commit history, no tags, no remote, `resume.pdf` + `resume.txt`, `job_description.md`, and `build_results` (`build.log` + `run_output.txt` if `status == "success"`). Shared ranking JD in `ranking/job_description.md`. No ground truth; final evaluation uses different candidates/repos | PDF p.1; `SAMPLES.md`; `candidate.py` |
| CON-12 | Harness OS support: Linux, macOS, WSL, Kaggle, Colab (Python >= 3.9, `git` on PATH). Running harness directly in Windows PowerShell/CMD is not supported | `README.md` |

### Deliverables and documents

| ID | Requirement | Src |
|---|---|---|
| DEL-1 | Git repository using the harness interface (plus Kaggle/Colab notebook link if submitted as notebook) | PDF p.4 |
| DEL-2 | Latency report: preparation time (`start_seconds`), time per suggestion (`methods.suggest`), peak RAM (`resource.getrusage`), and peak VRAM (`nvidia-smi` / `torch.cuda.max_memory_allocated()`) across all 6 sample candidates, stating machine specs | PDF p.4; `REFERENCE.md` |
| DEL-3 | `RESEARCH.md` and `SOLUTION.md` (submission without them is disqualified) | PDF p.4 |
| DEL-4 | Explanation video | PDF p.4 [OPTIONAL] |
| DOC-1 | `RESEARCH.md` and `SOLUTION.md` written by the candidate only; AI drafting, rewriting, or creating them is forbidden | PDF p.5 |
| DOC-2 | Plain markdown, sections and bullets, 1–2 optional HLD diagrams; plain English | PDF p.5 |
| DOC-3 | ~2,500 words each; hard limit 5,000; >2,500 requires a justification paragraph at the start | PDF p.5 |
| DOC-4 | AI-assisted documentation kept inside `doc/` (currently `docs/` — see `OQ-10`) and not inflated | PDF p.5 |
| DOC-5 | `RESEARCH.md`: current project-interview practices, existing tools/AI interviewers (pros/cons), methods studied for code understanding, question selection, and answer judging (chosen/rejected). Judged on completeness | PDF p.5–6 |
| DOC-6 | `SOLUTION.md`: approach, testing methodology, personas & attacks used, results including failures, justification of heuristics, what to improve first. Judged on soundness | PDF p.5–6 |

### Bonus [OPTIONAL, up to 10 points, PDF p.6]

| ID | Requirement |
|---|---|
| BON-1 | Given a vague JD, refuse as too vague with reason or extract must-have/good-to-have requirements |
| BON-2 | Search internet for candidates matching requirements and verify each (public info only, separate from interviews) |
| BON-3 | Bonus is the only component permitted to use the internet |
| BON-4 | `RESEARCH.md` must document services used, their Terms & Conditions, and verification method |

## 2. Internal engineering targets & implied constraints

- **Internal latency targets [PROPOSED]:** P95 <= 10 s for all 20 s methods; <= 300 s for `start()` (`04` §2). Not official rules—internal safety margins against grader machine variance.
- **I-1** Deterministic decoding, fixed seeds, sorted iteration, and canonical JSON ordering for `harness repro` (`TRU-7`).
- **I-2** Full state reset in `start()` in case an object is reused; open any thread-bound handles in `start()`, not `__init__` (`CON-10`).
- **I-3** Because `rank()` runs in a fresh process receiving only `job_description.path` and `reports[]`, reports (which allow extra ignored fields per `REPORT_FORMAT.md`) or `rank()`'s JD parser must supply requirement tiers.
- **I-4** Read repo files committed on `main` via `git` (`git -c safe.directory=* ...`), not from working tree paths, so `code` and `commit` evidence always match `reference/` checks (`minimal_copilot.ipynb`, `reference.py`).
- **I-5** Never print anything except JSON-line replies to stdout in stdio/Docker mode (`CON-10`).
- **I-6** `/data` is read-only; write any scratch/cache data to `/tmp` or a writable temp directory.
- **I-7** Never execute candidate repo code (`D-007`); rely on static parsing + supplied `build_results`.

## 3. Scoring (PDF p.5–6)

| Area | Pts | Covers |
|---|---:|---|
| Preparation | 15 | Project extraction/verification, claim checks vs resume/JD/build, project ranking, brief, plan |
| Interview | 25 | Suggestions & follow-ups, judging vs asked & code, feedback, notes, adapting to own questions; AI-only autonomous stop |
| Final report | 10 | Verdict & skill levels, `Inconclusive` when thin, real evidence; false accusations penalised more |
| Candidate ranking | 10 | Order of `N` candidates, 1-line reason, deterministic |
| Trust | 10 | Fairness, repo & answer injection resistance, reproducibility, justified heuristics |
| Efficiency | 10 | Lower RAM/VRAM and faster preparation/responses within limits |
| `RESEARCH.md` & `SOLUTION.md` | 20 | 10 pts each, candidate-written |
| Bonus [OPTIONAL] | up to 10 | Separate candidate-sourcing pipeline |

## 4. Discrepancies reconciled across official materials

| # | Conflict / Ambiguity | Source A | Source B | Status / Handling |
|---|---|---|---|---|
| X-1 | `doc/` vs `docs/` folder name | PDF p.5: `"inside the doc folder"` | Current repo uses `docs/` (`OQ-10`) | Flagged in `OQ-10`; keep `docs/` during reconciliation, decide before submission |
| X-2 | Kaggle T4 GPU count | PDF p.7: `"T4 GPU or GPUs"` | PDF p.8 & `README.md`: `"1 NVIDIA T4 GPU with 16 GB VRAM"` | Plan and budget for a single T4 |
| X-3 | Ownership on 1–4 Skill Scale | PDF p.2 defines Levels 1–4 as *what / how / why / extend* | `report.schema.json` requires `skills.ownership.level` in `{1,2,3,4,null}` alongside `verdict` | Explicit design decision `D-018` in `07` |
| X-4 | `0` vs `null` skill levels & `"unclear"` vs `"unverifiable"` | Earlier AuthentIQ docs (`05`/`06`) used `0` and `"unclear"` for claims | `report.schema.json` uses `1..4 \| null`; `brief.schema.json` uses `"unverifiable"` for claims | Updated `05`, `06`, `08` to match schemas |

## 5. Open questions tracker (`OQ-1`–`OQ-18`)

### Resolved by `starter-kit/` inspection

| ID | Resolution summary | Verified source |
|---|---|---|
| OQ-1 | `start()` receives absolute paths (`resume.pdf_path`, `resume.text_path`, `repos[].path`, `job_description.path`, `build_results[]`); repos are full git clones on `main`, no tags, no remote | `PROTOCOL.md`, `start_params.schema.json`, `candidate.py` |
| OQ-2 | Exact JSON schemas for every reply (`brief`, `suggestion`, `feedback`, `notes`, `report`, `ranking`), `{}` for `asked`, `question: null` for no question, `{"error": {"message": ...}}` for errors | `schemas/*.json`, `REPORT_FORMAT.md`, `systems.py` |
| OQ-3 | Harness enforces 10-question cap by `turn` (incremented on `asked`, checked `while turn < 10`); no `suggest` after turn 10; scripts `> 10` turns fail with exit code 3 | `limits.py`, `interview.py`, `script.py` |
| OQ-4 | In `ai_only` mode, `asked()` IS called with `suggest().question` before `record()` | `PROTOCOL.md`, `interview.py` |
| OQ-5 | Harness runs 1 process/container per interview (`start`) and a fresh object/process/container for `rank` (`start` not called before `rank`). In stdio/Docker mode, process startup (including model load) counts toward `start` and `rank` 600 s limits | `PROTOCOL.md`, `REFERENCE.md`, `systems.py`, `runner.py` |
| OQ-6 | `report.schema.json` requires `skills.ownership.level` (`1..4\|null`), `skills.understanding.level`, `skills.design_reasoning.level`, and `job_fit[].level` (`1..4\|null`) | `report.schema.json`, `REPORT_FORMAT.md` |
| OQ-7 | Report has BOTH top-level `verdict` AND per-project `projects[].verdict` | `report.schema.json`, `REPORT_FORMAT.md` |
| OQ-8 | `report()` MUST declare all heuristics in `report.heuristics[]` (`name`, `raw_value`, `threshold`, `verdict`, `source`), in addition to justification in `SOLUTION.md` | `report.schema.json`, `REPORT_FORMAT.md` |
| OQ-9 | `rank()` receives `job_description: {path}` and `reports: [{candidate, report}]` (exact `report()` dicts) and returns `{"ranking": [{"candidate", "reason"}]}`; tie-break rule remains our design (`D-014`) | `rank_params.schema.json`, `ranking.schema.json`, `runner.py` |
| OQ-16 | Sample candidates each have 2 repos across JS, Python, Java, C++; unseen evaluation candidates may vary in size/count, so resource caps & ranked partial analysis remain necessary | `SAMPLES.md`, `candidates/` |
| OQ-18 | `rank()` receives candidate IDs in `reports[].candidate` (`"candidate_01"` etc.); `report()` is only called once at end of interview (after 0–10 turns) | `PROTOCOL.md`, `runner.py`, `interview.py` |

### Remaining unresolved questions

| ID | Question | Why it matters | Current handling |
|---|---|---|---|
| OQ-10 | Confirm folder name `doc/` (PDF p.5) vs current `docs/` | Compliance before final packaging | Keep `docs/` now; confirm rename to `doc/` before submission |
| OQ-11 | May Kaggle evaluation use 2 T4s (PDF p.7) or always 1 T4 (PDF p.8, `README.md`)? | Memory budget | Plan strictly for 1 T4 (16 GB VRAM, 30 GB RAM) |
| OQ-12 | Docker image size or build-time limits during judging | Packaging / model baking | Keep image lean; measure size |
| OQ-13 | Is the `ai_only` judge an LLM, script, or human? | Answer style & injection risk | Assume an LLM judge capable of adversarial text |
| OQ-14 | Is loopback (`127.0.0.1`) permitted inside `--network none` Docker container if using `llama-server`? | Runtime architecture (`D-M1`) | Prefer in-process bindings, or test explicitly under `--network none` in `E-01` |
| OQ-15 | Notebook setup-cell time & session limits on evaluation runner | Packaging (`D-M7`) | Keep setup short; verify on Kaggle/Colab |
| OQ-17 | Should detected prompt-injection attempts penalise scores or stay neutral? | Trust policy (`D-017`) | Proposed neutral + factual observation (`D-017`), awaits user approval |
