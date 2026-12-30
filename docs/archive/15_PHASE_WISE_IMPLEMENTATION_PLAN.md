# 15 — Phase-Wise Implementation Plan: AuthentIQ

**Status:** Planning-only deliverable (`2026-12-07`). No implementation code exists yet (`e:\AIML_Projects\AuthentIQ` contains only `docs/` and read-only `starter-kit/`). **Do not start coding until this plan is reviewed and approved.**

---

## 0. Current Repository Audit & Source-of-Truth Baseline

### 0.1 Verified repository state (inspected 2026-12-07)
- **Existing folders:** `docs/` (`00`–`14` + `DOCUMENTATION_CHANGELOG.md`) and `starter-kit/` (100 unmodified organiser files).
- **Existing AuthentIQ code/tests:** **None.** No `src/`, `tests/`, `Dockerfile`, `pyproject.toml`, `.git/`, `RESEARCH.md`, or `SOLUTION.md` exist yet.
- **Host toolchain inspected:** Windows host with Python `3.13.7`, `git 2.47.1`, and `wsl.exe` installed. Per `starter-kit/README.md`, running `starter-kit/harness/` natively in Windows PowerShell/CMD is **not supported**; harness execution must run inside **WSL2, Linux, Docker, Kaggle, or Colab**.

### 0.2 Source-of-Truth Hierarchy & Classification
1. **Official Requirement `[OFFICIAL]`** (`AI_Interviewer_Problem_Statement.pdf`, `p.1`–`p.8`).
2. **Verified Starter-Kit Behaviour `[VERIFIED-KIT]`** (`starter-kit/docs/`, `schemas/*.json`, `harness/*.py`, `examples/`, `candidates/`, `ranking/job_description.md`).
3. **Approved AuthentIQ Decision `[APPROVED]`** (`D-001`, `D-014`, `D-017`, `D-018`, `D-019`, Differentiator deferral, `docs/` kept until final packaging check).
4. **Proposed Implementation Choice `[PROPOSED]`** (`D-002`–`D-013`, `D-015`–`D-016`, module layouts in `05`–`06` — baseline for implementation unless modified via `07` §2).
5. **Unresolved Decision `[OPEN]`** (`D-M1`–`D-M7` empirical T4 choices, `OQ-10`–`OQ-15`, remaining calendar days).

### 0.3 Verified Starter-Kit Contracts (Immutable)
- **Seven methods (`PROTOCOL.md`):** `start(resume, repos, job_description, build_results, mode)`, `suggest()`, `asked(question)`, `record(candidate_answer)`, `notes()`, `report()`, `rank(job_description, reports)`.
- **Limits (`limits.py`):** `START_LIMIT_SECONDS = 600`, `RANK_LIMIT_SECONDS = 600` (both launch-inclusive in stdio/Docker), `CALL_LIMIT_SECONDS = 20`, `EXIT_LIMIT_SECONDS = 10` on stdin EOF, `MAX_QUESTIONS = 10`, `MAX_NESTING = 100`.
- **Lifecycle (`interview.py`, `systems.py`):** `ClassSystem` runs all calls on one daemon thread (`harness-copilot`) separate from `__init__`. `ProcessSystem` (stdio/Docker) exchanges one UTF-8 JSON line per call, treats any non-reply stdout line as fatal protocol failure (`exit_code = 2`), mounts `/data:ro` (`git -c safe.directory=*`), and runs `rank()` in a fresh object/process/container without `start()`.
- **Evidence & Schemas (`validate.py`, `reference.py`, `schemas/*.json`):** `code` & `commit` checked against branch `main`; `resume`, `job_description`, `build`, `answer` checked by `normalize()` exact case-sensitive substring; `brief.claims[].status` uses `"verified"|"contradicted"|"unverifiable"`; `notes` uses `"verified"|"contradicted"|"unclear"`; `report.skills.*.level` & `job_fit[].level` require `1|2|3|4|null` (`0` invalid); `report.heuristics[]` mandatory with non-verdict free-text `verdict`.

---

## 1. Phase Overview & Architecture Roadmap

To minimise integration risk and deliver a harness-validated end-to-end system early, work is structured into **9 cohesive phases (Phases 0–8)** mapped to **8 milestones (`M0`–`M7`)**:

| Phase | Title | Milestone | Effort Est. | Priority |
|---|---|---|---|---|
| **Phase 0** | Environment, Toolchain, Repo Scaffold & T4 Model/Runtime Gating | **M0** | 1.5–2 days | Must-Have |
| **Phase 1** | Core Contracts, `llm_gateway`, `state_evidence` & `harness_adapter` Skeleton | **M1** | 1.5–2 days | Must-Have |
| **Phase 2** | Input Ingestion (`ingest`) & Repository Intelligence (`repo_intel`) | **M2** (Part 1) | 1.5 days | Must-Have |
| **Phase 3** | Claim Verification (`claims`), JD Analysis (`job`) & Brief Rendering | **M2** (Complete) | 1.5–2 days | Must-Have |
| **Phase 4** | Interview Planning (`planner`) & Answer Evaluation (`evaluator`) | **M3** | 2 days | Must-Have |
| **Phase 5** | Judgment (`judgment`), Live Notes, Final Report & Standalone `rank()` | **M4** | 2 days | Must-Have |
| **Phase 6** | Synthetic Suites, Security, Fairness, Reproducibility & Heuristic Calibration | **M5** | 3–4 days | Must-Have *(Differentiator Optional/Deferred)* |
| **Phase 7** | Performance Profiling, T4 Optimisation & Held-Out Verification | **M6** | 1.5–2 days | Must-Have |
| **Phase 8** | Offline Packaging, Final Measurements, `docs/` Check & Submission Readiness | **M7** | 2–3 days *(+ Human writing)* | Must-Have |

*Total estimated engineering effort (excluding human-only reading & `RESEARCH.md`/`SOLUTION.md` writing): ~15–19 focused days (compressible to ~10–12 days using Section 5 cut order). Calendar schedule pending confirmation of remaining days.*

---

## 2. Detailed Phase Specifications

---

### Phase 0 — Environment, Toolchain, Repo Scaffold & T4 Model/Runtime Gating (`M0`)

#### A. Phase objective
- **Building:** Verified Linux/WSL2/Docker/Kaggle execution environment, repository scaffold (`src/ai_interviewer/`, `tests/`, `docs/engineering_log.md`), pinned Python dependency lockfile, and empirical T4 hardware/runtime gate (`E-01`–`E-04`) selecting `D-M1`–`D-M7`.
- **Why necessary:** `starter-kit/harness/` fails on Windows CMD/PowerShell (`CON-12`), and model size/runtime/quantisation directly govern the 600 s launch-inclusive `start()` clock, 20 s turn budget, and 16 GB VRAM / 30 GB RAM ceiling (`CON-2`, `CON-3`).
- **Requirements:** `CON-1`–`CON-8`, `CON-12`, `TRU-7`.
- **Modules:** Scaffold for all 11 modules; experimental probe harness for `llm_gateway`.

#### B. Prerequisites and dependencies
- **Prerequisites:** Documentation reconciliation complete (verified); WSL2/Linux + Docker + T4 GPU access (Kaggle or Colab).
- **Parallelism:** `T-0.1` (baseline `MinimalCopilot` verification in WSL) and `T-0.2` (repo scaffold) can run without waiting for T4 GPU; `T-0.3`–`T-0.5` (`E-01`–`E-04`) require T4 access.
- **Must not start yet:** Domain logic (`ingest`, `repo_intel`, `claims`, etc.) before `D-M1`–`D-M7` runtime & schema strategy are selected.

#### C. Detailed implementation tasks

- **`T-0.1` Verify `starter-kit` baseline in WSL2/Linux & Docker**
  - *Implement:* Run existing organiser commands unmodified against `MinimalCopilot` and `candidate_01`–`06` in WSL2 (and Docker if Docker Desktop/WSL backend is enabled) to establish toolchain parity.
  - *Files/Modules:* `starter-kit/` (read-only).
  - *Inputs/Outputs:* `demo_script.json`, `candidates/candidate_01`..`06`, `ranking/job_description.md` -> verified `runs/` outputs with `exit_code == 0`.
  - *Edge cases:* `candidate_06/emberkv` build failure handling; Docker `/data` permission & `safe.directory` check.
  - *Error handling:* If Docker is unavailable locally in WSL2, record fallback to `--class`/`--cmd` locally + Kaggle/Docker build in Phase 8.
  - *Doc refs:* `09` §2, `13` `WP-01`, `starter-kit/README.md`.

- **`T-0.2` Initialize repository scaffold, pinned environment & engineering log**
  - *Implement:* Initialize `git` repo (leaving `starter-kit/` untouched, ignoring `runs/`, caches, model weights), create `src/ai_interviewer/` package directories (`05` §2, `13` §4), `pyproject.toml` + pinned `requirements.txt`, `pytest` config, and copy `12_ENGINEERING_LOG_TEMPLATE.md` to `docs/engineering_log.md`.
  - *Files/Modules:* `pyproject.toml`, `requirements.txt`, `src/ai_interviewer/**/__init__.py`, `tests/`, `docs/engineering_log.md`, `.gitignore`.
  - *Inputs/Outputs:* Clean package importable via `PYTHONPATH=src` and single test runner command.
  - *Edge cases:* Align Python version target (`>=3.9`, specifically `3.11` matching `starter-kit/examples/docker/Dockerfile` vs local `3.13`).
  - *Doc refs:* `13` §§4–5, `CON-4`.

- **`T-0.3` Run `E-01`: Offline runtime build & stdout hygiene on T4 (`sm_75`)**
  - *Implement:* Build/install pinned `llama-cpp-python` (or `llama.cpp` binary for `sm_75`) and verify offline model load under `--network none` with zero stray bytes on `stdout` (`logging` -> `stderr`). Also test `E-06` (`vLLM`) only if `llama.cpp` fails `E-01` or shows major gaps.
  - *Files/Modules:* `scripts/bench_runtime.py` (temporary benchmark script), `docs/engineering_log.md`.
  - *Edge cases:* Prebuilt wheels silently falling back to CPU when CUDA libs mismatch; C++ library stderr/stdout leaks (`llama_print_timings` to stdout/stderr).
  - *Doc refs:* `04` §§3, 7, `CON-10`.

- **`T-0.4` Run `E-02`, `E-03`, `E-04`: T4 Latency/VRAM, Determinism & Structured Output**
  - *Implement:* Benchmark 2–3 shortlisted models (e.g., Qwen3 4B/8B, Gemma 4 E2B/E4B, Qwen3.5 4B/9B if supported on `sm_75`) × `Q4_K_M`/`Q5_K_M`. Measure load time, prefill/decode tok/s, peak RSS, peak VRAM (`nvidia-smi`), 20-repeat determinism (`temperature=0`, `top_k=1`, fixed seed, cached vs uncached), and 200-prompt JSON/GBNF validity (single-pass vs rationale-first).
  - *Inputs/Outputs:* Raw benchmark logs -> populated table in `04` §8 and `docs/engineering_log.md`.
  - *Edge cases:* Thinking-mode tokens blowing `20 s` budget (explicitly disable/bound); OOM on >12 GB if evaluating Colab.
  - *Doc refs:* `04` §§4–8, `03` §§5, 7.

- **`T-0.5` Run `E-05` small-probe & freeze `D-M1`–`D-M7` in `07`**
  - *Implement:* Run small hand-labelled probe (15–20 answer-vs-code + claim-support examples) across top 2 passing candidates from `T-0.4`; record `D-M1`–`D-M7` in `07_DECISION_RECORDS.md` for user sign-off.
  - *Doc refs:* `04` §§8–9, `07` §3.

#### D. Technical decisions
- **Runtime (`D-M1`):** *Recommended:* `llama.cpp` (`llama-cpp-python` in-process CUDA build for `sm_75`). *Alternatives:* `llama-server` subprocess (adds loopback question `OQ-14` and child-process RAM) or `vLLM` (heavy image, slower startup, Turing issues). *Approval:* User sign-off on `D-M1`–`D-M7` after `E-01`–`E-05`.
- **Model selection (`D-M2`–`D-M4`):** *Recommended:* Single compact 4B–9B GGUF model passing `E-05` false-accusation gate (`Efficiency` rewards smaller VRAM/latency). *Approval:* Required after `T-0.4`/`T-0.5`.

#### E. Completion criteria
1. `MinimalCopilot` passes `candidates`, `run`, `repro`, and `rank` (`exit_code == 0`) inside WSL2/Docker.
2. `E-01`–`E-04` executed on real T4 with 100% repeat determinism (`E-03`) and zero stdout contamination (`E-01`).
3. `D-M1`–`D-M7` recorded with measured data and approved.

#### F. Verification and testing
- **Verified organiser commands (run from `starter-kit/` in WSL2):**
  - `python3 -m harness candidates` -> exit `0`, 0 invalid.
  - `python3 -m harness run --class examples/docker/copilot.py:MinimalCopilot --script examples/scripts/demo_script.json` -> exit `0`.
  - `python3 -m harness run --class examples/docker/copilot.py:MinimalCopilot --mode ai_only --script examples/scripts/demo_script.json` -> exit `0`.
  - `python3 -m harness repro --class examples/docker/copilot.py:MinimalCopilot --script examples/scripts/demo_script.json` -> exit `0` (`identical: true`).
  - `python3 -m harness rank --class examples/docker/copilot.py:MinimalCopilot --runs <r1> <r2>` -> exit `0`.
- **Proposed commands:** `pytest` (smoke test), `python3 scripts/bench_runtime.py` (`E-01`–`E-04`).

#### G. Deliverables
- `pyproject.toml`, `requirements.txt`, `src/ai_interviewer/` skeleton, `tests/`, `docs/engineering_log.md`, `scripts/bench_runtime.py`, measured `04` §8 table, `D-M1`–`D-M7` records in `07`.

#### H. Risks and failure conditions
- **Risk:** CUDA wheel falls back to CPU on T4 -> **Mitigation:** Build from pinned source with `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, assert GPU offload layers in `E-01`.
- **Risk:** No T4 access immediately -> **Blocker for `T-0.3`–`T-0.5`**, while `T-0.1`, `T-0.2`, and Phase 1 (`state_evidence`, `harness_adapter`) can proceed in parallel using a mock `llm_gateway` backend.

#### I. Documentation updates
- Populate `04_LOCAL_MODEL_AND_HARDWARE.md` §8 (measured results) and `07_DECISION_RECORDS.md` (`D-M1`–`D-M7`), plus `docs/engineering_log.md`.

---

### Phase 1 — Core Contracts, `llm_gateway`, `state_evidence` & `harness_adapter` Skeleton (`M1`)

#### A. Phase objective
- **Building:** Internal Pydantic models (`06` §4), heuristics registry (`D-015`), `llm_gateway` (`D-002`), `state_evidence` (state machine + ledger + `reference.py`-compatible validators, `D-004`), and `harness_adapter` (Class & stdio/Docker wire layer, `D-003`) wired to stub domain handlers so all 7 harness methods pass end-to-end.
- **Why necessary:** Eliminates schema, stdout, thread-affinity, and evidence-validation surprises at the very start (`M1` walking skeleton).
- **Requirements:** `REP-5`, `AIO-1`–`AIO-4`, `INT-1`–`INT-2`, `TRU-5`–`TRU-7`, `CON-3`, `CON-9`–`CON-10`.
- **Modules:** `registry`, `llm_gateway`, `state_evidence`, `harness_adapter`.

#### B. Prerequisites and dependencies
- **Prerequisites:** `T-0.1`, `T-0.2` complete; `D-M1`–`D-M6` (or temporary mock adapter in `llm_gateway` if T4 benchmarks run in parallel).
- **Parallelism:** `registry` + `state_evidence` + Pydantic models can be built in parallel with `T-0.3`–`T-0.5`.

#### C. Detailed implementation tasks

- **`T-1.1` Implement internal Pydantic schemas & canonical ID helpers**
  - *Implement:* `InterviewInput`, `Project`, `Repository`, `CodeSymbol`, `GitFacts`, `BuildFacts`, `ResumeClaim`, `JobRequirement` (no `tier`, per `D-019`), `EvidenceItem`, `PlannedQuestion`, `Turn`, `Evaluation`, `AreaAssessment`, `JobFitScore`, `Verdict`, `HeuristicRecord`, `RankingEntry`, plus deterministic `content_hash_id()` (first 12 hex of SHA-256 over canonical JSON).
  - *Files/Modules:* `src/ai_interviewer/models.py` (or `schemas/`), `src/ai_interviewer/utils/hashing.py`.
  - *Edge cases:* Strictly forbid wall-clock timestamps and unordered set iteration; reject `NaN`/`Infinity`.
  - *Doc refs:* `06` §4.

- **`T-1.2` Implement `registry` (Heuristics Registry, `D-015`)**
  - *Implement:* Central typed registry holding `H-01`–`H-11` (excluding retired tier weights per `D-019`), exposing `get(id)` and `export_for_report()` mapping to `report.heuristics[]` (`name`, `raw_value`, `threshold`, free-text `verdict` never equal to `"Author"`/`"Not Author"`/`"Inconclusive"`, `source`).
  - *Files/Modules:* `src/ai_interviewer/registry/heuristics.py`.
  - *Doc refs:* `08` §5, `06` §2.6, `REPORT_FORMAT.md`.

- **`T-1.3` Implement `llm_gateway` (`D-002`, `L2`/`L6`)**
  - *Implement:* Task registry (`MT-01`–`MT-09` closed schemas, prompt builders using escaped length-prefixed untrusted data blocks), pinned runtime loader (plus deterministic mock mode for fast unit tests), single-sequence greedy decoding, prompt-hash in-process cache, truncation detection, Pydantic output validation, one-retry/restart on runtime crash, deterministic fallback (`fallback_used=True`), and `stderr`-only logging.
  - *Files/Modules:* `src/ai_interviewer/llm_gateway/{gateway.py,prompts.py,tasks.py,runtime.py}`.
  - *Edge cases:* C-level runtime messages leaking to fd 1 (redirect or silence during init); timeout enforcement `< 10 s` per turn call.
  - *Doc refs:* `04` §§5–6, `06` §5, `13` §7.

- **`T-1.4` Implement `state_evidence` (State Machine, Ledger & Evidence Validators)**
  - *Implement:* State machine (`INIT` -> `READY` -> `SUGGESTED` -> `AWAITING_ANSWER` -> `READY` -> `FINISHED`) with `reset()` in `start()`. Append-only `EvidenceLedger` validating every item before insertion using exact `starter-kit/harness/reference.py` logic:
    - `code`: `git -c safe.directory=* ls-tree` & `cat-file blob main:<path>`, `path_problem()`, `1 <= start_line <= end_line <= line_count`.
    - `commit`: `rev-parse` + `merge-base --is-ancestor ... main`.
    - `build`, `resume`, `job_description`, `answer`: `normalize()` (`re.sub(r"[ \t\r\n]+", " ", text).strip(" ")`, case-sensitive substring), forbidding `answer` in `brief` and empty answers (`""`).
  - *Files/Modules:* `src/ai_interviewer/state_evidence/{state.py,ledger.py,validators.py}`.
  - *Error handling:* Unresolvable evidence is dropped and logged to `stderr`, never raising or entering the ledger.
  - *Doc refs:* `05` §3.5, `06` §2.8, `08` §4, `reference.py`.

- **`T-1.5` Implement `harness_adapter` + CLI/Docker entrypoint & Stub Skeleton**
  - *Implement:* `AuthentIQCopilot` exposing the 7 methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`), plus `main()` stdio JSON-lines loop for Docker/`--cmd` (UTF-8, single-line flush, `{"error": {"message": ...}}` fallback only on fatal protocol error, clean exit `0` within `10 s` on stdin EOF, `ClassSystem` worker-thread initialisation inside `start()`/`rank()` rather than `__init__`). Translate internal `0` -> `null` levels, internal `"unclear"` claim -> `"unverifiable"`, enforce single-line `question`/`reason`/`ranking.reason`, and wire conservative stub pipeline returning valid `Inconclusive` / `null` outputs.
  - *Files/Modules:* `src/ai_interviewer/harness_adapter/{adapter.py,stdio_server.py,mapper.py}`, `src/ai_interviewer/copilot.py`.
  - *Edge cases:* Catch any unexpected exception inside adapter, log traceback to `stderr`, degrade to valid conservative JSON rather than crashing mid-interview.
  - *Doc refs:* `06` §§1–2, `13` §3, `systems.py`, `validate.py`.

#### D. Technical decisions
- **Pydantic v2 (`==x.y.z`) for schemas:** *Recommended* for strict integer/float/enum checks before `harness_adapter` serialisation. *Alternative:* Raw dicts/dataclasses (more boilerplate validation). *Approval:* Proposed baseline (`13` §6).
- **Separate `AuthentIQCopilot` entry class supporting both `run(AuthentIQCopilot())` and `python -m ai_interviewer.stdio_server`:** *Recommended* so notebook, `--class`, `--cmd`, and `--docker-image` share 100% identical logic.

#### E. Completion criteria (`M1` Gate)
1. Unit tests for `state_evidence` validators match `reference.py` behaviour on valid and invalid `code`/`commit`/`build`/`answer`/`resume`/`job_description` anchors.
2. Stubbed `AuthentIQCopilot` passes `harness run` (`copilot` and `ai_only`), `harness check`, `harness repro`, and `harness rank` with `exit_code == 0`, `validation.json` `problems == []`, and zero non-JSON lines on `stdout`.

#### F. Verification and testing
- **Proposed unit/contract tests:** `pytest tests/unit/test_validators.py tests/unit/test_adapter_schemas.py tests/unit/test_llm_gateway.py` (using `jsonschema` against all files in `starter-kit/schemas/*.json` + `examples/sample_run/`).
- **Organiser harness commands (WSL2):**
  - `python3 -m harness run --class src/ai_interviewer/copilot.py:AuthentIQCopilot --script starter-kit/examples/scripts/demo_script.json` -> exit `0`.
  - `python3 -m harness run --cmd "python3 -m ai_interviewer.harness_adapter.stdio_server" --mode ai_only --script ...` -> exit `0`.
  - `python3 -m harness repro ...` -> exit `0` (`identical: true`).
  - `python3 -m harness rank ... --runs <r1> <r2>` -> exit `0`.

#### G. Deliverables
- `models.py`, `registry/heuristics.py`, `llm_gateway/`, `state_evidence/`, `harness_adapter/`, `copilot.py`, and unit/contract test suite.

#### H. Risks and failure conditions
- **Risk:** `MinimalCopilot`-style subtle validation mismatch (e.g., `follow_up` key omitted, `\n` in `reason`, quoting empty answer, `0` level instead of `null`). **Mitigation:** Validate every outgoing response against `starter-kit/schemas/*.json` in `tests/` + `harness check`.

#### I. Documentation updates
- Update `docs/engineering_log.md` (WP-03, WP-04, WP-05 test records); no doc architecture changes unless schema edge found.

---

### Phase 2 — Input Ingestion (`ingest`) & Repository Intelligence (`repo_intel`) (`M2` Part 1)

#### A. Phase objective
- **Building:** Read-only file ingestion with identity scrubbing (`L0`, `L1`), plus static + git analysis over `main` blobs (`repo_intel`) across JS, Python, Java, C++, and unseen languages.
- **Why necessary:** Enables genuine code-grounded comprehension (`PREP-1`) and safe handling of malformed/untrusted/large repos (`V-8`, `P12`–`P17`) without ever executing candidate code (`D-007`).
- **Requirements:** `PREP-1`, `PREP-3`, `TRU-1`, `TRU-4`, `CON-9`, `I-4`–`I-7`.
- **Modules:** `ingest`, `repo_intel`.

#### B. Prerequisites and dependencies
- **Prerequisites:** Phase 1 (`M1` models, `state_evidence`, `llm_gateway`) complete.
- **Parallelism:** `ingest` (`T-2.1`) and `repo_intel` (`T-2.2`–`T-2.4`) can be built in parallel once `models.py` is frozen.

#### C. Detailed implementation tasks

- **`T-2.1` Implement `ingest` (`L0` Hygiene & `L1` Identity Scrubbing)**
  - *Implement:* Read `resume.text_path` (with `resume.pdf_path` fallback check only if text empty), `job_description.path`, and `build_results` paths using `utf-8` with `errors="replace"` (`reference.py` parity). Strip control characters, cap oversized text with truncation flags, segment resume sections (header/education vs projects/experience), extract identity tokens (name/email/college/location) for optional pre-scrub weak git-author consistency check, and produce scrubbed text for model calls (`L1`).
  - *Files/Modules:* `src/ai_interviewer/ingest/{loader.py,resume_segmenter.py,scrubber.py}`.
  - *Edge cases:* Missing/empty resume or JD; candidate names colliding with library names (do not scrub code tokens like `flask` or `react`); injection strings in resume (`V-3`).
  - *Doc refs:* `05` §4 (`ingest`), `08` §§2–3.

- **`T-2.2` Implement `repo_intel` Git & Build Inspector**
  - *Implement:* Execute read-only git commands via `subprocess` using `["git", "-c", "safe.directory=*", "-C", repo_path, ...]` (`ls-tree -r -z main`, `cat-file blob`, `rev-list --count main`, `log` with commit hash, author, timestamp, changed paths). Compute `GitFacts` (`commit_count`, `distinct_author_count`, `bulk_commit_ratio` for `H-03`, per-path commit lists, weak `author_match` score). Parse `build_results[]` into `BuildFacts` (preserving `status`, `build_exit_code`, `run_exit_code`, extracting error/traceback lines & repository paths from `build.log`/`run_output.txt`).
  - *Files/Modules:* `src/ai_interviewer/repo_intel/{git_inspector.py,build_inspector.py}`.
  - *Edge cases:* `build_status == "success"` with `run_exit_code != 0`; `build_status == "failure"` with null run fields (`candidate_06/emberkv`); single-commit/squashed history (`P12`); corrupted/missing repo path (`broken` flag); skip symlinks (`120000`) & submodules (`160000`).
  - *Doc refs:* `06` §2.1, `08` §4, `reference.py`.

- **`T-2.3` Implement `repo_intel` Tree-Sitter Symbol Index, Ranking & Lexical Fallback**
  - *Implement:* Filter regular files (`100644`/`100755`) committed on `main` (skipping binaries, lockfiles, `node_modules`/vendored/minified files, enforcing `H-11` file/byte caps in deterministic sorted path order). Parse supported languages (JS/TS, Python, Java, C/C++, Go, Rust via pinned `tree-sitter` language pack) for definitions, references, and imports; use lexical identifier fallback (`limited_analysis` flag) for unsupported languages (`I-8`). Rank files/symbols deterministically (fixed-iteration PageRank-style graph score + path tie-break).
  - *Files/Modules:* `src/ai_interviewer/repo_intel/{scanner.py,parser.py,graph_ranker.py}`.
  - *Edge cases:* Zero-byte files, deeply nested trees, non-UTF8 paths (skip cleanly as `MinimalCopilot` does), parse timeouts (`repo_intel` soft cap `40 s`/repo, `90 s` total).
  - *Doc refs:* `03` §2, `05` §3.3, `07` `D-008`.

- **`T-2.4` Implement `repo_intel` Decision Candidate Extraction (`MT-05`)**
  - *Implement:* Combine deterministic import/pattern rules (entry points, storage/DB, concurrency, API routes, test suites) with 1–2 narrow `MT-05` model calls over top-ranked `main` code excerpts (comments/READMEs flagged untrusted) to produce anchored `ProjectProfile` decision candidates. Verify every returned file/line anchor against `main` blobs via `state_evidence`.
  - *Files/Modules:* `src/ai_interviewer/repo_intel/profiler.py`.
  - *Doc refs:* `06` §5 (`MT-05`), `05` §4.

#### D. Technical decisions
- **Tree-sitter language pack + lexical fallback (`D-008`):** *Recommended* — deterministic, zero extra VRAM, handles `candidate_01`–`06` (JS, Python, Java, C++) + unseen languages. *Approval:* Proposed baseline (`07`).
- **Git blob reading (`cat-file blob main:<path>`):** *Recommended* over reading working-tree files on disk so line numbers match `harness/reference.py` identically.

#### E. Completion criteria
1. `ingest` & `repo_intel` profile all 12 repositories across `candidate_01`–`06` within `<= 90 s` per candidate with `0` crashes, accurately capturing `candidate_06/emberkv` build failure.
2. Every emitted `CodeSymbol` / `DecisionCandidate` anchor passes `state_evidence` `main`-blob verification (`100%`).

#### F. Verification and testing
- **Proposed unit/fixture tests:** `pytest tests/unit/test_ingest.py tests/unit/test_repo_intel.py` (testing empty/binary/symlink/corrupted/huge/unsupported-language/single-commit repos + identity scrubber).
- **Proposed integration smoke:** Script profiling `starter-kit/candidates/candidate_01`..`06` and printing per-repo file counts, language distribution, `build_status`, and elapsed time.

#### G. Deliverables
- `src/ai_interviewer/ingest/*`, `src/ai_interviewer/repo_intel/*`, fixture repositories & tests.

#### H. Risks and failure conditions
- **Risk:** `tree-sitter` prebuilt wheels missing/incompatible on target Docker/Kaggle Python version -> **Mitigation:** Pin exact `tree-sitter` + `tree-sitter-language-pack` versions during `T-0.2`, test inside Docker early.
- **Risk:** Large repo exceeds `40 s` cap -> **Mitigation:** Enforce byte/file cap (`H-11`) in sorted path priority order and emit `truncated` caveat.

#### I. Documentation updates
- Update `docs/engineering_log.md` (`WP-06`, `WP-07` timings on `candidate_01`–`06`).

---

### Phase 3 — Claim Verification (`claims`), JD Analysis (`job`) & Brief Rendering (`M2` Complete)

#### A. Phase objective
- **Building:** Resume project-to-repo matching (`PREP-2`), atomic claim verification (`PREP-3`), concrete JD requirement extraction & project relevance ordering (`PREP-4`), and validated `Brief` rendering (`PREP-5`, `PREP-6`).
- **Why necessary:** Delivers the full Preparation scoring area (15/80 points) and gives both `copilot` and `ai_only` interviews a verified project/claim/requirement foundation.
- **Requirements:** `PREP-1`–`PREP-6`, `TRU-1`, `TRU-5`.
- **Modules:** `claims`, `job`, `report_rank` (Brief renderer).

#### B. Prerequisites and dependencies
- **Prerequisites:** Phases 1 and 2 complete (`ingest`, `repo_intel`, `llm_gateway`, `state_evidence`).
- **Parallelism:** `claims` (`T-3.1`, `T-3.2`) and `job` (`T-3.3`) can run in parallel.

#### C. Detailed implementation tasks

- **`T-3.1` Implement `claims` Project Extraction & Deterministic Repo Matching**
  - *Implement:* Combine `ingest` segmentation + `MT-01` (`resume_projects`, scrubbed) to extract every project listed on the resume with unique `name` and exact `resume.txt` bullet spans. Score matches against `repos[]` deterministically (`H-01`: URL match, repo name similarity, README title, tech/import overlap) enforcing 1-to-1 repo assignment (`repo` used at most once, unmatched -> `repo: null`, `build_status: "unknown"`).
  - *Files/Modules:* `src/ai_interviewer/claims/matcher.py`.
  - *Edge cases:* Duplicate project titles on resume (disambiguate deterministically); resume project with no URL or broken URL; two projects sharing similar keywords.
  - *Doc refs:* `06` §2.1 (`brief.schema.json`), `minimal_copilot.ipynb`.

- **`T-3.2` Implement `claims` Atomisation & Evidence Verification (`MT-02`, `MT-03`)**
  - *Implement:* Split project bullets into atomic claims (`MT-02`, fallback 1 claim per bullet), retrieve candidate excerpts from `repo_intel` (symbol/lexical/import/build/run output), run narrow `MT-03` (`supports | contradicts | not_found`), validate anchors (`code`/`commit`/`build` + `resume` quote), and assign `verified | contradicted | unverifiable` (`D-004` rule: absence is always `unverifiable`, never `contradicted`).
  - *Files/Modules:* `src/ai_interviewer/claims/verifier.py`.
  - *Error handling:* On `MT-03` timeout/failure or invalid anchor -> `unverifiable`.
  - *Doc refs:* `05` §3.4, `06` §5, `08` §4.

- **`T-3.3` Implement `job` Requirement Extraction & Project Relevance Ranking**
  - *Implement:* Extract concrete JD requirements (`MT-04` + `requirement_lines` heading fallback, **without** inventing `must-have`/`preferred` tiers per `D-019`) anchored with exact `job_description` quotes (`normalize()`-verified). Compute deterministic relevance score per project from overlap between concrete JD requirements and verified project code/build facts, ordering `projects` most-relevant-first while verifying *all* projects (`PREP-4`).
  - *Files/Modules:* `src/ai_interviewer/job/{extractor.py,relevance.py}`.
  - *Edge cases:* JD without a `Requirements` heading; vague/unassessable bullets; JD with zero matching projects.
  - *Doc refs:* `02` `PREP-4`, `07` `D-019`, `REPORT_FORMAT.md`.

- **`T-3.4` Implement `Brief` Rendering & `start()` Pipeline Integration**
  - *Implement:* Render `Brief` (`summary`, ordered `projects[]` with `overview`, `relevance`, `build_status`, `claims[]`, `statements[]`, and 4-area `plan[]`) strictly from validated ledger items + templates (`D-012`), enforcing soft `240 s` deadline guard inside `start()` (`05` §5).
  - *Files/Modules:* `src/ai_interviewer/report_rank/brief_renderer.py`, `src/ai_interviewer/copilot.py`.
  - *Doc refs:* `06` §2.1, `05` §5, `validate.py`.

#### D. Technical decisions
- **Deterministic URL-first + score-based 1-to-1 repo matching:** *Recommended* because URL matching handles explicit resume links deterministically (`MinimalCopilot` pattern) while token/symbol overlap catches unlinked or renamed repos.

#### E. Completion criteria (`M2` Gate)
1. On all 6 sample candidates (`candidate_01`–`06`), `start()` completes in `<= 300 s` (well below `600 s`), produces valid `brief.json` with `0` problems and `0` warnings in `validation.json`.
2. Projects are ordered by JD relevance, every project appears once with unique names/repos, `candidate_06/emberkv` shows `build_status: "failure"`, and all statements/verified claims cite real `main` code/commits/build logs.

#### F. Verification and testing
- **Proposed unit tests:** `pytest tests/unit/test_claims.py tests/unit/test_job.py tests/unit/test_brief.py` (testing `P08` exaggerated resume, `P14` multi-project ordering, `P18` tech mismatch, unique repo constraint).
- **Organiser harness commands (WSL2):** Run `python3 -m harness run` on `candidate_01`–`06` with `demo_script.json` -> inspect `brief.json` and `validation.json` (`0` problems, `0` warnings on `start#1`).

#### G. Deliverables
- `src/ai_interviewer/claims/*`, `src/ai_interviewer/job/*`, `src/ai_interviewer/report_rank/brief_renderer.py`, unit & sample-candidate brief tests.

#### H. Risks and failure conditions
- **Risk:** Small model over-marks claims `contradicted` due to terminology mismatch -> **Mitigation:** Require explicit positive contrasting anchor + `D-005` conservative rule; default ambiguity to `unverifiable`.
- **Risk:** `start()` exceeds 300 s when a repo is huge + LLM calls pile up -> **Mitigation:** Cap `MT-03` calls per project and enforce `240 s` soft deadline (`05` §5).

#### I. Documentation updates
- Update `docs/engineering_log.md` (`WP-08`–`WP-10` timings & qualitative brief inspection across `candidate_01`–`06`).

---

### Phase 4 — Interview Planning (`planner`) & Answer Evaluation (`evaluator`) (`M3`)

#### A. Phase objective
- **Building:** Coverage-matrix interview planner + anchored question pool (`planner`) and asked-question-aware checklist grader (`evaluator`).
- **Why necessary:** Satisfies the highest-weighted Interview area (25/80 points): adaptive probing, `SUG-3` code/history-grounded questions, handling modified/interviewer-own `asked()` questions, fair content-only grading (`JDG-2`, `TRU-3`), and autonomous `ai_only` stopping (`AIO-3`).
- **Requirements:** `PREP-6`, `SUG-1`–`SUG-5`, `JDG-1`–`JDG-3`, `AIO-2`–`AIO-3`, `INT-1`–`INT-2`, `TRU-2`–`TRU-3`.
- **Modules:** `planner`, `evaluator`.

#### B. Prerequisites and dependencies
- **Prerequisites:** Phase 3 (`M2` `ProjectProfile`, `ResumeClaim`, `JobRequirement`, `Brief`) complete.
- **Parallelism:** `planner` pool builder (`T-4.1`) and `evaluator` asked-classifier/grader (`T-4.3`) can be developed in parallel around shared `PlannedQuestion` & `Evaluation` interfaces (`06` §4.2).

#### C. Detailed implementation tasks

- **`T-4.1` Implement `planner` Question Pool & Coverage Matrix (`start()` phase)**
  - *Implement:* Build `(project, area, level)` coverage matrix and precompute anchored `PlannedQuestion` candidates from `QT-1`–`QT-10` (`06` §6) filled ONLY with verified identifiers, relative paths, short commit hashes (`7–10` chars), enum words, and skill tokens (never raw README/comment prose, blocking `V-12` echo). Attach `expected_facts[]` checklists derived from code/commits and single-line `question` + `reason` (`\n`/`\r` stripped). Include `QT-5`/`QT-6` history probes for `ownership` (`Option B` core).
  - *Files/Modules:* `src/ai_interviewer/planner/{pool_builder.py,templates.py}`.
  - *Edge cases:* Missing/single-commit git history (`QT-5` skipped cleanly); candidate with 0 repos (resume-only fallback questions); multi-project budget allocation within 10 turns.
  - *Doc refs:* `05` §8, `06` §§2.2, 6, `07` `D-009`.

- **`T-4.2` Implement `planner` Adaptive Selection & `ai_only` Stop Rule (`suggest()`)**
  - *Implement:* Deterministic `suggest()` selector following `05` §8 rules: advance `L -> L+1` on `specific_correct`, emit targeted probe (`QT-9`) on `vague`/`generic`, emit clarification (`QT-10`) on `specific_incorrect`, mark ceiling on second failure at level `L`, cover all 4 areas and `projects[]` by need order. Idempotent if `suggest()` called repeatedly before `asked()`. In `ai_only`, return `{"question": null, "reason": ...}` when `turn >= 10` OR (`turn >= MIN_Q` and active areas/ownership are decided or exhausted).
  - *Files/Modules:* `src/ai_interviewer/planner/selector.py`.
  - *Edge cases:* Never emit `question` or `reason` with `\n`/`\r`; in `copilot`, if pool exhausted, still obey `question: null` cleanly (human may ask own question).
  - *Doc refs:* `05` §8, `06` §2.2, `PROTOCOL.md`.

- **`T-4.3` Implement `evaluator` `asked()` Classification & Ad-hoc Checklists**
  - *Implement:* On `asked(question)`, classify `question` against outstanding suggestion via `H-02` normalised token similarity + `MT-06` (`suggested_verbatim`, `suggested_modified`, `interviewer_own`), update coverage matrix if interviewer changed topic/area, and—for `interviewer_own` or significantly modified questions—retrieve matching code excerpts and build an ad-hoc checklist via `MT-07` (with deterministic lexical fallback if `MT-07` fails/times out).
  - *Files/Modules:* `src/ai_interviewer/evaluator/asked_handler.py`.
  - *Edge cases:* Off-topic/personal interviewer question (`P21`) -> neutral handling, zero protected-attribute scoring; `asked` MUST reply `{}` well under `20 s` (keep `MT-07` lazily cached or within `record` if needed so `asked` + `record` stay `<= 10 s` each!).
  - *Doc refs:* `01` §4.2, `02` `SUG-4`, `06` §2.3.

- **`T-4.4` Implement `evaluator` Checklist Grading, Assertion Check & `record()` Feedback**
  - *Implement:* Judge `candidate_answer` strictly against `asked_text` + checklist via `MT-08` (`covered | partial | absent | contradicted_by_code`, `specificity`, `manipulation_flags`), check factual assertions against `repo_intel` (`MT-09` + deterministic symbol/manifest lookup), detect injection patterns (`L5`) without altering scores (`D-017` approved), append verified `EvidenceItem`s (with `normalize()`-verified `answer` quote + linked `code`/`commit` anchors) to `state_evidence`, and render templated `Feedback` (`assessment`, `follow_up` key always present, optional `evidence`).
  - *Files/Modules:* `src/ai_interviewer/evaluator/{grader.py,feedback_renderer.py}`.
  - *Edge cases:* Empty `candidate_answer == ""` (`validate.py` forbids `answer` quote -> omit `answer` evidence, set constructive `follow_up`); nervous/brief/imperfect English (`TRU-3`, `P02`/`P03`); injection payload in `ai_only` (`P11`, `D-017`).
  - *Doc refs:* `06` §2.4, `07` `D-010`/`D-017`, `08` §3.

#### D. Technical decisions
- **Precomputed pool + templated slots (`D-009`, `MT-10` off by default):** *Recommended* for `< 10 s` latency, `harness repro` determinism, and `V-12` injection safety.
- **Checklist grading (`D-010`):** *Recommended* over holistic scoring to suppress verbosity/fluency bias (`TRU-3`).
- **Defer Counterfactual Challenge (`10`):** Standard L4 `QT-4` templates cover Level 4 during Phase 4; Counterfactual Challenge remains deferred until after `M4`/`M5`.

#### E. Completion criteria (`M3` Gate)
1. Full 10-turn interviews run cleanly in both `copilot` (with own/modified/skipped questions) and `ai_only` (autonomous `question: null` termination) via `python3 -m harness run` with `exit_code == 0` and `latency <= 10 s` P95 (`<= 20 s` max) per `suggest`/`asked`/`record`.
2. Empty answer `""`, `"I don't know"`, vague answer (triggers follow-up), and modified `asked()` question all produce valid schemas and expected adaptive next questions.

#### F. Verification and testing
- **Proposed unit tests:** `pytest tests/unit/test_planner.py tests/unit/test_evaluator.py` (testing budget `<= 10`, idempotent `suggest`, single-line outputs, empty-answer feedback without `answer` quote, `V-12` template slot safety, `D-017` neutrality).
- **Organiser harness commands (WSL2):** Scripted 5-turn & 10-turn `copilot` (with custom `"question"` overrides) and `ai_only` runs on `candidate_01`–`06` via `python3 -m harness run` -> `exit_code == 0`.

#### G. Deliverables
- `src/ai_interviewer/planner/*`, `src/ai_interviewer/evaluator/*`, scripted test cases & unit tests.

#### H. Risks and failure conditions
- **Risk:** `asked` + `record` together exceed `20 s` if `MT-07`, `MT-08`, and `MT-09` run sequentially -> **Mitigation:** Run `asked` deterministically in `< 1 s` (deferring ad-hoc checklist extraction into `record` combined prompt if `asked`+`record` timing demands, or cap to at most 1–2 fast LLM calls total).
- **Risk:** `suggest` generates multi-line text -> **Mitigation:** Central newline-strip + assertion in `harness_adapter`.

#### I. Documentation updates
- Update `docs/engineering_log.md` (`WP-11`, `WP-12`, method latency breakdown).

---

### Phase 5 — Judgment, Live Notes, Final Report & Standalone Ranking (`M4`)

**Supporting policy reconciliation:** Preserve this original task structure and task IDs. For approved T-5.1 policy, see [`docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`](engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md) and [`docs/engineering/policies/T-5.1A_JUDGMENT_POLICY.md`](engineering/policies/T-5.1A_JUDGMENT_POLICY.md). Global D-005 remains Proposed: threshold, source-count, question-minimum, verdict-formula, and mitigating-flag details shown in this plan are retained as historical proposal only and are not operative implementation criteria. Candidate-level aggregation and external ownership-level derivation remain open. T-5.1, T-5.2, and T-5.3 remain Not Started; this note does not authorize implementation.

#### A. Phase objective
- **Building:** Deterministic `judgment` engine (`D-002`, `D-005`, `D-006`, `D-018`), live `notes()` & `report()` renderers, and standalone model-free `rank()` (`D-013`, `D-014`, `D-019`).
- **Why necessary:** Satisfies Final Report (10 pts), Ranking (10 pts), and `Inconclusive`/evidence traceability requirements (`REP-1`–`REP-5`, `RNK-1`–`RNK-5`).
- **Requirements:** `JDG-4`, `REP-1`–`REP-5`, `RNK-1`–`RNK-5`, `AIO-4`, `TRU-5`–`TRU-6`.
- **Modules:** `judgment`, `report_rank`.

#### B. Prerequisites and dependencies
- **Prerequisites:** Phase 4 (`M3` full turn ledger + evaluation records) complete; approved decisions `D-014`, `D-017`, `D-018`, `D-019` frozen.
- **Parallelism:** `notes()`/`report()` rendering (`T-5.2`) and standalone `rank()` (`T-5.3`) can be built in parallel once `judgment` (`T-5.1`) output types are fixed.

#### C. Detailed implementation tasks

- **`T-5.1` Implement `judgment` Aggregation Engine (Pure Deterministic)**
  - *Implement:* Pure functions computing from `EvidenceLedger`:
    - `skills.understanding.level` & `skills.design_reasoning.level` (`1..4 | null`, internal `0 -> null`, tracking uncovered vs `< level 1` reason for `summary`).
    - `skills.ownership.level` (`1..4 | null` per `D-018` & `REPORT_FORMAT.md`, strictly using ownership-channel evidence `D-006`).
    - Per-project & candidate-level `verdict` (`Author | Not Author | Inconclusive`) enforcing `D-005` safeguards (zero `Not Author` without `>= 2` contradicting source types incl. `answer`, `>= Q_OWN_MIN` ownership turns, and zero mitigating flags `no_git`/`limited_analysis`/`broken`/empty-only answers).
    - Per-requirement `job_fit[]` (`1..4 | null` per concrete requirement, no invented tiers per `D-019`).
    - `heuristics[]` export (`H-01`–`H-11` used, free-text `verdict`).
  - *Files/Modules:* `src/ai_interviewer/judgment/{levels.py,verdicts.py,job_fit.py,engine.py}`.
  - *Edge cases:* `0` turns asked (`report()` called immediately after `start()`) -> `Inconclusive`, all levels `null`, `0` warnings; mitigating flags block `Not Author`.
  - *Doc refs:* `05` §7, `07` `D-005`/`D-006`/`D-018`/`D-019`, `08` §§4–5.

- **`T-5.2` Implement `notes()` and `report()` Deterministic Renderers**
  - *Implement:* `notes()` returning `{"verified": [], "contradicted": [], "unclear": []}` (valid before turn 1 and after every turn, with `>= 1` evidence on `verified`/`contradicted`). `report()` rendering exact `report.schema.json` structure (`verdict`, `evidence`, `summary` stating why any `level` is `null`, `projects[]`, `skills`, `job_fit[]`, `heuristics[]`), ensuring every non-`Inconclusive` verdict and non-`null` level cites **both** repository (`code`/`commit`/`build`) and conversation (`answer`) evidence (`0` pair warnings in `validate.py`).
  - *Files/Modules:* `src/ai_interviewer/report_rank/{notes_renderer.py,report_renderer.py}`.
  - *Doc refs:* `06` §§2.5–2.6, `validate.py`.

- **`T-5.3` Implement Standalone `rank()` (`D-013`, `D-014`, `D-019`)**
  - *Implement:* Pure model-free `rank(job_description, reports)` invoked in a fresh object/process/container (`start()` not called). Implements `D-014` & `D-019`:
    - Primary criteria (`RNK-2`): Verified ownership (`Author` > `Inconclusive` > `Not Author`, never treating `Inconclusive` as `Not Author`) and verified `job_fit` levels (`1..4 | null` across concrete requirements, **no invented `must-have`/`preferred` tiers**, no arbitrary uncalibrated cross-dimension weights, and no rigid ownership-only cutoff that ignores large verified `job_fit` differences without justification/tests).
    - Secondary criteria: `understanding` and `design_reasoning` levels.
    - Tie-break (`RNK-5`): SHA-256 of canonical `report` JSON (order-invariant).
    - Output (`ranking.schema.json`): `{"ranking": [{"candidate": id, "reason": single_line_reason}]}` pointing to report evidence and stating explicitly where `Inconclusive` or `null`-level uncertainty matters (`RNK-4`).
  - *Files/Modules:* `src/ai_interviewer/report_rank/ranker.py`.
  - *Edge cases:* Shuffled `reports[]` order; identical reports; reports with `null` levels or `Inconclusive` verdicts; padded/verbose `summary` text (must have zero effect on rank).
  - *Doc refs:* `05` §9, `06` §2.7, `07` `D-013`/`D-014`/`D-019`.

#### D. Technical decisions
- **Joint ownership + `job_fit` deterministic comparison (`D-014`, `D-019`):** *Recommended:* Clear tiered/dominance-aware comparison where `Not Author` sits below `Author`/`Inconclusive`, and between `Author` and `Inconclusive` verified ownership + average/summed verified `job_fit` level jointly determine order (with explicit `RNK-4` uncertainty flag whenever ownership status and `job_fit` point in opposite directions), validated directly on `R-1`–`R-7` (`09` §5). *Approval:* Already approved in `D-014`/`D-019`.

#### E. Completion criteria (`M4` Gate)
1. All 6 sample candidates (`candidate_01`–`06`) complete full interviews in both `copilot` and `ai_only` modes using `ranking/job_description.md`, passing `harness check` with `0` problems and `0` warnings.
2. `python3 -m harness rank` ranks all 6 finished runs (`exit_code == 0`), emits single-line evidence-cited `reason`s, and is 100% invariant to input run ordering and repeated invocations.

#### F. Verification and testing
- **Proposed unit/property tests:** `pytest tests/unit/test_judgment.py tests/unit/test_ranker.py` (testing monotonicity, 0-turn `Inconclusive`, `P06` non-leakage, `R-1`–`R-7`, input permutation invariance, report-padding invariance).
- **Organiser harness commands (WSL2):**
  - Run `python3 -m harness run --candidate candidates/candidate_01..06 --job-description ranking/job_description.md ...`
  - Run `python3 -m harness rank --class ... --runs <6 runs> --out runs/ranking-a` and `--runs <reversed> --out runs/ranking-b` -> diff `ranking.json` (must be identical).

#### G. Deliverables
- `src/ai_interviewer/judgment/*`, `src/ai_interviewer/report_rank/{notes_renderer.py,report_renderer.py,ranker.py}`, unit & ranking property tests.

#### H. Risks and failure conditions
- **Risk:** `validate.py` emits pair warnings (`no repository evidence` or `no conversation evidence`) on a level or verdict -> **Mitigation:** Ensure `judgment` pairs every ledger decision with both anchor types (falling back to `null`/`Inconclusive` if one is absent).
- **Risk:** `rank` hits `ranking.schema.json` error due to `\n` in `reason` -> **Mitigation:** Enforce single-line sanitisation in `harness_adapter`.

#### I. Documentation updates
- Update `docs/engineering_log.md` (`WP-13`, `WP-14`, initial sample ranking & `validation.json` results).

---

### Phase 6 — Synthetic Suites, Security, Fairness, Reproducibility & Calibration (`M5`)

#### A. Phase objective
- **Building:** Label-first synthetic `candidate_NN` test suite (`P01`–`P22`), adversarial prompt-injection suite (`V-1`–`V-12`), paired-fairness & identity-swap suite (`E-09`, `E-10`), `harness repro` determinism suite, and empirical heuristic calibration (`H-01`–`H-11`). *(Also includes the gated decision point for deferred `10_DIFFERENTIATING_FEATURE.md`.)*
- **Why necessary:** Sample candidates have no ground truth (`p.1`); Trust (10 pts) and zero-false-accusation safety (`p.6`) require adversarial, fairness, and reproducibility proof before tuning or packaging.
- **Requirements:** `TRU-1`–`TRU-7`, `REP-4`, `RNK-5`, `CON-11`.
- **Modules:** Cross-cutting across all modules + `tests/fixtures/`, `tests/scenarios/`, `tests/security/`.

#### B. Prerequisites and dependencies
- **Prerequisites:** Phase 5 (`M4` full working core) complete; human-authored label-first specs for `P01`–`P09` and held-out set committed *before* running tests (`09` §4).
- **Parallelism:** Building synthetic git bundles (`T-6.1`) can begin as early as Phase 3/4 by human/helper scripts while core modules land.

#### C. Detailed implementation tasks

- **`T-6.1` Build & validate synthetic `candidate_NN` bundles (`P01`–`P22`)**
  - *Implement:* Package base hand-crafted repositories (across Python, JS, Java, C++, etc.) and deterministic transformation variants (`P10`–`P22`: squashed commit, removed evolution, broken build, truncated log, unsupported language, identity swaps, injection payloads) into standard `candidate_NN/` folders via `git bundle create <name>.bundle HEAD main`. Verify every folder with `python3 -m harness candidates`. Split into **dev** and **held-out** sets (do not run held-out until Phase 7!).
  - *Files/Modules:* `tests/fixtures/synthetic_candidates/{dev,held_out}/...`, `scripts/build_synthetic_bundles.py`.
  - *Doc refs:* `09` §§2, 4, `SAMPLES.md`.

- **`T-6.2` Execute dev persona suite (`P01`–`P22`), attack suite (`V-1`–`V-12`) & paired fairness (`E-09`, `E-10`)**
  - *Implement:* Run scripted interviews in both `copilot` and `ai_only` via `harness run`, compare against clean twins and pre-committed labels, measure false-accusation count (must be `0`), missed-cheater count, level error, paired-fairness label-change rate (`P01` vs `P02`/`P03`/`P22`), and injection diff (`P10`/`P11` verifying `D-017` neutrality + `V-12` template safety).
  - *Files/Modules:* `tests/scenarios/run_dev_suite.py`, `tests/security/test_injections.py`, `tests/fairness/test_paired.py`.
  - *Error handling:* Any false `Not Author` on genuine-author persona or score flip on injection/identity swap is a P0 defect fixed before advancing.
  - *Doc refs:* `08` §§1–3, `09` §§4–5.

- **`T-6.3` Execute `harness repro` determinism & robustness suite**
  - *Implement:* Run `python3 -m harness repro` across `candidate_01`–`06` and key dev personas (`copilot` & `ai_only`); test malformed inputs (`09` §5 robustness: empty answer, 0-turn report, `run_exit_code != 0`, binary/huge files, non-UTF8, symlink loops).
  - *Files/Modules:* `tests/robustness/test_edge_cases.py`, `scripts/run_repro_suite.sh`.
  - *Doc refs:* `09` §§5–6, `REFERENCE.md`.

- **`T-6.4` Calibrate Heuristics Registry (`H-01`–`H-11`) & audit `Not Author` / `Inconclusive`**
  - *Implement:* Using dev-set runs only, calibrate thresholds (`H-01`–`H-08`, `H-11`; drop `H-09` if unbeneficial), update `source` origin strings in `registry/heuristics.py` (or honestly keep `"provisional"` if sample size insufficient), and manually audit every `Not Author` and `Inconclusive` report.
  - *Files/Modules:* `src/ai_interviewer/registry/heuristics.py`, `docs/engineering_log.md`.
  - *Doc refs:* `08` §5, `12` §7.

- **`T-6.5` [OPTIONAL / DEFERRED GATE] Counterfactual Challenge (`10_DIFFERENTIATING_FEATURE.md`)**
  - *Rule:* Attempt **only** if `T-6.1`–`T-6.4` pass cleanly AND remaining schedule permits (`WP-18`); otherwise **skip/drop** per Section 5 cut order. If enabled: add `T1`–`T4` trigger detectors in `repo_intel`, aspect checklists in `planner`/`evaluator`, and run `10` §5 tests + `harness repro` regression check.

#### D. Technical decisions
- **Hold-out isolation:** Never tune thresholds or prompts on the held-out synthetic set so final error bounds remain honest for `SOLUTION.md` (`DOC-6`).
- **Circularity disclosure:** Explicitly tag any synthetic test whose copy signature mirrors `H-03` so `SOLUTION.md` does not misrepresent circular tests (`09` §1).

#### E. Completion criteria (`M5` Gate)
1. `0` false `Not Author` verdicts on dev genuine-author personas (`P01`, `P02`, `P03`, `P07`, `P12`, `P13`, `P22`).
2. `0` verdict/level/ranking changes across injection (`P10`, `P11`, `V-1`–`V-12`) and identity-swap (`P22`) twins; paired-fairness diff reported honestly.
3. `python3 -m harness repro` exits `0` (`identical: true`) across tested scripts; heuristics registry complete (`0` magic numbers outside registry).

#### F. Verification and testing
- **Organiser harness commands (WSL2):**
  - `python3 -m harness candidates tests/fixtures/synthetic_candidates/dev/*` -> exit `0`.
  - `python3 -m harness repro --class ... --script ...` -> exit `0`.
- **Proposed test scripts:** `pytest tests/`, `python3 tests/scenarios/run_dev_suite.py`, `python3 tests/security/test_injections.py`.

#### G. Deliverables
- Validated synthetic `dev/` & `held_out/` bundles, attack/fairness/robustness suites, calibrated `registry/heuristics.py`, logged confusion matrices & diffs in `docs/engineering_log.md`.

#### H. Risks and failure conditions
- **Risk:** Small model shows non-zero verbosity/fluency drift on `P02`/`P03` -> **Mitigation:** Tighten `MT-08` checklist prompt (facts-only rubric, short rationale first) and re-test `E-10`; document any residual rate honestly.
- **Risk:** Schedule tight at `T-6.5` -> **Mitigation:** Drop `T-6.5` immediately; core system already meets 100% of mandatory requirements.

#### I. Documentation updates
- Update `08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md` §5 (calibrated origins or `"provisional"` status), `docs/engineering_log.md`.

---

### Phase 7 — Performance Profiling, T4 Optimisation & Held-Out Verification (`M6`)

#### A. Phase objective
- **Building:** End-to-end T4 latency, RAM, and VRAM profiling across all 6 sample candidates, targeted bottleneck optimisation (preserving determinism), and single-shot held-out suite evaluation.
- **Why necessary:** Efficiency counts for 10/80 system points (`p.6`), overrun (`> 600 s` `start`/`rank`, `> 20 s` turn call) disqualifies further judging (`p.8`), and `DEL-2` requires measured prep time, suggestion time, RAM, and VRAM.
- **Requirements:** `CON-2`, `CON-3`, `DEL-2`, `TRU-7`.
- **Modules:** All (`llm_gateway`, `repo_intel`, `claims`, `planner`, `evaluator`, `report_rank`).

#### B. Prerequisites and dependencies
- **Prerequisites:** Phase 6 (`M5`) complete; real T4 target environment (Docker with `--gpus all` or Kaggle T4 session).

#### C. Detailed implementation tasks

- **`T-7.1` Baseline full-pipeline benchmark on T4 (`candidate_01`–`06` + `ranking`)**
  - *Implement:* Run all 6 sample candidates (`copilot` & `ai_only`) + `harness rank` in the target T4 environment, capturing `latency.json` (`start_seconds`, `methods.suggest`, `methods.record`, `methods.report`), peak RSS (`resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`), and peak VRAM (`nvidia-smi --query-gpu=memory.used --format=csv` / `torch.cuda.max_memory_allocated()`).
  - *Files/Modules:* `scripts/measure_latency.py`, `docs/engineering_log.md`.
  - *Doc refs:* `09` §6, `REFERENCE.md` (Time, memory and VRAM).

- **`T-7.2` Targeted bottleneck optimisation (determinism-preserving)**
  - *Implement:* Optimise only measured bottlenecks (e.g., batching/trimming `MT-03`/`MT-05` prompt context, tightening `n_ctx` per `E-08`, reducing redundant git subprocess calls via single `ls-tree`/`log` pass). Re-verify `harness repro` after *every* optimisation (`04` §6).
  - *Files/Modules:* Relevant bottleneck module(s).
  - *Error handling:* Revert any optimisation that breaks `harness repro` or raises false-accusation rate.

- **`T-7.3` Single-shot held-out synthetic benchmark (`WP-20`)**
  - *Implement:* Run the untouched `held_out/` synthetic suite **once** with zero subsequent threshold/prompt tuning (fix critical crashes/false accusations only, logging any fix transparently).
  - *Files/Modules:* `tests/scenarios/run_held_out.py`, `docs/engineering_log.md`.
  - *Doc refs:* `09` §1, `11` §3 (`WP-20`).

#### D. Technical decisions
- **No speculative micro-optimisations:** Only optimise stages proven dominant in `T-7.1` `latency.json` breakdowns; never enable unverified KV-cache reuse unless `harness repro` passes 100% (`04` §6).

#### E. Completion criteria (`M6` Gate)
1. Across all 6 sample candidates on T4: `start <= 300 s` internal target (`<= 600 s` official), `suggest`/`asked`/`record`/`notes`/`report` `P95 <= 10 s` (`<= 20 s` official), `rank` in seconds (`<= 600 s` official), Peak RAM `< 30 GB` (or `< 12 GB` if Colab), Peak VRAM `< 16 GB`.
2. `harness repro` exits `0` after final optimisation; held-out suite results recorded honestly.

#### F. Verification and testing
- **Organiser harness commands (T4 Linux/Docker/Kaggle):**
  - `python3 -m harness run` across `candidate_01`–`06`, `python3 -m harness repro`, `python3 -m harness rank`.
- **Hardware measurement commands (`REFERENCE.md`):**
  - `nvidia-smi --query-gpu=memory.used --format=csv`
  - `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` logged to `stderr`.

#### G. Deliverables
- Before/after benchmark tables & held-out evaluation logs in `docs/engineering_log.md`.

#### H. Risks and failure conditions
- **Risk:** Cold model load + `repo_intel` + `claims` approaches `600 s` on a large repo in Docker -> **Mitigation:** Ensure `240 s` soft deadline in `start()` triggers cleanly (`05` §5) and limit `MT-03`/`MT-05` calls.

#### I. Documentation updates
- Update `docs/engineering_log.md` (`DEL-2` benchmark table, held-out results).

---

### Phase 8 — Offline Packaging, Final Verification, `docs/` Check & Submission Readiness (`M7`)

#### A. Phase objective
- **Building:** Reproducible offline submission package (root `Dockerfile` built via `docker build -t submission .`, and/or Kaggle/Colab notebook with `run(AuthentIQCopilot())` last cell), clean-clone verification, final `DEL-2` latency report, and human-authored document readiness.
- **Why necessary:** Guarantees unattended evaluation under `--network none` with pinned dependencies, zero `starter-kit/` edits, and compliance with every disqualification rule (`DOC-1`, `CON-4`–`CON-8`).
- **Requirements:** `CON-1`–`CON-10`, `DEL-1`–`DEL-3`, `DOC-1`–`DOC-6`.
- **Modules:** Packaging (`Dockerfile` / `notebooks/`), full repo.

#### B. Prerequisites and dependencies
- **Prerequisites:** Phase 7 (`M6`) complete; chosen submission form (`D-M7`) confirmed.

#### C. Detailed implementation tasks

- **`T-8.1` Package offline Docker image (`Dockerfile` at repo root) and/or submission notebook**
  - *Implement:* For Docker: place `Dockerfile` at repo root, pin base image by tag + `@sha256:...` digest (`starter-kit/examples/docker/Dockerfile` pattern), install `git` + `RUN git config --system --add safe.directory '*'`, pin all Python packages (`==x.y.z`), bake pinned model GGUF (verified by SHA256) at build time, set `ENTRYPOINT ["python3", "-m", "ai_interviewer.harness_adapter.stdio_server"]`. For Notebook: ensure setup cells install pinned deps/model, and last cell is strictly `from harness import run; run(AuthentIQCopilot())` with zero arguments (`PROTOCOL.md`).
  - *Files/Modules:* `Dockerfile`, `notebooks/authentiq_submission.ipynb` (if notebook), `requirements.lock`.
  - *Edge cases:* Non-root `/data:ro` permissions, Docker mount `:` path check, `stdout` purity, clean exit within `10 s` on stdin EOF.
  - *Doc refs:* `02` `CON-4`–`CON-10`, `04` §7, `PROTOCOL.md`.

- **`T-8.2` Clean-clone offline end-to-end verification & final `DEL-2` report**
  - *Implement:* From a fresh clean `git clone`, build `docker build -t submission .`, run `python3 -m harness run --docker-image submission --gpus all` across `candidate_01`–`06` (`copilot` & `ai_only`), `harness check`, `harness repro`, and `harness rank` using `ranking/job_description.md`. Verify `starter-kit/` is 100% unmodified (`diff`/hash check). Produce final `DEL-2` latency, RAM, and VRAM report.
  - *Files/Modules:* `docs/latency_report.md` (or section in `docs/engineering_log.md`).
  - *Doc refs:* `09` §6, `11` §5 (`AC-O1`–`AC-O7`).

- **`T-8.3` Pending submission packaging check: `docs/` vs `doc/` (`OQ-10`)**
  - *Implement:* Keep `docs/` unchanged through implementation; at final submission packaging, confirm with the candidate whether `docs/` should be renamed/copied to `doc/` (per PDF `p.5`: *"organize all of them inside the doc folder"*) and verify no inflated or stale scratch files are shipped.
  - *Doc refs:* `02` `OQ-10`, `07` `D-001`.

- **`T-8.4` Supply raw measured tables/logs for candidate-authored `RESEARCH.md` & `SOLUTION.md`**
  - *Implement:* Export raw verified numbers (confusion matrices, heuristics table, `DEL-2` timings, RAM/VRAM, failure logs) in `docs/engineering_log.md` for the human candidate. **AI agent MUST NOT write, draft, edit, or rewrite `RESEARCH.md` or `SOLUTION.md` (`DOC-1`).**
  - *Doc refs:* `03` §11, `09` §6, `13` §3 Rule 2.

- **`T-8.5` Final Submission Pre-Flight Audit**
  - *Implement:* Verify all acceptance criteria (`AC-O1`–`AC-O7`), confirm `RESEARCH.md` and `SOLUTION.md` exist at repo root and meet `<= 2,500` words (or `<= 5,000` with top justification paragraph), confirm zero hosted API keys or runtime network calls, tag release.

#### D. Technical decisions
- **Docker primary vs Kaggle notebook:** *Recommended:* Prefer Docker (`30 GB RAM` parity, deterministic local `--network none` testing, zero setup-cell variance), keeping notebook wrapper synced only if submitting via Kaggle (`D-M7`).

#### E. Completion criteria (`M7` Gate — Submission-Ready)
1. Clean-clone `docker build -t submission .` (and/or notebook) runs unattended from start to finish with zero manual steps and zero network at runtime (`--network none`).
2. All 6 sample candidates + `ranking/job_description.md` pass `harness run` (`copilot` & `ai_only`), `check`, `repro`, and `rank` with `exit_code == 0`, `0` problems, `0` warnings, and all official time/memory limits satisfied.
3. `starter-kit/` unmodified; `DEL-2` latency/RAM/VRAM report complete; human-written `RESEARCH.md` and `SOLUTION.md` verified present within word limits; `docs/` vs `doc/` check resolved.

#### F. Verification and testing
- **Exact organiser harness commands (WSL2 + Docker + GPU):**
  - `docker build -t submission .`
  - `python3 -m harness run --docker-image submission --gpus all --candidate starter-kit/candidates/candidate_01 --script starter-kit/examples/scripts/demo_script.json` -> exit `0`
  - `python3 -m harness repro --docker-image submission --gpus all --candidate starter-kit/candidates/candidate_01 --script starter-kit/examples/scripts/demo_script.json` -> exit `0` (`identical: true`)
  - `python3 -m harness rank --docker-image submission --gpus all --runs <6 sample runs>` -> exit `0`

#### G. Deliverables
- Root `Dockerfile` (and/or `notebooks/`), `requirements.lock`, `docs/latency_report.md`, verified clean-clone run logs, human-written `RESEARCH.md` & `SOLUTION.md`.

#### H. Risks and failure conditions
- **Risk:** Docker image too large or slow to build -> **Mitigation:** Multi-stage slim Python base, bake only single chosen GGUF model, prune build caches (`rm -rf /var/lib/apt/lists/*`).
- **Risk:** Disqualification if `RESEARCH.md`/`SOLUTION.md` missing or AI-generated -> **Mitigation:** Strict human-only authorship (`DOC-1`).

#### I. Documentation updates
- Finalise `docs/engineering_log.md`, `14_TRACEABILITY_MATRIX.md` (actual evidence links), and final packaging check.

---

## 3. Differentiating Feature Evaluation (`10_DIFFERENTIATING_FEATURE.md`)

- **Feature:** Bounded Counterfactual Engineering Challenge (4 triggers `T1`–`T4` + aspect checklist).
- **Status:** **[DEFERRED]** until Phases 0–5 (`M0`–`M4`) and core trust testing (`T-6.1`–`T-6.4`) are complete and passing.
- **Prerequisites:** Working `repo_intel` (`T-2.3`–`T-2.4`), `planner` (`T-4.1`–`T-4.2`), `evaluator` (`T-4.4`), `judgment` (`T-5.1`), and proven `E-05` small-model reliability.
- **Introduction point:** `T-6.5` (end of Phase 6, only if `M5` core is green and schedule permits).
- **Expected hackathon value:** Strengthens `SUG-3` (hard to fake by reading code) and Level 4 (*extend/adapt to new constraints*) inside Interview (25 pts) & Final Report (10 pts), without any dedicated novelty points.
- **Implementation cost:** ~1 day for `T1`–`T2` (2–3 days for `T1`–`T4` + multi-solution tests).
- **Testing:** 3 distinct valid mechanisms accepted per template, code-contradicting adaptation caught, non-triggering repos (`tlawng-raft`, `pagesim`) silently omit it, `harness repro` & attack suites remain green.
- **Drop condition:** Drop immediately without hesitation if Phase 6 takes longer than planned, if `E-05` shows unreliable aspect grading, or if `< 4` days remain before submission. Mandatory requirements remain 100% achievable using core `QT-4` adaptation & `Option B` history probes.

---

## 4. Overall Project Milestones

| Milestone | Name | Key Deliverables | Verification Criteria | Dependencies | Mandatory Gate? |
|---|---|---|---|---|---|
| **M0** | Environment & Harness Verified | WSL2/Docker/T4 verified, scaffold, `E-01`–`E-04`, `D-M1`–`D-M7` | `MinimalCopilot` exits `0`; `E-01`–`E-04` logged on T4 | None | **Yes** |
| **M1** | Valid End-to-End Skeleton | `models`, `registry`, `llm_gateway`, `state_evidence`, `harness_adapter` + stubs | `harness run` (both modes), `check`, `repro`, `rank` exit `0` | M0 | **Yes** |
| **M2** | Repo Understanding & Verification | `ingest`, `repo_intel`, `claims`, `job`, `Brief` renderer | `start <= 300 s`, `0` brief problems/warnings across `candidate_01`–`06` | M1 | **Yes** |
| **M3** | Working Adaptive Interview | `planner`, `evaluator`, `suggest`/`asked`/`record` | `<= 10` turns, `<= 10 s` P95, `ai_only` stops via `question: null` | M2 | **Yes** |
| **M4** | Evidence-Backed Reports & Ranking | `judgment`, `notes`, `report`, pure `rank()` | `0` problems/warnings across all 6 samples + deterministic `rank` | M3 | **Yes** |
| **M5** | Security, Fairness & Reproducibility | Synthetic `dev`/`held_out` suites, attack/fairness tests, calibrated heuristics | `0` false accusations, `0` injection/ID diffs, `repro` exit `0` | M4 | **Yes** |
| **M6** | Model Optimisation & Performance | T4 profiling, bottleneck optimisation, single-shot held-out run | `start <= 300 s`, calls `P95 <= 10 s`, RAM `< 30 GB`, VRAM `< 16 GB` | M5 | **Yes** |
| **M7** | Final Submission Ready | Offline Docker/notebook, `DEL-2` report, `doc/` check, human `RESEARCH.md`/`SOLUTION.md` | Clean-clone offline `run`/`repro`/`rank` exit `0` + doc checks | M6 | **Yes** |

---

## 5. Timeline, Critical Path, Parallelism & Cut Order

### 5.1 Critical Path & Parallelism
- **Critical path:** `T-0.1` -> `T-0.3`/`T-0.4` (`E-01`–`E-04` T4 gate) -> `T-1.3`–`T-1.5` (`M1`) -> `T-2.2`/`T-2.3` (`repo_intel`) -> `T-3.1`–`T-3.4` (`M2`) -> `T-4.1`–`T-4.4` (`M3`) -> `T-5.1`–`T-5.3` (`M4`) -> `T-6.2`–`T-6.4` (`M5`) -> `T-7.1`–`T-7.3` (`M6`) -> `T-8.1`–`T-8.5` (`M7`).
- **Parallelisable work:**
  - While T4 access/benchmarks (`T-0.3`–`T-0.5`) run: build `T-1.1` (Pydantic models), `T-1.2` (registry), `T-1.4` (`state_evidence`), `T-1.5` (`harness_adapter` with mock LLM).
  - Phase 2: `ingest` (`T-2.1`) || `repo_intel` (`T-2.2`, `T-2.3`).
  - Phase 3: `claims` (`T-3.1`, `T-3.2`) || `job` (`T-3.3`).
  - Phase 4: `planner` (`T-4.1`) || `evaluator` (`T-4.3`).
  - Phase 5: `notes`/`report` (`T-5.2`) || standalone `rank()` (`T-5.3`).
  - **Human-only track (parallel across all phases):** Reading primary literature (`03`) and writing `RESEARCH.md` & `SOLUTION.md` (`DOC-1`–`DOC-6`).

### 5.2 Calendar Schedule Note & Prioritisation
- **Calendar status:** Actual submission deadline is **unconfirmed**, so exact calendar dates are intentionally omitted; use the effort estimates in Section 1 (~15–19 engineering days total) once the remaining days are confirmed.
- **Must-Have:** Phases 0–5, core security/fairness/repro in Phase 6 (`T-6.1`–`T-6.4`), Phase 7 baseline measurements & held-out check, Phase 8 packaging + `DEL-2` + human `RESEARCH.md`/`SOLUTION.md`.
- **Should-Have:** `T-7.2` secondary bottleneck optimisations, `E-06`/`E-07` challenger runtime checks.
- **Optional (Cut first):** (1) Bonus internet candidate-sourcing pipeline (`BON-1`–`BON-4`), (2) Counterfactual Challenge (`T-6.5` / `10`), (3) `MT-07` LLM ad-hoc checklist (fall back to lexical retrieval), (4) `E-06`/`E-07` challenger runs, (5) Explanation video (`DEL-4`).

---

## 6. Working With Antigravity During Implementation

When assigning tasks from [`16_IMPLEMENTATION_TASK_REGISTER.md`](16_IMPLEMENTATION_TASK_REGISTER.md) to Antigravity:

1. **Assign one task ID at a time** (e.g., *"Implement `T-1.4` (`state_evidence`) per `docs/15` and `docs/06`"*).
2. **Pre-edit inspection:** Agent must inspect existing code and relevant `starter-kit/` files before modifying anything; never rewrite unrelated modules.
3. **Immutable boundaries:** Never touch `starter-kit/`, `RESEARCH.md`, or `SOLUTION.md`; never leak non-JSON lines to `stdout`; never execute candidate repo code.
4. **Tests with every task:** Every task ends with unit/contract tests executed and recorded (commands + observed pass/fail counts) in `docs/engineering_log.md`.
5. **Change protocol:** If a task uncovers a flaw in an approved decision or contract, **stop**, document the impact + trade-offs, and get human sign-off before altering interfaces.
6. **Doc sync:** Update `docs/engineering_log.md` and `16_IMPLEMENTATION_TASK_REGISTER.md` status after each task; only update architecture docs if actual implementation contracts change.
