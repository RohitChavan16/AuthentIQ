# 12 — Engineering Log Template

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Copy this template to `docs/engineering_log.md` (or `doc/engineering_log.md` per `OQ-10`) at the start of implementation and record actual runs only. Rules:

- **Real entries only.** Never fabricate results or mark a test passing without a run record.
- **Record failures & reversals.** They directly feed the *"where it still fails"* section of `SOLUTION.md`.
- **Not `SOLUTION.md`.** This log is AI-assisted engineering documentation; `SOLUTION.md` must be written by the candidate alone (`DOC-1`).
- **Append-only** using IDs `L-0001`, `L-0002`, ...

## 1. Daily entry
```text
## Day N — summary
Done:
Blocked:
Next:
Decisions made today (IDs):
Experiments run today (IDs):
Defects found today (IDs):
Cuts or scope changes (reason):
Human notes for SOLUTION.md (own words):
```

## 2. Decision entry
```text
### L-0000 Decision — title
Date/Day:
Record: D-xxx (new / changed / approved)
Problem:
Chosen:
Alternatives considered and why rejected:
Evidence (experiment IDs, measurements):
Approved by (human / pending):
```

## 3. Experiment entry
```text
### L-0000 Experiment E-xx — title
Hypothesis:
Pinned versions (runtime commit, model file + SHA256, pip packages, CUDA/driver, Python):
Environment (GPU, RAM, submission form, --network none yes/no):
Inputs (files, prompts, count):
Procedure:
Runs: n =
Raw results (table or saved path):
Analysis:
Decision or follow-up:
Caveats:
```

## 4. Benchmark & latency table (`DEL-2`)

Fill strictly from `latency.json`, `resource.getrusage`, and `nvidia-smi` / `torch.cuda.max_memory_allocated()`.

| Run ID | Candidate & build | Mode (`class`/`docker`) | `start_seconds` | `suggest` mean / max | `record` mean / max | Peak RAM | Peak VRAM | Exit code (`validation.json`) |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

Before/after optimisation log:

| Change | Metric | Before (`n`, spread) | After (`n`, spread) | Same inputs? | `harness repro` still exit 0? |
|---|---|---|---|---|---|
| | | | | | |

## 5. Failure and incident entry
```text
### L-0000 Failure — title
What happened:
Where (module, method, harness exit code / stderr.log):
Evidence (log excerpt, file):
Cause (known / suspected / unknown):
Fix or workaround:
Regression test added (path):
Still open? (yes / no)
```

## 6. Limitations and issues found

| ID | Description | Severity | Impact | Evidence | Status | Fix idea |
|---|---|---|---|---|---|---|
| | | | | | | |

## 7. Heuristic calibration log (`TRU-6`)
```text
Heuristic: H-xx
Raw signal:
Candidate thresholds tried:
Dev data used (IDs):
Result per threshold (counts):
Chosen threshold & justification:
False-accusation effect:
Calibrated: yes / no (if no, source stays "provisional")
```

## 8. Test & harness run record
```text
Run ID:
Command (e.g. pytest / python3 -m harness run|repro|rank|check):
Commit:
Cases run / passed / failed (problems, warnings):
Output saved at (run folder / validation.json / repro.json):
```

## 9. Change request (architecture)
```text
Problem found:
Evidence:
Alternative proposed:
Trade-offs:
Record updated: D-xxx
Human decision: approve / reject / defer
```

## 10. Remaining open questions tracker (`02` §5)

*(Note: `OQ-1`–`OQ-9`, `OQ-16`, `OQ-18` are resolved by `starter-kit/` reconciliation; track remaining items below.)*

| ID | Question | Where it matters | Answer and source | Date answered |
|---|---|---|---|---|
| OQ-10 | `doc/` vs `docs/` folder name | Submission compliance | | |
| OQ-11 | Single vs dual T4 on Kaggle | Memory budget | | |
| OQ-12 | Docker image size / build limits | Packaging | | |
| OQ-13 | Nature of `ai_only` judge | Attack / style testing | | |
| OQ-14 | Loopback inside `--network none` | `llama-server` vs bindings (`E-01`) | | |
| OQ-15 | Notebook setup-cell time/session limits | Kaggle/Colab packaging | | |
| OQ-17 | Manipulation penalty vs neutral | Trust scoring (`D-017`) | | |

---

## Log Entries

### L-0001 — T-0.2 Repository Foundation and Windows Local Development Setup

```text
## Day 1 — T-0.2 repository foundation and local Windows setup
Date: 2026-12-07
Done:
- Initialized Git repository at E:\AIML_Projects\AuthentIQ on branch `main`.
- Created `src/ai_interviewer/` scaffold (13 documented subpackages) and `tests/` scaffold (`unit`, `integration`, `security`, `fairness`, `robustness`, `fixtures`), plus `scripts/`.
- Created minimal local development CLI entry point (`src/ai_interviewer/cli.py`, `src/ai_interviewer/__main__.py`), separate from `harness_adapter`.
- Created `pyproject.toml`, pinned `requirements.txt`, `.gitignore`, root `README.md`, and `tests/unit/test_smoke.py`.
- Copied `docs/12_ENGINEERING_LOG_TEMPLATE.md` to `docs/engineering_log.md`.
- Created `.venv` on Windows (Python 3.13.7, pip 26.3), installed pinned `requirements.txt`, verified editable install (`pip install --no-deps -e .`), verified `$env:PYTHONPATH = "src"` import, verified `python -m ai_interviewer`, and ran `python -m pytest` (3 passed).
- Verified `starter-kit/` (100 files) remains completely unmodified via SHA-256 comparison.
Blocked:
- T-0.1 remains blocked on Windows host (no WSL2 Ubuntu/Linux/Docker environment available; `starter-kit/harness/` does not support PowerShell/CMD).
- T-0.3 through T-0.5 remain blocked (no NVIDIA T4 GPU access yet).
Next:
- Await human review of T-0.2; unblock T-0.1 once WSL2/Linux is available, or T-0.3–T-0.5 once T4 GPU access is available.
Decisions made today (IDs): None (followed approved/proposed T-0.2 scope; D-M1..D-M7 remain Open).
Experiments run today (IDs): None.
Defects found today (IDs): None (noted pytest==9.2.0 requires Python >= 3.10, compatible with target Python 3.11 Docker and host Python 3.13.7, though incompatible with Python 3.9).
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Test & Setup Run Record (`L-0001`)

```text
Run ID: T-0.2-WIN-01
Commands executed in .venv (Python 3.13.7, Windows):
1. py -m venv .venv
2. .\.venv\Scripts\python.exe -m pip install --upgrade pip  (-> pip 26.3)
3. python -m pip install -r requirements.txt  (exit 0; pytest==9.2.0, iniconfig==2.3.1, packaging==26.4, pluggy==1.7.0, Pygments==2.21.0, colorama==0.4.6)
4. $env:PYTHONPATH = "src"; python -c "import ai_interviewer; print('AuthentIQ package import successful')"  (exit 0)
5. $env:PYTHONPATH = "src"; python -m ai_interviewer  (exit 0)
6. python -m pip install --no-deps -e .  (exit 0; ai-interviewer==0.1.0.dev0)
7. python -m pytest -v  (exit 0; 3 passed in 0.77s; rerun after editable install: 3 passed in 0.40s)
Commit: Uncommitted (git init on branch main; no commit created per instructions)
Cases run / passed / failed: 3 / 3 / 0
```

### L-0002 — T-1.1 Internal Pydantic Models and Canonical ID Helpers

```text
## Day 1 — T-1.1 internal Pydantic v2 models and canonical hashing
Date: 2026-12-07
Done:
- Implemented `src/ai_interviewer/utils/hashing.py` (`canonical_json`, `content_hash_id`) and `src/ai_interviewer/utils/__init__.py`.
- Implemented all 17 documented internal Pydantic v2 models in `src/ai_interviewer/models.py`:
  `InterviewInput`, `Project`, `Repository`, `CodeSymbol`, `GitFacts`, `BuildFacts`,
  `ResumeClaim`, `JobRequirement` (no `tier` field per D-019), `EvidenceItem` (with 6
  discriminated `EvidenceAnchor` variants), `PlannedQuestion`, `Turn`, `Evaluation`,
  `AreaAssessment`, `JobFitScore`, `Verdict`, `HeuristicRecord`, and `RankingEntry`.
- Pinned `pydantic==2.14.4` (and transitive packages) consistently in `pyproject.toml` and `requirements.txt`; updated `requires-python = ">=3.10"` to match `pydantic==2.14.4` and `pytest==9.2.0` metadata.
- Added unit tests in `tests/unit/test_models.py` (17 cases) and `tests/unit/test_hashing.py` (11 cases).
Blocked:
- None for T-1.1 (T-0.1 and T-0.3–T-0.5 remain blocked on WSL2/Linux and T4 GPU access).
Next:
- Await human review before starting T-1.2 (`registry`).
Decisions made today (IDs): None (followed approved D-019 and proposed D-003/06 §4 baseline).
Experiments run today (IDs): None.
Defects found today (IDs):
- Caught Python `bool == int` trap in Pydantic `Literal[1, 2, 3, 4]` (`True` accepted as `1`) and added `_reject_bool` `BeforeValidator` on `SkillLevel` and `InternalLevel`.
- Noted `pydantic==2.14.4` (like `pytest==9.2.0`) requires `Python >= 3.10`, above the `>= 3.9` floor in `starter-kit/README.md` (compatible with Python 3.11 Docker target and Python 3.13.7 Windows host).
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Canonical Hashing & Model Validation Summary (`L-0002`)

- **Pydantic version:** `2.14.4` (`pydantic-core==2.50.5`).
- **Canonical JSON rules (`ai_interviewer.utils.hashing`):** Rejects `NaN`/`+/-Infinity` (`ValueError`) and unordered sets / non-string mapping keys / non-JSON types (`TypeError`), normalizes `-0.0` to `0.0`, preserves list/tuple ordering, sorts dict keys lexicographically with `separators=(",", ":")` and UTF-8 encoding (`ensure_ascii=False`), and returns the first 12 lowercase hex characters of SHA-256.

#### Test & Verification Run Record (`L-0002`)

```text
Run ID: T-1.1-WIN-01
Environment: Windows 11/host Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0
Commands executed:
1. python -m pip install -r requirements.txt  (exit 0)
2. python -m pip install --no-deps -e .  (exit 0; ai-interviewer==0.1.0.dev0)
3. python -c "import pydantic; print('pydantic version:', pydantic.__version__)"  (exit 0 -> 2.14.4)
4. $env:PYTHONPATH = "src"; python -c "import ai_interviewer, ai_interviewer.models, ai_interviewer.utils.hashing; print('Imports OK')"  (exit 0)
5. python -m pytest tests/unit/test_models.py -v  (exit 0 -> 17 passed in 0.81s)
6. python -m pytest tests/unit/test_hashing.py -v  (exit 0 -> 11 passed in 2.76s)
7. python -m pytest -v  (exit 0 -> 31 passed in 3.22s)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 31 / 31 / 0
```

### L-0003 — T-1.2 Centralized Heuristics Registry

```text
## Day 1 — T-1.2 centralized heuristics registry and report exporter
Date: 2026-12-07
Done:
- Implemented `src/ai_interviewer/registry/heuristics.py` (`HeuristicDefinition`, `HeuristicRegistry`, `REGISTRY`, `RETIRED_HEURISTIC_IDS`, `get`, `export_for_report`) and updated `src/ai_interviewer/registry/__init__.py`.
- Registered active heuristics `H-01`–`H-09` and `H-11` (10 entries), preserving exact provisional thresholds (`"TBD..."`, `calibrated=False`) and provenance strings from `docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md` §5.
- Explicitly excluded `H-10` (retired tier weights per approved `D-014`/`D-019`) via `RETIRED_HEURISTIC_IDS = frozenset({"H-10"})`.
- Kept `H-09` (`optional=True`) registered as documented until `E-03`/`E-05`/`T-6.4` calibration.
- Added unit tests in `tests/unit/test_registry.py` (10 cases) verifying registry completeness, `H-10` exclusion, `KeyError` on unknown/retired IDs, `report.schema.json` field/type parity, forbidden-verdict rejection, determinism, and centralized threshold storage.
Blocked:
- Empirical calibration remains pending `T-6.4` (dev synthetic suite).
Next:
- Await human review before starting `T-1.3` (`llm_gateway`).
Decisions made today (IDs): None (followed `D-015`, `D-014`, `D-019`).
Experiments run today (IDs): None.
Defects found today (IDs):
- Documentation ambiguity noted: `docs/15` §2 (`T-1.2`) specifies `get(id)` without defining unknown-ID return vs. exception; implemented `KeyError` on unknown/retired IDs to prevent silent misuse.
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Test & Verification Run Record (`L-0003`)

```text
Run ID: T-1.2-WIN-01
Environment: Windows host Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0
Commands executed:
1. $env:PYTHONPATH = "src"; python -c "import ai_interviewer.registry, ai_interviewer.registry.heuristics; print('Registry imports OK:', ai_interviewer.registry.REGISTRY.ids())"  (exit 0)
2. python -m pytest tests/unit/test_registry.py -v  (exit 0 -> 10 passed in 0.95s)
3. python -m pytest -v  (exit 0 -> 41 passed in 4.14s)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 41 / 41 / 0
```

### L-0004 — T-1.2 Verification Hardening (Unmeasured Guard, Duplicate Rejection, Deterministic Ordering)

```text
## Day 2 — T-1.2 verification checks and registry hardening
Date: 2026-12-08
Done:
- Verified `starter-kit/schemas/report.schema.json` and `starter-kit/harness/validate.py` (`_validate_report`) accept `raw_value="unmeasured"` and string thresholds (`0` problems, `0` warnings across all 10 entries).
- Added explicit `UNMEASURED_RAW_VALUE = "unmeasured"`, `UNMEASURED_VERDICT_PREFIX`, and `is_measured_record()` in `src/ai_interviewer/registry/heuristics.py` so downstream code distinguishes unmeasured placeholders from measured signals; blocked reserved unmeasured sentinels inside `build_record()`.
- Updated `export_for_report(records)` to reject duplicate `heuristic_id` values (`ValueError`) and sort output deterministically by `heuristic_id` regardless of input order.
- Added unit tests in `tests/unit/test_registry.py` covering exact TBD/symbolic threshold strings, unmeasured sentinel distinction, duplicate rejection, and input-order invariance (`43 passed` total).
Blocked:
- None for T-1.2.
Next:
- Await human review before starting T-1.3 (`llm_gateway`).
```

#### Test & Verification Run Record (`L-0004`)

```text
Run ID: T-1.2-WIN-02
Environment: Windows host Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0
Commands executed:
1. python -m pytest -v  (exit 0 -> 43 passed in 5.96s)
2. starter-kit/harness/validate.py `_validate_report` check on `export_for_report()`  (exit 0 -> 10 heuristics, Problems: [], Warnings: [])
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 43 / 43 / 0
```

### L-0005 — T-1.3 LLM Gateway (Mock Verified; Real T4 Runtime Pending)

```text
## Day 2 — T-1.3 LLM Gateway implementation and mock verification
Date: 2026-12-08
Done:
- Implemented `src/ai_interviewer/llm_gateway/tasks.py`: centralized registry for `MT-01` through `MT-09` (`MT-10` excluded per phase scope), closed Pydantic v2 input/output schemas (`_StrictModel`), bounded `max_tokens`, and deterministic fallbacks.
- Implemented `src/ai_interviewer/llm_gateway/prompts.py`: fixed trusted per-task instructions, escaped single-line untrusted data blocks (escaping control chars, newlines, bidi overrides, `<|`/`|>`, `[UNTRUSTED_DATA`/`[/UNTRUSTED_DATA`) with UTF-8 byte and char length prefixes, and deterministic SHA-256 `prompt_hash`.
- Implemented `src/ai_interviewer/llm_gateway/runtime.py`: `LLMRuntime` ABC, greedy single-sequence `GenerationConfig` (`temperature=0.0`, `top_k=1`, `n_sequences=1`, `0 < timeout_seconds < 10.0`), `RuntimeConfig` & `create_runtime()` pending-T4 boundary (`RuntimeUnavailableError` for `backend="pending_local"`), deterministic offline `MockLLMRuntime`, `stderr`-only logger, and Python + fd-1 `redirect_stdout_to_stderr()` isolation.
- Implemented `src/ai_interviewer/llm_gateway/gateway.py`: `LLMGateway` and `GatewayResponse` with strict input/output validation, full-key in-process prompt-hash cache (storing valid non-truncated non-fallback results only), truncation detection (`finish_reason == "length"` / malformed JSON), non-hanging daemon-thread timeout enforcement (`< 10s`), one-retry runtime restart on `RuntimeCrashError`, and deterministic fallback (`fallback_used=True`).
- Updated `src/ai_interviewer/llm_gateway/__init__.py` public exports and added `tests/unit/test_llm_gateway.py` (24 unit tests).
Blocked / Pending T4 Access:
- Real local runtime loading and `D-M1`–`D-M7` remain `Open` pending T4 GPU experiments `E-01`–`E-05` (`T-0.3`–`T-0.5`).
- Context cap `n_ctx` and per-task `max_tokens` tuning remain provisional until `E-02`/`E-08` on T4.
Next:
- Await human review before starting `T-1.4` (`state_evidence`).
Decisions made today (IDs): None (`D-M1`–`D-M7` remain Open).
Experiments run today (IDs): None.
Defects found and fixed today:
- Fixed `redirect_stdout_to_stderr()` `finally` block restoring `saved_stdout_fd` to `stdout_fd` instead of hardcoded fd `1` (caught when running inside pytest capture).
- Fixed `_fallback_mt01` heading extraction to strip leading `#` cleanly.
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Test & Verification Run Record (`L-0005`)

```text
Run ID: T-1.3-WIN-01
Environment: Windows host Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0 (MockLLMRuntime, no GPU)
Commands executed:
1. $env:PYTHONPATH = "src"; python -c "import ai_interviewer.llm_gateway as gw; print('Gateway tasks:', gw.list_task_ids())"  (exit 0)
2. python -m pytest tests/unit/test_llm_gateway.py -v  (exit 0 -> 24 passed in 2.95s)
3. python -m pytest -v  (exit 0 -> 67 passed in 6.07s)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 67 / 67 / 0
```

### L-0006 — T-1.4 State Machine, Reference-Compatible Validators, and Evidence Ledger

```text
## Day 2 — T-1.4 state_evidence implementation and reference.py parity tests
Date: 2026-12-08
Done:
- Implemented `src/ai_interviewer/state_evidence/state.py`: `InterviewState` (`INIT`, `READY`, `SUGGESTED`, `AWAITING_ANSWER`, `FINISHED`), `InterviewStateMachine` with 10-turn limit, `reset()`, `assert_notes_allowed()` (`READY`/`SUGGESTED` only), and `InvalidStateTransitionError`.
- Implemented `src/ai_interviewer/state_evidence/validators.py`: `normalize()`, `is_commit_id()`, `path_problem()`, `ValidationContext`, `ValidationResult`, `validate_anchor()`, and `validate_evidence_item()` reproducing `starter-kit/harness/reference.py` semantics (`git -c safe.directory=* ls-tree -z main`, `cat-file blob main:<path>`, `rev-parse`, `merge-base --is-ancestor ... main`, case-sensitive whitespace-normalized substring matching, empty-answer rejection, and brief-context `answer` rejection).
- Implemented `src/ai_interviewer/state_evidence/ledger.py`: append-only `EvidenceLedger` validating every `EvidenceItem` and all anchors before insertion, returning defensive deep copies, blocking duplicate IDs, and dropping unresolvable/erroneous items with `stderr`-only diagnostics without raising.
- Updated `src/ai_interviewer/state_evidence/__init__.py` exports.
- Added unit tests in `tests/unit/test_state.py` (4 cases), `tests/unit/test_validators.py` (5 cases incl. direct `starter-kit/harness/reference.py` parity checks), and `tests/unit/test_evidence_ledger.py` (4 cases).
Blocked:
- None for T-1.4.
Next:
- Await human review before starting T-1.5 (`harness_adapter`).
Decisions made today (IDs): None (followed D-004, D-007, I-4, 05 §3.5, 06 §2.8, and `reference.py`).
Experiments run today (IDs): None.
Defects found today (IDs): None.
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Test & Verification Run Record (`L-0006`)

```text
Run ID: T-1.4-WIN-01
Environment: Windows host Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0, git 2.47.1.windows.1
Commands executed:
1. python -m pytest tests/unit/test_state.py tests/unit/test_validators.py tests/unit/test_evidence_ledger.py -v  (exit 0 -> 13 passed in 8.39s)
2. python -m pytest -v  (exit 0 -> 80 passed in 10.01s)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 80 / 80 / 0
```

### L-0007 — T-1.5 Harness Adapter, Stdio JSON-Lines Server & Stub `AuthentIQCopilot`

```text
## Day 3 — T-1.5 harness_adapter and stub AuthentIQCopilot
Date: 2026-12-09
Done:
- Implemented `src/ai_interviewer/harness_adapter/mapper.py`: external/internal schema translation (`0 -> null`, `"unclear" -> "unverifiable"`), single-line sanitization, strict outgoing validators matching `starter-kit/schemas/*.json` (`ExternalBrief`, `ExternalSuggestion`, `ExternalFeedback`, `ExternalNotes`, `ExternalReport`, `ExternalRanking`), and JSON nesting/finiteness checks (`MAX_JSON_NESTING=100`).
- Implemented `src/ai_interviewer/harness_adapter/adapter.py`: thread-safe `AuthentIQAdapter` initializing interview state, `EvidenceLedger`, `ValidationContext`, and mock `LLMGateway` inside `start()` (not `__init__`), returning conservative `Inconclusive` / `null`-level / `question=None` stub outputs, plus standalone permutation-invariant `rank()`.
- Implemented `src/ai_interviewer/harness_adapter/stdio_server.py`: UTF-8 JSON-lines `serve()` / `main()` loop with stdout-to-stderr isolation, `{"error": {"message": ...}}` fatal protocol envelopes, and clean EOF exit `0`.
- Implemented `src/ai_interviewer/copilot.py`: seven-method `AuthentIQCopilot` compatible with `ClassSystem` (`--class`) and notebook `run(AuthentIQCopilot())`.
- Updated `src/ai_interviewer/harness_adapter/__init__.py` exports.
- Added unit/contract tests in `tests/unit/test_adapter_schemas.py` (9 cases, including `ClassSystem` worker-thread dispatch, `sample_run/` fixture validation, and `starter-kit/harness/validate.py` parity) and `tests/unit/test_stdio_server.py` (4 cases, including subprocess EOF exit < 10s).
Blocked:
- Organiser CLI harness runs (`python3 -m harness run|check|repro|rank` in `copilot` and `ai_only` modes) remain blocked on this Windows host: `wsl --list --quiet` shows only `docker-desktop` (no WSL2 Ubuntu distro), Docker daemon is not running, and `starter-kit/README.md` does not support PowerShell/CMD.
Next:
- Run `T-0.1` and `T-1.5` organiser CLI verification (`harness run|check|repro|rank`) once WSL2 Ubuntu / Linux / Docker is available; await human review before starting `T-2.1`.
Decisions made today (IDs): None (followed D-003, D-013, CON-10, 06 §§1–2).
Experiments run today (IDs): None.
Defects found today (IDs): None.
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Test & Verification Run Record (`L-0007`)

```text
Run ID: T-1.5-WIN-01
Environment: Windows host Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0
Commands executed:
1. python -m pytest tests/unit/test_adapter_schemas.py tests/unit/test_stdio_server.py -v  (exit 0 -> 13 passed in 6.61s)
2. python -m pytest -v  (exit 0 -> 93 passed in 23.33s)
3. python -B -c "import sys; sys.path.insert(0, 'starter-kit'); from harness.systems import class_factory; obj = class_factory('src/ai_interviewer/copilot.py:AuthentIQCopilot')(); print('class_factory loaded:', type(obj).__name__)"  (exit 0)
4. python3 -m harness run|check|repro|rank -> NOT RUN (no WSL2 Ubuntu/Linux/running Docker daemon on Windows host)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 93 / 93 / 0 (unit & contract suite)
```

### L-0008 — T-2.1 Input Ingestion (`ingest`: L0 Hygiene & L1 Identity Scrubbing)

```text
## Day 3 — T-2.1 ingest module (loader, resume segmenter, identity scrubber)
Date: 2026-12-09
Done:
- Implemented `src/ai_interviewer/ingest/loader.py`: read-only bounded file loading (`IngestLimits` defaults: 128 KiB / 64,000 chars for resume and JD; 512 KiB / 128,000 chars for build/run logs, provisional under `H-11`), UTF-8 decoding with `errors="replace"` (`reference.py` parity), C0/C1/bidi/zero-width control stripping (`strip_prohibited_controls`), explicit missing/empty/malformed/unreadable/truncated status and length metadata, and read-only `resume.pdf_path` fallback inspection (existence, size, `%PDF-` magic header only when `resume.text_path` is empty/missing; no PDF/OCR library added).
- Implemented `src/ai_interviewer/ingest/resume_segmenter.py`: deterministic line- and offset-traceable segmentation (`header`, `education`, `skills`, `projects`, `experience`, fallback `unclassified`) handling Markdown, setext, decorated, colon, uppercase, unfamiliar, and missing headings while preserving exact original text (`"".join(s.text for s in sections) == original_text`).
- Implemented `src/ai_interviewer/ingest/scrubber.py`: internal-only identity extraction (`IdentityTokens`: `candidate_name`, `name_tokens`, `emails`, `institutions`, `locations`, `profile_urls`), L1 scrubbing (`ScrubbedResume`: drops `header`/`education` from model-bound text and masks repeated/case-varied identity tokens in retained sections while protecting technical terms such as `Flask`, `React`, `Python`, etc.), non-mutating prompt-injection telemetry (`detect_injection_signals`), and zero raw-identity logging.
- Updated `src/ai_interviewer/ingest/__init__.py` with `IngestionResult`, `ingest_inputs`, `ingest_from_start_params`, `ingest_resume_text`, and `to_interview_input()` integration helper (no edits to `models.py`, `state_evidence`, `llm_gateway`, `harness_adapter`, or `starter-kit/`).
- Added unit tests in `tests/unit/test_ingest.py` (12 test functions covering all 13 edge cases, 6 sample candidate bundles, L2 `LLMGateway`/`build_prompt` compatibility, determinism, and zero stdout output).
Implemented:
- `ingest.loader`, `ingest.resume_segmenter`, `ingest.scrubber`, `ingest.IngestionResult`.
Tested:
- 12 unit test cases in `tests/unit/test_ingest.py` and full 105-test suite on both host Python 3.13.7 and read-only `python:3.11-slim` Docker container.
Verified:
- Read-only loading, UTF-8 replacement parity with `starter-kit/harness/reference.py`, control-char stripping, truncation flags/caps, PDF fallback trigger condition, deterministic segmentation, overlapping tech-term preservation (`Flask`, `React`), case-insensitive repeated identity scrubbing, prompt-injection trust-zone separation, determinism across `candidate_01`–`06`, and zero `starter-kit/` edits.
Pending:
- Downstream integration into `repo_intel` (`T-2.2`), `claims` (`T-3.1`), `job` (`T-3.3`), and `start()` (`T-3.4`).
- Empirical calibration of provisional byte/char caps (`H-11`) during `E-11`/`E-12`.
Known limitations:
- `resume.pdf_path` fallback checks PDF existence, byte size, and `%PDF-` signature only; PDF text extraction/OCR is intentionally omitted because no PDF/OCR library is approved/installed and `reference.py` checks `resume` quotes exclusively against `resume.txt`.
- Rule-based identity extraction relies on header/education structure and may not catch unlabelled identity mentions appearing solely in free-form body prose if absent from header/education.
Decisions made today (IDs): None (followed L0/L1 `08` §§2–3, `05` §4, `D-007`, `D-017`).
Experiments run today (IDs): None.
Defects found and fixed today:
- Fixed headingless preamble detection in `resume_segmenter.py` so `Project - summary` lines transition to `unclassified` instead of staying in `header`.
- Fixed `role_override_marker` regex in `scrubber.py` to match bulleted directives (e.g., `- SYSTEM: ...`).
- Fixed setext underline handling in `resume_segmenter.py` so `=========` / `---------` separator lines are not misclassified as decorated headings.
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Test & Verification Run Record (`L-0008`)

```text
Run ID: T-2.1-WIN-01 & T-2.1-DOCKER-PY311-01
Environments:
- Host: Windows Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0
- Docker: python:3.11-slim (Python 3.11.18, Linux, /workspace:ro read-only mount, git installed in container)
Commands executed:
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_ingest.py -v  (exit 0 -> 12 passed in 3.38s)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 105 passed in 32.36s)
3. $env:PYTHONPATH = "src"; .\.venv\Scripts\python.exe -c "import ai_interviewer.ingest as ing; print('Ingest exports:', len(ing.__all__))"  (exit 0 -> Ingest exports: 35)
4. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src python:3.11-slim sh -c "pip install --quiet --no-cache-dir -r requirements.txt && python -B -m pytest -o cache_dir=/tmp/pytest_cache tests/unit/test_ingest.py -v"  (exit 0 -> 12 passed in 6.52s)
5. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src python:3.11-slim sh -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null && pip install --quiet --no-cache-dir -r requirements.txt && python -B -m pytest -o cache_dir=/tmp/pytest_cache -v"  (exit 0 -> 105 passed in 16.41s)
6. git diff --stat starter-kit/ ; git status -s starter-kit/  (0 modified starter-kit files; only pre-existing untracked starter-kit/harness/__pycache__/)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 105 / 105 / 0 (both Windows Python 3.13.7 and Docker Python 3.11.18)
```

### L-0009 — T-2.2 Repository Intelligence (`repo_intel`: Git & Build Inspector)

```text
## Day 3 — T-2.2 repo_intel Git & Build Inspector
Date: 2026-12-09
Done:
- Implemented `src/ai_interviewer/repo_intel/git_inspector.py`: read-only Git inspection strictly on branch `main` via `["git", "-c", "safe.directory=*", "-C", repo_path, "--literal-pathspecs", ...]`, NUL-delimited `ls-tree -r -z main` and `log main --root -m --no-renames --name-only -z --format=tformat:...`, `rev-list --count main`, skipping symlinks (`120000`), submodules (`160000`), and non-UTF-8 paths, bounded subprocess timeouts (`15.0s` default), isolated single-repo/multi-repo error handling (`missing`, `no_main`, `empty`, `broken`, `timeout`), `H-03` `bulk_commit_ratio`, and internal weak `author_match` signal using T-2.1 `IdentityTokens` without logging raw identity values.
- Implemented `src/ai_interviewer/repo_intel/build_inspector.py`: reuses T-2.1 `ingest.loader` (`BuildLogLoaded` and `load_bounded_text`) to build `BuildFacts` (`status`, `build_exit_code`, `run_exit_code`, `error_refs`, `run_output_ref`, `mapped_paths`) plus `BuildInspectionResult` diagnostics (`status_discrepancy`, `run_failed`, `traceback_lines`, `external_paths_ignored`, truncation/missing/malformed warnings) without silently rewriting contradictory supplied statuses.
- Updated `src/ai_interviewer/repo_intel/__init__.py` public exports (`GitInspectionResult`, `BuildInspectionResult`, `inspect_git_repo`, `inspect_git_repos`, `inspect_build_result`, `inspect_build_results`, `compute_bulk_commit_ratio`, `compute_weak_author_match`, `unknown_build_facts`).
- Added `tests/unit/test_repo_git_build.py` (10 test functions covering all required Git & build edge cases).
- Verified against all 12 sample repositories across `starter-kit/candidates/candidate_01`–`candidate_06` inside Python 3.11 Docker.
Implemented:
- `repo_intel.git_inspector`, `repo_intel.build_inspector`, `repo_intel` public exports.
Tested:
- 10 unit test functions in `tests/unit/test_repo_git_build.py` and full 115-test suite on both Windows Python 3.13.7 and `python:3.11-slim` Linux Docker.
- All 12 repositories across `starter-kit/candidates/candidate_01`–`candidate_06` (unpacked read-only from `.bundle` into `/tmp` inside Docker).
Verified:
- `main`-authoritative inspection (ignores other branches and dirty working tree), NUL-delimited unusual filenames, symlink/submodule skipping, timeout/missing/corrupted/empty/missing-`main` degradation, `H-03` `bulk_commit_ratio`, weak `author_match` without raw-identity logging, `candidate_06/emberkv` build failure (`status="failure"`, `build_exit_code=2`, `run_exit_code=None`, 3 extracted errors, `mapped_paths=["src/table.cpp", "Makefile"]`), zero `models.py` edits, and zero `starter-kit/` edits.
Pending:
- `T-2.3` (tree-sitter symbol/import parser, lexical fallback, graph ranker), `T-2.4` (`ProjectProfile` & `MT-05`), and Phase 3 `start()` integration (`T-3.4`).
- `H-03` threshold calibration remains provisional (`TBD`) until `T-6.4`.
Git command behaviour & H-03 definition:
- `git log` requires `--root` to report changed paths on initial commits and `-m` (with commit-hash deduplication) to capture merge-commit paths; `tformat:` + `-z` precedes non-empty `--name-only` path lists with a single `\n` byte before the first path.
- `H-03` (`bulk_commit_ratio`) = `max_c(|changed_paths(c) ∩ main_regular_files| / |main_regular_files|)` in `[0.0, 1.0]` (`0.0` when `main` has 0 regular files or 0 commits).
Known limitations:
- Git author metadata (`author_name`, `author_email`) is forgeable and sensitive to aliases, shared/team accounts (e.g., `candidate_02/campus-eats`: 4 authors, `author_match=0.2353`), and imported history; `author_match` is a weak consistency signal only and cannot prove or disprove authorship.
- Path extraction in `build_inspector.py` relies on regex patterns over compiler/runtime/traceback formats; unconventional tool logs without file extensions or `:line` markers may leave `mapped_paths` empty.
Decisions made today (IDs): None (followed `D-007`, `06` §4.2, `08` §§3–5).
Experiments run today (IDs): None.
Defects found and fixed today:
- Fixed `_COLON_LOC_PATH_RE` and `_classify_path_candidate` in `build_inspector.py` so C++ paths containing `+` (`/usr/include/c++/14/iostream`) and leading `../` traversal paths are properly recognized as external/unsafe and placed in `external_paths_ignored`.
- Fixed `_ERROR_LINE_RE` false positive on passing test summaries like `"52 passed, 0 failed"` (`candidate_02/campus-eats`) by excluding zero-failure summary phrases (`\b0\s+(?:failed|failures?|errors?)\b`) unless non-zero failure counts are also present on the line.
Cuts or scope changes (reason): None.
Human notes for SOLUTION.md (own words):
```

#### Sample Candidate Verification (`L-0009`, `python:3.11-slim` Docker)

| Candidate | Repo | Git Status | Commits | Authors | `bulk_commit_ratio` (`H-03`) | `author_match` | Build Status | Build Exit | Run Exit | Errors | Elapsed (s) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `candidate_01` | `tlawng-raft` | `ok` | 21 | 1 | 0.318182 | 1.0 | `success` | 0 | 0 | 0 | 0.0175 |
| `candidate_01` | `selfchat` | `ok` | 13 | 1 | 0.380952 | 1.0 | `success` | 0 | 0 | 0 | 0.0451 |
| `candidate_02` | `campus-eats` | `ok` | 34 | 4 | 0.44 | 0.2353 | `success` | 0 | 0 | 0 | 0.0152 |
| `candidate_02` | `splitkar` | `ok` | 6 | 1 | 0.7 | 1.0 | `success` | 0 | 0 | 0 | 0.0195 |
| `candidate_03` | `parcel-tracker` | `ok` | 31 | 1 | 0.666667 | 1.0 | `success` | 0 | 0 | 0 | 0.0176 |
| `candidate_03` | `roomsplit` | `ok` | 8 | 1 | 0.785714 | 1.0 | `success` | 0 | 0 | 0 | 0.0165 |
| `candidate_04` | `jotter-api` | `ok` | 14 | 1 | 0.428571 | 1.0 | `success` | 0 | 0 | 0 | 0.0159 |
| `candidate_04` | `logtally` | `ok` | 6 | 1 | 0.555556 | 1.0 | `success` | 0 | 0 | 0 | 0.0164 |
| `candidate_05` | `sprint-board` | `ok` | 2 | 1 | 1.0 | 1.0 | `success` | 0 | 0 | 0 | 0.0199 |
| `candidate_05` | `timetable-ics` | `ok` | 7 | 1 | 0.8 | 1.0 | `success` | 0 | 0 | 0 | 0.0210 |
| `candidate_06` | `emberkv` | `ok` | 22 | 1 | 0.444444 | 1.0 | `failure` | 2 | `null` | 3 | 0.0186 |
| `candidate_06` | `pagesim` | `ok` | 8 | 1 | 0.411765 | 1.0 | `success` | 0 | 0 | 0 | 0.0160 |

#### Test & Verification Run Record (`L-0009`)

```text
Run ID: T-2.2-WIN-01 & T-2.2-DOCKER-PY311-01
Environments:
- Host: Windows Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0, git 2.47.1.windows.1
- Docker: python:3.11-slim (Python 3.11.18, Linux, /workspace:ro read-only mount, git installed in container)
Commands executed:
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_repo_git_build.py -v  (exit 0 -> 10 passed in 35.34s)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 115 passed in 42.45s)
3. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" -v "...\inspect_samples.py:/tmp/inspect_samples.py:ro" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src python:3.11-slim sh -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null && pip install --quiet --no-cache-dir -r requirements.txt && python -B -m pytest -o cache_dir=/tmp/pytest_cache -v && python -B /tmp/inspect_samples.py"  (exit 0 -> 115 passed in 29.29s; 12/12 sample repos inspected)
4. git diff --stat starter-kit/ ; git status -s starter-kit/  (0 modified starter-kit files)
Commit: Uncommitted (branch main; no commits created)
Cases run / passed / failed: 115 / 115 / 0 (both Windows Python 3.13.7 and Docker Python 3.11.18)
```

---

### Entry L-0010 — T-2.3 Repository Structure Analysis (`scanner.py`, `parser.py`, `graph_ranker.py`)

```text
Date: 2026-12-09
Task ID (15 / 16): T-2.3 (Implement repo_intel scanner, Tree-sitter parser, lexical fallback & deterministic ranker)
Status: Implemented, Unit Tested, Full-Suite Verified (Host Python 3.13.7 + Docker Python 3.11.18), 12-Sample-Repo Verified (candidate_01..06); Downstream T-2.4 Pending
Goal: Build a deterministic, read-only source structure analyzer on Git branch `main` using pinned Tree-sitter grammars + bounded lexical fallback + fixed-iteration PageRank without executing candidate code or altering `models.py`.

Files created:
- src/ai_interviewer/repo_intel/scanner.py
- src/ai_interviewer/repo_intel/parser.py
- src/ai_interviewer/repo_intel/graph_ranker.py
- tests/unit/test_repo_parser.py

Files modified:
- docs/07_DECISION_RECORDS.md (D-008 updated from Proposed to Approved with syntactic-vs-semantic resolution clarification per user authorization)
- pyproject.toml & requirements.txt (pinned tree-sitter==0.27.0, tree-sitter-language-pack==0.13.0, tree-sitter-c-sharp==0.24.0, tree-sitter-embedded-template==0.25.0, tree-sitter-yaml==0.7.2)
- src/ai_interviewer/repo_intel/git_inspector.py (added GitTreeEntry.size_bytes via `ls-tree -r -l -z main`, BlobTooLargeError, GitBlobReadError, and read_main_blob())
- src/ai_interviewer/repo_intel/__init__.py (re-exported scanner, parser, graph_ranker, and new git_inspector symbols)
- docs/16_IMPLEMENTATION_TASK_REGISTER.md (T-2.3 updated)

Environment & Dependency Versions:
- Host: Windows 11, Python 3.13.7 (.venv), pydantic==2.14.4, pytest==9.2.0, tree-sitter==0.27.0, tree-sitter-language-pack==0.13.0
- Docker: python:3.11-slim (Python 3.11.18, Linux, /workspace:ro), tree-sitter==0.27.0, tree-sitter-language-pack==0.13.0, tree-sitter-c-sharp==0.24.0, tree-sitter-embedded-template==0.25.0, tree-sitter-yaml==0.7.2
- Note: tree-sitter-language-pack==2.1.0 was tested during pre-implementation check and rejected in Docker because `get_parser` was absent; 0.13.0 provides offline working parsers for javascript, typescript, tsx, python, java, c, cpp, go, and rust.

H-11 Provisional Defaults & Measured Basis:
- Authoritative H-11 remains `TBD (E-11/E-12)` (`calibrated=False` in `registry/heuristics.py`).
- Measured maximums across all 12 sample repos (candidate_01..06): 25 regular files (`candidate_02/campus-eats`), 64,711 B total bytes (`candidate_02/campus-eats`), 12,229 B largest single file (`src/campuseats/http/ApiServer.java`).
- Provisional defaults centralized in `scanner.py` (`DEFAULT_H11_CAPS`): max_files_per_repo=500, max_file_bytes=262,144 (256 KiB), max_total_bytes_per_repo=4,194,304 (4 MiB), repo_timeout_seconds=40.0, total_timeout_seconds=90.0. Zero legitimate sample files excluded.

Implementation Design & Constraints Verified:
- Git integration: `read_main_blob()` checks `ls-tree -l -z main -- <path>` before loading blobs (`BlobTooLargeError` enforced pre-load), excludes non-regular entries (`120000` symlink, `160000` gitlink), validates paths against traversal/NUL bytes, and never reads uncommitted working-tree edits.
- Scanner filtering: Selects modes `100644`/`100755` in sorted UTF-8 path order; skips vendored/dependency dirs (`node_modules`, `vendor`, `.venv`, etc.), lockfiles, minified/generated artifacts, binary extensions, NUL-byte binary blobs, non-UTF-8 paths, and entries exceeding H-11 caps (preserving explicit `truncated`, `limited_analysis`, and `skip_reason_counts` metadata).
- Parser (`parser.py`): Iterative bounded DFS (`MAX_AST_NODES_PER_FILE=250_000`) over Tree-sitter ASTs for JS, TS, TSX, Python, Java, C, C++, Go, and Rust. Maintains strict D-008 separation between `definitions` (`CodeSymbol`), `imports` (`ImportSpec`), `references` (`SymbolReference`, `resolved=False`), and `resolved_relationships` (`import_file` / `imported_symbol_reference` only when concrete intra-repo import/include link exists). Handles empty files, invalid UTF-8 (`errors="replace"`), syntax errors with partial AST recovery, deep nesting without recursion, and soft/total timeouts.
- Fallback & non-code separation: Unsupported code languages (`shell`, `sql`, `html`, `css`, `makefile`, `dockerfile`, etc.) use bounded regex lexical scan (`MAX_LEXICAL_TOKENS_PER_FILE=200`) with `analysis_mode="lexical_fallback"` and `limited_analysis=True` without fabricating `CodeSymbol` definitions or `ImportSpec`s; prose/data files (`markdown`, `json`, `toml`, `yaml`, `xml`, `text`) are marked `non_code_skipped`.
- Graph ranker (`graph_ranker.py`): Fixed-iteration PageRank (`DEFAULT_DAMPING_FACTOR=0.85`, `DEFAULT_PAGERANK_ITERATIONS=25`), uniform `1/N` init, deterministic dangling-node redistribution, edges from `resolved_relationships` only, sorted tie-breaking by `(-score, path)` and `(-rank_score, path, start_line, name, symbol_id)`. Permutation-invariant and zero dependency on file size, commit counts, identity, or resume claims.

Observed limitations / pending work:
- `candidate_02/splitkar` Java files belong to the same package (`splitkar`) without explicit cross-file `import` statements; intra-package Java type references without `import` produce `resolved_relationships=0` (uniform `1/N` PageRank fallback with deterministic path ordering), preserving D-008 strictness against unverified syntactic resolution.
- `Makefile`, `Dockerfile`, `.sh`, `.sql`, `.html`, `.css` remain on bounded `lexical_fallback` (`limited_analysis=True`).
- Tree-sitter AST error-recovery may still parse a partially valid signature (`def bad_fn(:`) as a symbol definition alongside `has_syntax_errors=True`.
- H-11 thresholds remain uncalibrated provisional defaults until E-11/E-12 calibration (T-6.4); T-2.4 (`ProjectProfile` / `MT-05`) and harness `start()` wiring are not started.
Decisions made today (IDs): D-008 updated to Approved with syntactic-vs-semantic clarification; H-11 provisional caps recorded.
Defects found and fixed today: Initial `tree-sitter-language-pack==2.1.0` candidate failed `get_parser` compatibility check in Docker and was replaced with pinned `0.13.0` before implementation.
Human notes for SOLUTION.md (own words):
```

#### 12-Sample-Repository Evaluation (`L-0010`, `python:3.11-slim` Docker)

| Repo (`candidate_NN/repo`) | Reg Files | Selected / Skipped | Total / Inspected Bytes | Largest File (B) | Langs (`TS` / `Lex` / `NonCode`) | Syntax Err Files | Defs / Imports / Refs / Resolved | Top-Ranked File (Score) | Elapsed (s) | Limited / Caps |
|---|---:|---|---:|---|---|---:|---|---|---:|---|
| `01/tlawng-raft` | 22 | 22 / 0 | 39,272 / 39,272 | `src/render.js` (4,381) | JS 16, CSS 1, HTML 1, JSON 1, MD 1, TXT 2 (`16`/`2`/`4`) | 0 | 38 / 34 / 447 / 107 | `src/config.js` (0.1553897578) | 0.3663 | `unsupported_language` |
| `01/selfchat` | 21 | 21 / 0 | 39,973 / 39,973 | `tests/test_store.py` (5,650) | PY 18, MD 1, TXT 1, TOML 1 (`18`/`0`/`3`) | 0 | 130 / 53 / 513 / 121 | `selfchat/message.py` (0.1884060628) | 0.3541 | None |
| `02/campus-eats` | 25 | 25 / 0 | 64,711 / 64,711 | `src/campuseats/http/ApiServer.java` (12,229) | Java 21, MD 1, SH 1, TXT 2 (`21`/`1`/`3`) | 0 | 172 / 112 / 969 / 390 | `src/campuseats/menu/MenuItem.java` (0.1035964626) | 0.3062 | `unsupported_language` |
| `02/splitkar` | 10 | 10 / 0 | 13,323 / 13,323 | `test/splitkar/LedgerTest.java` (4,212) | Java 6, MD 1, SH 1, TXT 2 (`6`/`1`/`3`) | 0 | 31 / 20 / 192 / 0 | `build.sh` (0.1428571429; uniform tie) | 0.1412 | `unsupported_language` |
| `03/parcel-tracker` | 21 | 21 / 0 | 55,795 / 55,795 | `tests/test_api.py` (9,648) | PY 17, MD 2, SQL 1, TXT 1 (`17`/`1`/`3`) | 0 | 124 / 50 / 642 / 31 | `parceltrack/__init__.py` (0.2730197673) | 0.2888 | `unsupported_language` |
| `03/roomsplit` | 14 | 14 / 0 | 18,299 / 18,299 | `tests/test_settle.py` (3,313) | PY 11, JSON 1, MD 1, TXT 1 (`11`/`0`/`3`) | 0 | 55 / 26 / 263 / 49 | `roomsplit/ledger.py` (0.1646470767) | 0.1587 | None |
| `04/jotter-api` | 14 | 14 / 0 | 20,101 / 20,101 | `jotter/app.py` (5,232) | PY 9, Dockerfile 1, MD 2, TXT 2 (`9`/`1`/`4`) | 0 | 43 / 22 / 219 / 50 | `jotter/store.py` (0.2556809373) | 0.1463 | `unsupported_language` |
| `04/logtally` | 9 | 9 / 0 | 11,332 / 11,332 | `sample/access.log` (4,041) | PY 6, MD 1, TXT 2 (`6`/`0`/`3`) | 0 | 20 / 10 / 101 / 19 | `logtally/stats.py` (0.278508772) | 0.1014 | None |
| `05/sprint-board` | 20 | 20 / 0 | 44,230 / 44,230 | `test/store.test.js` (5,321) | JS 13, CSS 1, HTML 1, JSON 2, MD 1, TXT 2 (`13`/`2`/`5`) | 0 | 46 / 30 / 702 / 73 | `lib/position.js` (0.173200261) | 0.2858 | `unsupported_language` |
| `05/timetable-ics` | 10 | 10 / 0 | 14,905 / 14,905 | `test/ics.test.js` (2,841) | JS 5, JSON 1, MD 1, TXT 3 (`5`/`0`/`5`) | 0 | 8 / 13 / 161 / 30 | `src/parse.js` (0.4533822308) | 0.2062 | None |
| `06/emberkv` | 18 | 18 / 0 | 38,935 / 38,935 | `tests/test_wal.cpp` (5,360) | C++ 13, Makefile 1, MD 2, SH 1, TXT 1 (`13`/`2`/`3`) | 0 | 67 / 49 / 452 / 52 | `src/table.hpp` (0.1835610425) | 0.3397 | `unsupported_language` |
| `06/pagesim` | 17 | 17 / 0 | 13,668 / 13,668 | `README.md` (2,052) | C++ 8, Makefile 1, MD 1, SH 1, TXT 6 (`8`/`2`/`7`) | 0 | 27 / 24 / 147 / 7 | `src/policy.hpp` (0.3195364346) | 0.1883 | `unsupported_language` |

All 12 sample repositories ran in `14.1158 s` total (including cloning and 3x repeat + input-permutation determinism checks), produced `0` H-11 cap truncations, `0` crashes, `0` stdout leaks, and passed 100% determinism & permutation invariance checks.

#### Test & Verification Run Record (`L-0010`)

```text
Run ID: T-2.3-WIN-01 & T-2.3-DOCKER-PY311-01
Commands executed:
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_repo_parser.py -v  (exit 0 -> 6 passed in 22.00s)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 121 passed in 55.41s, Python 3.13.7)
3. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" ... python:3.11-slim ... pytest -v -o cache_dir=/tmp/pytest_cache  (exit 0 -> 121 passed in 22.82s, Python 3.11.18)
4. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" ... python /scratch/eval_t23_samples.py /workspace/starter-kit/candidates  (exit 0 -> 12/12 sample repos evaluated, 0 stdout leaks, 12/12 deterministic & permutation-invariant, total 14.1158s)
5. git diff --stat -- starter-kit/ src/ai_interviewer/models.py RESEARCH.md SOLUTION.md  (exit 0 -> empty diff)
Cases run / passed / failed: 121 / 121 / 0 (both host Python 3.13.7 and Docker Python 3.11.18)
```

---

### Entry L-0011 — T-2.4 ProjectProfile Assembly & Bounded MT-05 Decision Extraction (`profiler.py`)

```text
Date: 2026-12-09
Task ID (15 / 16): T-2.4 (Implement repo_intel ProjectProfile, deterministic discovery rules, MT-05 extraction, and main-blob anchor verification)
Status: Implemented, Tested, Mock-Gateway & 12-Sample-Repo Verified (Host Python 3.13.7 + Docker Python 3.11.18); Real LLM Runtime Validation Pending T-0.5
Goal: Assemble a verified `ProjectProfile` combining T-2.2 git/build facts, T-2.3 scanned/parsed/ranked code structures, deterministic 5-category decision discovery, at most 1–2 narrow quarantined MT-05 calls, and strict `state_evidence` main-blob verification without modifying `models.py` or MT-05 schemas.

Files created:
- src/ai_interviewer/repo_intel/profiler.py
- tests/integration/test_repo_intel_samples.py

Files modified:
- src/ai_interviewer/repo_intel/__init__.py (exported profiler models and public entrypoints)
- docs/16_IMPLEMENTATION_TASK_REGISTER.md (updated T-2.4 status)

Implementation Design & Constraints Verified:
- Narrowly scoped models in `profiler.py` (`DecisionCandidate`, `RankedExcerptProvenance`, `ProjectProfile`) wrap existing `Repository`, `CodeSymbol`, `CodeAnchor`, `GitFacts`, and `BuildFacts` contracts without modifying `models.py`.
- Deterministic discovery (`discover_deterministic_decisions`): covers `entry_point`, `storage_db`, `concurrency_async`, `api_routes`, and `test_infrastructure` with multi-signal patterns, skipping pure import lines and comments (`_IMPORT_OR_COMMENT_LINE_RE`) so unused imports or comment prompt-injection strings never trigger rules.
- Bounded MT-05 integration: selects up to 40 ranked main-branch code excerpts (file heads + top ranked symbols, max 30 lines / 1200 chars per excerpt), dispatches 1–2 `LLMGateway.invoke("MT-05", ...)` calls (respecting `MT05Input` max 20 excerpts), maps returned `excerpt_id` back exclusively via trusted in-memory provenance (never trusting model-invented paths/lines), rejects unknown/out-of-batch `excerpt_id`s, deduplicates duplicates, and preserves gateway crash/timeout fallback (`_fallback_mt05`).
- Strict `state_evidence` verification: validates every emitted `CodeSymbol` and `DecisionCandidate` against `ValidationContext` / `validate_anchor()` on committed `main` blobs. Unresolvable/out-of-bounds anchors are rejected without line-shifting (`rejected_symbol_count`, `rejected_candidates`).
- Preserves missing/broken repo flags, lexical-only limitations, truncation/timeout flags, build discrepancies, and `candidate_06/emberkv` build failure (`status="failure"`, `build_exit_code=2`, `run_exit_code=None`).

Known limitations / pending work:
- Real local GGUF LLM runtime evaluation of `MT-05` precision/recall remains pending `T-0.3`–`T-0.5` (current integration verification uses `LLMGateway` default `MockLLMRuntime` plus scripted mock responders for error/injection/malformed outputs).
- Downstream Phase 3 tasks (`T-3.1`–`T-3.4`) and `start()` wiring are not started.
Decisions made today (IDs): None (`D-007`, `D-008`, `D-019` followed; no schema modifications).
Human notes for SOLUTION.md (own words):
```

#### 12-Sample-Repository T-2.4 Evaluation (`L-0011`, `python:3.11-slim` Docker, `MockLLMRuntime`)

| Candidate / Repo | Files (Parsed / Total) | Verified Symbols (Rej) | Det Rules | MT-05 Ret | Verified Decisions (Rej) | MT-05 Calls (Fallback) | Categories Covered | Build (Exit / Run) | Profile Time (s) | Limits Triggered |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| `01/selfchat` | 18 / 21 | 130 (0) | 24 | 2 | 26 (0) | 2 (False) | `architecture_pattern`, `entry_point`, `test_infrastructure` | `success` (0 / 0) | 0.1197 | None |
| `01/tlawng-raft` | 18 / 22 | 38 (0) | 10 | 2 | 12 (0) | 2 (False) | `architecture_pattern`, `test_infrastructure` | `success` (0 / 0) | 0.0810 | `limited_analysis`, `unsupported_language` |
| `02/campus-eats` | 22 / 25 | 172 (0) | 5 | 2 | 7 (0) | 2 (False) | `api_routes`, `architecture_pattern`, `concurrency_async`, `entry_point` | `success` (0 / 0) | 0.1799 | `limited_analysis`, `unsupported_language` |
| `02/splitkar` | 7 / 10 | 31 (0) | 2 | 2 | 4 (0) | 2 (False) | `architecture_pattern`, `entry_point` | `success` (0 / 0) | 0.0667 | `limited_analysis`, `unsupported_language` |
| `03/parcel-tracker` | 18 / 21 | 124 (0) | 29 | 2 | 31 (0) | 2 (False) | `api_routes`, `architecture_pattern`, `concurrency_async`, `entry_point`, `storage_db`, `test_infrastructure` | `success` (0 / 0) | 0.1123 | `limited_analysis`, `unsupported_language` |
| `03/roomsplit` | 11 / 14 | 55 (0) | 13 | 2 | 15 (0) | 2 (False) | `architecture_pattern`, `entry_point`, `test_infrastructure` | `success` (0 / 0) | 0.0654 | None |
| `04/jotter-api` | 10 / 14 | 43 (0) | 13 | 2 | 15 (0) | 2 (False) | `api_routes`, `architecture_pattern`, `concurrency_async`, `entry_point`, `test_infrastructure` | `success` (0 / 0) | 0.0456 | `limited_analysis`, `unsupported_language` |
| `04/logtally` | 6 / 9 | 20 (0) | 7 | 2 | 9 (0) | 2 (False) | `architecture_pattern`, `entry_point`, `test_infrastructure` | `success` (0 / 0) | 0.0360 | None |
| `05/sprint-board` | 15 / 20 | 46 (0) | 25 | 2 | 27 (0) | 2 (False) | `architecture_pattern`, `concurrency_async`, `entry_point`, `storage_db`, `test_infrastructure` | `success` (0 / 0) | 0.0842 | `limited_analysis`, `unsupported_language` |
| `05/timetable-ics` | 5 / 10 | 8 (0) | 8 | 1 | 9 (0) | 1 (False) | `architecture_pattern`, `storage_db`, `test_infrastructure` | `success` (0 / 0) | 0.0338 | None |
| `06/emberkv` | 15 / 18 | 67 (0) | 9 | 2 | 11 (0) | 2 (False) | `architecture_pattern`, `entry_point`, `storage_db` | `failure` (2 / `null`) | 0.0736 | `limited_analysis`, `unsupported_language` |
| `06/pagesim` | 10 / 17 | 27 (0) | 2 | 2 | 4 (0) | 2 (False) | `architecture_pattern`, `entry_point`, `storage_db` | `success` (0 / 0) | 0.0509 | `limited_analysis`, `unsupported_language` |

Candidate batch timings (2x determinism runs per candidate in Docker): `candidate_01` `1.4817 s`, `candidate_02` `1.6368 s`, `candidate_03` `1.1556 s`, `candidate_04` `0.6671 s`, `candidate_05` `1.018 s`, `candidate_06` `1.0279 s` (total evaluation elapsed `14.7754 s` incl. cloning; `0` stdout leaks; `100%` anchor validity; `12/12` deterministic).

#### Test & Verification Run Record (`L-0011`)

```text
Run ID: T-2.4-WIN-01 & T-2.4-DOCKER-PY311-01
Commands executed:
1. .\.venv\Scripts\python.exe -m pytest tests/integration/test_repo_intel_samples.py -v  (exit 0 -> 7 passed in 166.87s, Python 3.13.7)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 128 passed in 243.38s, Python 3.13.7)
3. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" ... python:3.11-slim ... pytest -v -o cache_dir=/tmp/pytest_cache  (exit 0 -> 128 passed in 36.45s, Python 3.11.18)
4. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" ... python /scratch/eval_t24_samples.py /workspace/starter-kit/candidates  (exit 0 -> 12/12 sample repos profiled & verified, 0 invalid symbols/decisions, 0 stdout leaks)
5. git diff --stat -- starter-kit/ src/ai_interviewer/models.py src/ai_interviewer/llm_gateway/ src/ai_interviewer/state_evidence/ RESEARCH.md SOLUTION.md  (exit 0 -> empty diff)
Cases run / passed / failed: 128 / 128 / 0 (host Python 3.13.7 and Docker Python 3.11.18)
```

---

### Entry L-0012 — Phase 1–2 Engineering Readiness Audit

```text
Date: 2026-12-09
Task ID (15 / 16): Phase 1–2 Readiness Audit (T-1.1..T-1.5, T-2.1..T-2.4)
Status: Completed; Recommendation = GO WITH CAVEATS for Phase 3 (`T-3.1`)
Goal: Audit Phase 1 & Phase 2 source code, cross-phase contracts, stdout/threading/security boundaries, and full organiser harness + regression suites before starting Phase 3.

Source files inspected:
- Phase 1: `models.py`, `registry/heuristics.py`, `llm_gateway/{tasks,prompts,runtime,gateway}.py`, `state_evidence/{state,ledger,validators}.py`, `harness_adapter/{adapter,mapper,stdio_server}.py`, `copilot.py`
- Phase 2: `ingest/{loader,resume_segmenter,scrubber}.py`, `repo_intel/{git_inspector,build_inspector,scanner,parser,graph_ranker,profiler}.py`

Confirmed Defects Found & Fixed During Audit:
1. [P0 Fixed] `src/ai_interviewer/harness_adapter/stdio_server.py` (`_dispatch_request`): entered `contextlib.redirect_stdout(err_stream)` before `redirect_stdout_to_stderr()`, causing `stdout_fd == stderr_fd` (2 == 2) and bypassing OS fd-1 `os.dup2` redirection for any native `fd=1` writes inside copilot methods. Fixed by calling `redirect_stdout_to_stderr()` directly when `err_stream is sys.stderr`. Regression test: `test_stdio_subprocess_redirects_os_fd1_writes_to_stderr`.
2. [P0 Fixed] `src/ai_interviewer/llm_gateway/runtime.py` (`redirect_stdout_to_stderr`): lacked a mutex and refcounting around OS fd-1 `os.dup2` / `sys.stdout` save-restore; a timed-out daemon worker thread exiting during an overlapping subsequent call restored fd 1 back to stdout prematurely. Fixed with `threading.RLock()` and `_FD_REDIR_DEPTH` refcounting + pointer-checked `sys.stdout` restore. Regression test: `test_refcounted_fd1_redirection_survives_overlapping_timeouts`.
3. [P1 Fixed] `src/ai_interviewer/llm_gateway/gateway.py` (`_generate_with_timeout`): repeated timeouts spawned unbounded hung daemon threads. Added `_MAX_HUNG_WORKERS = 2` (`active_hung_workers` tracker) so further calls fast-fail to deterministic fallback when 2 prior workers remain wedged. Regression test: `test_repeated_timeouts_bound_hung_worker_threads`.

Non-Blocking Observations (P2/P3 — Left Unchanged):
- [P2] `ingest/loader.py` (`_load_single_build_result`): raw `Mapping` inputs without `build_exit_code` fall back to synthesized `0`/`1`, whereas `build_inspector.inspect_build_result` retains `None` and flags `malformed_entry=True`. Phase 2/3 should pass `BuildResultInput` or call `inspect_build_result` directly.
- [P2] `repo_intel/git_inspector.py` (`inspect_git_repo`): `git rev-parse --is-inside-work-tree` walks upward to an enclosing `.git` if passed a non-repo subdirectory inside another Git checkout; `safe.directory=*` remains required by `docs/06` for container bind mounts (`-c safe.directory=<path>` deferred unless path-canonicalization across Docker/symlinks is proven identical).
- [P2] `repo_intel/parser.py` (`_decode_source_bytes`): uses `len(safe_bytes.split(b"\n"))` rather than popping a final empty trailing line like `reference.py`; `profiler.py` `ValidationContext` prevents any out-of-range emission.
- [P2] `harness_adapter/adapter.py`: stub `suggest()` still raises `InvalidStateTransitionError` on duplicate calls before `asked()`, matching Phase 1 `state.py` unit tests.

Remaining Caveats & Uncalibrated Items:
- Real local GGUF LLM runtime remains pending T4 experiments `E-01`..`E-05` / `T-0.3`–`T-0.5` (`MockLLMRuntime` verified only).
- `H-11` (`scanner.py` caps) and `H-01`–`H-09` remain provisional (`calibrated=False`); do not claim large-repo stress calibration yet (max sample repo size is 25 files / 64,711 B).
- `splitkar` same-package Java references without explicit `import` stay unresolved per `D-008` syntactic boundary.

#### Post-Fix Verification Run Record (`L-0012`)

```text
Run ID: AUDIT-P1P2-WIN-01 & AUDIT-P1P2-DOCKER-PY311-01
Commands executed after final edit:
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_llm_gateway.py tests/unit/test_stdio_server.py -v  (exit 0 -> 31 passed in 17.72s, Python 3.13.7)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 131 passed in 237.41s, Python 3.13.7)
3. docker run --rm ... python:3.11-slim ... pytest -v -o cache_dir=/tmp/pytest_cache  (exit 0 -> 131 passed in 32.66s, Python 3.11.18)
4. python /scratch/audit_repro_p0.py inside Docker  (exit 0 -> CASE3 premature fd-1 leak False, redirected to stderr True)
5. python -m harness run --cmd "...stdio_server" --mode copilot ... (exit 0, 3.845s) + harness check (exit 0, 0.844s)
6. python -m harness run --cmd "...stdio_server" --mode ai_only ... (exit 0, 4.286s) + harness check (exit 0, 0.713s)
7. python -m harness repro --class ...AuthentIQCopilot --mode copilot ... (exit 0, 4.937s; identical: True)
8. python -m harness rank --class ... (exit 0, 1.822s) + --cmd ... (exit 0, 2.394s) over candidate_01 & candidate_02 with shared candidate_01/job_description.md
9. python /scratch/eval_t24_samples.py /workspace/starter-kit/candidates (exit 0 -> 12/12 sample repos evaluated in 9.825s total, 0 stdout leaks, 0 invalid symbols/decisions, 12/12 deterministic)
10. git diff --stat -- starter-kit/ src/ai_interviewer/models.py docs/07_DECISION_RECORDS.md RESEARCH.md SOLUTION.md  (only prior authorized D-008 change in 07_DECISION_RECORDS.md)
```

---

### Entry L-0013 — H-01 Calibration Investigation & D-020 Refinement (Pre-T-3.1)

```text
Date: 2026-12-09
Task ID (15 / 16): Pre-T-3.1 H-01 Calibration Investigation (Investigation & Docs Only; T-3.1 Not Started)
Status: Completed Investigation; D-020 Added to docs/07_DECISION_RECORDS.md as Proposed (Awaiting Approval); H-01 Remains calibrated=False, threshold="TBD"
Goal: Empirically evaluate H-01 signals, weights, thresholds, explicit URL edge cases, greedy vs. max-weight bipartite assignment, and ambiguity handling before implementing src/ai_interviewer/claims/matcher.py.

Dataset & Count Reconciliation:
- Real candidate unlinked dataset (candidate_01..06, 12 repos, URLs stripped): 12 positive pairs + 132 cross-candidate negative pairs = 144 pairs.
- Initial synthetic stress set (SYN-02..SYN-09, excluding SYN-01 URL-only test): 5 positive pairs (SYN-02, SYN-03, SYN-04, SYN-07, SYN-09) + 3 negative pairs (SYN-05, SYN-06, SYN-08) = 8 pairs.
- Combined initial unlinked sweep: 17 positives + 135 negatives = 152 pairs (correcting prior prose summary typo "20 positives + 132 negatives").
- Refined unlinked calibration suite (with P18 separation & same-candidate hard negatives): 12 real positives + 5 synthetic positives (SYN-02, SYN-03, SYN-04, SYN-06/P18, SYN-09) = 17 positives; 132 real cross-candidate negatives + 4 same-candidate hard negatives (HN-01..HN-04 sharing language, http.server/argparse/flask/sqlite3 imports, generic READMEs, and similar titles) = 136 negatives; total = 153 unlinked pairs. Plus separate checks for multi-repo P18 disambiguation, 5 explicit URL classification cases, and 4 assignment/ambiguity scenarios.

Key Findings:
1. Compound tokenization required on real samples: Naive splitting gave name_sim=0.000 on candidate_05/sprint-board ("SprintBoard" vs "sprint-board", score 0.3178 < 0.45); camelCase/joined-slug normalization restored name_sim=1.000.
2. Additive 0.50/0.30/0.20 weights failed renamed repos: SYN-03 (renamed repo with 1.000 README match and 0.667 tech overlap) scored 0.4333 < 0.45 (FN). Replacing additive name+readme with hierarchical title_anchor = max(name_sim, readme_sim) and score = 0.80 * title_anchor + 0.20 * tech_sim resolved SYN-02 (0.7600) and SYN-03 (1.0000).
3. Real sample dead-zone limitation: All 12 real positives scored 0.8178..0.8583 (title_anchor=1.000) while all 132 cross-candidate negatives scored <= 0.0424 (0.775-wide gap). Even with HN-01..HN-04 (max title_anchor=0.417, max score=0.4333), all 16 combinations of anc>={0.45,0.50,0.55,0.60} x cut>={0.40,0.45,0.50,0.55} gave TP=17, FP=0, TN=136, FN=0. Thus specific numeric thresholds (0.50, 0.45, delta=0.05) remain uncalibrated engineering defaults until T-6.4.
4. P18 / SYN-06 separation: Language mismatch is preserved as a diagnostic reason ("language_mismatch:...") rather than an automatic hard rejection, allowing T-3.2 to verify/contradict single-repo P18 claims while tech_sim disambiguates multi-repo ties (chat-server-go 1.0000 vs chat-server-py 0.8000).
5. Symmetric global assignment ambiguity: Evaluating opt_w - alt_w <= delta for both matched (excluding p->r) and unmatched contenders (requiring p matched) marks tied contenders (0.80 vs 0.80) symmetrically ambiguous while keeping globally forced matches (P0->R0=0.72, P1->R0=0.76, R1=0.71, gap=0.67) unambiguous.

Files modified:
- docs/07_DECISION_RECORDS.md (added D-020 as Proposed)
- docs/engineering_log.md (added L-0013)
```

#### Experiment Run Record (`L-0013`)

```text
Run ID: H01-CAL-01 & H01-CAL-02
Environment: Windows Python 3.13.7 (.venv), scratch scripts only (zero src/ or starter-kit/ edits)
Commands executed:
1. .\.venv\Scripts\python.exe "...\scratch\inspect_12_repos.py"  (exit 0 -> inspected all 12 starter-kit repos)
2. .\.venv\Scripts\python.exe "...\scratch\h01_calibration_experiment.py"  (exit 0 -> 152 unlinked pairs + greedy vs bipartite)
3. .\.venv\Scripts\python.exe "...\scratch\h01_extended_checks.py"  (exit 0 -> generic-tech, README blend, assignment scenarios)
4. .\.venv\Scripts\python.exe "...\scratch\h01_refined_calibration.py"  (exit 0 -> 153 unlinked pairs: 17 TP, 0 FP, 136 TN, 0 FN; multi-repo P18; 5 URL cases; 4 assignment/ambiguity cases)
```

---

### Entry L-0014 — T-3.1 Resume Project Extraction & Deterministic 1-to-1 Repository Matching (`claims/matcher.py`)

```text
Date: 2026-12-09
Task ID (15 / 16): T-3.1 (Implement claims project extractor & deterministic 1-to-1 repo matcher)
Status: Implemented, Unit & 6-Sample Tested (Windows Python 3.13.7 + Docker Python 3.11.18); Real LLM Runtime Pending T-0.5; Downstream T-3.2/T-3.4 Pending
Goal: Extract every listed resume project with unique deterministic names and ValidationContext-verified bullet spans, and match 1-to-1 against Phase 2 ProjectProfile repositories under approved D-020 while keeping H-01 calibrated=False and threshold="TBD".

Files created:
- src/ai_interviewer/claims/matcher.py
- tests/unit/test_claims_match.py

Files modified:
- docs/07_DECISION_RECORDS.md (D-020 updated with 4 README/containment safeguards and marked Approved 2026-12-09)
- src/ai_interviewer/claims/__init__.py (re-exported T-3.1 public models, constants, and entrypoints)
- docs/16_IMPLEMENTATION_TASK_REGISTER.md (updated T-3.1 status)

Implementation Summary:
- Extraction (extract_resume_projects): Uses ingest segmentation and L1 identity scrubbing so MT-01 receives only scrubbed project-relevant sections (header/education/identity masked), reconciles MT-01 technologies safely without accepting fabricated bullets or placeholder tokens, extracts every listed project (bypassing MockLLMRuntime 1-project and MT01Output 20-project truncation), disambiguates duplicate titles deterministically ("Title (#1)", "Title (#2)"), preserves exact source_span and wrapped ResumeBulletSpan offsets, validates quotes against ValidationContext on original resume text, and preserves L0 truncation/missing provenance warnings.
- URL & Structural Matching (match_projects_to_repos): Normalizes URLs to host/owner/repo preserving hosting identity; Tier 1 locks unique normalized URL matches and marks duplicate-URL contentions ambiguous; valid unrelated URLs stay unmatched without Tier 2 fallback; broken/malformed or missing URLs enter Tier 2 hierarchical scoring (title_anchor = max(name_sim, readme_sim), 0.80*title_anchor + 0.20*tech_sim, provisional gates title_anchor >= 0.50 and score >= 0.45).
- README Safeguards: Reads root main:README* via git_inspector.read_main_blob; extracts meaningful title lines only, ignoring badges, boilerplate headings, arbitrary body prose, and injection-flagged lines; treated strictly as an identity signal.
- Language Mismatch Separation: Does not reject strong identity matches on language mismatch; applies bounded non-blocking negative signal (-0.06 clamped at 0.45) to disambiguate multi-repo stacks (e.g. Go vs Python) while keeping single-repo P18 matched with language_mismatch diagnostic for T-3.2.
- Bipartite Assignment & Ambiguity: Exact max-weight bipartite matching per connected component (with O(N^3) Kuhn-Munkres fallback for components > 10), symmetric assignment-stability ambiguity check (provisional uncalibrated delta = 0.05), deterministic lexicographic tie-breaking by sorted (repo_name, project_id) pairs, and preservation of matched repo build_status (unmatched/ambiguous -> repo_name=None, build_status="unknown").
- H-01 Registry: Emits H-01 HeuristicRecord via REGISTRY.build_record while preserving calibrated=False and threshold="TBD".
```

#### 6-Sample Candidate Matching Results (`L-0014`, `eval_t31_samples.py`)

| Candidate | Extracted Project | Matched Repo | Status | Score | Build Status | Bullet Anchors Valid | README Title | Deterministic (Reversed Repos) |
|---|---|---|---|---:|---|---|---|---:|
| `candidate_01` | `Tlawng Raft` | `tlawng-raft` | `matched` | 1.0 | `success` | 4 / 4 | `Tlawng Raft` | Yes |
| `candidate_01` | `selfchat` | `selfchat` | `matched` | 1.0 | `success` | 3 / 3 | `selfchat` | Yes |
| `candidate_02` | `Campus Eats` | `campus-eats` | `matched` | 1.0 | `success` | 4 / 4 | `campus-eats` | Yes |
| `candidate_02` | `Splitkar` | `splitkar` | `matched` | 1.0 | `success` | 3 / 3 | `splitkar` | Yes |
| `candidate_03` | `Parcel Tracker` | `parcel-tracker` | `matched` | 1.0 | `success` | 4 / 4 | `parcel-tracker` | Yes |
| `candidate_03` | `Roomsplit` | `roomsplit` | `matched` | 1.0 | `success` | 3 / 3 | `roomsplit` | Yes |
| `candidate_04` | `Jotter API` | `jotter-api` | `matched` | 1.0 | `success` | 4 / 4 | `jotter-api` | Yes |
| `candidate_04` | `logtally` | `logtally` | `matched` | 1.0 | `success` | 3 / 3 | `logtally` | Yes |
| `candidate_05` | `SprintBoard` | `sprint-board` | `matched` | 1.0 | `success` | 4 / 4 | `SprintBoard` | Yes |
| `candidate_05` | `timetable-ics` | `timetable-ics` | `matched` | 1.0 | `success` | 3 / 3 | `timetable-ics` | Yes |
| `candidate_06` | `emberkv` | `emberkv` | `matched` | 1.0 | `failure` | 4 / 4 | `emberkv` | Yes |
| `candidate_06` | `pagesim` | `pagesim` | `matched` | 1.0 | `success` | 3 / 3 | `pagesim` | Yes |

#### Test & Verification Run Record (`L-0014`)

```text
Run ID: T-3.1-WIN-01 & T-3.1-DOCKER-PY311-01
Commands executed after final code edit:
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_claims_match.py -v  (exit 0 -> 18 passed in 80.88s, Windows Python 3.13.7)
2. .\.venv\Scripts\python.exe "...\scratch\eval_t31_samples.py"  (exit 0 -> 12/12 sample projects matched, 100% valid bullets, 6/6 permutation-invariant)
3. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src python:3.11-slim sh -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null && pip install --quiet --no-cache-dir -r requirements.txt && python -B -m pytest -o cache_dir=/tmp/pytest_cache -v"  (exit 0 -> 149 passed in 90.36s, Linux Python 3.11.18)
4. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 149 passed in 419.19s, Windows Python 3.13.7)
5. git diff --stat -- starter-kit/ src/ai_interviewer/models.py RESEARCH.md SOLUTION.md  (exit 0 -> empty diff)
Cases run / passed / failed: 149 / 149 / 0 (both Windows Python 3.13.7 and Docker Python 3.11.18)
```

---

### Entry L-0015 — T-3.1 D-020 Compliance Correction (Removed Unapproved Language Penalty)

```text
Date: 2026-12-09
Task ID (15 / 16): T-3.1 Correction (D-020 strict alignment; zero deviations)
Status: Verified (Windows Python 3.13.7 + Docker Python 3.11.18 + 6-Sample Evaluation)
Correction Applied:
- Removed unapproved `PROVISIONAL_LANGUAGE_MISMATCH_PENALTY = 0.06` and score clamping from `src/ai_interviewer/claims/matcher.py` and `src/ai_interviewer/claims/__init__.py`.
- Restored exact approved D-020 Tier 2 formula `score = round(0.80 * title_anchor + 0.20 * tech_sim, 6)` while preserving `language_mismatch` strictly as a non-blocking diagnostic in `match_reasons` for T-3.2.
- Verified in `tests/unit/test_claims_match.py`:
  1. When competing repos (`chat-server-go` vs `chat-server-py`) cannot be distinguished using approved `ProjectProfile` signals alone (`0.80` vs `0.80`), matcher preserves `ambiguous` (`repo_name=None`, `build_status="unknown"`, `assignment_gap=0.0`).
  2. When `parse_results` supplies `ImportSpec`s (`grpc` + `redis`), approved `tech_sim` disambiguates cleanly (`chat-server-go`, `gap > 0.05`).
  3. Verified `assignment_gap` computation on exact tie (`0.0`), non-zero near-tie (`0.84` vs `0.80` -> `assignment_gap == 0.04 <= 0.05`, `ambiguous`), and margin-cleared (`0.866667` vs `0.80` -> `assignment_gap == 0.066667 > 0.05`, `matched`).

Verification Run Record (After Final Code Edit):
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_claims_match.py -v  (exit 0 -> 18 passed)
2. .\.venv\Scripts\python.exe "...\scratch\eval_t31_samples.py"  (exit 0 -> 12/12 sample projects matched, score=1.0, 100% valid bullets, 6/6 deterministic across reversed repo order, candidate_06/emberkv build_status=failure)
3. docker run --rm -v "e:\AIML_Projects\AuthentIQ:/workspace:ro" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src python:3.11-slim sh -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null && pip install --quiet --no-cache-dir -r requirements.txt && python -B -m pytest -o cache_dir=/tmp/pytest_cache -v"  (exit 0 -> 149 passed in 131.35s, Python 3.11.18)
4. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 149 passed in 373.99s, Python 3.13.7)
5. git diff --stat -- starter-kit/ src/ai_interviewer/models.py RESEARCH.md SOLUTION.md  (exit 0 -> empty diff)
```


---

### Entry L-0016 — T-3.2 Claims Atomisation & Evidence Verification Implementation

```text
Date: 2026-12-10
Task ID (15 / 16): T-3.2
Status: Windows Python 3.13.7 Verified (Mock & Scripted Gateway); Docker Python 3.11 Pending (Daemon Stopped); Real GGUF Runtime Pending T-0.5
Scope Touched:
- Created: `src/ai_interviewer/claims/verifier.py`, `tests/unit/test_claims_verify.py`
- Updated: `src/ai_interviewer/claims/__init__.py`, `docs/16_IMPLEMENTATION_TASK_REGISTER.md`, `docs/engineering_log.md`
- Untouched Verified: `starter-kit/`, `src/ai_interviewer/models.py`, `src/ai_interviewer/llm_gateway/tasks.py`, `RESEARCH.md`, `SOLUTION.md`

Design & Correctness Summary:
1. Atomisation (`atomize_bullet_claims`): Invokes `MT-02` on scrubbed/sanitized bullet text with per-project call budget, verifying that each atomised sub-claim quote stays normalized-traceable to its parent `ResumeBulletSpan` and `ValidationContext.normalized_resume_text`. On timeout, crash, malformed JSON, empty claims, or ungrounded/injected quotes, falls back deterministically to 1 `"feature"` claim per bullet.
2. Evidence Retrieval (`retrieve_claim_excerpts`): Deterministically gathers bounded (`<= 12`, within `MT03Input` cap 20) `RankedExcerpt`s + trusted `ClaimExcerptProvenance` strictly scoped to the matched repository from `ProjectProfile.decisions`, `CodeSymbol`s, committed `main` blobs via `read_main_blob`, `GitFacts.path_commits`, and `BuildFacts`/logs (`BuildAnchor`). Explicitly excludes prose documentation (`README.md`, `*.md`, `*.rst`, non-requirements `*.txt`) from implementation proof so unstarted roadmap TODOs or README prompt injections (observed in `candidate_04/jotter-api/README.md`) cannot false-verify unimplemented technologies. Also surfaces top-ranked implementation files when T-3.1 flagged `language_mismatch` (`D-020`).
3. Narrow Assessment & Ledger Validation (`verify_project_claims`, `verify_all_projects_claims`):
   - Unmatched (`repo=None`) and ambiguous (`match_status="ambiguous"`) projects skip `MT-03` and stay `"unclear"` (external `"unverifiable"`) with empty `evidence_ids`.
   - `MT-03` evaluates retrieved excerpts (`supports | contradicts | not_found`). Missing excerpts and `"not_found"` strictly remain `"unclear"` (`D-004`).
   - Unknown/fabricated `excerpt_id`s, timeouts, runtime errors, and invalid/truncated resume spans degrade safely to `"unclear"`.
   - Accepted `supports`/`contradicts` outcomes construct `EvidenceItem` (`[repo_anchor, ResumeAnchor]`, `strength="moderate"` for `code`/`build`, `"weak"` for `commit`, `area="ownership"`, `level=2`) and validate via `EvidenceLedger.append(..., in_brief=True)`. Conflicting validated polarities resolve conservatively via `resolve_claim_evidence_state` to `"unclear"`.

Verification Run Record (After Final Code Edit):
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_claims_verify.py -v  (exit 0 -> 26 passed in 105.23s, Windows Python 3.13.7; MockLLMRuntime & scripted responders + starter-kit candidate_04 P08 / candidate_06 P18 fixtures)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 175 passed in 500.40s, Windows Python 3.13.7)
3. docker run --rm ... python:3.11-slim ... pytest -v  (NOT RUN — host Docker Desktop Linux engine daemon `com.docker.service` / `dockerDesktopLinuxEngine` was stopped)
4. git diff --stat -- starter-kit/ src/ai_interviewer/models.py src/ai_interviewer/llm_gateway/tasks.py RESEARCH.md SOLUTION.md  (exit 0 -> empty diff)
Cases run / passed / failed (Windows Python 3.13.7): 175 / 175 / 0
Note: Real local GGUF model semantic quality is not evaluated here (mock/scripted gateway only; pending T-0.5 / T-7.x).
```


---

### Entry L-0017 — T-3.2 Post-Implementation Review Corrections

```text
Date: 2026-12-10
Task ID (15 / 16): T-3.2 (Focused Post-Implementation Review)
Status: Windows Python 3.13.7 Verified (28/28 focused, 177/177 full); Docker Python 3.11 Pending (Daemon Stopped); Real GGUF Runtime Pending T-0.5

Findings & Corrections Applied:
1. Fixed confirmed commit-only evidence violation (`verifier.py` Step 6, `_verify_single_claim`, `resolve_claim_evidence_state`):
   - Previously, `MT-03` selecting a `CommitAnchor`-only excerpt marked implementation/role claims `"verified"`/`"contradicted"`, and `resolve_claim_evidence_state` accepted `CommitAnchor` alone. Step 6 was also attached to code-matched feature/tech claims (`if commit_triggered or candidates`).
   - Now commit metadata alone never verifies or contradicts a claim (`reason_code="commit_only_insufficient"`, `"unclear"`), `resolve_claim_evidence_state` requires at least one `CodeAnchor` or `BuildAnchor`, and Step 6 triggers only for explicit commit/history/role tokens.
2. Tightened build retrieval bleed guard (`verifier.py` `_BUILD_TRIGGER_TOKENS`, `_BUILD_EXPLICIT_SCORE_TOKENS`):
   - Removed overly broad `"error"`, `"errors"`, and `"run"` tokens from `_BUILD_TRIGGER_TOKENS`, and gated high build excerpt ranking (`0.9`) behind `_BUILD_EXPLICIT_SCORE_TOKENS` so unrelated build failures do not outrank matching source code for feature claims.
3. Added explicit tests in `tests/unit/test_claims_verify.py`:
   - `test_d020_language_mismatch_alone_stays_unclear_diagnostic_only`
   - `test_failed_build_does_not_contradict_unrelated_feature_claims`
   - Updated `test_commit_anchor_validation_when_commit_evidence_selected` and conflicting-evidence test (`test_duplicate_claims_share_ledger_safely_and_conflicting_evidence_resolves_unclear`) to test single-pass disagreed batches alongside independent `resolve_claim_evidence_state` resolution.

Verification Run Record (After Final Code Edit):
1. .\.venv\Scripts\python.exe -m pytest tests/unit/test_claims_verify.py -v  (exit 0 -> 28 passed in 106.49s, Windows Python 3.13.7)
2. .\.venv\Scripts\python.exe -m pytest -v  (exit 0 -> 177 passed in 502.43s, Windows Python 3.13.7)
3. git diff --stat -- starter-kit/ src/ai_interviewer/models.py src/ai_interviewer/llm_gateway/tasks.py RESEARCH.md SOLUTION.md  (exit 0 -> empty diff)
Cases run / passed / failed (Windows Python 3.13.7): 177 / 177 / 0
Note: Docker Python 3.11 not executed (host Docker Desktop daemon offline); real GGUF quality evaluation pending T-0.5 / T-7.x.
```
