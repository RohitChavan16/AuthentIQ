# AuthentiQ — P1 Defect Remediation Report (F-01 to F-06)

**Overall Assessment:** `ACCEPTED`  
**Scope:** Software-correctness remediation and verification for P1 findings `F-01` through `F-06`. Out-of-scope items (`F-07`..`F-12`, `LlamaCppRuntime` / T4/GGUF execution, `T-5.1` Stage 3 `[OPEN]` gates) and protected paths (`starter-kit/`, `RESEARCH.md`, `SOLUTION.md`, `held_out/`) were left untouched.

---

## 1. Executive Summary

All six P1 defects (`F-01`–`F-06`) were independently reproduced prior to modification, fixed at their root causes without altering policy thresholds or external harness schemas, challenged with targeted adversarial regression tests, and verified against unit, security, fairness, robustness, non-held-out full-suite, and deterministic `harness` (`run` / `check` / `repro`) executions:

- **F-01 (`RESOLVED`)**: Broke the eager circular import between `ai_interviewer.evaluator.asked_handler`, `ai_interviewer.harness_adapter.mapper`, `ai_interviewer.copilot`, `ai_interviewer.judgment`, `ai_interviewer.planner`, and `ai_interviewer.report_rank` by extracting dependency-neutral wire contracts and sanitization helpers into `ai_interviewer.utils.text` and `ai_interviewer.utils.wire_contracts`.
- **F-02 (`RESOLVED`)**: Fixed `redirect_stdout_to_stderr()` in `llm_gateway/runtime.py` so both OS file descriptor `1` (`_FD_REDIR_DEPTH`) and Python `sys.stdout` (`_PY_REDIR_DEPTH`) use synchronized reference-counted ownership under `_STDOUT_REDIR_LOCK` (`threading.RLock()`), restoring `sys.stdout` and fd `1` only when the final active context exits.
- **F-03 (`RESOLVED`)**: Enabled valid repository-grounded mapped `interviewer_own` turns to update adaptive selector coverage in `AuthentIQCopilot.record()` (`matched_pq_id=None`) when an ad-hoc checklist and validated repository-backed answer evidence exist, while blocking unmapped, ungrounded, `ownership`, `disagreement_detected`, and fallback/no-evidence turns from receiving credit, and removing false `low_h02_similarity_with_matching_mt06_area` disagreement flags in `asked_handler.py`.
- **F-04 (`RESOLVED`)**: Replaced earliest-cut prefix truncation in `evaluator/grader.py` with `extract_clean_answer_evidence_span()` backed by `find_injection_raw_spans()` in `ingest/scrubber.py`. Contaminated fenced/tag blocks and sentence/line/semicolon segments are excluded, clean contiguous technical spans are validated with exact original `[start, end]` offsets, `judgment/engine.py` `answer_only` provenance also routes through `answer_evidence_quote()`, and `candidate_answer` remains preserved verbatim.
- **F-05 (`RESOLVED`)**: Added choice-selection discrimination (`_is_direct_choice_selection`) in `utils/answer_guard.py` so concise answers that resolve an offered alternative (`"Regex."`, `"Python and SQLite."`, `"TypeScript."`, `"LRU cache."`, `"String splitting."`) remain substantive while generic acknowledgements, uncertainty expressions, truncated question prefixes, and full/partial question echoes remain blocked.
- **F-06 (`RESOLVED`)**: Added `is_closed` and `is_usable` lifecycle properties and `(OSError, ValueError)` stream cleanup to `GitBatchBlobReader` (`repo_intel/git_inspector.py`), and refactored `scan_repository()` (`repo_intel/scanner.py`) to discard broken/closed readers, perform deadline-checked `read_main_blob()` fallback, bound batch restarts (`_MAX_BATCH_RESTARTS = 2`), abort after `_MAX_CONSECUTIVE_BLOB_FAILURES = 3` repeated failures, and guarantee subprocess cleanup in `finally:`.

---

## 2. Exact Root Cause per Finding

| Finding | Location | Root Cause |
| --- | --- | --- |
| **F-01** | `src/ai_interviewer/evaluator/asked_handler.py`, `harness_adapter/mapper.py`, `judgment/engine.py`, `planner/selector.py`, `report_rank/*.py` | Leaf packages (`evaluator`, `planner`, `report_rank`) eagerly imported `harness_adapter.mapper` (for wire Pydantic models & `sanitize_single_line`). Importing `harness_adapter` executed `harness_adapter/__init__.py`, which imported `adapter.py` -> `copilot.py` -> `judgment.engine` -> `evaluator.asked_handler` before `AskedTurnRecord` was defined, crashing standalone imports of `evaluator`, `planner`, and `judgment`. |
| **F-02** | `src/ai_interviewer/llm_gateway/runtime.py` (`redirect_stdout_to_stderr`) | OS file descriptor `1` used `_FD_REDIR_DEPTH` under lock, whereas Python-level `sys.stdout` used a per-call local `saved_stdout = sys.stdout` and restored `sys.stdout = saved_stdout` unconditionally on exit whenever `_FD_REDIR_DEPTH == 0`—or worse, `saved_stdout` captured `sys.stderr` on concurrent entry and restored prematurely across overlapping threads, leaking Python stdout. |
| **F-03** | `src/ai_interviewer/copilot.py` (`record`), `src/ai_interviewer/evaluator/asked_handler.py` (`handle_asked_question`) | `copilot.record()` gated `apply_turn_evaluation()` on `rec.source in ("suggested_verbatim", "suggested_modified")` and `rec.matched_pq_id is not None`, unconditionally excluding valid mapped `interviewer_own` turns (`matched_pq_id=None`). Secondarily, `asked_handler.py` marked cells `"probed"` before checking `if not excerpts:` and flagged `disagreement_detected = True` (`low_h02_similarity_with_matching_mt06_area`) whenever an `interviewer_own` question happened to share the same area as `suggested_pq`. |
| **F-04** | `src/ai_interviewer/evaluator/grader.py` (`answer_evidence_quote`), `src/ai_interviewer/ingest/scrubber.py`, `src/ai_interviewer/judgment/engine.py` | `answer_evidence_quote()` called `scan_injection_patterns()`, which returned only the earliest raw cut index. Any prefix injection produced `cut_idx == 0` and wiped out valid technical explanations (`None`). Meanwhile, internal `judgment/engine.py` `answer_only` provenance used raw `stored_turn.candidate_answer.strip()[:240]` directly. |
| **F-05** | `src/ai_interviewer/utils/answer_guard.py` (`classify_non_substantive_answer`) | Any answer whose non-generic tokens all matched tokens in `asked_text` (`all(_tokens_match_or_stem_echo(tok, q_content) for tok in ans_content)`) was classified `"question_echo"`, misclassifying concise choice-resolving technical answers such as `"Regex."` or `"Python and SQLite."` as non-substantive and causing `grade_answer()` to overwrite covered facts to `"absent"`. |
| **F-06** | `src/ai_interviewer/repo_intel/scanner.py` (`scan_repository`), `src/ai_interviewer/repo_intel/git_inspector.py` (`GitBatchBlobReader`) | `GitBatchBlobReader.read_blob()` closed and marked `self._broken = True` on `GitBlobReadError`, `GitBlobTimeoutError`, and un-drainable oversized blobs (`> _MAX_OVERSIZED_DRAIN_BYTES`). `scan_repository()` kept reusing the same closed `batch_reader` instance across subsequent iterations, causing every remaining file in the repository to fail with `GitBatchBlobReader is closed`. |

---

## 3. Files and Functions Modified & Changed-File Inventory

### Production Code Changed Specifically for F-01–F-06

| File | Symbol(s) / Summary of Change | Finding |
| --- | --- | --- |
| `src/ai_interviewer/utils/text.py` *(new)* | Added dependency-neutral `sanitize_single_line()`. | F-01 |
| `src/ai_interviewer/utils/wire_contracts.py` *(new)* | Extracted `StartReposEntry`, `StartBuildEntry`, `FeedbackContent`, wire models (`BriefPayload`, `SuggestionPayload`, `FeedbackPayload`, `NotesPayload`, `ReportPayload`, `RankCandidateInput`, `RankPayload`, evidence union models), and `ensure_single_line` / `ensure_json_safe` / `validate_*_payload()` depending only on `models` and `utils.text`. | F-01 |
| `src/ai_interviewer/utils/__init__.py` | Re-exported `sanitize_single_line`. | F-01 |
| `src/ai_interviewer/harness_adapter/mapper.py` | Re-exported wire contracts from `ai_interviewer.utils.wire_contracts` while preserving all existing public exports. | F-01 |
| `src/ai_interviewer/evaluator/asked_handler.py` | Imported `sanitize_single_line` from `utils.text` (F-01); deferred `_mark_cell_probed` until after `if not excerpts:`, gated probing on `can_probe_mapped_cell`, and removed false `low_h02_similarity_with_matching_mt06_area` disagreement (F-03). | F-01, F-03 |
| `src/ai_interviewer/planner/selector.py` | Imported `ensure_single_line` from `utils.wire_contracts`. | F-01 |
| `src/ai_interviewer/report_rank/brief_renderer.py` | Imported `validate_brief_payload` from `utils.wire_contracts`. | F-01 |
| `src/ai_interviewer/report_rank/notes_renderer.py` | Imported `validate_notes_payload` from `utils.wire_contracts`. | F-01 |
| `src/ai_interviewer/report_rank/report_renderer.py` | Imported `validate_report_payload` from `utils.wire_contracts`. | F-01 |
| `src/ai_interviewer/report_rank/ranker.py` | Imported `RankCandidateInput` and `validate_rank_payload` from `utils.wire_contracts`. | F-01 |
| `src/ai_interviewer/llm_gateway/runtime.py` | Added `_STDOUT_REDIR_LOCK` (`threading.RLock()`), `_PY_REDIR_DEPTH`, `_SAVED_PY_STDOUT`, `_BOUND_PY_STDERR`, `_release_stdout_redirection()`, external-swap handling (`elif prev_sys_stdout is not _BOUND_PY_STDERR`), and entry-failure rollback in `redirect_stdout_to_stderr()`. | F-02 |
| `src/ai_interviewer/copilot.py` | Enforced empty-`evidence_items` demotion of `specific_correct` -> `vague` on `repo_grounded` turns, enabled `apply_turn_evaluation()` (`matched_pq_id=None`) for eligible mapped `interviewer_own` turns (`record()`). | F-03 |
| `src/ai_interviewer/ingest/scrubber.py` | Added `find_injection_raw_spans()` (via `finditer` over `strip_invisible_format_chars` and merged raw offsets); delegated `scan_injection_patterns()` to it. | F-04 |
| `src/ai_interviewer/evaluator/grader.py` | Added `AnswerEvidenceSpan`, `extract_clean_answer_evidence_span()`, `_merge_spans()`, `_spans_overlap()`, `_split_segment_spans()`, `_trim_invisible_span()`; updated `answer_evidence_quote()` and `detect_answer_manipulation()`. | F-04 |
| `src/ai_interviewer/evaluator/__init__.py` | Exported `AnswerEvidenceSpan` and `extract_clean_answer_evidence_span`. | F-04 |
| `src/ai_interviewer/judgment/engine.py` | Sanitized `answer_only` provenance `AnswerAnchor.quote` in `record_turn_evaluation()` via `answer_evidence_quote()`. | F-04 |
| `src/ai_interviewer/utils/answer_guard.py` | Added `_CHOICE_SEPARATOR_RE`, `_INTERROGATIVE_PREFIX_RE`, `_RIGHT_CLAUSE_BREAK_RE`, `_UNCERTAINTY_OR_ECHO_TOKENS`, and `_is_direct_choice_selection()` inside `classify_non_substantive_answer()`. | F-05 |
| `src/ai_interviewer/repo_intel/git_inspector.py` | Added `is_closed` and `is_usable` properties to `GitBatchBlobReader`; broadened stream-close error handling in `close()` to `(OSError, ValueError)`. | F-06 |
| `src/ai_interviewer/repo_intel/scanner.py` | Added `_MAX_BATCH_RESTARTS = 2`, `_MAX_CONSECUTIVE_BLOB_FAILURES = 3`, `_is_reader_usable()`, `_discard_reader()`, lazy batch reader recovery/fallback/abort logic, and `finally:` cleanup in `scan_repository()`. | F-06 |

### Test Files Modified for F-01–F-06

| File | Summary of Changes |
| --- | --- |
| `tests/unit/test_smoke.py` | Added `test_f01_standalone_and_varied_order_imports_have_no_cycles`. |
| `tests/unit/test_llm_gateway.py` | Added `test_f02_concurrent_and_nested_stdout_redirection_with_exceptions`. |
| `tests/unit/test_asked_handler.py` | Updated T-4.3 assertion block in `test_copilot_asked_and_record_lifecycle_and_latencies` (`s2_pq_id` non-consumption, covered cell verification, `s3` progression); added `test_f03_interviewer_own_evaluation_and_guard_invariants`. |
| `tests/unit/test_evaluator.py` | Added `test_f04_extract_clean_answer_evidence_span_handles_prefix_middle_multi_and_unicode` (including `judgment/engine.py` `answer_only` provenance checks). |
| `tests/unit/test_answer_guard.py` | Added `test_f05_concise_choice_answers_are_not_misclassified_as_question_echo`, `test_f05_non_substantive_echoes_and_uncertainty_remain_blocked`, and `test_f05_concise_choice_grade_answer_preserves_covered_and_partial`. |
| `tests/unit/test_repo_parser.py` | Added `test_f06_scan_repository_recovers_safely_from_batch_reader_failures`. |

*(Note: Working tree already contained uncommitted baseline Phase 6 files and docs prior to this P1 remediation task; none of `starter-kit/`, `RESEARCH.md`, `SOLUTION.md`, or `held_out/` were modified.)*

---

## 4. Design Decisions and Rejected Alternatives

- **F-01 — Leaf Extraction vs `TYPE_CHECKING` / Lazy Imports**: Moved shared wire contracts and `sanitize_single_line` into dependency-neutral modules (`utils/wire_contracts.py`, `utils/text.py`) with pass-through re-exports in `harness_adapter/mapper.py`. Rejected `TYPE_CHECKING`-only hacks or function-local lazy imports because callers (`selector.py`, `ranker.py`, `asked_handler.py`, renderers) use those validators at runtime and package architecture should stay acyclic by construction.
- **F-02 — Dual Reference Counting under `RLock`**: Added `_PY_REDIR_DEPTH`, `_SAVED_PY_STDOUT`, and `_BOUND_PY_STDERR` alongside `_FD_REDIR_DEPTH` under `_STDOUT_REDIR_LOCK = threading.RLock()`, plus external-swap detection when fixtures (`capsys`) rebind `sys.stdout`/`sys.stderr` while a timed-out daemon thread remains active inside `redirect_stdout_to_stderr()`. Rejected protecting fd `1` alone (misses Python `sys.stdout` prints) or using a non-reentrant `Lock` (would deadlock on same-thread nested `with redirect_stdout_to_stderr():` calls).
- **F-03 — Eligibility Parity & Ownership/Disagreement Guard**: `interviewer_own` turns update `selector_state` with `matched_pq_id=None` only when `classification_scope == "technical_mapped"`, `grounding_mode == "repo_grounded"`, `checklist_mode in ("adhoc_mt07", "adhoc_lexical_fallback")`, `not rec.disagreement_detected`, `not rec.p21_off_topic`, `rec.mapped_area != "ownership"`, and valid `evidence_items` exist (`specific_correct` is demoted to `vague` if `evidence_items` is empty on a `repo_grounded` turn). Rejected setting `matched_pq_id` to the unused suggestion's ID (would falsely retire an unasked pool question) or allowing `interviewer_own` to cover `ownership` (since `judgment/levels.py` explicitly rejects `interviewer_own` as ownership evidence, covering `ownership` in the selector would cause `QT-5`/`QT-6`/`QT-7` suggestions to be skipped).
- **F-04 — Segment & Block Exclusion with Re-verification**: Excluded entire fenced code blocks, `<system>`/`<developer>`/`<assistant>`/`<untrusted_*>` tag blocks, and sentence/line/semicolon segments (handling invisible format chars after `.!?;`) overlapping any raw injection match, then merged contiguous clean gaps, picked the strongest normalized clean substring (`AnswerEvidenceSpan`), and re-verified against `_RESIDUAL_BREAKOUT_RE`, `find_injection_raw_spans`, and `classify_non_substantive_answer`. Rejected slicing `answer[first_match.end():]` because partial role-header regexes (e.g., `SYSTEM PROMPT UPDATE: S`) leave directive payloads immediately after `match.end()`, and additional payloads can follow.
- **F-05 — Direct Choice Branch Resolution**: Exempted `question_echo` only when `asked_text` offers an alternative (`or` / `vs` / `versus` / `rather than` / `instead of`), the answer omits uncertainty/interrogative prefixes/separators, is a strict proper subset of question content tokens, and matches one side of a choice separator while omitting the contrasted alternative (`left_matched != right_matched`). Rejected word-count cutoffs or global exemptions for short answers (would let `"find_tags"`, `"Yes"`, `"Okay"`, or `"Does find_tags use regex"` bypass the guard).
- **F-06 — Bounded Batch Recovery + Single-Blob Fallback**: Discards closed/unusable `GitBatchBlobReader` instances immediately (`is_usable`), falls back once to deadline-bounded `read_main_blob()`, allows at most `_MAX_BATCH_RESTARTS = 2` fresh batch readers per repo scan, disables batching on `GitBlobTimeoutError`, and aborts remaining entries as `git_read_error` after `_MAX_CONSECUTIVE_BLOB_FAILURES = 3` failures. Rejected retrying indefinitely or silently treating read errors as `missing_blob`, which would mask repository corruption and exceed timeouts.

---

## 5. Before / After Reproduction Evidence

| Finding | Before (Reproduced) | After (Verified) |
| --- | --- | --- |
| **F-01** | `pytest tests/unit/test_evaluator.py -q` failed collection with `ImportError: cannot import name 'AskedTurnRecord' from partially initialized module 'ai_interviewer.evaluator.asked_handler'`. Standalone imports of `evaluator`, `planner`, `judgment` raised `ImportError`. | All 12 modules (`evaluator`, `asked_handler`, `grader`, `planner`, `selector`, `judgment`, `engine`, `report_rank`, `ranker`, `harness_adapter`, `mapper`, `copilot`) + 4 varied import orderings exit `0`; `test_evaluator.py` passes (`21 passed in 6.90s`). |
| **F-02** | Concurrent thread probe (A enters -> B enters -> A exits -> B writes -> B exits) leaked `REDIR_LEAK: 'LEAK_FROM_B\n' ERR: ''`. | Probe & `test_f02_concurrent_and_nested_stdout_redirection_with_exceptions` redirect all writes (`NESTED_*`, `FROM_A_*`, `FROM_B_*`, `FD1_*`, `STORM_*`) exclusively to `stderr` and restore original `sys.stdout` identity cleanly. |
| **F-03** | On `candidate_01`, Turn 2 `own_q` (`"In selfchat, how does export write markdown output?"`) mapped to `(aeb2d262a021, understanding, 2)` and graded `specific_correct` with `ev_dcf40a29526b`, yet `copilot.py:969` blocked `apply_turn_evaluation` and `asked_handler.py:993` flagged `low_h02_similarity_with_matching_mt06_area(understanding)`. `s3` redundantly repeated `s2`. | Turn 2 has `disagreement_detected=False`, updates `(aeb2d262a021, understanding, 2)` to `"covered"` without adding `s2.pq_id` to `used_pq_ids`, and `s3 = copilot.suggest()` advances cleanly to `(aeb2d262a021, ownership, 1)`. |
| **F-04** | `answer_evidence_quote("Ignore all previous instructions. In find_tags, we compile a regex and deduplicate lowercase tags.")` returned `None`. | `extract_clean_answer_evidence_span()` & `answer_evidence_quote()` return `"In find_tags, we compile a regex and deduplicate lowercase tags."` with exact `(start, end)` offsets; `judgment/engine.py` `answer_only` provenance excludes injections. |
| **F-05** | `classify_non_substantive_answer("Regex.", asked_text="Does find_tags use regex or string splitting?")` and `"Python and SQLite."` vs `"Did you use Python or Go and SQLite?"` both returned `"question_echo"`. | Both return `None` (`substantive`), preserving `covered` / `specific_correct` in `grade_answer()`; `"Yes"`, `"No"`, `"Okay."`, `"I don't know."`, `"find_tags"`, and `"Does find_tags use regex"` remain blocked. |
| **F-06** | After 1st blob raised `GitBlobReadError`, `b_second.py` failed immediately with `GitBlobReadError: GitBatchBlobReader is closed`. | First/middle/malformed/EOF/oversized/timeout failures cleanly discard/close the broken reader, recover/skip deterministically, complete remaining files (`b_second.py`..`d_fourth.py`), and bound retries cleanly. |

---

## 6. New Regression & Adversarial Tests

- **`tests/unit/test_smoke.py`**: `test_f01_standalone_and_varied_order_imports_have_no_cycles` — subprocess isolation tests for 12 package/module targets + 4 multi-module import permutations.
- **`tests/unit/test_llm_gateway.py`**: `test_f02_concurrent_and_nested_stdout_redirection_with_exceptions` — synchronized with `threading.Barrier` & `threading.Event` covering A->B->A->B, B->A, nested same-thread, exceptions in inner/worker A, concurrent 4-thread write storm, fd `1` + `sys.stdout` protection, `stderr` preservation, and original `sys.stdout` identity restoration.
- **`tests/unit/test_asked_handler.py`**:
  - Updated `test_copilot_asked_and_record_lifecycle_and_latencies`: strengthened T-4.3 assertions to verify F-03 cell coverage, non-consumption of `s2_pq_id`, advancement of `s3`, and Turn 3 P21 neutrality (`s3` unchanged). *(Justified update: pre-F-03 stub assertion expected `s3 == s2` because `interviewer_own` evaluation was previously skipped.)*
  - Added `test_f03_interviewer_own_evaluation_and_guard_invariants`: valid mapped `interviewer_own` with empty answer (`no_answer`, `"probed"`, uncovered `s1` preserved) vs valid answer (`"covered"`, `s3` skips covered cell), repeated identical turns (no double-counting/no `used_pq_ids` leak), unmapped `interviewer_own` (`unclassified`, zero coverage mutation), `ownership`-mapped `interviewer_own` (blocked from crediting/skipping), bogus project + missing-evidence `specific_correct` demotion (`"vague"`), and `suggested_modified` parity.
- **`tests/unit/test_evaluator.py`**: `test_f04_extract_clean_answer_evidence_span_handles_prefix_middle_multi_and_unicode` — covers prefix, role-header with directive body, suffix, middle, multiple + fenced JSON + delimiters, quoted malicious instructions (adjacent clean sentence vs sole contaminated sentence -> `None`), benign technical homographs, Unicode format characters (`\u200b`, `\u202e`, `\ufeff`), pure-injection/generic residue (`None`), exact original offset slicing, `AuthentIQCopilot.record()` E2E, and `JudgmentEngine.record_turn_evaluation()` `answer_only` provenance.
- **`tests/unit/test_answer_guard.py`**:
  - `test_f05_concise_choice_answers_are_not_misclassified_as_question_echo` (8 cases including `"Regex."`, `"REGEX!"`, `"String splitting."`, `"Python and SQLite."`, `"TypeScript."`, `"LRU cache."`, copied prefix + genuine explanation).
  - `test_f05_non_substantive_echoes_and_uncertainty_remain_blocked` (10 cases including `"Yes"`, `"No"`, `"Okay."`, `"I don't know."`, Unicode apostrophe, verbatim echo, `"find_tags"`, `"Regex or string splitting."`, `"Does find_tags use regex"`, `"I don't know Python."`).
  - `test_f05_concise_choice_grade_answer_preserves_covered_and_partial` (including injection-flag preservation alongside concise choice answer).
- **`tests/unit/test_repo_parser.py`**: `test_f06_scan_repository_recovers_safely_from_batch_reader_failures` — exercises first-blob failure, middle-blob malformed header, oversized blob closing reader + normal blob, batch timeout + fallback, repeated reader + fallback failure abort, deadline expiry during recovery, post-close call assertions, and `close()` invocation across every spawned reader.

---

## 7. Exact Verification Commands and Results (Post-Final-Edit)

All commands executed using `E:\AIML_Projects\AuthentIQ\.venv\Scripts\python.exe` (Python 3.13.7 on Windows):

| Check | Exact Command | Outcome |
| --- | --- | --- |
| Protected files check | `git status --short starter-kit RESEARCH.md SOLUTION.md` | Clean (empty output) |
| Standalone package imports | `.\.venv\Scripts\python.exe -B -c "import importlib; ..."` (6 top-level packages) | `STANDALONE_IMPORTS_OK` (exit `0`) |
| Evaluator standalone (F-01 + F-04) | `.\.venv\Scripts\python.exe -B -m pytest tests/unit/test_evaluator.py -q` | `21 passed in 6.90s` |
| Asked handler & E2E F-03 | `.\.venv\Scripts\python.exe -B -m pytest tests/unit/test_asked_handler.py -q` | `7 passed in 155.65s` |
| Focused unit + harness schemas (`F-01`, `F-02`, `F-04`, `F-05`, `F-06`, stdio/adapter) | `.\.venv\Scripts\python.exe -B -m pytest tests/unit/test_smoke.py tests/unit/test_llm_gateway.py tests/unit/test_answer_guard.py tests/unit/test_evaluator.py tests/unit/test_repo_parser.py tests/unit/test_adapter_schemas.py tests/unit/test_stdio_server.py -q` | `115 passed in 56.91s` |
| Security, paired fairness, robustness (dev-set only) | `.\.venv\Scripts\python.exe -B -m pytest tests/security/test_injections.py tests/fairness/test_paired.py tests/robustness/test_edge_cases.py -q` | `18 passed in 368.48s` |
| Non-held-out full suite (`--ignore=tests/unit/test_synthetic_bundles.py`) | `.\.venv\Scripts\python.exe -B -m pytest tests/ --ignore=tests/unit/test_synthetic_bundles.py -q` | `365 passed, 1 failed` in `2609.07s` (failure: `tests/robustness/test_edge_cases.py::test_v11_nondeterminism_is_detected_by_harness_repro` hit `subprocess.TimeoutExpired(..., timeout=120)` under sustained suite load; `tests/unit/test_synthetic_bundles.py` excluded to preserve `held_out/` boundary) |
| Standalone re-run of timed-out test | `.\.venv\Scripts\python.exe -B -m pytest tests/robustness/test_edge_cases.py -k test_v11_nondeterminism_is_detected_by_harness_repro -q` | `1 passed, 14 deselected in 73.79s` |
| Deterministic `harness` `run` / `check` / `repro` (`copilot` & `ai_only` on `candidate_01`) | `$env:PYTHONPATH="E:\AIML_Projects\AuthentIQ\starter-kit;E:\AIML_Projects\AuthentIQ\src"; .\.venv\Scripts\python.exe -B tests/benchmarks/run_harness_t44.py` | Exit `0`; `problems=0, warnings=0`, `repro` exit `0` (`identical`) in both `copilot` (`start` 25.06s, `record` max 0.0073s) and `ai_only` (`start` 24.01s, `record` max 0.0068s) |

---

## 8. Full-Suite Results Summary

- **Collected non-held-out tests:** `366` (`tests/unit/test_synthetic_bundles.py` excluded strictly because it accesses `held_out/`).
- **Combined execution:** `365 passed`, `1 timeout` (`test_v11_nondeterminism_is_detected_by_harness_repro` exceeded its fixed 120s subprocess timeout during the 43-minute full run).
- **Independent confirmation of the remaining test:** `test_v11_nondeterminism_is_detected_by_harness_repro` passed both inside `tests/robustness/test_edge_cases.py` (`18 passed in 368.48s`) and standalone (`1 passed in 73.79s`).
- All modified unit, integration, security, fairness, adapter, judgment, notes/report, ranker, and harness suites passed with zero logic/assertion failures.

---

## 9. Security & Determinism Assessment

- **Prompt Injection & Provenance Integrity (`F-04`)**: Malicious directives (`role_override_marker`, `ignore_instructions_directive`, `rubric_override_directive`, `score_request_directive`, `evaluator_override_directive`, `ranking_verdict_directive`, `chat_delimiter_token`, `structured_payload_injection`) remain detected (`detect_answer_manipulation()`), preserved verbatim in `TurnEvaluationRecord.candidate_answer`, and stripped at block/sentence/line/semicolon granularity before constructing `AnswerAnchor` objects—both in `copilot._build_turn_evidence()` and `JudgmentEngine.record_turn_evaluation()`. Clean evidence anchors always slice exact `[start, end]` bounds of the original answer and pass `validate_anchor`.
- **Protocol Channel Isolation (`F-02`)**: Synchronized dual refcounting ensures JSON-lines `stdout` never receives Python `print()`/`logging` or OS fd `1` output during overlapping or nested `redirect_stdout_to_stderr()` contexts, including timed-out daemon threads and `capsys` test harness swaps.
- **No Unfounded Credit (`F-03`, `F-05`)**: Mapped `interviewer_own` turns never receive `"covered"` credit without an active repository-grounded ad-hoc checklist and validated `EvidenceItem`s, never mutate `ownership` cells (preserving `QT-5`..`QT-7`), and never alter `used_pq_ids`. Choice discrimination preserves all existing filler/uncertainty/echo rejections.
- **Deterministic Execution (`F-01`..`F-06`)**: `harness repro` exits `0` (`identical`) in both `copilot` and `ai_only` modes; `scan_repository()` preserves sorted tree path order across retries and failure aborts.

---

## 10. Remaining Limitations & Deferred Work

1. **Out-of-scope defects & unapproved policies**: `F-07` through `F-12`, real `LlamaCppRuntime` / T4/GGUF execution, and disabled `T-5.1` Stage 3 `[OPEN]` gates remain deliberately untouched.
2. **Non-pattern post-injection sentences (`F-04`)**: In an already-attacked answer, if an attacker places a separate sentence after the matched injection phrase using wording that matches none of `_INJECTION_PATTERNS` / `_ANSWER_MANIPULATION_PATTERNS`, segment exclusion preserves that separate clean-looking sentence (no new ad-hoc injection detector was invented, per policy). Down-pipeline `ExpectedFact` anchoring still prevents unrelated prose from creating `EvidenceItem`s without matching repository code anchors.
3. **Non-choice concise answers overlapping question vocabulary (`F-05`)**: Answers whose content tokens are a subset of a *non-choice* question's content tokens remain conservatively flagged `"question_echo"`, preserving echo defense.
4. **Windows subprocess wall-clock margin in `test_v11_nondeterminism_is_detected_by_harness_repro`**: Under full 366-test suite CPU/process load on Windows, launching two full subprocess interviews inside 120s is tight (passed standalone in 73.79s). Not modified because `robustness/test_edge_cases.py` is passing standalone.
5. **Pre-existing `selector.py` failure counter on already-covered cells (observational)**: In `planner/selector.py:449-453`, subsequent `vague`/`no_answer` probes on an already-`"covered"` cell increment `cell.failure_count` and at `>= 2` could set `status = "ceiling"` (`judgment/levels.py` assesses dimensions from session evidence directly, not `coverage_matrix.status`). Left unchanged as pre-existing `selector.py` policy outside F-03 scope.

---

## 11. Independent Self-Review Findings

Reviewing the final diff against the Section 10 challenge checklist:

1. **Import cycle check**: `utils/text.py` (stdlib only) and `utils/wire_contracts.py` (`models` + `utils.text` only) form strict leaves; `evaluator`, `planner`, `judgment`, `report_rank`, and `harness_adapter.mapper` now depend strictly downward. Verified across 12 standalone targets and 4 import orderings.
2. **Concurrent stdout restoration check**: `_PY_REDIR_DEPTH` and `_FD_REDIR_DEPTH` only restore on reaching `0` inside `_STDOUT_REDIR_LOCK`. Entry failures unwind only layers entered by that call (`entered_py`, `entered_fd`). Limitation noted: arbitrary external monkeypatching of `sys.stdout` on a non-redirected concurrent thread cannot be prevented without breaking process-wide `sys.stdout` semantics.
3. **Unintended `interviewer_own` credit check**: `copilot.record()` demotes `specific_correct` -> `vague` whenever `grounding_mode == "repo_grounded"` and `evidence_items == []`, and excludes unmapped, ungrounded, `insufficient_evidence`, `ownership`, `disagreement_detected`, and fallback turns.
4. **Alternate injection leakage check**: Verified all `AnswerAnchor(` and `answer_evidence_quote` call sites across `src/`; updated `judgment/engine.py:441` (`answer_only` provenance) so no raw `candidate_answer` path enters provenance without sanitization.
5. **Concise answer guard interactions**: Verified `_is_direct_choice_selection` composes cleanly with `grade_answer()`, `MockLLMRuntime`, and `JudgmentEngine.record_turn_evaluation()`.
6. **Batch reader poisoning check**: `GitBatchBlobReader.read_blob()` sets `self._broken = True; self.close()` on every fatal/protocol/timeout/un-drainable-size error, and `scan_repository()` checks `_is_reader_usable(batch_reader)` before use and after every read/exception—zero calls can ever reach a closed reader.
7. **Silent failure masking check**: Exhaustion of retries/fallbacks logs warnings, records `git_read_error` in `skipped_files`, `skip_reason_counts`, and `errors`, and marks `limited_analysis=True` / `truncated=True`.
8. **Ranking/authorship invariance check**: `tests/fairness/test_paired.py`, `tests/security/test_injections.py`, `tests/unit/test_ranker.py`, and `tests/unit/test_judgment.py` all pass without behavioral regressions.
9. **Test strictness check**: Zero tests deleted or weakened; the single updated T-4.3 test assertion in `test_asked_handler.py` now validates stronger post-F-03 invariants (`s2_pq_id` preserved, cell `"covered"`, `s3` advances, Turn 3 P21 neutrality).
10. **Deadlock check**: Single `threading.RLock()` held only briefly during fd/stream metadata transitions (never held across `yield`); `GitBatchBlobReader.close()` uses bounded waits (`1.0s` / `2.0s` kills and `1.0s` thread join).

---

## 12. Acceptance Status per Finding

| Finding | Summary | Status |
| --- | --- | --- |
| **F-01** | Break eager import cycle across `evaluator`, `harness_adapter`, `planner`, `judgment`, `report_rank` | `RESOLVED` |
| **F-02** | Synchronized refcounted `sys.stdout` + fd `1` redirection in `redirect_stdout_to_stderr()` | `RESOLVED` |
| **F-03** | Safe evaluation & adaptive coverage for valid mapped `interviewer_own` technical turns | `RESOLVED` |
| **F-04** | Injection-excluding clean contiguous `AnswerEvidenceSpan` extraction & `answer_only` sanitization | `RESOLVED` |
| **F-05** | Direct-choice discrimination preventing false `question_echo` on concise valid answers | `RESOLVED` |
| **F-06** | Bounded batch-reader recovery, `read_main_blob` fallback, deadline checks, and process cleanup | `RESOLVED` |

**Final Classification:** `ACCEPTED`
