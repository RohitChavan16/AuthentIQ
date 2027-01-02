# AuthentIQ — Priority 3B Full Regression Test Report

**Status:** PASSED (`718 passed, 13 skipped, 0 failed, 0 errors`, `exit 0`)  
**Base Commit:** `e614930167e54cadfa55bb692f24be4e6c8ed211` (`main` + uncommitted Priority 3B changes)  
**Environment:** Windows, Python `3.13.7` (`.venv\Scripts\python.exe`), `pytest 9.2.0`, `MockLLMRuntime` (`AUTHENTIQ_MODEL_PATH=''`, `llama_cpp` not installed)

---

## 1. Execution Summary

| Metric | Value |
|---|---|
| **Collection Command** | `.venv\Scripts\python.exe -m pytest --collect-only -q` |
| **Collected Tests** | `731` (in `3.55s`) |
| **Test Command** | `.venv\Scripts\python.exe -m pytest -q` (sequential, no concurrent test processes) |
| **Exit Code** | `0` |
| **Passed** | `718` |
| **Failed** | `0` |
| **Skipped** | `13` (real `.gguf` / `llama_cpp` tests skipped on Windows without local weights) |
| **Errors** | `0` |
| **Pytest Duration** | `3677.72s` (`1:01:17`) |
| **Wall Stopwatch Duration** | `3679.79s` |

- **Raw Console Log:** [full_test_output.txt](file:///e:/AIML_Projects/AuthentIQ/artifacts/test_results/priority3b_full_regression/full_test_output.txt)
- **Machine-Readable Summary:** [test_summary.json](file:///e:/AIML_Projects/AuthentIQ/artifacts/test_results/priority3b_full_regression/test_summary.json)

---

## 2. Skipped Tests (13)

All 13 skipped tests require local `.gguf` weights and `llama-cpp-python`:
- `tests/unit/test_atomic_checklists_real_model.py` (`5` skipped)
- `tests/unit/test_fact_grounding_real_model.py` (`8` skipped)

---

## 3. Failed Tests

None (`0` failed, `0` errors).

---

## 4. 20-Second `record()` Constraint & Latency-Sensitive Lifecycle Tests

- **Sequential Run Status:** All latency-sensitive mock lifecycle and budget-bounded tests passed, including:
  - `test_copilot_asked_and_record_lifecycle_and_latencies` (`tests/unit/test_asked_handler.py`, `< 10000ms` per `asked()`/`record()`)
  - `test_interactive_record_timeout_and_budget_bounded_no_candidate_failure` (`tests/integration/test_fact_grounding_pipeline.py`)
  - `tests/unit/test_bench_efficiency.py` and `tests/unit/test_inference_efficiency_configs.py`
  - `test_mt08_timeout_is_observable_in_turn_record_and_logs` and `test_mt07_timeout_falls_back_to_lexical_and_creates_zero_evidence` (`tests/unit/test_priority3b_assessment_reliability.py`)
- **Timeout Budgets Unchanged:** `MT08_TIMEOUT_SECONDS = 5.0`, `MT09_TIMEOUT_SECONDS = 4.0`, `DEFAULT_RECORD_MT07_TIMEOUT_SECONDS = 8.5`, and `turn_deadline = self._clock() + 18.0` remain unchanged.
- **Scope Caveat:** This Windows `MockLLMRuntime` run does **not** establish real Tesla T4 `Qwen2.5-7B-Instruct Q4_K_M` latency; real T4 validation must be run separately on Kaggle.
