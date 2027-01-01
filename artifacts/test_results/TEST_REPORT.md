# AuthentIQ Automated Test Report

## Execution Summary

- **Execution Start:** `2027-01-01T08:05:23+05:30`
- **Execution End:** `2027-01-01T09:00:26+05:30`
- **Exact Command:** `.venv\Scripts\python.exe -m pytest -q --tb=short`
- **Exit Code:** `0`
- **Total Collected:** `632`
- **Passed:** `619`
- **Failed:** `0`
- **Skipped:** `13`
- **Execution Duration:** `3302.71s` (`0:55:02`)

## Environment

- **Repository Root:** `E:\AIML_Projects\AuthentIQ`
- **Operating System:** `Microsoft Windows NT 10.0.26300.0`
- **Python Interpreter:** `E:\AIML_Projects\AuthentIQ\.venv\Scripts\python.exe` (`Python 3.13.7`)
- **Pytest Version:** `9.2.0`
- **Runtime Configuration:** No `.env` file or `AUTHENTIQ_*` environment variables set (`AUTHENTIQ_RUNTIME_BACKEND` defaults to `mock`; `AUTHENTIQ_MODEL_PATH` is unset).
- **Optional Dependencies:** `llama_cpp` (`t4` extra) is not installed in `.venv`.

## Test Coverage Categories

| Category | Total | Passed | Failed | Skipped | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Unit tests (`tests/unit/`) | 597 | 584 | 0 | 13 | 584 mock/deterministic passed; 13 real-model skipped |
| Integration tests (`tests/integration/`) | 18 | 18 | 0 | 0 | All mock/deterministic pipeline & sample repo tests |
| E-05 regression tests | 16 | 16 | 0 | 0 | `test_e05_checklist_and_metadata_regressions.py` (3), `test_bench_e05_probe.py` (13) |
| Repository intelligence | 36 | 36 | 0 | 0 | `test_repo_git_build.py` (10), `test_repo_parser.py` (10), `test_repo_relationships.py` (4), `test_repo_intel_samples.py` (12) |
| Evidence & evaluation | 135 | 122 | 0 | 13 | 122 mock/deterministic passed; 13 real-model skipped |
| Security & prompt-injection (`tests/security/`) | 1 | 1 | 0 | 0 | `test_injections.py` (1); additional injection isolation in `test_repo_intel_samples.py` |
| Fairness (`tests/fairness/`) | 2 | 2 | 0 | 0 | `test_paired.py` (2) |
| Robustness & edge cases (`tests/robustness/`) | 15 | 15 | 0 | 0 | `test_edge_cases.py` (15) |
| Real-model tests | 13 | 0 | 0 | 13 | Skipped due to missing `llama_cpp` and `AUTHENTIQ_MODEL_PATH` |

*(Note: Thematic categories such as E-05 regression, Repository intelligence, and Evidence & evaluation overlap with `tests/unit/` and `tests/integration/` counts.)*

## Mock-Based vs. Real-Model Tests

- **Mock-Based / Deterministic Tests:** `619` passed, `0` failed. All unit, integration, E-05 regression, repository intelligence, evidence/evaluation, security, fairness, and robustness tests ran against deterministic fixtures, mock gateways, and local git bundles.
- **Real-Model Tests:** `0` passed, `13` skipped:
  - `tests/unit/test_atomic_checklists_real_model.py` (`5` skipped)
  - `tests/unit/test_fact_grounding_real_model.py` (`8` skipped)
  - **Skip Reason:** `Real local GGUF/llama_cpp runtime unavailable (installed=False, version_matches_pinned=False, supports_gpu_offload=None, AUTHENTIQ_MODEL_PATH='').`

## Failures

None (`0` failed).

## Environment Limitations

1. **Real-model runtime unavailable:** `llama-cpp-python` (`t4` optional dependency) is not installed in `.venv`, and `AUTHENTIQ_MODEL_PATH` is not configured with a local `.gguf` model file. Consequently, the 13 real-model tests were skipped by pytest.
2. **Execution duration:** The full suite took `55m 02s` (`3302.71s`), primarily due to synthetic git bundle unbundling, repository scanning, and build/test subprocesses on Windows.

## Artifacts

- [full_test_output.txt](file:///e:/AIML_Projects/AuthentIQ/artifacts/test_results/full_test_output.txt)
- [test_summary.json](file:///e:/AIML_Projects/AuthentIQ/artifacts/test_results/test_summary.json)
- [TEST_REPORT.md](file:///e:/AIML_Projects/AuthentIQ/artifacts/test_results/TEST_REPORT.md)
