# AuthentIQ — Startup & Testing Guide

## 1. Prerequisites

- **Python:** `>= 3.10` (`pyproject.toml`; target container is Python `3.11`, locally verified on Windows Python `3.13.7`).
- **Git:** `git` CLI available on `PATH` (used read-only on `main` branches).
- **OS for Starter-Kit Harness:** Linux, macOS, WSL2, Docker, Kaggle, or Colab. Running `starter-kit/harness` directly in Windows PowerShell/CMD is not supported by the organiser (`starter-kit/README.md`).

---

## 2. Environment Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

For Linux / macOS / WSL2:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Optional local GPU inference extra (requires CUDA-capable `llama-cpp-python` build and a local `.gguf` file):

```bash
pip install -e ".[t4]"
```

---

## 3. Model & Runtime Configuration

Environment variables read by `stdio_server.py` (`runtime_config_from_environment()`):

| Variable | Allowed Values | Default | Purpose |
|---|---|---|---|
| `AUTHENTIQ_RUNTIME_BACKEND` | `mock` \| `llama_cpp` | `mock` | Selects `MockLLMRuntime` or `LlamaCppRuntime`. |
| `AUTHENTIQ_MODEL_PATH` | Local `.gguf` path | Unset | Required when `AUTHENTIQ_RUNTIME_BACKEND=llama_cpp`. |
| `AUTHENTIQ_N_CTX` | Integer `>= 256` | Unset (512 lib default) | Context window tokens; set explicitly (e.g. `4096`) in real mode. |
| `AUTHENTIQ_N_GPU_LAYERS` | Integer `>= -1` | `-1` | GPU offload layers (`-1` = all layers). |
| `AUTHENTIQ_N_THREADS` | Integer `>= 1` | Unset | CPU thread count. |
| `AUTHENTIQ_N_BATCH` | Integer `>= 1` | Unset | Prompt-processing batch size. |
| `AUTHENTIQ_FLASH_ATTN` | `true/false`, `yes/no`, `on/off`, `1/0` | Unset | Flash-attention toggle. |

**Fallback & Failure Behavior:**
- **When unset (`mock`):** Runs deterministically without a GPU or `.gguf` file. `AuthentIQCopilot.record()` returns simulation-only feedback (`follow_up=None`) and does not fabricate assessment evidence.
- **When `llama_cpp` is requested without a valid `.gguf` or GPU:** `start()` fails closed with `RuntimeUnavailableError` (never silently falls back to `mock`).

---

## 4. Running Tests

All unit, integration, security, fairness, robustness, and scripted adaptive tests run locally without a `.gguf` model:

```powershell
# 1. Targeted adaptive follow-up & LLM gateway tests (87 tests)
.\.venv\Scripts\python.exe -m pytest tests/unit/test_llm_gateway.py tests/unit/test_llm_gateway_stage_a.py tests/unit/test_adaptive_decision.py tests/unit/test_interview_memory.py tests/unit/test_mt10_followup.py tests/unit/test_copilot_adaptive_followup.py -v

# 2. Full test suite (619 passed, 0 failed, 13 real-model tests skipped without GGUF)
.\.venv\Scripts\python.exe -m pytest -q

# 3. Focused real-model tests (Kaggle T4 / Linux with AUTHENTIQ_MODEL_PATH set)
python -m pytest -v -s --tb=short tests/unit/test_atomic_checklists_real_model.py tests/unit/test_fact_grounding_real_model.py
```

---

## 5. Running the Organiser Harness (WSL2 / Linux / Docker / Colab / Kaggle)

*(Requires a POSIX environment supported by `starter-kit/harness`.)*

```bash
cd starter-kit

# Copilot mode on sample candidate_01
PYTHONPATH=../src python3 -m harness run \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --candidate candidates/candidate_01 \
  --script examples/scripts/demo_script.json \
  --out ../runs/demo_c01

# AI-only mode
PYTHONPATH=../src python3 -m harness run \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --candidate candidates/candidate_02 \
  --mode ai_only \
  --out ../runs/demo_c02

# Reproducibility check
PYTHONPATH=../src python3 -m harness repro \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --candidate candidates/candidate_01 \
  --script examples/scripts/demo_script.json

# Standalone ranking across completed runs
PYTHONPATH=../src python3 -m harness rank \
  --class ai_interviewer.copilot:AuthentIQCopilot \
  --runs ../runs/demo_c01 ../runs/demo_c02 \
  --job-description ranking/job_description.md \
  --out ../runs/demo_ranking
```

---

## 6. Verification Boundaries

- **Locally verified (latest `2027-01-01`: `675 passed, 0 failed, 13 skipped` in `2955.34s`; historical baseline: `619 passed, 0 failed, 13 skipped`):** Deterministic core, `EvidenceLedger`, `JudgmentEngine`, Pareto `rank()`, `MockLLMRuntime`, scripted `MT-10` adaptive follow-ups, Stage 4E `MT-05` compact schema/priority prompt/config precedence, and fake-binding `LlamaCppRuntime`.
- **Kaggle T4 Real-Model Milestone (`MT-07` + `EV-01`: `13 passed, 0 failed in 67.49s`, exit code `0`):** Verified on Kaggle Linux (`Python 3.12.3`, `pytest 9.2.0`, NVIDIA Tesla T4 `14,911 MiB` visible VRAM, `CUDA_VISIBLE_DEVICES=0`, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python 0.3.38`, `n_ctx=4096`). Covers `5/5` `MT-07` cases and `8/8` `EV-01` cases (`direct_support`, `partial_support`, `unrelated_evidence`, `contradictory_evidence`, `ambiguous_evidence`, `multiple_excerpts`, `truncated_evidence`, `prompt_injection_in_repo`). Two `MT-07` cases (`multi_step_impl` ~1.26s, `security_middleware` ~1.30s) logged `EV-01` gateway timeout fallbacks and passed via accepted fallback behavior. Verified improvements: status-conditioned `EV-01` union JSON schema, deterministic claim-completeness safeguard against unsupported named technologies, bounded `EV-01` truncated-excerpt payload, concise structured output, and preserved prompt-injection and citation-validation safeguards. This milestone covers focused `MT-07`/`EV-01` real-model tests only and is distinct from full end-to-end organiser harness validation.
- **Kaggle T4 Scripted-Interview Benchmarks (Stages 1–3B, `n_ctx=4096`, `n_batch=128`, `flash_attn=False`, `n_gpu_layers=-1`, `MT-05` budget `1800`):** Stages 1 (Telemetry, `99` unit passed), 2 (Grammar Caching, `109` unit passed), 3 (`MT-05` 1800-token Budget, `28` `repo_intel` passed), and 3B (`MT-05` Observability, `9+4` unit passed) are implemented and locally tested. On T4, grammar cache hits and deterministic `MT-05` batching (`Tlawng Raft`: 2 batches of 1,662 & 1,764 toks; `Selfchat`: 2 batches of 1,657 & 1,783 toks) were verified, but all 4 `MT-05` batches still timed out at ~9s, yielding `Verdict: Inconclusive` (`0` evidence items, 3 turns, understanding/design reasoning unassessed) with harness exit code `0`. Exit code `0` does not establish semantic assessment quality (see [`archive/engineering_log.md`](archive/engineering_log.md)).
- **Kaggle T4 Isolated `MT-05` Optimization (Stages 4A–4E, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`):** Stages 4A–4D (`scripts/bench_stage4_mt05.py`) identified decode (`12.1–12.6s` at `224` tokens) as the bottleneck and validated `max_length=3, max_tokens=128` + priority prompt (`~7.10s–7.44s`, `3/3` schema-valid). Stage 4E implemented `MT05Output.decisions` `max_length=3`, `MT-05` `max_tokens=128`, priority prompt, and `n_batch=512`/`flash_attn=True` defaults for `backend="llama_cpp"`. Isolated Stage 4E T4 `MT-05` benchmarks (`12/12` schema-valid, `3` decisions/call, grammar cache hits on subsequent calls) achieved `7.59s` (`B128/FA-OFF`), `7.24s` (`B512/FA-OFF`), `7.20s` (`B128/FA-ON`) on `Selfchat`, and `7.89s` (`B128/FA-OFF`), `7.47s` (`B512/FA-OFF`), `7.50s` (`B128/FA-ON`) on `Tlawng Raft`. Qualifications: `2` calls/config were reported (`--repeats 3` requested), combined `B512 + FA-ON` has not yet been directly benchmarked, and in `runs/stage4e_direct_e2e_20270101_131754` `4/4` `MT-05` calls succeeded while `0` verified evidence items were produced (`3` scripted Q&A mismatches, `MT-04` `9s` timeout at `526` toks, `MT-09` `4s` timeout at `198` toks after `2` earlier passes). Follow-up fixes (`candidate_01_grounded_script.json`, `test_e2e_evidence_pipeline.py`, `MT-04` `max_tokens=192`/`max_length=10`, `MT-09` `max_tokens=96`/`max_length=6`) passed `107` local mock/unit tests; **full end-to-end real-model interview rerun remains pending**.
- **Kaggle T4 E2E Run (`runs/final_validation_20270101_170611`, `1` Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`):** All `3` explicit scripted Q&A turns were asked with aligned answers, but `suggest()` repeated the same `find_tags` question on all `3` turns (overridden by the script). All `3` `record()` calls returned `"I could not assess this answer because the asked question has insufficient validated checklist evidence."`, producing `verdict: Inconclusive` and empty evidence lists (`top-level`, `project`, `understanding`, `design_reasoning`). Measured task diagnostics: `MT-04` (`max_tokens=144`, `prompt_tokens=547`, `generation=144`, `total=7912.94 ms`, `finish_reason=length`, `schema_valid=false`, `fallback=true`, `9s` budget); `MT-09` (`max_tokens=64`, `prompt_tokens=218/249/238`, `generation=64` on all `3` calls, `total=3338–3561 ms`, `finish_reason=length`, `schema_valid=false`, `fallback=true`, `4s` budget); `MT-07` (`1st` call timed out at `8.5s`, subsequent calls succeeded including `6.2s`). Consolidated fixes applied in commit `cd62292`.
- **Kaggle T4 E2E Run (`runs/cd62292_e2e_20270101_174551` / `runs/cd62292_logs_20270101_174551`, `1` Tesla T4, `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, `n_ctx=4096`, `n_batch=512`, `flash_attn=true`):** Question progression succeeded across `6` distinct questions and `MT-09` passed `3/3` (`42`, `62`, `56` tokens, `2607–3761 ms`, `schema_valid=True`, `fallback=False`), but `0` evidence items were produced and `0` concrete JD requirements were extracted. Root causes identified from logs and code: (1) `ExtractedRequirement.skills` `max_length=3` caused `ValidationError` in `job/extractor.py` `extract_requirement_lines_fallback()` on `['postgresql', 'sql', 'sqlite', 'storage']` before `MT-04` was invoked; (2) all `3` `MT-07` calls (`prompt_tokens=942/1390/936`, `1066–1449 ms`) generated `5` tokens (`{"facts": []}`, schema-valid but empty), skipping `EV-01` (`0` `EV-01` log entries) and falling back to non-assessable lexical checklists. Fixes applied: `ExtractedRequirement.skills` `max_length=10` (preserving all distinct skills in `job/extractor.py`), `MT-07` prompt updated to extract `1-2` observed facts whenever relevant excerpts are supplied (`DEFAULT_MT07_MAX_EXCERPT_CHARS=1100`), diagnostic logging added to `resolve_adhoc_checklist()`, and regression tests added.
- **Kaggle T4 E2E Milestone (`runs/verified_e2e_20270101_211642`, commit `9839c65`, `2027-01-01`):**
  - **Objective:** Verify end-to-end grounded evidence generation (`MT-07` → `EV-01` → `MT-08` → `EvidenceLedger` → `JudgmentEngine` → `report.json`) under the `< 20s` interactive limit.
  - **Hardware & Runtime:** NVIDIA Tesla T4 (`16 GB` VRAM), `Qwen2.5-7B-Instruct Q4_K_M`, `llama-cpp-python==0.3.38`, offline deterministic inference (`n_ctx=4096`, `n_gpu_layers=-1`, `n_batch=512`, `flash_attn=true`, `require_gpu_offload=true`).
  - **Implementation Changes (`15b8abd`–`9839c65`):** `MT-07` single highest-signal fact prompt with `DEFAULT_MT07_MAX_EXCERPT_CHARS=800` (`MT07Output.facts` `max_length=2` preserved); `EV-01` `6.5s` aggregate grounding budget; `MT-10` Phase B deadline guard (`remaining < 4.0s`); `Turn evidence diag` structured metadata logging in `copilot.py`; explicit `MT-06` area/level rubric (`1=what, 2=how, 3=why/trade-offs, 4=adapt/hypothetical`).
  - **Targeted Local Tests:** `test_llm_gateway.py` + `test_inference_efficiency_configs.py` (`81 passed` in `9.37s`), `test_asked_handler.py` (`17 passed` in `451.52s`), `test_judgment.py` + `test_e2e_evidence_pipeline.py` (`43 passed` in `1119.33s` prior to `9839c65` prompt-only/test commit). Full local `pytest` suite not re-run after `cd62292`–`9839c65`.
  - **Real T4 Results:** All `3` `record()` calls completed `< 20s` (`12.30s`, `15.04s`, `12.13s`). Turn `1` (`understanding L2`, `1` fact, `EV-01=supported`, `MT-08=covered`, `fallback=False`, `valid_repo_anchors=1`, `evidence_built=1`, `ledger 33→34`, `unassigned=[]`); Turn `2` (`understanding L2`, `1` fact, `EV-01=supported`, `MT-08=covered`, `fallback=False`, `valid_repo_anchors=1`, `evidence_built=1`, `ledger 34→35`, `unassigned=[]`); Turn `3` (`ownership L2`, `1` fact, `EV-01=supported`, `MT-08=covered`, `fallback=False`, `valid_repo_anchors=1`, `evidence_built=1`, `ledger 35→36`, `judgment_links=2`, `unassigned=[3]`). Final report: `verdict: Inconclusive`, `skills.understanding.level=1` (`4` evidence entries = `2` answer/code pairs), `skills.ownership: null / []`, `skills.design_reasoning: null / []`, `projects[].evidence: []`, `report.evidence: []`.
  - **Policy Explanation & Known Limitations:** This run validates evidence generation and `understanding` assessment, **not** full candidate assessment. Turn `3` was intentionally unassigned by `resolve_ownership_turn_target()` (`interviewer_own_not_ownership_evidence`), and `D5`, `B-01`, `UQ-5`, `D6` (with `D7` status preserved) remain `[OPEN]` policy gates keeping `verdict="Inconclusive"`, `skills.ownership=null`, `projects[].evidence=[]`, and `report.evidence=[]`. `design_reasoning` L3/L4 has not yet been validated in a real T4 E2E run.
  - **Next Steps:** Run real T4 E2E coverage on `design_reasoning` L3/L4 and planned `QT-5`/`QT-6`/`QT-7` turns, and re-run the full local `pytest` suite.
- **Previously reported Kaggle T4 (`E-04`):** `Qwen2.5-7B-Instruct Q4_K_M` with `llama-cpp-python==0.3.38` was recorded as **PASS** on `json_schema` reliability (`200/200`, 100%; raw E-04 logs are not committed in this repository).
- **`E-05` & End-to-End T4 Harness:** Tooling (`scripts/bench_e05_probe.py`) and fixtures exist, but no `E-05` execution logs or acceptance status are committed in this repository.
