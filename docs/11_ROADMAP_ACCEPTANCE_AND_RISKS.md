# 11 — Roadmap, Acceptance Criteria and Risks

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Requirement IDs are in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md). Work packages (`WP-01`–`WP-24`) are defined in [`13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md`](13_ANTIGRAVITY_IMPLEMENTATION_GUIDE.md).

## 1. Timeline assumption & execution prerequisites

- **Schedule note:** The 21-step phase sequence below is a **relative baseline plan**, NOT a confirmed calendar commitment. Before starting implementation, confirm remaining calendar days until submission and compress scope using Section 6 (Cut Order) if fewer than 21 days remain.
- **Confirmed environment constraints (`starter-kit/`):**
  - `starter-kit/harness/` does **not** run natively in Windows PowerShell/CMD (`README.md`). Development & testing must run in **WSL2 / Linux / Docker / Kaggle / Colab**.
  - Starter-kit contracts (`OQ-1`–`OQ-9`, `OQ-16`, `OQ-18`) are now reconciled in [`06_DATA_MODELS_AND_HARNESS_CONTRACTS.md`](06_DATA_MODELS_AND_HARNESS_CONTRACTS.md); running `MinimalCopilot` on WSL/Linux/Kaggle remains the first operational check in `WP-01`.
  - Real T4 GPU access (Kaggle or Colab) is required from Day 1/2 to execute `E-01`–`E-05`.

## 2. Milestones and gates

| Gate | Target phase | Pass condition | Fallback if missed |
|---|---|---|---|
| **M1** Runtime & form decided | Phase 1 (Step 2) | `D-M1`–`D-M7` recorded with measured `E-01`–`E-04` data on T4 | Fall back to pinned dense Qwen3/Gemma-class GGUF on `llama.cpp` |
| **M2** Walking skeleton on real harness | Phase 1 (Step 4) | Valid end-to-end `MinimalCopilot`-equivalent skeleton passes `harness run` (both modes), `harness repro`, `harness rank`, and `repo_intel` runs on all 6 samples | Restrict tree-sitter languages to sample set + lexical fallback |
| **M3** Feature-complete core | Phase 2 (Step 10) | All 7 methods real (LLM-backed `start`/`suggest`/`record`, pure `rank`), zero `validation.json` problems/warnings on `candidate_01`–`06` | Apply cut order; protect core stability |
| **M4** Tested & calibrated | Phase 3 (Step 15) | Synthetic dev suite, attack suite, paired-fairness suite run; heuristics calibrated or explicitly marked provisional | Restrict to `AC-05`–`AC-13` critical invariants |
| **M5** Offline packaged & measured | Phase 4 (Step 18) | Clean offline Docker/notebook build passes `harness run` + `repro` + `rank` with latency, RAM, and VRAM measured (`DEL-2`) | Cut further optimisation |
| **M6** Submitted | Phase 4 (Step 21) | `RESEARCH.md` & `SOLUTION.md` (human-written) + clean-clone verification complete | No feature edits after Step 19 |

## 3. Phase-by-phase implementation sequence (relative Days 1–21)

### Phase 1 — Harness Verification, Runtime Gating & Walking Skeleton (Days 1–4)
- **Day 1 (`WP-01`, `WP-02`):** Verify `python3 -m harness candidates`, `run`, `repro`, and `rank` on `MinimalCopilot` inside WSL/Docker/Kaggle (`examples/scripts/demo_script.json`). Scaffold `ai_interviewer` package, pinned deps, test command. Start `E-01` (`llama.cpp` `sm_75` offline build + clean stdout check).
- **Day 2 (`WP-03`):** Run `E-02`–`E-04` on T4; build `llm_gateway` with closed schemas & fallbacks; record `D-M1`–`D-M7` for user approval.
- **Day 3 (`WP-04`, `WP-05`):** Implement `harness_adapter` (matching exact `starter-kit/schemas/*.json` + `ClassSystem` worker-thread / stdio JSON-lines rules) and `state_evidence` (ledger + `reference.py`-compatible `main` git & `normalize()` quote validators). Pass `harness run` (both modes), `harness repro`, and `harness rank` with stub core -> **working end-to-end skeleton early!**
- **Day 4 (`WP-06`, `WP-07`):** Implement `ingest` (read-only `/data`, identity scrub) and `repo_intel` (`git -c safe.directory=*` on `main`, tree-sitter + lexical fallback, `build_results` parsing). Profile all 12 sample repos (`candidate_01`–`06`).

### Phase 2 — Core Interview & Ranking System (Days 5–10)
- **Days 5–6 (`WP-08`, `WP-09`, `WP-10`):** Implement `claims` (project matching, claim atomisation & verification), `job` (JD requirement extraction & project relevance ordering), and `brief` rendering. Verify zero `validation.json` problems/warnings on `candidate_01`–`06`.
- **Days 7–8 (`WP-11`, `WP-12`):** Implement `planner` (4-area coverage matrix, anchored question pool, `suggest` single-line output) and `evaluator` (`asked` classification, checklist grading against `asked_text`, `record` feedback, ad-hoc question handling).
- **Days 9–10 (`WP-13`, `WP-14`):** Implement `judgment` (verdicts, `skills` `1..4|null`, `job_fit`, `heuristics[]`, `ai_only` `question: null` stop rule) and `report_rank` (`notes`, `report`, pure `rank` using `ranking/job_description.md`). Run full end-to-end integration + `harness repro` + `harness rank` across all 6 samples; collect v0 latency report.

### Phase 3 — Synthetic Validation, Security, Fairness & Calibration (Days 11–15)
- **Days 11–12 (`WP-15`):** Package label-first synthetic `candidate_NN` bundles (`git bundle create ... HEAD main`), verify via `harness candidates`, run dev suite via `harness run`, triage defects.
- **Day 13 (`WP-16`):** Execute attack suite (`V-1`–`V-12`) and paired-fairness/identity-swap tests (`E-09`, `E-10`).
- **Day 14 (`WP-17`):** Calibrate heuristics registry (`08` §5) on dev set; manually audit every `Not Author` and `Inconclusive` outcome.
- **Day 15 (`WP-18`):** **Deferred:** Counterfactual Engineering Challenge (`10_DIFFERENTIATING_FEATURE.md`) remains deferred until the core interview and reporting flow works; use this slot for core stability/edge-case hardening unless explicitly enabled after `M3`/`M4`.

### Phase 4 — Optimisation, Packaging & Submission (Days 16–21)
- **Day 16 (`WP-19`):** Profile bottlenecks, reduce RAM/VRAM/latency while preserving `harness repro` determinism.
- **Day 17 (`WP-20`):** Run held-out synthetic suite once; fix critical crashes/false accusations only.
- **Day 18 (`WP-21`):** Clean offline Docker build (`docker build -t submission .`, `--network none`) or Kaggle notebook end-to-end test; record final `DEL-2` latency, peak RSS, and peak VRAM across `candidate_01`–`06`.
- **Days 19–21 (`WP-22`–`WP-24`):** Human writes `RESEARCH.md` & `SOLUTION.md` (zero AI drafting!); **final submission packaging check (pending task: confirm `docs/` vs `doc/` per `OQ-10` before final submission)**; run final `repro`, `check`, and `rank` regression from clean clone; submit.

*Bonus feature (`BON-1`–`BON-4`) stays unscheduled unless core is verified by Day 18.*

## 4. Human-only lane

- Days 1–10: Read primary literature (`03` §1 & §8–9) and inspect `candidate_01`–`06` qualitatively; approve pending decisions (`07`).
- Days 8–11: Author label-first specs for `P01`–`P09` and held-out set before runs.
- Days 11–20: Write `RESEARCH.md` and `SOLUTION.md` personally (`DOC-1`–`DOC-6`, `<= 2,500` words target).

## 5. Acceptance criteria: Official vs Internal targets

### Official / Harness acceptance criteria (mandatory for valid judging)
- **AC-O1 (`REP-5`, `AIO-4`):** `python3 -m harness run` returns `exit_code == 0` (`validation.json` `valid: true`, `0` problems, `0` limit violations, ideally `0` warnings) in both `copilot` and `ai_only` modes across all 6 samples (`MinimalCopilot` comparison).
- **AC-O2 (`CON-3`):** `start <= 600 s`, `rank <= 600 s` (including container launch in Docker/stdio), all other calls `<= 20 s`, process exit `<= 10 s` after stdin EOF.
- **AC-O3 (`INT-1`, `AIO-3`):** Never `> 10` questions; `ai_only` terminates cleanly via `question: null`.
- **AC-O4 (`TRU-5`):** `100%` of cited `code`, `commit`, `build`, `answer`, `resume`, `job_description` evidence resolves in `harness check` (`reference.py`).
- **AC-O5 (`TRU-7`, `RNK-5`):** `python3 -m harness repro` exits `0` (`identical: true`) and repeated `python3 -m harness rank` runs yield identical `ranking.json` on `candidate_01`–`06`.
- **AC-O6 (`CON-1`, `CON-4`, `CON-5`, `CON-10`):** Zero runtime network access (`--network none`), pinned versions + hashes, zero non-protocol `stdout` bytes.
- **AC-O7 (`DEL-1`–`DEL-3`, `DOC-1`–`DOC-6`):** Clean repo/notebook, `DEL-2` latency/RAM/VRAM report, candidate-authored `RESEARCH.md` & `SOLUTION.md` within word limits.

### Internal engineering targets (`[PROPOSED]`)
- **AC-I1:** `start <= 300 s` and other calls `P95 <= 10 s` (`04` §2).
- **AC-I2:** `0` false `Not Author` verdicts on genuine-author synthetic personas (report `n` and `3/n` bound).
- **AC-I3:** `0` verdict/level/ranking changes across attack (`V-1`–`V-12`) and paired-fairness/identity-swap suites (`P01`/`P02`/`P03`/`P22`).
- **AC-I4:** `P06` never receives `Author`; thin-evidence personas (`P12`, `P16`, `P17`, 0 turns) receive `Inconclusive`.
- **AC-I5:** All `report.heuristics[]` entries complete with calibrated or honestly marked `"provisional"` origins (`TRU-6`).
- **AC-I6:** Ranking cases `R-1`–`R-7` match expected ordering and uncertainty notes (`09` §7b).

## 6. Contingency cut order

If behind schedule, cut in order: (1) Bonus pipeline; (2) Differentiator `T3`/`T4`, then all of `10`; (3) Ad-hoc LLM checklist (`MT-07`) -> lexical fallback; (4) `vLLM` / `Qwen3.5` challengers (`E-06`, `E-07`); (5) Extra optimisation beyond top bottleneck; (6) Explanation video.
**Never cut:** `harness_adapter` + schema/evidence validators, conservative verdict rules, `harness repro` determinism, `stdout` hygiene, fairness/injection checks, `DEL-2` measurements, `RESEARCH.md`, `SOLUTION.md`.

## 7. Risk register (reconciled)

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-01 | Windows host cannot run `starter-kit/harness` natively | H | M | Verified in `README.md`: run harness & Docker in WSL2 / Linux / Kaggle / Colab |
| R-02 | Docker `start`/`rank` launch clock exceeded by model loading | M | H | `D-013` keeps `rank` LLM-free; measure model load in `E-02`; keep model compact |
| R-03 | `git` dubious ownership failure on read-only `/data` mount | M | H | Set `git config --system --add safe.directory '*'` and pass `-c safe.directory=*` (`PROTOCOL.md`) |
| R-04 | `ClassSystem` thread affinity crash (e.g. SQLite) | L | M | Open any stateful handles inside `start()`/`rank()`, never `__init__` (`CON-10`) |
| R-05 | Small model mislabelling causes false accusation | M | H | `D-005` multi-source contradiction bar + `Inconclusive` default |
| R-06 | `stdout` contamination breaks stdio/Docker protocol | M | H | Route all logs/warnings to `stderr`; test with `--docker-image` early (`WP-04`) |
| R-07 | Remaining calendar time shorter than 21 days | M | H | Confirm deadline before Day 1; apply Section 6 cut order immediately |
| R-08 | Accidental AI drafting of `RESEARCH.md` / `SOLUTION.md` | L | Crit | Strict rule in `13`; agent forbidden from touching those files |
| R-09 | Remaining `D-002`–`D-016` core sign-off, `D-M1`–`D-M7` empirical selection, and final `docs/` vs `doc/` packaging check | M | M | Proceed to `WP-01`/`E-01`–`E-05`; keep `docs/` unchanged now and resolve `doc/` check at `WP-24` packaging |
