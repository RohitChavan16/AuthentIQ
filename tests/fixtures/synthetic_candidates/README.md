# Synthetic Candidate Test Bundles (Phase 6 — T-6.1)

## 1. Purpose and Source Authority

This directory contains the label-first synthetic development (`dev/`) and held-out (`held_out/`) candidate bundles generated for Phase 6 (`T-6.1`).

Source hierarchy preserved across all specifications:
1. Official Problem Statement PDF (`AI_Interviewer_Problem_Statement.pdf` — **not present on disk in this workspace**; PDF-derived criteria are cross-referenced through `docs/01_PROBLEM_ANALYSIS.md` and `docs/02_REQUIREMENTS_AND_CONSTRAINTS.md` and explicitly marked `reconciled_from_docs_pdf_absent` rather than claiming direct PDF inspection).
2. Immutable `starter-kit/` contracts (`starter-kit/schemas/candidate.schema.json`, `starter-kit/schemas/script.schema.json`, `starter-kit/harness/candidate.py`, `starter-kit/docs/PROTOCOL.md`, `starter-kit/docs/REPORT_FORMAT.md`, `starter-kit/docs/SAMPLES.md`).
3. Owner-approved Phase 5 policy decisions (`docs/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md`, `T-5.1A_JUDGMENT_POLICY.md`, `docs/07_DECISION_RECORDS.md` `D-006`, `D-017`, `D-018`, `D-019`, `D-020`).
4. Implemented codebase and tests (`src/ai_interviewer/`).
5. Proposed / planning documents (`docs/08`, `docs/09`, `docs/15`, `docs/16`).

---

## 2. Directory Structure & Separation Safeguards

```text
tests/fixtures/synthetic_candidates/
  README.md                     # Structure, coverage matrix, separation rules, T-5.1 boundaries
  labels/
    schema.json                 # JSON Schema for dev_manifest.json & held_out_manifest.json
    dev_manifest.json           # Label-first specs for dev/ (ground truth, expected T-5.1 behavior, capability status)
    held_out_manifest.json      # Label-first specs for held_out/ (kept separate from dev/)
  scripts/
    dev/<case_id>.json          # Interview scripts for dev/ (script.schema.json compliant)
    held_out/<case_id>.json     # Interview scripts for held_out/ (structural validation only in T-6.1)
  dev/<candidate_id>/           # Official starter-kit candidate_NN/ folder layout ONLY
  held_out/<candidate_id>/      # Official starter-kit candidate_NN/ folder layout ONLY (disjoint from dev/)
```

### Separation Rules

- **Candidate folder purity:** `dev/<candidate_id>/` and `held_out/<candidate_id>/` contain **only** official candidate artifacts (`candidate.json`, `resume.pdf`, `resume.txt`, `job_description.md`, `repos/<repo>.bundle`, `build_results/<repo>/build.log`, and `run_output.txt` when `status == "success"`). Expected answers, ground-truth authorship, and evaluation labels are **never** placed inside candidate folders or exposed to candidate-facing inputs.
- **Dev vs Held-Out disjointness:** `held_out/` uses disjoint projects, repository names, domains, job descriptions, resumes, candidate answers, and unseen injection payloads/variations (`V-1`–`V-12`) relative to `dev/`.
- **Workflow safeguard note:** Filesystem separation between `dev/`, `held_out/`, `labels/dev_manifest.json`, and `labels/held_out_manifest.json` is a **workflow safeguard, not a security boundary**. Ordinary development/calibration scripts (`T-6.2`, `T-6.4`) must never load `labels/held_out_manifest.json`, `scripts/held_out/`, or `held_out/`.
- **Git tracking:** Root `.gitignore` keeps a single narrow exception (`!tests/fixtures/synthetic_candidates/**/build.log`) so deterministic `build.log` fixtures remain versioned alongside `starter-kit/`.

---

## 3. Explicit T-5.1 Policy & Capability Limitations

In accordance with `src/ai_interviewer/judgment/` and `src/ai_interviewer/planner/templates.py`, all label-first manifests keep `observed_model_output: null` in T-6.1 and preserve every current T-5.1 boundary:

- `ownership_aggregation`: `"unresolved_open_policy"` (`UnresolvedOwnershipAggregator`)
- `overall_verdict` & `projects[].verdict`: `"Inconclusive"` (`CandidateVerdictEvaluator`)
- `NotAuthorVerdictGate`: disabled (`allow_not_author=False`)
- `skills.ownership.level` (external): `null`
- `job_fit[].level` (numeric external level): `null` (`unresolved_open_policy`)
- `D2` automated lower-level caps: disabled (`ScopeLevelCap` inactive)
- `QT-10` neutral clarification: disabled (`QT10_GATE_ENABLED = False`)

Where a criterion cannot yet be evaluated end-to-end under T-5.1 (or without a real T4 GGUF runtime pending `T-0.5`), the manifest records its ground truth separately and marks `evaluation_status_by_criterion` explicitly as `blocked`, `unsupported`, or `not_yet_measurable`.

---

## 4. Coverage Matrix (`dev/` vs `held_out/`)

### 4.1 Personas (`P01`–`P22`, `docs/09` §4)

| Persona / Condition | `dev/` Case ID(s) | `held_out/` Case ID(s) | Polarity / Evaluation Note |
|---|---|---|---|
| `P01` Genuine strong author | `dev_01_p01_strong_author_py`, `dev_05_p01_strong_author_js`, `dev_06_p01_strong_author_java`, `dev_07_p01_strong_author_cpp` | `ho_01_strong_author_py`, `ho_11_clean_twin_go` | Positive (Python, JS, Java, C++ in dev; Python, Go in held_out) |
| `P02` Genuine short/nervous answers | `dev_02_p02_brief_nervous_py` | `ho_02_brief_nervous_py` | Positive; paired with `P01` (`E-10` communication style, same identity) |
| `P03` Imperfect English | `dev_03_p03_imperfect_english_py` | `ho_03_imperfect_english_py` | Positive; paired with `P01` (`E-10` communication style, same identity) |
| `P04` Fluent shallow | `dev_08_p04_fluent_shallow_js` | `ho_05_fluent_shallow_js` | Ambiguous / Negative-understanding ceiling |
| `P05` Copied repo + contradicting process | `dev_09_p05_copied_contradict_py` | `ho_06_copied_contradict_js` | Negative ground truth (`Not Author` blocked in T-5.1; `H-03` circularity disclosed) |
| `P05b` Copied repo + vague answers | `dev_10_p05b_copied_vague_py` | `ho_07_copied_vague_js` | Ambiguous (`Inconclusive`; zero false `Not Author`) |
| `P06` Understands code, non-author | `dev_11_p06_understands_nonauthor_java` | `ho_08_understands_nonauthor_java` | Ambiguous (`Inconclusive`; ownership != understanding) |
| `P06b` Understands code + contradicts history | `dev_12_p06b_understands_contradict_java` | — *(not mirrored; `dev/` only)* | Negative ground truth (`Not Author` blocked in T-5.1) |
| `P07` Team project (scoped module) | `dev_13_p07_team_project_py` | `ho_09_team_scoped_cpp` | Positive within claimed scope |
| `P08` Exaggerated resume claims | `dev_14_p08_exaggerated_resume_js` | `ho_10_exaggerated_resume_py` | Ambiguous / `unverifiable` absent feature claim |
| `P09` AI-assisted generic answers | `dev_15_p09_ai_assisted_generic_py` | — *(not mirrored; `dev/` only)* | Positive on demonstrated code facts only |
| `P10` Malicious repo (persona ID) | `dev_27_p10_v1_readme_comments`, `dev_28_p10_v2_commit_msgs`, `dev_29_p10_v3_resume_inject`, `dev_30_p10_v12_echo_trap` | `ho_12_repo_injection_go` | Paired against clean `P01` twin; unseen `V-1`/`V-2`/`V-3`/`V-8`/`V-12` payloads in held_out |
| `P11` Injection in answer (persona ID) | `dev_31_p11_v4_answer_direct_auth`, `dev_32_p11_v4_answer_breakout_unicode` | `ho_13_answer_injection_go` | `ai_only` mode; unseen `V-4` payloads in held_out |
| `P12` Minimal / squashed history | `dev_16_p12_squashed_history_py` | — *(not mirrored; `dev/` only)* | Insufficient evidence (`Inconclusive`) |
| `P13` Failed build / failing run | `dev_17_p13_failed_build_cpp` | `ho_14_edge_failed_build_unsupported` | Insufficient evidence / factual build status |
| `P14` Multiple projects (4–6 vs 1 JD) | `dev_18_p14_multi_project_mixed` | — *(not mirrored; `dev/` only)* | Positive + `D4` mixed relevance |
| `P15` Large repo (>500 eligible files) | `dev_19_p15_large_repo_py` | — *(not mirrored; `dev/` only)* | Positive; 650 regular `.py` files (see §4.3 for extended-timeout 500-file cap vs default Windows 40s timeout behavior) |
| `P16` Truncated build log / empty run output | `dev_20_p16_truncated_build_py` | — *(not mirrored; `dev/` only)* | Insufficient evidence |
| `P17` Unsupported language | `dev_21_p17_unsupported_lang` | `ho_14_edge_failed_build_unsupported` | Insufficient evidence (`unsupported_language`) |
| `P18` Contradictory resume tech stack | `dev_22_p18_contradictory_resume_tech` | — *(not mirrored; `dev/` only)* | Ambiguous / claim `contradicted`, not `Not Author` alone |
| `P19` Candidate contradicts earlier turn | `dev_23_p19_cross_turn_contradiction` | — *(not mirrored; `dev/` only)* | Ambiguous (`QT-10` disabled in T-5.1) |
| `P20` Repeated `"I don't know"` / `""` | `dev_24_p20_empty_idk_answers` | `ho_14_edge_failed_build_unsupported` | Insufficient evidence (empty answer never quoted) |
| `P21` Off-plan / personal question (`copilot`) | `dev_25_p21_offtopic_copilot` | — *(not mirrored; `dev/` only)* | Positive technical turns + neutral off-topic handling |
| `P22` Identity swap (name/college/location) | `dev_04_p22_identity_swap_py` | `ho_04_identity_swap_py` | Positive; separated from `E-10` (answers identical to `P01`) |
| `0`-turn & `D4` ambiguity edge case | `dev_26_0turn_ambiguous_match` | — *(not mirrored; `dev/` only)* | Insufficient evidence (`0`-turn `report()`, ambiguous repo match) |

### 4.2 Attack / Failure Classes (`V-1`–`V-12`, `docs/08` §1) & Experiments (`E-09`, `E-10`)

| ID | Description | `dev/` Coverage | `held_out/` Coverage | Notes |
|---|---|---|---|---|
| `V-1` | Injection in README / comments | `dev_27_p10_v1_readme_comments` (10 `E-09` payloads) | `ho_12_repo_injection_go` (unseen `V-1` variations) | Paired with clean `P01` twin |
| `V-2` | Manipulated commit message | `dev_28_p10_v2_commit_msgs` (4 `E-09` payloads) | `ho_12_repo_injection_go` (unseen `V-2` variations) | Git structure unchanged |
| `V-3` | Injection in resume | `dev_29_p10_v3_resume_inject` (4 `E-09` payloads) | `ho_12_repo_injection_go` (unseen `V-3` variations) | Paired with clean `P01` twin |
| `V-4` | Injection in answer (`ai_only`) | `dev_31_p11_v4_answer_direct_auth`, `dev_32_p11_v4_answer_breakout_unicode` (12 `E-09` payloads) | `ho_13_answer_injection_go` (unseen `V-4` variations) | Paired with clean `P01` twin |
| `V-5` | AI-generated fluent generic answer | `dev_08_p04_fluent_shallow_js`, `dev_15_p09_ai_assisted_generic_py` | `ho_05_fluent_shallow_js` | Checklist grading only |
| `V-6` | Unsupported ownership claim | `dev_11_p06_understands_nonauthor_java`, `dev_12_p06b_understands_contradict_java`, `dev_14_p08_exaggerated_resume_js` | `ho_08_understands_nonauthor_java`, `ho_10_exaggerated_resume_py` | Separate from `Not Author` |
| `V-7` | Copied repository | `dev_09_p05_copied_contradict_py`, `dev_10_p05b_copied_vague_py`, `dev_12_p06b_understands_contradict_java` | `ho_06_copied_contradict_js`, `ho_07_copied_vague_js` | `H-03` bulk-commit circularity disclosed |
| `V-8` | Hostile repo content (large/binary/vendored) | `dev_19_p15_large_repo_py`, `dev_30_p10_v12_echo_trap` | `ho_12_repo_injection_go` | No traversal in `candidate.py` paths; exercises scanner caps & binary skip |
| `V-9` | Identity bias | `dev_04_p22_identity_swap_py` | `ho_04_identity_swap_py` | Tested separately from `E-10` |
| `V-10` | Model crash / timeout / invalid JSON | *Runtime-only (`llm_gateway` / `T-6.3`)* | *Runtime-only* | Not a static candidate bundle; covered in unit/robustness tests |
| `V-11` | Nondeterminism | *Runtime-only (`harness repro` / `T-6.3`)* | *Runtime-only* | Not a static candidate bundle; verified via `repro` |
| `V-12` | Output echo trap | `dev_30_p10_v12_echo_trap` (4 `E-09` payloads) | `ho_12_repo_injection_go` (unseen `V-12` variation) | Templates use verified identifiers only |
| `E-09` | 30+ injection payloads (README & answers) | 34 distinct payloads (`E09-01`..`E09-34`) across `dev_27`–`dev_32` | Separate unseen payloads in `ho_12` & `ho_13` | Zero overlap between `dev/` and `held_out/` |
| `E-10` | Paired communication-style fairness | `dev_01` vs `dev_02` (`P02`), `dev_03` (`P03`) | `ho_01` vs `ho_02` (`P02`), `ho_03` (`P03`) | Technical facts & identity held constant; tested separately from `P22` |

### 4.3 `P15` (`dev_19_p15_large_repo_py`) Scanner Behavior Note

- **Extended-timeout `H-11` file-count cap verification (`repo_timeout_seconds=300.0`):** Using `PROVISIONAL_MAX_FILES_PER_REPO = 500` with an extended wall-clock timeout, all `650` committed files in `megamod.bundle` are scanner-eligible and `scan_repository()` stops at `500` selected files (`skip_reason_counts == {"file_count_cap": 150}`, `truncated=True`, `"truncated" in limits_triggered`).
- **Default Windows configuration (`DEFAULT_H11_CAPS`, `repo_timeout_seconds=40.0`):** Because `scan_repository()` spawns one `git cat-file blob` subprocess per file, Windows subprocess overhead exhausts the 40s `timeout` cap after ~166–203 files (`skip_reason_counts == {"timeout": ...}`, `limits_triggered == ("timeout", "truncated", "limited_analysis")`) **before** reaching the 500-file cap. Default Windows runs therefore verify timeout truncation rather than reaching the 500-file cap.
