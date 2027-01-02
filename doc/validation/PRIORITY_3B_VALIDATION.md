# AuthentIQ — Real-Model Assessment Quality Validation (Priority 3B, Tesla T4)

## 1. Objective and Scope

This report documents the Priority 3B real-model assessment quality validation of `AuthentIQCopilot` executed on Kaggle NVIDIA Tesla T4 with quantized local GGUF weights via `llama.cpp`. It exercises all six controlled assessment scenario groups (`S1`–`S6`, `14` isolated scenarios) through the real AuthentIQ pipeline (`start` → `suggest` → `asked` → `record` → `notes` → `report`):

1. **S1 — Understanding (`QT-1`):** Accurate vs. partial vs. fluent-but-incorrect explanations.
2. **S2 — Design Reasoning L3 (`QT-3`):** Genuine rationale/trade-off vs. descriptive-only explanation.
3. **S3 — Design Reasoning L4 (`QT-4`):** Concrete adaptation (`HypotheticalAdaptationRecord`, `is_historical_ownership=False`) vs. generic hand-waving.
4. **S4 — Ad-Hoc Question Routing (`interviewer_own`):** Grounded understanding (`adhoc_mt07`) vs. ad-hoc ownership (`unassigned_turn_evaluations`).
5. **S5 — Planned Ownership (`QT-5`, `QT-6`, `QT-7`):** Targeted internal `AtomicClaimRecord` progression with conservative `null` external ownership.
6. **S6 — Contradiction & Unsupported Claims:** Contradictory answer isolation and unsupported resume claim handling (`Inconclusive`).

---

## 2. Hardware and Runtime Configuration

- **Commit Tested:** `44147260552da5a16275edd18394c8a718e7aebf`
- **Execution Timestamp (UTC):** `2027-01-02T15:34:29.924417+00:00`
- **Hardware:** Kaggle Tesla T4 (`nvidia-smi` reported `Tesla T4, Tesla T4`, `visible=2`)
- **Backend / Runtime Label:** `llama_cpp` (`real_gguf`)
- **Model:** `Qwen2.5-7B-Instruct Q4_K_M` (`/kaggle/working/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf`)
- **Effective Inference Configuration:**
  - `n_ctx = 4096`
  - `n_batch = 512`
  - `n_gpu_layers = -1`
  - `flash_attn = true`
- **Validation Runner:** [scripts/validate_priority3b_t4.py](../../scripts/validate_priority3b_t4.py)

---

## 3. Summary & Metric Reconciliation

- **Total Scenarios:** `14`
- **Semantic Outcomes:** **`13` passed, `0` failed, `1` inconclusive (`S5_a_planned_qt5_ownership`), `0` not_executed**
- **Protocol Failures:** `0` (`14/14` `protocol_success=true`)
- **Latency (`record()`):** Max **`15.2372s`**, **`0`** calls exceeding `20.0s`
- **MT-08 (answer grader) Timeouts:** `0`
- **Runtime Fallbacks (`fallback_used=True`):** `0`

### Metric Reconciliation (`S5_a` and `S6_b`)

- **Protocol Success vs. Semantic Status vs. Inconclusive vs. Runtime Fallback:**
  - `protocol_success=true` means the 7-method lifecycle completed with a schema-valid `Report` and no unhandled exception.
  - `semantic_status` (`passed` / `failed` / `inconclusive` / `not_executed`) evaluates whether the actual assessment outputs satisfied the scenario's semantic criteria.
  - **`S5_a_planned_qt5_ownership` (`inconclusive`, `fallback_used=false`):** `MT-08` completed in `8.5355s` without timing out (`fallback_used=false`), but real `Qwen2.5-7B` graded both `QT-5` expected facts as `absent` (`specificity="vague"`, `demonstrated=[]`). Because no internal `ContributionProcessAssessment` progressed, the evaluator recorded `semantic_status="inconclusive"` rather than fabricating a pass or forcing an ownership score.
  - **`S6_b_unsupported_resume_claim` (`passed`, `fallback_used=false`, `fallback_reason="mt07_empty_or_fallback"`):** Because `selfchat` does not implement Kubernetes autoscaling, `MT-07` cleanly returned `[]` (no relevant code excerpts), causing `asked_handler.py` to select `checklist_mode="adhoc_lexical_fallback"` (`checklist_reason="mt07_empty_or_fallback"`). `grade_answer()` skipped `MT-08` (`evaluation_invoked=false`) with `fallback_used=false` while preserving `fallback_reason="mt07_empty_or_fallback"`. Thus `validation_summary.json` accurately reports `fallback_count=0` (`fallback_used=true` count) while `VALIDATION_REPORT.md` surfaces `mt07_empty_or_fallback` in its `Fallback` column.

---

## 4. Scenario Results Table

| Scenario | Group | Protocol | Semantic Status | `record()` (s) | >20s? | Fallback (`used` / `reason`) | Outcome Summary |
|---|---|---|---|---:|---|---|---|
| `S1_a_understanding_accurate` | S1_Understanding | `True` | **passed** | `6.0965` | `False` | `False` / `none` | Accurate understanding grounded `1` `EvidenceItem` → `understanding.level=1` |
| `S1_b_understanding_partial` | S1_Understanding | `True` | **passed** | `3.7772` | `False` | `False` / `none` | Partial answer did not inflate `understanding.level` (`absent`, `level=null`) |
| `S1_c_understanding_fluent_wrong` | S1_Understanding | `True` | **passed** | `3.7993` | `False` | `False` / `none` | Fluent-but-wrong answer rejected (`absent`, `level=null`, `0` answer `EvidenceItem`s) |
| `S2_a_qt3_rationale_tradeoff` | S2_DesignReasoning_L3 | `True` | **passed** | `8.1034` | `False` | `False` / `none` | `QT-3` rationale/trade-off awarded `design_reasoning.level=3`; `ownership.level=null` |
| `S2_b_qt3_descriptive_only` | S2_DesignReasoning_L3 | `True` | **passed** | `10.6348` | `False` | `False` / `none` | Descriptive-only `QT-3` answer did not receive `design_reasoning.level=3` |
| `S3_a_qt4_concrete_adaptation` | S3_DesignReasoning_L4 | `True` | **passed** | `7.4281` | `False` | `False` / `none` | `QT-4` concrete adaptation awarded `design_reasoning.level=4` (`HypotheticalAdaptationRecord`, `is_historical_ownership=False`) |
| `S3_b_qt4_generic_handwaving` | S3_DesignReasoning_L4 | `True` | **passed** | `9.0178` | `False` | `False` / `none` | Generic `QT-4` answer did not receive `design_reasoning.level=4` |
| `S4_a_adhoc_understanding` | S4_AdhocRouting | `True` | **passed** | `12.3066` | `False` | `False` / `none` | Ad-hoc understanding resolved via `adhoc_mt07` and created `1` `EvidenceItem` |
| `S4_b_adhoc_ownership` | S4_AdhocRouting | `True` | **passed** | `15.2372` | `False` | `False` / `none` | Ad-hoc ownership remained unassigned with `0` ownership progression |
| `S5_a_planned_qt5_ownership` | S5_PlannedOwnership | `True` | **inconclusive** | `8.5355` | `False` | `False` / `none` | `MT-08` graded `QT-5` facts `absent`; no internal claim progressed (`ownership.level=null`) |
| `S5_b_planned_qt6_ownership` | S5_PlannedOwnership | `True` | **passed** | `6.3546` | `False` | `False` / `none` | Planned `QT-6` updated only targeted claim scope; `ownership.level=null` |
| `S5_c_planned_qt7_ownership` | S5_PlannedOwnership | `True` | **passed** | `5.1720` | `False` | `False` / `none` | Planned `QT-7` updated only targeted claim scope; `ownership.level=null` |
| `S6_a_contradiction_isolation` | S6_Contradiction | `True` | **passed** | `14.8778` | `False` | `False` / `none` | Contradiction isolated (`verdict=Inconclusive`, `0` answer `EvidenceItem`s) |
| `S6_b_unsupported_resume_claim` | S6_Contradiction | `True` | **passed** | `2.6518` | `False` | `False` / `mt07_empty_or_fallback` | Unsupported claim isolated (`verdict=Inconclusive`, `ownership.level=null`, `0` answer `EvidenceItem`s) |

---

## 5. Preserved Evidence Artifacts

All Priority 3B validation artifacts are archived under [`artifacts/validation/priority3/`](../../artifacts/validation/priority3/):
- **Summary JSON:** [validation_summary.json](../../artifacts/validation/priority3/validation_summary.json)
- **Run Report:** [VALIDATION_REPORT.md](../../artifacts/validation/priority3/VALIDATION_REPORT.md)
- **Per-Scenario JSONs (`14` files):** [`artifacts/validation/priority3/scenarios/`](../../artifacts/validation/priority3/scenarios/)
- **Per-Scenario Logs (`14` files):** [`artifacts/validation/priority3/logs/`](../../artifacts/validation/priority3/logs/)
