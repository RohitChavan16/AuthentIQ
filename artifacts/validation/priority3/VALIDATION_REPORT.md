# AuthentIQ Priority 3B — Real-Model T4 Assessment Validation Report

- **Timestamp (UTC):** `2027-01-02T15:34:29.924417+00:00`
- **Git Commit:** `44147260552da5a16275edd18394c8a718e7aebf`
- **Runtime Backend:** `llama_cpp` (`real_gguf`)
- **Model Path:** `/kaggle/working/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf`
- **GPU:** `Tesla T4, Tesla T4` (visible=2)
- **Effective Config:** `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=True`
- **Counts:** `13` passed, `0` failed, `1` inconclusive, `0` not_executed (total `14`)
- **Protocol Failures:** `0` | **MT-08 Timeouts:** `0` | **Fallbacks:** `0`
- **`record()` Max (s):** `15.2372` | **>20s Violations:** `0`

## Scenario Results

| Scenario | Group | Protocol | Semantic Status | `record()` (s) | >20s? | Fallback | Reason |
|---|---|---|---|---:|---|---|---|
| `S1_a_understanding_accurate` | S1_Understanding | `True` | **passed** | 6.0965 | False | `no` | Accurate understanding grounded 1 EvidenceItem(s) -> understanding level 1. |
| `S1_b_understanding_partial` | S1_Understanding | `True` | **passed** | 3.7772 | False | `no` | Partial explanation did not inflate understanding level (statuses=['absent'], level=None). |
| `S1_c_understanding_fluent_wrong` | S1_Understanding | `True` | **passed** | 3.7993 | False | `no` | Fluent-but-wrong answer rejected (statuses=['absent'], level=None, 0 answer EvidenceItems). |
| `S2_a_qt3_rationale_tradeoff` | S2_DesignReasoning_L3 | `True` | **passed** | 8.1034 | False | `no` | QT-3 rationale/trade-off awarded design_reasoning level 3; ownership remains null. |
| `S2_b_qt3_descriptive_only` | S2_DesignReasoning_L3 | `True` | **passed** | 10.6348 | False | `no` | Descriptive-only QT-3 answer did not receive design_reasoning level 3. |
| `S3_a_qt4_concrete_adaptation` | S3_DesignReasoning_L4 | `True` | **passed** | 7.4281 | False | `no` | QT-4 concrete adaptation awarded design_reasoning=4 with HypotheticalAdaptationRecord(is_historical_ownership=False). |
| `S3_b_qt4_generic_handwaving` | S3_DesignReasoning_L4 | `True` | **passed** | 9.0178 | False | `no` | Generic QT-4 answer did not receive design_reasoning level 4. |
| `S4_a_adhoc_understanding` | S4_AdhocRouting | `True` | **passed** | 12.3066 | False | `no` | Ad-hoc understanding resolved via adhoc_mt07 and created 1 EvidenceItem(s). |
| `S4_b_adhoc_ownership` | S4_AdhocRouting | `True` | **passed** | 15.2372 | False | `no` | Ad-hoc ownership remained unassigned (unassigned_reason=None) with zero ownership progression. |
| `S5_a_planned_qt5_ownership` | S5_PlannedOwnership | `True` | **inconclusive** | 8.5355 | False | `no` | No internal claim progressed (answer may not have covered D1 criteria under real Qwen). |
| `S5_b_planned_qt6_ownership` | S5_PlannedOwnership | `True` | **passed** | 6.3546 | False | `no` | Planned ownership updated only targeted claim scope (aeb2d262a021::unclassified_contribution::aeb2d262a021); external ownership=None. |
| `S5_c_planned_qt7_ownership` | S5_PlannedOwnership | `True` | **passed** | 5.172 | False | `no` | Planned ownership updated only targeted claim scope (aeb2d262a021::implementation::wrote_a_python_command_line_tool#1183241bc799); external ownership=None. |
| `S6_a_contradiction_isolation` | S6_Contradiction | `True` | **passed** | 14.8778 | False | `no` | Contradiction isolated (verdict=Inconclusive, 0 answer EvidenceItems, MT-09=[]). |
| `S6_b_unsupported_resume_claim` | S6_Contradiction | `True` | **passed** | 2.6518 | False | `mt07_empty_or_fallback` | Unsupported claim isolated: verdict=Inconclusive, projects=Inconclusive, ownership.level=None, 0 answer EvidenceItems, conservative attribution states. |
