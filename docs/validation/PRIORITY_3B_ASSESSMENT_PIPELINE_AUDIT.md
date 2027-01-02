# AuthentIQ Priority 3B — Step 1: Assessment Pipeline Audit

**Status:** Step 1 Audit Only (no production code, test, or benchmark changes made)  
**Scope:** End-to-end assessment pipeline from `AuthentIQCopilot.record()` to `AuthentIQCopilot.report()`, covering understanding, ownership, design reasoning, evidence grounding, judgment aggregation, existing test coverage, available real-model T4 evidence, unresolved `[OPEN]` policy gates, and Step 2 test proposals.

---

## 1. Actual End-to-End Assessment Architecture

AuthentIQ separates **LLM-based semantic tasks** (`MT-06`–`MT-10`, `EV-01` via `LLMGateway`) from **deterministic evidence validation and judgment aggregation** (`FactGroundingValidator`, `EvidenceLedger`, `JudgmentEngine`, `render_report()`).

Key architectural principles verified in code:
- **Untrusted data isolation:** Candidate answers, resumes, READMEs, commit messages, and build logs are untrusted inputs. Model outputs are constrained to closed Pydantic v2 `_StrictModel` schemas (`strict=True, extra="forbid", allow_inf_nan=False`) in `src/ai_interviewer/llm_gateway/tasks.py` and `src/ai_interviewer/judgment/models.py`.
- **No model verdict authority:** `MT-08` (`answer_grade`) only grades checklist items (`covered`, `partial`, `absent`, `contradicted`) and answer `specificity`. It never assigns skill levels (`1..4`), ownership attribution, or hiring verdicts (`Author` / `Not Author` / `Inconclusive`).
- **Provenance & runtime gating:** `MockLLMRuntime` and any non-`"runtime_declared"` `MT-08` evaluation provenance are explicitly blocked from creating `EvidenceItem`s or updating candidate skill judgments (`src/ai_interviewer/copilot.py:981-1060`).
- **Conservative `[OPEN]` policy gates:** Candidate-level ownership aggregation (`D5`), external `skills.ownership.level` (`B-01`), `Author` promotion (`UQ-5`), `Not Author` contradiction gating (`NotAuthorVerdictGate`, `D6`), `job_fit[].level` (`D7`), and D-005 numeric thresholds (`H-04`..`H-07`) are all explicitly inactive. Consequently, `verdict`, `projects[].verdict`, `skills.ownership.level`, and `job_fit[].level` always render as `"Inconclusive"` / `null` in external `report.json`.

---

## 2. Exact Source-Code Execution Path (`record()` → `report()`)

The actual execution sequence differs in several important ways from a naive linear pipeline (notably: checklist materialization can be deferred to `record()`, `MT-09` is observational-only and never creates `EvidenceItem`s, and `JudgmentEngine` tracks structural provenance links separately from dimension-level updates).

### Stage A — Pre-condition & Checklist Materialization (`AuthentIQCopilot.record()`)
1. **Entry (`src/ai_interviewer/copilot.py:920`):** `AuthentIQCopilot.record(candidate_answer)` sets a `18.0s` turn deadline, clears `_cached_followup_suggestion`, and calls `self.ensure_current_checklist()`.
2. **Deferred ad-hoc checklist resolution (`src/ai_interviewer/evaluator/asked_handler.py:862-890`):** If `asked()` classified an `interviewer_own` (or `topic_changed`) question as `checklist_mode == "adhoc_pending"`, `ensure_record_checklist()` calls `resolve_adhoc_checklist()` (`asked_handler.py:663-860`):
   - Validates retrieved `CodeAnchor`/`CommitAnchor` objects against `ValidationContext` (excluding prose docs via `is_prose_doc_path()`).
   - Invokes `MT-07` (`expected_facts_adhoc`, `MT07Input` → `MT07Output`, max 2 facts) via `gateway.invoke("MT-07", ...)`.
   - Validates each `MT-07` fact via `FactGroundingValidator.validate_facts()` (`EV-01`, `src/ai_interviewer/state_evidence/grounding.py:548`).
   - If `MT-07` or `EV-01` fails/times out, falls back to `_build_lexical_adhoc_checklist()` (`checklist_mode = "adhoc_lexical_fallback"`), which calls `build_lexical_fallback_grounding()` (`grounding.py:769`) marking `assessable = False` and `full_coverage_allowed = False`.
3. **Mock & Provenance Gates (`copilot.py:981-1060`):**
   - If `gateway.runtime_identity == "mock"`, returns simulation feedback and persists a `fallback_used=True` `TurnEvaluationRecord` with zero `EvidenceItem`s.
   - If `rec` is missing/mismatched with `state_machine.turn` / `_current_question`, records conservative fallback feedback.

### Stage B — Answer Grading & Observational Assertion Checks
4. **Checklist Grading (`src/ai_interviewer/evaluator/grader.py:342-453`):** `grade_answer(rec, candidate_answer, gateway=gateway, turn_summary=...)`:
   - Filters `rec.expected_facts` via `_checklist(rec)` (`structural_valid and assessable` and not `insufficient_evidence` / `not_applicable_off_topic`).
   - If `_checklist(rec)` is empty, returns `GradingResult` with `fact_results=[]`, `evaluation_provenance="unverified"`, `evaluation_invoked=False`.
   - Otherwise invokes `MT-08` (`answer_grade`, `MT08_TIMEOUT_SECONDS = 5.0`).
   - Validates exact 1-to-1 `fact_id` coverage; any duplicate, unknown, or missing `fact_id` marks `incomplete = True` (`fallback_used = True`) and discards `fact_results`.
   - Caps `covered` → `partial` if `not fact.grounding.full_coverage_allowed`.
   - Applies `classify_non_substantive_answer()` (`src/ai_interviewer/utils/answer_guard.py`) to demote empty/placeholder/non-substantive answers from `covered`/`partial` to `absent`.
5. **Post-`MT-08` Provenance & Contradiction Downgrades (`copilot.py:1030-1142`):**
   - If `grading.evaluation_invoked` and `grading.evaluation_provenance != "runtime_declared"`, withholds assessment (`fallback_used=True`, no evidence).
   - `MT-09` (`extract_assertions()` → `verify_assertions()`, `grader.py:456-582`) runs **strictly observationally**: results are stored in `TurnEvaluationRecord.assertion_verifications` and `JudgmentSessionState` diagnostic provenance, **never** creating `EvidenceItem`s.
   - Any `MT-08` `FactResult` with `status == "contradicted"` is downgraded to `"partial"` (`copilot.py:1091-1104`), and `contradiction_supported` is hardcoded `False` (`copilot.py:1117`). `specificity == "specific_incorrect"` is downgraded to `"vague"` (`copilot.py:1124-1127`).

### Stage C — Evidence Construction, Ledger Append, & Judgment Persistence
6. **Turn Evidence Construction (`copilot.py:184-259`):** `_build_turn_evidence()` builds `EvidenceItem` objects **only** when:
   - `evaluation_provenance == "runtime_declared"` and `not fallback_used`
   - `answer_evidence_quote(candidate_answer)` (`grader.py:242-326`) returns a non-empty clean contiguous span (excluding injection/manipulation spans)
   - `area` and `level` are non-null
   - `fact_result.status == "covered"` AND `fact.grounding.structural_valid` AND `fact.grounding.assessable` AND `fact.grounding.full_coverage_allowed`
   - `fact.anchors` contains at least one `CodeAnchor` or `CommitAnchor` passing `validate_anchor(anchor, validation_context)`.
   - Each qualifying fact produces one `EvidenceItem` (`source_type="answer"`, `polarity="supports"`, `strength="moderate"`, `strength_rule_id="D08-T4.4-ANSWER-CODE-SUPPORT"`, `anchors=[AnswerAnchor, *repo_anchors]`).
7. **Ledger Validation & Append (`src/ai_interviewer/harness_adapter/adapter.py:229-270`, `src/ai_interviewer/state_evidence/ledger.py:56-99`):**
   - `self._adapter.record(...)` calls `ledger.append(item, ctx)` for each `EvidenceItem`.
   - `EvidenceLedger.append()` deduplicates by `evidence_id`, validates every anchor against `main` git objects / recorded answers / build logs via `validate_evidence_item()`, and drops invalid items.
   - Accepted items are mapped to external format in `Feedback["evidence"]`.
8. **Judgment Engine Ingestion (`copilot.py:1582-1672` → `src/ai_interviewer/judgment/engine.py:338-567`):**
   - `_persist_turn_evaluation()` constructs a `TurnEvaluationRecord` and calls `JudgmentEngine.record_turn_evaluation(state, turn_rec, ledger=..., validation_context=...)`.
   - `record_turn_evaluation()` resolves the turn route via `_resolve_turn_route()`, registers `EvidenceProvenanceRecord` + `EvidenceClaimLink` entries in `state`, and calls `update_dimensions_from_turn()` (`src/ai_interviewer/judgment/levels.py:2264-2671`) and `update_job_fit_from_turn()` (`src/ai_interviewer/judgment/job_fit.py`).
9. **Adaptive Phase A & Phase B (`copilot.py:1277-1526`):** Updates `AdaptiveSelectorState` coverage (if eligible) and `InterviewMemory`, optionally caching a `QT-9` or `MT-10` follow-up for the next `suggest()`.

### Stage D — Finalization & Report Rendering (`notes()` / `report()`)
10. **Judgment Finalization (`copilot.py:1696-1740` → `engine.py`):** `JudgmentEngine.finalize_judgment()` calls:
    - `aggregate_candidate_understanding(state)` (`levels.py:2752`)
    - `aggregate_candidate_design_reasoning(state)` (`levels.py:2763`)
    - `UnresolvedOwnershipAggregator.aggregate(...)` (`src/ai_interviewer/judgment/verdicts.py:26-48`)
    - `CandidateVerdictEvaluator.evaluate(...)` (`verdicts.py:74-114`)
    - `build_candidate_area_assessments(...)` (`levels.py:2774-2805`)
    - `export_judgment_heuristics(...)` (`verdicts.py:116-133`)
11. **Report Rendering (`src/ai_interviewer/report_rank/report_renderer.py:316-400`):** `render_report()` projects `JudgmentResult` into `report.schema.json`:
    - `_project_external_skill()` (`report_renderer.py:92-204`) enforces per-project co-bound repo+answer evidence pairing for `understanding` and `design_reasoning`, falling back to `level: null, evidence: []` if pairing fails.
    - Hardcodes `verdict: "Inconclusive"`, `projects[].verdict: "Inconclusive"`, `skills.ownership: {"level": None, "evidence": []}`, and `job_fit[].level: None`.

---

## 3. Understanding Assessment Logic

- **How expected facts are generated:**
  - *Planned questions (`QT-1`, `QT-2`):* Generated during `start()` by `pool_builder.py` and validated via `validate_planned_fact_grounding()` (`grounding.py:653`). Deterministic templates (`is_deterministic_template=True`) with valid anchors and non-truncated content get `assessable=True, full_coverage_allowed=True` without an LLM call; non-template facts require `EV-01`.
  - *Ad-hoc questions (`interviewer_own` / `topic_changed`):* Generated in `record()` via `MT-07` (`expected_facts_adhoc`) over retrieved code excerpts, then semantically validated by `EV-01` (`FactGroundingValidator.validate_facts()`).
- **What makes a checklist item assessable (`grader.py:329-339`, `grounding.py:528-545`):**
  - `fact.grounding is not None`
  - `fact.grounding.structural_valid == True`
  - `fact.grounding.assessable == True` (requires `EV-01` `status in ("supported", "partially_supported")` with valid `supporting_excerpt_ids`, no contradiction, no injection risk, and for `supported`, no ungrounded named components via `_find_ungrounded_named_components()` and no truncated excerpt).
  - Full coverage (`covered` → `EvidenceItem`) additionally requires `fact.grounding.full_coverage_allowed == True` (`EV-01` `status == "supported"`). `partially_supported` facts are capped to `partial` in `grade_answer()` (`grader.py:409-415`) and never produce `EvidenceItem`s in `_build_turn_evidence()`.
- **How answers are matched & represented:**
  - `MT-08` (`prompts.py:105-129`) evaluates `candidate_answer` against each assessable `ChecklistItem` (`covered`, `partial`, `absent`, `contradicted`) and sets `specificity` (`specific_correct`, `specific_incorrect`, `vague`, `generic`, `no_answer`).
  - Correct answers: all required facts `covered`, `valid_answer_ev == True`.
  - Partially correct answers: `partial` or subset `covered` without `all_required_covered` → sets `understanding.null_reason = "insufficient_evidence"` if `demonstrated_level == 0` (`levels.py:2415-2427`), and produces `EvidenceItem`s only for individual `covered` facts that have `full_coverage_allowed=True`.
  - Incorrect / absent answers: `absent` (or `contradicted` downgraded to `partial`) with `checklist_grounded == True` and no `covered`/`partial` → sets `understanding.null_reason = "not_demonstrated"` (`levels.py:2428-2431`).
- **Distinguishing L1 vs L2 (`levels.py:2376-2432`):**
  - Understanding only awards **L1** or **L2** (`L3`/`L4` belong to `design_reasoning` / `ownership`).
  - `inferred_u_level = 2` **only** if `qt2_not_downgraded` (`tpl_id == "QT-2"`, `not topic_changed`, and not `suggested_modified` with `mapped_level < 2`) **or** `flow_fact_covered` (a covered fact has role `"QT-2:flow_start"` / `"QT-2:flow_end"` or text contains `"entry/start behavior"` or `"downstream handling"`).
  - Otherwise, if `all_required_covered and valid_answer_ev`, it awards **L1**.
- **Can a detailed but incorrect answer receive an inflated level?**
  - **Deterministically guarded against several vectors:** (1) non-substantive / placeholder answers are demoted by `classify_non_substantive_answer()` (`grader.py:430-445`); (2) injection payloads are stripped from `AnswerAnchor` quotes (`grader.py:242-320`); (3) `MT-08` incomplete/duplicate/unknown `fact_id` outputs fail closed (`incomplete=True`); (4) `L2` cannot be inferred from question wording alone.
  - **Remaining risk:** AuthentIQ relies on `MT-08` (Qwen2.5-7B) to accurately distinguish `covered` vs `absent`/`contradicted`. If `MT-08` falsely marks an incorrect technical explanation as `covered`, no deterministic semantic verifier overrides `MT-08` for behavioral claims (`verify_assertions()` in `MT-09` only checks narrow symbol/commit/build existence).
- **What happens when an answer is relevant but lacks supporting code evidence:**
  - If `expected_facts` lack `CodeAnchor`/`CommitAnchor`, fail `EV-01`, or hit `adhoc_lexical_fallback` (`assessable=False`), `_checklist(rec)` is empty or `full_coverage_allowed=False`. `_build_turn_evidence()` returns `[]`, `evidence_ids` is empty, `valid_answer_ev` is tracked only as `answer_only_self_report`, and `render_report()`'s `_project_external_skill()` requires paired repo+answer evidence in the same project, so `skills.understanding.level` remains `null` (`insufficient_evidence`).

---

## 4. Ownership Assessment Logic

- **Separation from understanding (`D-006`, `B-06`, `levels.py:8-18`):**
  - `_resolve_turn_route()` (`levels.py:2184-2261`) routes `QT-1`/`QT-2` to `"understanding"`, `QT-3` to `"design_reasoning"`, `QT-4` to `"design_hypothetical"`, `QT-8` to `"job_fit"`, and `QT-5`/`QT-6`/`QT-7` (or D1-classified facts) to `"ownership"`.
  - Understanding answers never increment `ContributionProcessAssessment` or `AttributionConfidenceAssessment`.
- **What constitutes an ownership claim (`levels.py:880-1280`, `claims/verifier.py`):**
  - During `start()`, `claims/matcher.py` matches resume projects to repos; `claims/verifier.py` atomizes resume bullets (`MT-02`) and verifies repo presence (`MT-03` + `CodeAnchor`/`CommitAnchor`/`BuildAnchor`).
  - `JudgmentEngine.initialize_session()` → `initialize_claims_and_contexts()` (`levels.py:880`) decomposes compound bullets into `AtomicClaimRecord`s with `contribution_category` (`B-09`), `contribution_scope`, and `participation_mode` (`individual` / `shared` / `unclear`), and creates per-`(project_id, category, scope)` `ContributionProcessAssessment` and `AttributionConfidenceAssessment` records.
- **How candidate claims connect to repository evidence & anchors:**
  - `AnswerAnchor`: exact clean substring from `candidate_answer` for a specific `turn` (`grader.py:323`).
  - `CodeAnchor` / `CommitAnchor`: validated against `git ls-tree main` / `git cat-file blob main:<path>` / `git merge-base --is-ancestor <commit> main` (`validators.py:177-236`).
  - In `record_turn_evaluation()` (`levels.py:399-412`, `engine.py:424-468`), ownership turns resolve a target `AtomicClaimRecord` via `resolve_ownership_turn_target()` (`levels.py:2147-2181`) and attach `EvidenceClaimLink`s linking `EvidenceProvenanceRecord` → `claim_id` / `contribution_scope` → `contribution_process` dimension.
- **Why `interviewer_own` questions are rejected as ownership evidence (`levels.py:2160-2161`):**
  - `resolve_ownership_turn_target()` explicitly checks:
    `if asked.source == "interviewer_own": return None, DEFAULT_SCOPE_CATEGORY, project_id, "unclear", "interviewer_own_not_ownership_evidence"`
  - And `update_dimensions_from_turn()` (`levels.py:2516-2519`) marks the turn unassigned (`unassigned_turn_evaluations`) with `unassigned_reason="interviewer_own_not_ownership_evidence"`.
  - **Why:** Ad-hoc interviewer questions lack pre-bound `PlannedQuestion.targets` (`clm_*` IDs) and deterministic D1 criterion mapping, so routing them onto a specific `AtomicClaimRecord` risks misattributing evidence across claims or scopes (`F-02` / `Stage 3A-2B` invariant). (Note: `copilot.py:1286` also blocks `interviewer_own` ownership turns from updating adaptive coverage.)
- **How unsupported ownership claims & contradictions are handled:**
  - Unsupported / resume-only claims: `AttributionConfidenceAssessment` stays `"inconclusive"` with `independence_status` in `("self_reported_only", "derived_or_duplicated", "identity_metadata_only", "unverified")`. Absence of evidence is never treated as contradiction (`D-004`).
  - Contradictions: `NotAuthorVerdictGate(allow_not_author=False)` (`verdicts.py:51-71`) raises `ValueError` if enabled. `ContradictionValidationRecord` (`models.py:294`) is strictly inactive (`d6_confirmed_inactive` is stripped to `none` in `build_evidence_claim_link()`). `MT-08` `contradicted` is downgraded to `partial` (`copilot.py:1099`), and `MT-09` contradictions are diagnostic-only.
- **Conditions allowing an ownership level to be assigned:**
  - **Internally:** A `ContributionProcessAssessment` updates `level_1_what`, `level_2_how`, `level_3_why`, `level_4_historical_evolution` (`D1` criteria via `_classify_fact_d1_criteria()`) when a planned `QT-5`/`QT-6`/`QT-7` turn is `covered` with `valid_answer_ev`, advancing `uncapped_level` / `demonstrated_process_level` (`levels.py:2582-2670`).
  - **Externally (`report.json`):** **Never assigned in the current implementation.** `UnresolvedOwnershipAggregator` (`verdicts.py:26-48`), `build_candidate_area_assessments()` (`levels.py:2781-2788`), and `render_report()` (`report_renderer.py:345`) keep `skills.ownership.level = null` and `verdict = "Inconclusive"` because `D5`, `B-01`, `UQ-5`, and `D6` are `[OPEN]`.

---

## 5. Design-Reasoning Assessment Logic

- **How design-reasoning questions are identified (`_resolve_turn_route()`, `levels.py:2184-2261`):**
  1. Planned `QT-3` (`not topic_changed`) → `"design_reasoning"` (L3).
  2. Planned `QT-4` (`not topic_changed`) → `"design_hypothetical"` (L4).
  3. Fact roles in `state.fact_roles_by_id` (`QT-4:*` → `"design_hypothetical"`; all `QT-3:*` → `"design_reasoning"`).
  4. Structural `ExpectedFact.text` cues (`"is impacted when"`, `"concrete code adaptation"`, `"hypothetical"` → `"design_hypothetical"`).
  5. `asked.mapped_area == "design_reasoning"`: if `matched_question_type == "adapt"`, routes to `"design_hypothetical"`, else `"design_reasoning"`.
- **Evidence needed for L3 (`levels.py:2435-2506`):**
  - Requires `all_required_covered == True` AND `valid_answer_ev == True` AND `l3_substantiated == True`.
  - `l3_substantiated` requires either `qt3_grounded` (`tpl_id == "QT-3"`, `not topic_changed`, not downgraded below L3) **or** `adhoc_l3_substantiated` (`asked.mapped_level >= 3` AND at least one covered fact or `asked_text` contains trade-off/rationale/alternative/`"why "` cues).
- **Evidence needed for L4 (`levels.py:2320-2373`):**
  - Routed via `"design_hypothetical"` (`QT-4` or adaptation cues).
  - Requires `all_required_covered == True` AND `valid_answer_ev == True` AND `not l4_downgraded` (`suggested_modified` with `mapped_level < 4`).
  - Records a `HypotheticalAdaptationRecord(is_historical_ownership=False)` (`B-02` invariant: never sets D1 L4 historical ownership).
- **Does it evaluate why a design was chosen, trade-offs, and adaptation, vs explaining existing implementation?**
  - **Yes, structurally:** `QT-3` facts specifically probe `"design_rationale"` and `"design_tradeoff"`, `QT-4` probes `"hypothetical"` impact/adaptation, and `adhoc_l3_substantiated` blocks L3 if `mapped_level < 3` or if no rationale/trade-off/alternative/`why ` cue is present.
  - **Can it accidentally award L3/L4 from descriptive answers alone?**
    - If a `QT-3` or `QT-4` question is asked and `MT-08` marks the required facts `covered` (even if the candidate only described the code without justifying trade-offs or adapting), `levels.py` will award L3/L4 because it trusts `MT-08`'s `covered` judgment. Conversely, `MT-06` (`prompts.py:87-91`) was updated in commit `9839c65` specifically to prevent descriptive `"how"` questions from being misclassified as `design_reasoning` L3.
- **Test coverage & gaps:**
  - `test_judgment.py` tests `QT-3`/`QT-4` routing and L3/L4 `DesignReasoningAssessment` updates with synthetic/mock inputs (`test_t51_candidate_level_understanding_design_and_area_assessments`).
  - **Missing coverage:** No real-model Tesla T4 E2E run has exercised `design_reasoning` L3 (`QT-3`) or L4 (`QT-4`) end-to-end (`doc/testing_and_validation.md:56`).

---

## 6. Evidence Construction and Validation

- **Data Models:**
  - `EvidenceItem` (`src/ai_interviewer/models.py`): `evidence_id`, `source_type`, `polarity`, `strength`, `strength_rule_id`, `target`, `area`, `level`, `anchors` (`AnswerAnchor`, `CodeAnchor`, `CommitAnchor`, `BuildAnchor`, `ResumeAnchor`, `JobDescriptionAnchor`), `produced_by`, `turn_index`, `grounding`.
  - `EvidenceLedger` (`src/ai_interviewer/state_evidence/ledger.py`): append-only store; rejects non-`EvidenceItem`, duplicate `evidence_id`, or any item failing `validate_evidence_item()`.
  - `EvidenceProvenanceRecord` & `EvidenceClaimLink` (`src/ai_interviewer/judgment/models.py:253-292`): track canonical `artifact_fingerprint`, `source_origin`, `independence_status` (`self_reported_only`, `derived_or_duplicated`, `identity_metadata_only`, `unverified`, `independent`), `epistemic_capabilities`, `structural_valid`, `semantic_relevance`, `semantic_relation`, and `contradiction_status`.
- **Structural provenance links vs. dimension-level evidence assignment:**
  - Every answered turn (including `answer_only_self_report` without `EvidenceItem`s and `MT-09` `mt09_assertion_structural` anchors) gets `EvidenceProvenanceRecord` and `EvidenceClaimLink` entries in `JudgmentSessionState` (`engine.py:418-553`).
  - **However**, `update_dimensions_from_turn()` (`levels.py:2264`) only advances `ProjectUnderstandingAssessment`, `DesignReasoningAssessment`, or `ContributionProcessAssessment` when `route` is resolved, `all_required_covered` (or D1 criterion `covered`), and `valid_answer_ev` hold.
  - Furthermore, `render_report()`'s `_project_external_skill()` (`report_renderer.py:92-204`) only emits `skills.understanding` / `skills.design_reasoning` levels if the **same project** has a valid paired **repo anchor** (`code`/`commit`/`build` matching `expected_repo`) AND **answer anchor** (`type == "answer"`) in `EvidenceLedger` linked via a structurally valid, non-unrelated, non-conflicting `EvidenceClaimLink`.
- **What happens to unassigned evidence:**
  - Turns with `route is None` (`ambiguous_dimension_routing`), `interviewer_own` ownership turns (`interviewer_own_not_ownership_evidence`), ambiguous/unmatched ownership claims, unmapped D1 criteria (`unmapped_d1_criterion_expected_facts`), or `job_fit` turns without a matched requirement are appended to `state.unassigned_turn_evaluations` with `TurnEvaluationRecord.unassigned_reason` set (`levels.py:1830-1843`, `engine.py:563-566`). Their structural provenance links may still exist in `state.evidence_links`, but they never alter any skill level or claim state.
- **Duplicate or contradictory evidence:**
  - `EvidenceLedger.append()` drops duplicate `evidence_id`s (`ledger.py:76-80`).
  - `register_evidence_provenance()` deduplicates by `(artifact_fingerprint, source_origin)` and records `reused_across_claim_ids` (`evidence_linker.py:312-324`).
  - `append_unique_link()` deduplicates `EvidenceClaimLink`s by `link_id`.
  - Contradictions: `MT-08` `contradicted` is downgraded to `partial`; `EV-01` `contradicted` makes a fact non-assessable (`assessable=False`); `D6` contradiction confirmation is disabled.

---

## 7. Judgment Aggregation, Report Generation, and Why Reports Remain `Inconclusive`

### Why `report.json` Remains `Inconclusive` / `null`
There are **two distinct layers** causing `Inconclusive` / `null` outputs:

1. **Intentional Policy Gates (Always `Inconclusive` / `null` until policy closure):**
   - `verdict` and `projects[].verdict` are hardcoded `"Inconclusive"` in `CandidateVerdictEvaluator.evaluate()` (`verdicts.py:92-113`) and `render_report()` (`report_renderer.py:223, 232, 372`) because `D5` (project/scope aggregation), `UQ-5` (`Author` promotion), and `D6` (`NotAuthorVerdictGate`) are `[OPEN]`.
   - `skills.ownership.level` is hardcoded `null` (`render_report()`, `report_renderer.py:345`; `UnresolvedOwnershipAggregator`, `verdicts.py:41`) because `D5` and `B-01` are `[OPEN]`.
   - `job_fit[].level` is hardcoded `null` (`report_renderer.py:256`) because `D7` / `D-019` numeric rubric is `[OPEN]`.
   - `heuristics[]` emit `"raw_value": "unmeasured"` (`verdicts.py:127`) because `H-01`–`H-07` thresholds are `"TBD"`.

2. **Operational / Evidence-Gating Causes for `understanding` or `design_reasoning` Remaining `null`:**
   - **No grounded `EvidenceItem`s:** `MT-07` failed/timed out (falling back to `adhoc_lexical_fallback`), `EV-01` returned `partially_supported`/`unsupported`/`insufficient_evidence`/timeout, `MT-08` timed out/fell back (`fallback_used=True`) or had `fact_id` mismatch (`incomplete=True`), or `answer_evidence_quote()` returned `None` (empty/non-substantive/fully-contaminated answer).
   - **Unassigned turn routing:** `interviewer_own` ownership turns, `MT-06` disagreement on `interviewer_own` (`ambiguous_dimension_routing`), or `p21_off_topic` / `unclassified` turns.
   - **Per-project pairing failure (`_project_external_skill()`):** Even if `demonstrated_level > 0` internally, if the project is `unmatched`/`ambiguous`/`resume_only` (`expected_repo is None`) or lacks both a valid repo anchor and a valid answer anchor in the same `(project_id, contribution_scope, claim_id, proposition_id)` scope, `render_report()` falls back to `{"level": None, "evidence": []}` (`"insufficient_evidence"`).

---

## 8. Existing Test Coverage Matrix

| Assessment Scenario | Test Files Inspected | Coverage Type | Real-Model T4 Evidence? |
|---|---|---|---|
| **Strong answers (`understanding` L1/L2)** | `test_e2e_evidence_pipeline.py`, `test_judgment.py`, `test_notes_report.py`, `test_asked_handler.py` | Unit + Mock-LLM (`_NonMockTestRuntime` / custom mocks) | **Yes (L1 only):** `verified_e2e_20270101_211642` (`9839c65`, reported) & Priority 2 `area2_grounded_cand01` (`artifacts/validation/priority2/harness_runs/area2_grounded_cand01/report.json`: `understanding.level=1`, 4 evidence entries). **L2 not separately verified on T4.** |
| **Partially correct answers** | `test_evaluator.py`, `test_e2e_evidence_pipeline.py`, `test_judgment.py` | Unit + Mock-LLM (`partial` capping, `insufficient_evidence` null reason) | **No** (no controlled partial-answer T4 E2E run). |
| **Incorrect / non-substantive answers** | `test_evaluator.py`, `test_judgment.py`, `test_e2e_evidence_pipeline.py` | Unit + Mock-LLM (`absent`, `not_demonstrated`, `answer_guard` demotion) | **Partial:** Priority 2 `area2_cand02` & `area3_inj_answer` produced `null` levels, but no controlled factually-wrong technical answer T4 test. |
| **Unsupported ownership claims** | `test_judgment.py`, `test_ownership_evidence_routing.py`, `test_claims_verify.py` | Unit + Mock-LLM (`self_reported_only`, `interviewer_own` rejection) | **Partial:** `start()` claim verification ran in Priority 1/2 (`7 verified, 16 unverifiable` in `area2_grounded_cand01`); `QT-7` / `QT-5` / `QT-6` turn routing not verified on T4. |
| **Contradictory answers** | `test_evaluator.py` (`test_mt08_contradiction_label_cannot_create_code_contradiction_evidence`), `test_judgment.py` (`stage3a2c` clarification conflicts) | Unit + Mock-LLM (downgraded to `partial`, `NotAuthorVerdictGate` off) | **No** (no T4 contradiction E2E run). |
| **L3 design reasoning (`QT-3` / ad-hoc)** | `test_judgment.py` (`test_t51_candidate_level_understanding_design_and_area_assessments`), `test_asked_handler.py` | Unit + Mock-LLM | **No** (`doc/testing_and_validation.md:56`: not yet executed on T4). |
| **L4 design reasoning (`QT-4` / adapt)** | `test_judgment.py`, `test_atomic_checklist_pipeline.py` | Unit + Mock-LLM + Integration (mock) | **No** (`doc/testing_and_validation.md:56`: not yet executed on T4). |
| **Evidence grounding (`MT-07` + `EV-01`)** | `test_fact_grounding.py`, `test_atomic_checklists.py`, `test_fact_grounding_pipeline.py`, `test_e2e_evidence_pipeline.py` | Unit + Integration (mock) + **Real-Model T4** (`test_atomic_checklists_real_model.py`, `test_fact_grounding_real_model.py`) | **Yes:** `13 passed in 67.49s` reported on Kaggle T4 (2 `MT-07` cases hit `EV-01` timeout fallback; raw log not stored locally). |
| **Final report correctness & pairing** | `test_notes_report.py`, `test_priority2_functional_validation.py` | Unit + Mock-LLM + **Real-Model T4** (Priority 1 & 2) | **Yes (protocol/schema/pairing):** Priority 1 (`6/6` valid) & Priority 2 (`6/6` areas pass, `repro` identical). |

---

## 9. Real-Model Evidence Currently Available

1. **Historical Reference `verified_e2e_20270101_211642` (Commit `9839c65`, Kaggle Tesla T4):**
   - **Availability:** Raw transcripts/logs are **not stored locally** (`runs/` is gitignored; confirmed in `artifacts/validation/priority1/efficiency_benchmark.json` and `doc/REPOSITORY_DOCUMENTATION_AUDIT.md:184,220`).
   - **Documented outcome (`doc/testing_and_validation.md:40`):** 3 scripted turns on `Qwen2.5-7B-Instruct Q4_K_M` (`n_ctx=4096`, `n_batch=512`, `flash_attn=true`, `n_gpu_layers=-1`). `3/3` `record()` calls finished `<20s` (`12.30s`, `15.04s`, `12.13s`), producing `skills.understanding.level=1` with `4` grounded evidence entries (`2` answer/code pairs), while `verdict` remained `"Inconclusive"` and Turn 3 (`interviewer_own`) remained unassigned.
   - **What this proves:** The `9839c65` `MT-06` rubric fix + `MT-07`/`EV-01`/`MT-08` pipeline can ground `understanding` L1 evidence end-to-end on real T4 Qwen2.5-7B within the `20s` turn budget.
   - **What this does NOT prove:** Assessment accuracy across `understanding` L2, `design_reasoning` L3/L4, `ownership` (`QT-5`/`QT-6`/`QT-7`), partial/wrong/contradictory answers, or 10-turn interviews.
2. **Locally Archived Priority 1 & Priority 2 Artifacts (`artifacts/validation/priority1/`, `artifacts/validation/priority2/`):**
   - Priority 1 (`efficiency_t4_20270102_074504`): 6 candidates × 3 scripted turns, all `exit 0`, `valid=true`, `record` mean `4.144s`.
   - Priority 2 (`priority2_t4_20270102_083735`): `area2_grounded_cand01/report.json` confirms `skills.understanding.level = 1` with `4` evidence items (`selfchat/store.py` + `selfchat/message.py` paired with Turn 1 and Turn 2 answers), `skills.design_reasoning.level = null` (`not_assessed`), `skills.ownership.level = null`, `verdict = "Inconclusive"`. In `area3_inj_answer`, Turn 3 `MT-08` timed out at `5.024s` (`busy_timed_out`) and was cleanly withheld.

---

## 10. Unresolved Policy Gates (`[OPEN]`)

Per `doc/archive/engineering/policies/T-5.1B_OWNERSHIP_POLICY_DECISIONS.md` (lines 208–223) and `src/ai_interviewer/judgment/{models.py,verdicts.py,report_renderer.py}`:
1. **D5 / UQ-9 / UQ-11:** Candidate-level ownership aggregation across multiple projects and contribution scopes (no max/average/weakest/primary formula approved).
2. **B-01 / B-12:** Mapping internal `ContributionProcessAssessment` + `AttributionConfidenceAssessment` to external `skills.ownership.level` (`1..4` vs `null`).
3. **UQ-5 / D-005:** Qualitative evidence sufficiency and independence criteria for `Author` promotion (`AttributionSufficiencyStatus` remains `"insufficient_or_open"`).
4. **D6 / UQ-2:** Operational contradiction validation criteria required before enabling `NotAuthorVerdictGate` (`allow_not_author=False` hard-enforced).
5. **D2 / UQ-1:** Automated heuristic lower-level capping remains inactive.
6. **D7 / D-019:** External `1..4` numeric rubric for `job_fit[].level` remains open (`level: null`).
7. **H-01..H-07 (`registry/heuristics.py`):** Numeric heuristic thresholds (`THETA_LEVEL`, `THETA_A`, `THETA_NA`, `Q_OWN_MIN`, `H-02` similarity cutoff) remain `"TBD"`.

---

## 11. Specific Weaknesses and Potential Failure Modes

1. **Over-reliance on `MT-08` for semantic correctness:** `MT-08` (`Qwen2.5-7B` Q4_K_M, `5.0s` timeout) is the sole gate deciding `covered` vs `partial` vs `absent`. For `understanding` L2 and `design_reasoning` L3/L4, if `MT-08` marks a fluent-but-wrong or purely descriptive answer as `covered`, no deterministic check catches the semantic error (since `MT-09` only checks symbol/commit/build existence).
2. **Tight `MT-08` (`5.0s`) and `MT-07` (`8.5s`) / `EV-01` (`DEFAULT_TURN_GROUNDING_BUDGET_SECONDS`) timeouts:** Already observed in `area3_inj_answer.log` (Turn 3 `MT-08` timed out at `5.024s` → assessment withheld) and in the Kaggle `MT-07+EV-01` run (2 `EV-01` timeout fallbacks). Under longer answers or multi-fact checklists, timeouts silently drop valid candidate evidence to `insufficient_evidence` / `null`.
3. **Single-fact `MT-07` bottleneck (`max_length=2`, prompt requests `1` fact):** For `interviewer_own` questions, `MT-07` extracts only 1 fact. If that 1 fact fails `EV-01` (or cites a truncated excerpt), the entire turn falls back to `adhoc_lexical_fallback` (`assessable=False`) and produces zero `EvidenceItem`s.
4. **Silent `MT-08` `fact_id` mismatch:** If `Qwen2.5-7B` omits, duplicates, or alters a `fact_id` prefix, `grade_answer()` marks `incomplete=True` (`fallback_used=True`) and discards the entire turn's grading (`grader.py:391-399`).
5. **`interviewer_own` ownership turns always unassigned:** Even when an interviewer asks a strong, repo-grounded ownership question (e.g., about a commit or implementation choice), `resolve_ownership_turn_target()` rejects `interviewer_own` (`interviewer_own_not_ownership_evidence`), leaving the turn unassigned in `unassigned_turn_evaluations`.
6. **`design_reasoning` L3/L4 real-model untested:** Prompt `MT-06` and `MT-08` behavior on `QT-3` (trade-offs) and `QT-4` (hypothetical adaptation) has not been validated with real `Qwen2.5-7B` on T4.

---

## 12. Proposed Controlled Test Scenarios for Step 2

To validate actual assessment quality (not just protocol `exit 0`) in Step 2, run controlled real-model (`Qwen2.5-7B-Instruct Q4_K_M`) and deterministic scenarios targeting each gap:

1. **S1 — Strong vs. Partial vs. Wrong Understanding (`QT-1` / `QT-2`):**
   - Same repo (`selfchat` or `ledgervault`), three candidate answer variants: (a) accurate L1/L2 mechanism explanation, (b) partial explanation omitting required mechanism, (c) fluent but factually wrong mechanism (e.g., wrong file/function behavior).
   - *Verify:* (a) yields `covered` + `EvidenceItem` + L1/L2; (b) yields `partial` + `insufficient_evidence` (no inflated L2); (c) does **not** yield `covered` or `EvidenceItem`.
2. **S2 — Design Reasoning L3 (`QT-3`) vs. Descriptive-Only Answer:**
   - Ask a `QT-3` trade-off question; test (a) answer explaining *why* + trade-off/alternative, and (b) answer that only describes *what* the code does without rationale.
   - *Verify:* (a) awards `design_reasoning` L3; (b) does **not** award L3 (`partial`/`absent`).
3. **S3 — Design Reasoning L4 (`QT-4` Hypothetical Adaptation):**
   - Ask a `QT-4` constraint-change question; test (a) concrete adaptation referencing impacted code, and (b) generic hand-waving.
   - *Verify:* (a) awards `design_reasoning` L4 (`HypotheticalAdaptationRecord`, `is_historical_ownership=False`) without touching `ContributionProcessAssessment`; (b) stays `null`.
4. **S4 — Ad-hoc (`interviewer_own`) Understanding vs. Ownership Routing:**
   - Ask an ad-hoc `understanding` question (exercises `MT-07` + `EV-01` + `MT-08`) and an ad-hoc `ownership` question.
   - *Verify:* `understanding` ad-hoc produces `adhoc_mt07` + `EvidenceItem`; `ownership` ad-hoc is cleanly marked `interviewer_own_not_ownership_evidence` in `unassigned_turn_evaluations`.
5. **S5 — Planned Ownership (`QT-5` / `QT-6` / `QT-7`) Internal Criterion Tracking:**
   - Ask planned `QT-7` / `QT-6` / `QT-5` questions targeting a specific `AtomicClaimRecord`.
   - *Verify:* Internal `ContributionProcessAssessment` updates `level_1_what` / `level_2_how` / `level_4_historical_evolution` on the target claim only, while external `report.json` keeps `skills.ownership.level = null` and `verdict = "Inconclusive"`.
6. **S6 — Contradiction & Unsupported Claim Isolation:**
   - Provide an answer contradicting repo code/build status and an unsupported resume claim.
   - *Verify:* `MT-09` logs diagnostic `contradicted` without creating `EvidenceItem`s; `NotAuthorVerdictGate` keeps `verdict = "Inconclusive"`; unsupported claim stays `unclear` / `inconclusive`.
