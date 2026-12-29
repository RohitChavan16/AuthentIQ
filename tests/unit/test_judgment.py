"""Deterministic unit & boundary tests for T-5.1 Stage 1–2 Judgment Engine foundation."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import ai_interviewer.copilot as copilot_mod
from ai_interviewer.claims.matcher import (
    ExtractedProjectRecord,
    MatchedProjectRecord,
    ResumeBulletSpan,
)
from ai_interviewer.claims.verifier import (
    ClaimsVerificationResult,
    ProjectVerificationResult,
    VerifiedClaimRecord,
)
from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.job.extractor import JDExtractionResult
from ai_interviewer.job.relevance import (
    ProjectRelevanceRecord,
    RelevanceRankingResult,
    RequirementMatchDetail,
)
from ai_interviewer.judgment import (
    AssertionVerificationRecord,
    AtomicClaimRecord,
    AttributionConfidenceAssessment,
    AttributionState,
    B09_ILLUSTRATIVE_CATEGORIES,
    CandidateSkillAssessment,
    CandidateVerdictEvaluator,
    ClaimClarificationEvent,
    ContradictionValidationRecord,
    ContributionProcessAssessment,
    DEFAULT_SCOPE_CATEGORY,
    DesignReasoningAssessment,
    EvidenceClaimLink,
    EvidenceProvenanceRecord,
    JobFitRequirementAssessment,
    JudgmentEngine,
    JudgmentResult,
    JudgmentSessionState,
    MAX_GIT_METADATA_COMMITS_PER_REPO,
    NotAuthorVerdictGate,
    OriginalClaimRecord,
    ProjectAssessmentContext,
    ProjectUnderstandingAssessment,
    SnapshotNoteEntry,
    TurnEvaluationRecord,
    UnresolvedOwnershipAggregator,
    append_unique_link,
    build_deterministic_contribution_scope,
    build_evidence_claim_link,
    canonical_artifact_fingerprint,
    classify_contribution_category,
    classify_participation_mode,
    create_inactive_contradiction_record,
    default_attribution_assessment,
    default_contribution_process_assessment,
    decompose_compound_claim_clauses,
    derive_project_relevance_context,
    export_judgment_heuristics,
    initialize_claims_and_contexts,
    record_clarification_event,
    register_evidence_provenance,
    register_repo_git_metadata_provenance,
    scope_key,
)
from ai_interviewer.llm_gateway import (
    BuiltPrompt,
    GenerationConfig,
    LLMRuntime,
    MockLLMRuntime,
    RawGeneration,
)
from ai_interviewer.models import (
    AnswerAnchor,
    AssertionItem,
    BuildAnchor,
    BuildFacts,
    CodeAnchor,
    CommitAnchor,
    Evaluation,
    EvidenceItem,
    ExpectedFact,
    FactGroundingResult,
    FactResult,
    FeedbackContent,
    GitFacts,
    JobDescriptionAnchor,
    JobRequirement,
    Project,
    Repository,
    ResumeAnchor,
    ResumeClaim,
)
from ai_interviewer.planner.pool_builder import (
    CoverageMatrix,
    QuestionPoolResult,
)
from ai_interviewer.planner.templates import (
    QT10_GATE_ENABLED,
    make_expected_fact,
    render_qt1,
    render_qt2,
    render_qt5,
    render_qt6,
    render_qt8,
    render_qt10,
)
from ai_interviewer.registry import is_measured_record
from ai_interviewer.repo_intel.profiler import ProjectProfile
from ai_interviewer.state_evidence import EvidenceLedger, ValidationContext

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
CANDIDATES_DIR = STARTER_KIT_DIR / "candidates"


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    for rel, content in files.items():
        path = repo_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo_dir, check=True, capture_output=True)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return rev.stdout.strip()


def _make_asked_record(
    *,
    turn_index: int,
    asked_text: str,
    project_id: str | None = "p1",
    mapped_area: str | None = "ownership",
    mapped_level: int | None = 1,
    mt06_level: int | None = None,
    facts: list[ExpectedFact] | None = None,
    insufficient_evidence: bool = False,
    p21_off_topic: bool = False,
    classification_scope: str = "technical_mapped",
) -> AskedTurnRecord:
    return AskedTurnRecord(
        turn_index=turn_index,
        asked_text=asked_text,
        source="suggested_verbatim",
        matched_pq_id=f"pq_{turn_index}",
        suggested_text=asked_text,
        similarity=1.0,
        h02_calibrated=False,
        h02_threshold_used=None,
        topic_changed=False,
        classification_scope=classification_scope,  # type: ignore[arg-type]
        mapped_project_id=project_id,
        mapped_area=mapped_area,  # type: ignore[arg-type]
        mapped_level=mapped_level,  # type: ignore[arg-type]
        grounding_mode="repo_grounded",
        mt06_invoked=mt06_level is not None,
        mt06_fallback_used=False,
        mt06_area=mapped_area,  # type: ignore[arg-type]
        mt06_level=mt06_level,  # type: ignore[arg-type]
        mt06_identifiers=[],
        disagreement_detected=False,
        p21_off_topic=p21_off_topic,
        checklist_mode="reused_suggested" if facts else "insufficient_evidence",
        expected_facts=facts or [],
        insufficient_evidence=insufficient_evidence,
    )


def _stage_candidate(candidate_id: str, tmp_path: Path) -> dict[str, object]:
    import sys

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT_DIR))
    from harness import candidate as cand_mod

    cand_obj = cand_mod.load_candidate(str(CANDIDATES_DIR / candidate_id))
    run_dir = tmp_path / f"stage_{candidate_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir, _ref_dir = cand_mod.prepare_run_folder(cand_obj, str(run_dir))
    return cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode="copilot")


# ---------------------------------------------------------------------------
# 1. Stage 1 Model Serialization & Roundtrip Tests
# ---------------------------------------------------------------------------


def test_internal_d8_models_json_roundtrip_and_strict_bounds() -> None:
    """All D8 internal models serialize/deserialize cleanly and reject invalid fields."""
    state = JudgmentSessionState()
    orig = OriginalClaimRecord(
        original_claim_id="orig_1",
        project_id="p1",
        source_origin="candidate_resume",
        raw_text="- Built SQLite store and query engine.",
        source_anchor=ResumeAnchor(quote="Built SQLite store"),
        created_turn=0,
        decomposition_method="hybrid_mt02_plus_rules",
    )
    atomic = AtomicClaimRecord(
        claim_id="c1",
        parent_claim_id="orig_1",
        original_claim_id="orig_1",
        project_id="p1",
        proposition_id="prop_1",
        claim_text="Built SQLite store",
        claim_type="feature",
        contribution_category="implementation",
        contribution_scope="storage_layer",
        participation_mode="individual",
    )
    clar = ClaimClarificationEvent(
        event_id="clar_1",
        project_id="p1",
        target_claim_id="c1",
        proposition_id="prop_1",
        turn_index=2,
        trigger="ambiguous_scope",
        neutral_prompt_text="Which portion of the storage layer did you personally build?",
        prior_statement_ref="Built SQLite store",
        prior_anchor=ResumeAnchor(quote="Built SQLite store"),
        clarification_text="I implemented the SQLite adapter wrapper only.",
        clarification_anchor=AnswerAnchor(turn=2, quote="I implemented the SQLite adapter wrapper only."),
        updated_scope="sqlite_adapter_wrapper",
        resolution_status="resolved_scoped_down",
        rationale="Candidate narrowed scope neutrally without disclosing repo facts.",
    )
    prov = EvidenceProvenanceRecord(
        provenance_id="prov_1",
        evidence_id="ev_1",
        artifact_fingerprint="art_abc",
        source_origin="repo_source_code",
        origin_entity="r1:src/store.py",
        structural_valid=True,
        independence_status="unverified",
        epistemic_capabilities=["component_existence", "component_behavior"],
    )
    link = EvidenceClaimLink(
        link_id="link_1",
        provenance_id="prov_1",
        evidence_id="ev_1",
        claim_id="c1",
        project_id="p1",
        dimension="contribution_process",
        epistemic_capability="component_existence",
        structural_valid=True,
        semantic_relevance="topically_bound",
        semantic_relation="model_labeled_supports",
        contradiction_status="none",
        independence_status="unverified",
        attribution_sufficiency="insufficient_or_open",
        validation_method="structural_test",
        rationale="Valid structural anchor only.",
    )
    contra = create_inactive_contradiction_record(
        project_id="p1",
        specific_claim_id="c1",
        proposition_id="prop_1",
        claim_anchor=ResumeAnchor(quote="Built SQLite store"),
        rationale="D6 gate inactive.",
    )
    assert contra.confirmed is False
    assert contra.semantic_link_validated is False

    asked = _make_asked_record(turn_index=1, asked_text="Explain storage_layer in p1.")
    turn_rec = TurnEvaluationRecord(
        turn_index=1,
        asked_record=asked,
        candidate_answer="I wrote sqlite persistence calls.",
        answer_status="answered",
        evaluation=Evaluation(
            fact_results=[FactResult(fact_id="f1", status="covered")],
            specificity="specific_correct",
            demonstrated=["f1"],
            assertions=[AssertionItem(text="sqlite persistence", kind="storage")],
            manipulation_flags=[],
            fallback_used=False,
            feedback=FeedbackContent(assessment="Good detail.", follow_up=None),
        ),
        assertion_verifications=[
            AssertionVerificationRecord(
                assertion=AssertionItem(text="sqlite persistence", kind="storage"),
                status="supported",
                anchors=[CodeAnchor(repo="r1", path="src/store.py", start_line=1, end_line=2)],
            )
        ],
        evidence_ids=["ev_1"],
        fallback_used=False,
    )
    state.original_claims.append(orig)
    state.atomic_claims.append(atomic)
    state.clarification_events.append(clar)
    state.provenance_records[prov.provenance_id] = prov
    state.evidence_links.append(link)
    state.contradiction_records.append(contra)
    state.turn_history.append(turn_rec)
    state.contribution_assessments[scope_key("p1", "implementation", "storage_layer")] = (
        default_contribution_process_assessment(
            project_id="p1",
            contribution_category="implementation",
            contribution_scope="storage_layer",
        )
    )
    state.attribution_assessments[scope_key("p1", "implementation", "storage_layer")] = (
        default_attribution_assessment(
            project_id="p1",
            contribution_category="implementation",
            contribution_scope="storage_layer",
            participating_claim_ids=["c1"],
        )
    )
    state.job_fit_assessments["req_1"] = JobFitRequirementAssessment(
        req_id="req_1",
        requirement_text="Python SQLite",
        jd_anchor=JobDescriptionAnchor(quote="Python SQLite"),
        evidence_policy="repository_demonstrable",
        rationale="Initial flat D7 record.",
    )

    payload_json = state.model_dump_json()
    restored = JudgmentSessionState.model_validate_json(payload_json)
    assert restored == state

    result = JudgmentEngine().finalize_judgment(restored)
    restored_result = JudgmentResult.model_validate_json(result.model_dump_json())
    assert restored_result == result
    assert restored_result.not_author_gate_enabled is False

    # Cannot construct an active confirmed contradiction or active D2 auto-cap
    with pytest.raises(Exception):
        ContradictionValidationRecord(
            record_id="bad",
            specific_claim_id="c1",
            proposition_id="prop_1",
            claim_anchor=ResumeAnchor(quote="Built SQLite store"),
            rationale="Illegal active contradiction",
            confirmed=True,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 2. Durable Multi-Turn Persistence in Copilot Lifecycle
# ---------------------------------------------------------------------------


def _grounding(fact_id: str) -> FactGroundingResult:
    return FactGroundingResult(
        fact_id=fact_id,
        structural_valid=True,
        structural_status="valid",
        semantic_status="supported",
        assessable=True,
        full_coverage_allowed=True,
        validation_method="deterministic_template",
    )


def test_copilot_persists_session_multi_turn_evaluation_history(tmp_path: Path) -> None:
    """AuthentIQCopilot preserves every turn's Evaluation/Assertions in memory and resets cleanly."""
    class _ScriptedJudgmentRuntime(LLMRuntime):
        def __init__(self) -> None:
            self._delegate = MockLLMRuntime()

        @property
        def runtime_id(self) -> str:
            return "scripted-judgment-test"

        def initialize(self) -> None:
            self._delegate.initialize()

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig, cancel_token=None) -> RawGeneration:
            _ = cancel_token
            raw = self._delegate.generate(prompt, config)
            return RawGeneration(
                text=raw.text,
                finish_reason=raw.finish_reason,
                evaluation_provenance="runtime_declared",
            )

        def restart(self) -> None:
            self._delegate.restart()

        def close(self) -> None:
            self._delegate.close()

    params1 = _stage_candidate("candidate_01", tmp_path)
    copilot = AuthentIQCopilot(runtime=_ScriptedJudgmentRuntime())
    copilot.start(**params1)

    assert copilot.judgment_state is not None
    assert copilot.turn_evaluation_history == ()

    s1 = copilot.suggest()
    assert s1["question"] is not None
    copilot.asked(s1["question"])
    copilot.record("find_tags scans strings for hashtags using regex tokens.")

    s2 = copilot.suggest()
    assert s2["question"] is not None
    copilot.asked(s2["question"])
    copilot.record("")  # empty answer turn 2

    # P21 personal off-topic question turn 3 (requires suggest() per state machine)
    copilot.suggest()
    copilot.asked("Where is your hometown and what are your hobbies?")
    copilot.record("I prefer keeping personal topics private.")

    # Verify external notes() & report() schemas remain unchanged conservative outputs
    ext_notes = copilot.notes()
    assert set(ext_notes.keys()) == {"verified", "contradicted", "unclear"}
    ext_report = copilot.report()
    assert ext_report["verdict"] == "Inconclusive"
    assert ext_report["skills"]["ownership"]["level"] is None

    history = copilot.turn_evaluation_history
    assert len(history) == 3
    assert [t.turn_index for t in history] == [1, 2, 3]
    assert history[0].answer_status == "answered"
    assert history[0].evaluation is not None
    assert history[1].answer_status == "empty"
    assert history[2].non_evidentiary is True
    assert history[2].non_evidentiary_reason == "p21_personal_or_off_topic"

    assert len(copilot.judgment_state.turn_history) == 3
    snap = copilot.judgment_snapshot()
    assert snap is not None and snap.turn_count == 3
    final_res = copilot.finalize_judgment()
    assert final_res is not None
    assert final_res.verdict.verdict == "Inconclusive"
    assert final_res.ownership_aggregation.external_ownership_level is None
    assert final_res.ownership_aggregation.aggregation_status == "unresolved_open_policy"

    # Restart resets durable history cleanly
    params6 = _stage_candidate("candidate_06", tmp_path)
    copilot.start(**params6)
    assert copilot.turn_evaluation_history == ()
    assert copilot.judgment_state is not None
    assert copilot.judgment_state.turn_history == []


# ---------------------------------------------------------------------------
# 3. Evidence Reuse, Derivation, Structural != Semantic Support/Contradiction
# ---------------------------------------------------------------------------


def test_provenance_reuse_derivation_and_structural_vs_semantic_separation(tmp_path: Path) -> None:
    """Reuse shares fingerprint without inflating independence; valid anchor != support/contradiction."""
    repo_dir = tmp_path / "r1"
    commit_hash = _init_git_repo(
        repo_dir,
        {
            "src/store.py": "def save(x):\n    return 1\n",
            "README.md": "# Store\nBuilt custom WAL cache in Python.\n",
        },
    )
    resume_txt = "- Built custom WAL cache in Python."
    val_ctx = ValidationContext(
        repo_paths={"r1": repo_dir},
        resume_text=resume_txt,
        answers={1: "Built custom WAL cache in Python."},
    )
    state = JudgmentSessionState()

    code_anc = CodeAnchor(repo="r1", path="src/store.py", start_line=1, end_line=2)
    commit_anc = CommitAnchor(repo="r1", commit=commit_hash)
    resume_anc = ResumeAnchor(quote="Built custom WAL cache in Python.")
    readme_anc = CodeAnchor(repo="r1", path="README.md", start_line=2, end_line=2)
    ans_anc = AnswerAnchor(turn=1, quote="Built custom WAL cache in Python.")

    # Same CodeAnchor reused across Claim A and Claim B (B-17)
    p_code_a = register_evidence_provenance(
        state,
        anchor=code_anc,
        evidence_id="ev_a",
        origin_entity="r1:src/store.py",
        validation_context=val_ctx,
        claim_id="claim_a",
    )
    p_code_b = register_evidence_provenance(
        state,
        anchor=code_anc,
        evidence_id="ev_b",
        origin_entity="r1:src/store.py",
        validation_context=val_ctx,
        claim_id="claim_b",
    )
    assert p_code_a.provenance_id == p_code_b.provenance_id
    assert p_code_b.artifact_fingerprint == canonical_artifact_fingerprint(code_anc)
    assert p_code_b.reused_across_claim_ids == ["claim_a", "claim_b"]
    assert p_code_b.structural_valid is True
    # Structural tracking NEVER auto-promotes repo code to 'independent' in Stage 2
    assert p_code_b.independence_status == "unverified"
    assert "personal_contribution" not in p_code_b.epistemic_capabilities

    # Resume -> README overlap -> Answer verbatim repeat = derived_or_duplicated / self_reported_only (B-13)
    p_res = register_evidence_provenance(
        state,
        anchor=resume_anc,
        evidence_id="ev_res",
        origin_entity="resume:bullet_1",
        validation_context=val_ctx,
        claim_id="claim_a",
        readme_texts=["Built custom WAL cache in Python."],
    )
    p_readme = register_evidence_provenance(
        state,
        anchor=readme_anc,
        evidence_id="ev_readme",
        origin_entity="r1:README.md:Built custom WAL cache in Python.",
        validation_context=val_ctx,
        claim_id="claim_a",
        resume_texts=[resume_txt],
    )
    p_ans = register_evidence_provenance(
        state,
        anchor=ans_anc,
        evidence_id="ev_ans",
        origin_entity="turn:1",
        validation_context=val_ctx,
        claim_id="claim_a",
        resume_texts=[resume_txt],
    )
    p_commit = register_evidence_provenance(
        state,
        anchor=commit_anc,
        evidence_id="ev_commit",
        origin_entity="r1:commit",
        validation_context=val_ctx,
        claim_id="claim_a",
    )
    p_git_meta = register_evidence_provenance(
        state,
        anchor=None,
        evidence_id=None,
        origin_entity="git_author_email:test@example.com",
        validation_context=val_ctx,
        source_origin_override="repo_git_metadata",
    )
    assert p_res.independence_status in ("self_reported_only", "derived_or_duplicated")
    assert p_readme.independence_status == "derived_or_duplicated"
    assert p_ans.independence_status == "derived_or_duplicated"
    assert p_commit.independence_status == "unverified"
    assert p_git_meta.independence_status == "identity_metadata_only"

    # Structurally valid unrelated CodeAnchor != semantic support or contradiction (L-0027)
    link_unrelated = append_unique_link(
        state,
        build_evidence_claim_link(
            p_code_b,
            evidence_id="ev_a",
            claim_id="claim_a",
            project_id="p1",
            dimension="contribution_process",
            epistemic_capability="component_existence",
            semantic_relevance="unverified",
            semantic_relation="unverified",
            contradiction_status="d6_confirmed_inactive",  # must be stripped/kept inactive
            validation_method="structural_only",
            rationale="Anchor exists on main but semantic link is unverified.",
        ),
    )
    assert link_unrelated.structural_valid is True
    assert link_unrelated.semantic_relevance == "unverified"
    assert link_unrelated.semantic_relation == "unverified"
    assert link_unrelated.contradiction_status == "none"
    assert link_unrelated.attribution_sufficiency == "insufficient_or_open"


# ---------------------------------------------------------------------------
# 4. Separate Scopes, Anti-Blind-Level-Inference, Clarifications & Missing Evidence
# ---------------------------------------------------------------------------


def test_scopes_stay_separate_no_blind_level_inference_and_missing_evidence_non_negative() -> None:
    """D1 levels ignore PlannedQuestion.level/MT-06; QT-4!=D1 L4; missing!=negative; no aggregation."""
    engine = JudgmentEngine()
    state = JudgmentSessionState()
    state.projects["p1"] = derive_project_relevance_context(
        MatchedProjectRecord(
            project=Project(
                project_id="p1",
                name="StoreApp",
                source_span=(0, 10),
                repo_name="r1",
                match_status="matched",
                build_status="failure",  # build failure is factual context, never adverse ownership
            ),
            extracted=ExtractedProjectRecord(
                project_id="p1",
                raw_title="StoreApp",
                unique_name="StoreApp",
                source_span=(0, 10),
                start_line=1,
                end_line=2,
                section_type="projects",
                bullets=(),
                extraction_source="deterministic_fallback",
            ),
        ),
        ProjectProfile(
            repo_name="r1",
            repository=Repository(
                repo_name="r1",
                file_count=3,
                parsed_file_count=3,
                languages={"python": 3},
                limits=["no_git"],  # missing git alone must NOT force inconclusive_verification!
                git=GitFacts(available=False),
                build=BuildFacts(status="failure", build_exit_code=1),
            ),
        ),
        ProjectRelevanceRecord(
            project_id="p1",
            project_name="StoreApp",
            repo_name="r1",
            match_status="matched",
            relevance_score=1.0,
            relevance_rank=1,
            matched_requirement_count=1,
            total_requirement_count=1,
            verified_fact_count=2,
            has_code_facts=True,
            has_build_facts=False,
            status_note="ok",
            requirement_matches=(),
        ),
    )
    assert state.projects["p1"].relevance_state == "matched_and_relevant"
    from ai_interviewer.judgment.models import (
        DesignReasoningAssessment,
        ProjectUnderstandingAssessment,
    )

    state.understanding_assessments["p1"] = ProjectUnderstandingAssessment(
        project_id="p1",
        demonstrated_level=0,
        null_reason="not_assessed",
        rationale="init",
    )
    state.design_reasoning_assessments["p1"] = DesignReasoningAssessment(
        project_id="p1",
        demonstrated_level=0,
        null_reason="not_assessed",
        rationale="init",
    )
    state.atomic_claims.extend(
        [
            AtomicClaimRecord(
                claim_id="c_scope_a",
                parent_claim_id="orig_a",
                original_claim_id="orig_a",
                project_id="p1",
                proposition_id="prop_a",
                claim_text="Built storage engine",
                claim_type="feature",
                contribution_category="implementation",
                contribution_scope="storage_engine",
                participation_mode="individual",
            ),
            AtomicClaimRecord(
                claim_id="c_scope_b",
                parent_claim_id="orig_b",
                original_claim_id="orig_b",
                project_id="p1",
                proposition_id="prop_b",
                claim_text="Co-designed CLI integration",
                claim_type="role",
                contribution_category="integration",
                contribution_scope="cli_integration",
                participation_mode="shared",
            ),
        ]
    )
    state.contribution_assessments[scope_key("p1", "implementation", "storage_engine")] = (
        default_contribution_process_assessment(
            project_id="p1",
            contribution_category="implementation",
            contribution_scope="storage_engine",
            participation_mode="individual",
        )
    )
    state.attribution_assessments[scope_key("p1", "implementation", "storage_engine")] = (
        default_attribution_assessment(
            project_id="p1",
            contribution_category="implementation",
            contribution_scope="storage_engine",
            participating_claim_ids=["c_scope_a"],
        )
    )
    state.contribution_assessments[scope_key("p1", "integration", "cli_integration")] = (
        default_contribution_process_assessment(
            project_id="p1",
            contribution_category="integration",
            contribution_scope="cli_integration",
            participation_mode="shared",
        )
    )
    state.attribution_assessments[scope_key("p1", "integration", "cli_integration")] = (
        default_attribution_assessment(
            project_id="p1",
            contribution_category="integration",
            contribution_scope="cli_integration",
            participating_claim_ids=["c_scope_b"],
        )
    )

    ledger = EvidenceLedger()
    val_ctx = ValidationContext(answers={1: "Explained prior commit evolution.", 2: "Would add WAL sharding."})

    # Turn 1: QT-5 in pool_builder has mapped_level=1 and MT-06 guessed level=1,
    # YET ExpectedFact is historical evolution -> semantic criterion maps L4 without trusting level=1!
    t1_asked = _make_asked_record(
        turn_index=1,
        asked_text="store.py changed in commit abc1234. What problem did the prior version have?",
        mapped_area="ownership",
        mapped_level=1,
        mt06_level=1,
        facts=[
            ExpectedFact(
                fact_id="f_hist",
                text="Explain the prior commit problem and how your implementation evolved.",
                anchors=[],
                required=True,
            )
        ],
    )
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=t1_asked,
            candidate_answer="Explained prior commit evolution.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_hist", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_hist"],
                feedback=FeedbackContent(assessment="Clear.", follow_up=None),
            ),
            matched_targets=["p1", "c_scope_a"],
            fallback_used=False,
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    proc_a = state.contribution_assessments[scope_key("p1", "implementation", "storage_engine")]
    proc_b = state.contribution_assessments[scope_key("p1", "integration", "cli_integration")]
    assert proc_a.level_4_historical_evolution.status == "demonstrated"
    assert proc_a.demonstrated_process_level == 4
    # Unrelated scope B remains completely unassessed; attribution stays inconclusive!
    assert proc_b.demonstrated_process_level == 0
    assert proc_b.null_reason == "not_assessed"
    assert state.attribution_assessments[scope_key("p1", "implementation", "storage_engine")].state == "inconclusive"

    # Turn 2: Hypothetical adaptation (QT-4) -> DesignReasoning L4 only; never touches D1 ownership!
    t2_asked = _make_asked_record(
        turn_index=2,
        asked_text="If storage grew 10x, what would you change in save?",
        mapped_area="design_reasoning",
        mapped_level=4,
        facts=[ExpectedFact(fact_id="f_hyp", text="Describe hypothetical 10x adaptation.", anchors=[], required=True)],
    )
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=t2_asked,
            candidate_answer="Would add WAL sharding.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_hyp", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_hyp"],
                feedback=FeedbackContent(assessment="Good adaptation.", follow_up=None),
            ),
            fallback_used=False,
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert len(state.design_reasoning_assessments["p1"].hypothetical_adaptations) == 1
    assert state.design_reasoning_assessments["p1"].hypothetical_adaptations[0].is_historical_ownership is False
    assert state.understanding_assessments["p1"].null_reason == "not_assessed"

    # Clarification conflict isolates strictly to scope A (B-21)
    event = record_clarification_event(
        state,
        project_id="p1",
        target_claim_id="c_scope_a",
        turn_index=3,
        trigger="apparent_conflict",
        neutral_prompt_text="Could you clarify what part of storage engine you worked on?",
        clarification_text="Two conflicting accounts remained.",
        resolution_status="unresolved_material_conflict",
        rationale="Preserves conflict cleanly on scope A.",
    )
    attr_a = state.attribution_assessments[scope_key("p1", "implementation", "storage_engine")]
    attr_b = state.attribution_assessments[scope_key("p1", "integration", "cli_integration")]
    assert attr_a.state == "inconclusive"
    assert event.event_id in attr_a.unresolved_conflict_ids
    assert attr_b.unresolved_conflict_ids == []

    # Finalize preserves separate scopes, unresolved aggregation, and disabled Not Author
    final = engine.finalize_judgment(state)
    assert len(final.contribution_assessments) == 2
    assert final.ownership_aggregation.aggregation_status == "unresolved_open_policy"
    assert final.ownership_aggregation.external_ownership_level is None
    assert final.verdict.verdict == "Inconclusive"
    assert final.not_author_gate_enabled is False
    assert all(not is_measured_record(h) for h in final.heuristics)


# ---------------------------------------------------------------------------
# 5. D4 Edge Rules, Job Fit Separation, Verdicts & QT-10 Gate
# ---------------------------------------------------------------------------


def test_d4_relevance_guards_job_fit_separation_verdicts_and_qt10_gate() -> None:
    """Verify D4 non-inference, D7 qualitative job fit without 1..4 levels, disabled Not Author, and QT-10 block."""
    # D4: 0 extracted JD requirements MUST NOT become matched_and_relevant!
    clean_prof = ProjectProfile(
        repo_name="r1",
        repository=Repository(
            repo_name="r1",
            file_count=2,
            parsed_file_count=2,
            languages={"python": 2},
            limits=[],
            git=GitFacts(available=True, commit_count=2, distinct_author_count=1),
            build=BuildFacts(status="success", build_exit_code=0),
        ),
    )
    matched_proj = MatchedProjectRecord(
        project=Project(
            project_id="p_empty_jd",
            name="App",
            source_span=(0, 5),
            repo_name="r1",
            match_status="matched",
            build_status="success",
        ),
        extracted=ExtractedProjectRecord(
            project_id="p_empty_jd",
            raw_title="App",
            unique_name="App",
            source_span=(0, 5),
            start_line=1,
            end_line=1,
            section_type="projects",
            extraction_source="deterministic_fallback",
        ),
    )
    ctx_empty_jd = derive_project_relevance_context(
        matched_proj,
        clean_prof,
        ProjectRelevanceRecord(
            project_id="p_empty_jd",
            project_name="App",
            repo_name="r1",
            match_status="matched",
            relevance_score=0.0,
            relevance_rank=1,
            matched_requirement_count=0,
            total_requirement_count=0,
            verified_fact_count=3,
            has_code_facts=True,
            has_build_facts=True,
            status_note="0 reqs",
            requirement_matches=(),
        ),
    )
    assert ctx_empty_jd.relevance_state == "inconclusive_verification"

    # Job Fit D7: repo_demonstrable requires repo + answer; non_repository allows answer; missing = not negative; no 1..4 levels
    engine = JudgmentEngine()
    extraction = JDExtractionResult(
        requirements=(
            JobRequirement(
                req_id="req_sql",
                text="SQL database queries",
                jd_quote="SQL database queries",
                assessable=True,
                skills=["sql"],
            ),
            JobRequirement(
                req_id="req_comm",
                text="Cross-functional communication",
                jd_quote="Cross-functional communication",
                assessable=True,
                skills=[],
            ),
        ),
        extraction_source="deterministic_fallback",
        mt04_calls_made=0,
        mt04_fallback_used=False,
        mt04_error_reason=None,
        has_requirements_heading=True,
        jd_status="ok",
        jd_truncated=False,
        skipped_unassessable_quotes=(),
        skipped_ungrounded_quotes=(),
        injection_detected=False,
        injection_signals=(),
    )
    ranking = RelevanceRankingResult(
        ordered_projects=(),
        relevance_records=(
            ProjectRelevanceRecord(
                project_id="p_empty_jd",
                project_name="App",
                repo_name="r1",
                match_status="matched",
                relevance_score=0.5,
                relevance_rank=1,
                matched_requirement_count=0,  # Note: req_sql has NO repo match here
                total_requirement_count=2,
                verified_fact_count=2,
                has_code_facts=True,
                has_build_facts=False,
                status_note="no sql repo evidence",
                requirement_matches=(),
            ),
        ),
        records_by_project={},
        requirements=extraction.requirements,
    )
    val_ctx = ValidationContext(answers={1: "I explained SQL database queries.", 2: "I led stakeholder communication."})
    j_state = engine.initialize_session(
        matched_records=(),
        verification=None,
        extraction=extraction,
        ranking=ranking,
        profiles={},
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    assert j_state.job_fit_assessments["req_sql"].evidence_policy == "repository_demonstrable"
    assert j_state.job_fit_assessments["req_comm"].evidence_policy == "non_repository"

    # Candidate explains SQL without repo evidence -> stays insufficient_evidence (D7!)
    engine.record_turn_evaluation(
        j_state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=_make_asked_record(
                turn_index=1,
                asked_text="Where did you apply SQL database queries?",
                project_id=None,
                mapped_area="job_fit",
                facts=[ExpectedFact(fact_id="f_sql", text="SQL query explanation.", anchors=[], required=True)],
            ),
            candidate_answer="I explained SQL database queries.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_sql", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_sql"],
                feedback=FeedbackContent(assessment="Explained SQL.", follow_up=None),
            ),
            fallback_used=False,
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    assert j_state.job_fit_assessments["req_sql"].assessment_status == "insufficient_evidence"
    assert j_state.job_fit_assessments["req_sql"].external_level_derivation == "unresolved_open_policy"

    # Non-repo requirement with fallback_used/empty -> insufficient_evidence, never negative
    engine.record_turn_evaluation(
        j_state,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text="Tell me about cross-functional communication.",
                project_id=None,
                mapped_area="job_fit",
                facts=[ExpectedFact(fact_id="f_c", text="Communication example.", anchors=[], required=True)],
            ),
            candidate_answer="",
            answer_status="empty",
            evaluation=None,
            fallback_used=True,
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    assert j_state.job_fit_assessments["req_comm"].assessment_status == "insufficient_evidence"
    assert j_state.job_fit_assessments["req_comm"].null_reason == "insufficient_evidence"

    # NotAuthorVerdictGate refuses allow_not_author=True and defaults strictly to Inconclusive
    with pytest.raises(ValueError):
        NotAuthorVerdictGate(allow_not_author=True)
    gate = NotAuthorVerdictGate(allow_not_author=False)
    allowed, _msg = gate.evaluate([])
    assert allowed is False
    verdict, _per_proj = CandidateVerdictEvaluator().evaluate(
        contexts=[ctx_empty_jd],
        contribution_assessments=[],
        attribution_assessments=[],
        contradiction_records=[],
        not_author_gate=gate,
    )
    assert verdict.verdict == "Inconclusive"
    agg = UnresolvedOwnershipAggregator().aggregate(
        contexts=[ctx_empty_jd],
        contribution_assessments=[],
        attribution_assessments=[],
        job_fit_assessments=list(j_state.job_fit_assessments.values()),
    )
    assert agg.external_ownership_level is None
    assert all(not is_measured_record(h) for h in export_judgment_heuristics())

    # QT-10 gate inactive and cannot leak path or expected fact
    assert QT10_GATE_ENABLED is False
    with pytest.raises(ValueError, match="gated inactive"):
        render_qt10(
            project_id="p1",
            area="ownership",
            level=1,
            component_id="save",
            assertion_kind="in-memory storage",
            path="secret/store.py",
            anchor_fact_kind="data persistence and storage management",
            anchors=[
                CodeAnchor(repo="r1", path="secret/store.py", start_line=1, end_line=2),
                AnswerAnchor(turn=1, quote="I explained SQL database queries."),
            ],
            expected_facts=[ExpectedFact(fact_id="f1", text="Check store.", anchors=[], required=True)],
        )


# ---------------------------------------------------------------------------
# 6. Remediation Regression Suite (F-01 through F-09)
# ---------------------------------------------------------------------------


def test_f01_real_qt6_qt5_and_adhoc_criteria_mapping(tmp_path: Path) -> None:
    """Verify real QT-6 initial_scope->what, early bug->how, QT-5 prior_behavior->L4, adhoc temporal!=L4."""
    repo_dir = tmp_path / "r1"
    c_hash = _init_git_repo(repo_dir, {"app.py": "def run():\n    return 1\n"})
    code_anc = CodeAnchor(repo="r1", path="app.py", start_line=1, end_line=2)
    commit_anc = CommitAnchor(repo="r1", commit=c_hash)

    qt6 = render_qt6(
        project_id="p1",
        project_label="App",
        anchors=[commit_anc],
        expected_facts=[
            make_expected_fact(
                pq_seed=f"p1:QT-6:{c_hash[:7]}",
                fact_tag="initial_scope",
                text=f"Describe what the initial version of App around commit {c_hash[:7]} supported.",
                anchors=[commit_anc],
            ),
            make_expected_fact(
                pq_seed=f"p1:QT-6:{c_hash[:7]}",
                fact_tag="initial_failure_debug",
                text="Describe an early bug or implementation obstacle encountered while building App.",
                anchors=[commit_anc],
            ),
        ],
    ).question
    qt5 = render_qt5(
        project_id="p1",
        project_label="App",
        path="app.py",
        commit_hash=c_hash[:7],
        anchors=[commit_anc, code_anc],
        expected_facts=[
            make_expected_fact(
                pq_seed=f"p1:QT-5:app.py:{c_hash[:7]}",
                fact_tag="commit_problem",
                text=f"Describe the problem addressed in app.py at commit {c_hash[:7]}.",
                anchors=[commit_anc, code_anc],
            ),
            make_expected_fact(
                pq_seed=f"p1:QT-5:app.py:{c_hash[:7]}",
                fact_tag="prior_behavior",
                text=f"Explain how app.py differed prior to commit {c_hash[:7]}.",
                anchors=[commit_anc, code_anc],
            ),
        ],
    ).question

    pool = QuestionPoolResult(
        coverage_matrix=CoverageMatrix(cells=[], project_order=["p1"]),
        questions=(qt6, qt5),
        standby_probes=(),
        all_candidates=(qt6, qt5),
        template_ids_by_pq_id={qt6.pq_id: "QT-6", qt5.pq_id: "QT-5"},
        grounding_modes_by_pq_id={qt6.pq_id: "repo_grounded", qt5.pq_id: "repo_grounded"},
        fallback_pq_ids=frozenset(),
        skipped_candidates=(),
        candidate_count_considered=2,
        retained_count=2,
        skipped_count=0,
        zero_repo_fallback_used=False,
        elapsed_seconds=0.0,
        per_project_elapsed_seconds={},
        warnings=(),
    )
    val_ctx = ValidationContext(
        repo_paths={"r1": repo_dir},
        answers={
            1: "Initial version parsed JSON config and hit an early EOF bug in reader.",
            2: "Validate schema before saving config records.",
            3: "Prior to that commit, app.py buffered lines in memory only.",
        },
    )
    engine = JudgmentEngine()
    state = engine.initialize_session(
        matched_records=(),
        verification=None,
        extraction=None,
        ranking=None,
        profiles={},
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
        question_pool=pool,
    )
    from ai_interviewer.judgment.models import ProjectAssessmentContext

    state.projects["p1"] = ProjectAssessmentContext(
        project_id="p1",
        project_name="App",
        repo_name="r1",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )
    scope_k = scope_key("p1", "unclassified_contribution", "p1")

    # Turn 1: Real QT-6 covered -> L1 what & L2 how demonstrated; L4 historical stays NOT_ASSESSED!
    t1_asked = _make_asked_record(
        turn_index=1,
        asked_text=qt6.text,
        mapped_area="ownership",
        mapped_level=1,
        facts=list(qt6.expected_facts),
    )
    t1_asked = t1_asked.model_copy(update={"matched_pq_id": qt6.pq_id})
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=t1_asked,
            candidate_answer="Initial version parsed JSON config and hit an early EOF bug in reader.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id=f.fact_id, status="covered") for f in qt6.expected_facts],
                specificity="specific_correct",
                demonstrated=[f.fact_id for f in qt6.expected_facts],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            matched_template_id="QT-6",
            matched_question_type="history",
            matched_targets=list(qt6.targets),
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    proc = state.contribution_assessments[scope_k]
    assert proc.level_1_what.status == "demonstrated"
    assert proc.level_2_how.status == "demonstrated"
    assert proc.level_3_why.status == "not_assessed"
    assert proc.level_4_historical_evolution.status == "not_assessed"
    assert proc.demonstrated_process_level == 2

    # Turn 2: Ad-hoc temporal fact containing "before" MUST NOT infer L4 historical evolution!
    adhoc_fact = ExpectedFact(
        fact_id="f_adhoc_temp",
        text="Explain how you personally implemented validation before saving config.",
        anchors=[code_anc],
        required=True,
    )
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text="How did you implement validation before saving?",
                mapped_area="ownership",
                mapped_level=4,
                mt06_level=4,
                facts=[adhoc_fact],
            ),
            candidate_answer="Validate schema before saving config records.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_adhoc_temp", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_adhoc_temp"],
                feedback=FeedbackContent(assessment="Good.", follow_up=None),
            ),
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    proc_after_adhoc = state.contribution_assessments[scope_k]
    assert proc_after_adhoc.level_4_historical_evolution.status == "not_assessed"
    assert proc_after_adhoc.demonstrated_process_level == 2

    # Turn 3: Real QT-5 prior_behavior covered -> sets L4 historical_evolution legitimately
    t3_asked = _make_asked_record(
        turn_index=3,
        asked_text=qt5.text,
        mapped_area="ownership",
        mapped_level=1,
        facts=list(qt5.expected_facts),
    ).model_copy(update={"matched_pq_id": qt5.pq_id})
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=3,
            asked_record=t3_asked,
            candidate_answer="Prior to that commit, app.py buffered lines in memory only.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id=f.fact_id, status="covered") for f in qt5.expected_facts],
                specificity="specific_correct",
                demonstrated=[f.fact_id for f in qt5.expected_facts],
                feedback=FeedbackContent(assessment="Clear evolution.", follow_up=None),
            ),
            matched_template_id="QT-5",
            matched_question_type="history",
            matched_targets=list(qt5.targets),
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    assert state.contribution_assessments[scope_k].level_4_historical_evolution.status == "demonstrated"


def test_f02_multi_claim_scope_routing_and_ambiguity_isolation() -> None:
    """F-02: Target second claim accurately without falling back to first claim on ambiguity."""
    engine = JudgmentEngine()
    state = JudgmentSessionState()
    from ai_interviewer.judgment.models import ProjectAssessmentContext

    state.projects["p1"] = ProjectAssessmentContext(
        project_id="p1",
        project_name="App",
        repo_name="r1",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )
    state.atomic_claims.extend(
        [
            AtomicClaimRecord(
                claim_id="claim_1_storage",
                parent_claim_id="orig_1",
                original_claim_id="orig_1",
                project_id="p1",
                proposition_id="prop_1",
                claim_text="Built storage_engine persistence",
                claim_type="feature",
                contribution_category="implementation",
                contribution_scope="storage_engine",
                participation_mode="individual",
            ),
            AtomicClaimRecord(
                claim_id="claim_2_auth",
                parent_claim_id="orig_2",
                original_claim_id="orig_2",
                project_id="p1",
                proposition_id="prop_2",
                claim_text="Built auth_gateway JWT middleware",
                claim_type="feature",
                contribution_category="integration",
                contribution_scope="auth_gateway",
                participation_mode="shared",
            ),
        ]
    )
    k1 = scope_key("p1", "implementation", "storage_engine")
    k2 = scope_key("p1", "integration", "auth_gateway")
    state.contribution_assessments[k1] = default_contribution_process_assessment(
        project_id="p1", contribution_category="implementation", contribution_scope="storage_engine"
    )
    state.attribution_assessments[k1] = default_attribution_assessment(
        project_id="p1", contribution_category="implementation", contribution_scope="storage_engine", participating_claim_ids=["claim_1_storage"]
    )
    state.contribution_assessments[k2] = default_contribution_process_assessment(
        project_id="p1", contribution_category="integration", contribution_scope="auth_gateway"
    )
    state.attribution_assessments[k2] = default_attribution_assessment(
        project_id="p1", contribution_category="integration", contribution_scope="auth_gateway", participating_claim_ids=["claim_2_auth"]
    )
    val_ctx = ValidationContext(answers={1: "Configured JWT auth_gateway middleware.", 2: "Worked on the module."})

    # Turn 1 specifically targets claim_2_auth -> updates k2 ONLY, leaving k1 not_assessed
    f_auth = ExpectedFact(
        fact_id="f_auth",
        text="Explain how auth_gateway was configured and integrated.",
        anchors=[],
        required=True,
    )
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=_make_asked_record(
                turn_index=1,
                asked_text="How did you configure auth_gateway?",
                mapped_area="ownership",
                facts=[f_auth],
            ),
            candidate_answer="Configured JWT auth_gateway middleware.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_auth", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_auth"],
                feedback=FeedbackContent(assessment="Clear.", follow_up=None),
            ),
            matched_targets=["p1", "auth_gateway"],
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    assert state.contribution_assessments[k2].level_2_how.status == "demonstrated"
    assert state.contribution_assessments[k1].level_2_how.status == "not_assessed"

    # Turn 2 has zero disambiguating scope info across the 2 claims -> stays unassigned!
    f_amb = ExpectedFact(
        fact_id="f_amb",
        text="Describe what the initial version supported.",
        anchors=[],
        required=True,
    )
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text="What did you build initially?",
                mapped_area="ownership",
                facts=[f_amb],
            ),
            candidate_answer="Worked on the module.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_amb", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_amb"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
        ),
        ledger=EvidenceLedger(),
        validation_context=val_ctx,
    )
    assert 2 in state.unassigned_turn_evaluations
    assert state.contribution_assessments[k1].level_1_what.status == "not_assessed"
    assert state.contribution_assessments[k2].level_1_what.status == "not_assessed"


def test_f03_and_f08_job_fit_req_isolation_stopwords_and_evidence_links(tmp_path: Path) -> None:
    """F-03/F-08: Shared stopwords do not cross-contaminate JD reqs; uncovered/non-repo links checked safely."""
    repo_dir = tmp_path / "r1"
    _init_git_repo(repo_dir, {"db.py": "import sqlite3\ndef query():\n    return 1\n"})
    sql_anchor = CodeAnchor(repo="r1", path="db.py", start_line=1, end_line=3)

    req_sql = JobRequirement(
        req_id="req_sql",
        text="Build and maintain SQL queries for the storage layer",
        jd_quote="Build and maintain SQL queries for the storage layer",
        assessable=True,
        skills=["sql"],
    )
    req_docker = JobRequirement(
        req_id="req_docker",
        text="Build and test Docker containers with the CI pipeline",
        jd_quote="Build and test Docker containers with the CI pipeline",
        assessable=True,
        skills=["docker"],
    )
    req_comm = JobRequirement(
        req_id="req_comm",
        text="Design review and technical coordination for the team",
        jd_quote="Design review and technical coordination for the team",
        assessable=True,
        skills=[],
    )
    extraction = JDExtractionResult(
        requirements=(req_sql, req_docker, req_comm),
        extraction_source="deterministic_fallback",
        mt04_calls_made=0,
        mt04_fallback_used=False,
        mt04_error_reason=None,
        has_requirements_heading=True,
        jd_status="ok",
        jd_truncated=False,
        skipped_unassessable_quotes=(),
        skipped_ungrounded_quotes=(),
        injection_detected=False,
        injection_signals=(),
    )
    ranking = RelevanceRankingResult(
        ordered_projects=(),
        relevance_records=(
            ProjectRelevanceRecord(
                project_id="p1",
                project_name="App",
                repo_name="r1",
                match_status="matched",
                relevance_score=0.5,
                relevance_rank=1,
                matched_requirement_count=1,
                total_requirement_count=3,
                verified_fact_count=2,
                has_code_facts=True,
                has_build_facts=False,
                status_note="sql matched",
                requirement_matches=(
                    RequirementMatchDetail(
                        req_id="req_sql",
                        requirement=req_sql.text,
                        jd_quote=req_sql.jd_quote,
                        matched=True,
                        coverage=1.0,
                        matched_fact_descriptions=("db.py",),
                        anchors=(sql_anchor,),
                    ),
                ),
            ),
        ),
        records_by_project={},
        requirements=extraction.requirements,
    )
    val_ctx = ValidationContext(
        repo_paths={"r1": repo_dir},
        jd_text="\n".join([req_sql.jd_quote, req_docker.jd_quote, req_comm.jd_quote]),
        answers={
            1: "SQL queries use sqlite3 parameterized statements in db.py.",
            2: "Vague ungrounded reply.",
            3: "Provided architecture notes.",
        },
    )
    qt8 = render_qt8(
        project_id="p1",
        project_label="App",
        skill_token="sql",
        anchors=[JobDescriptionAnchor(quote=req_sql.jd_quote), sql_anchor],
        expected_facts=[
            make_expected_fact(
                pq_seed="p1:QT-8:req_sql:sql",
                fact_tag="skill_application",
                text="Identify where sql is applied in r1.",
                anchors=[sql_anchor],
            )
        ],
        targets=["req_sql"],
    ).question
    pool = QuestionPoolResult(
        coverage_matrix=CoverageMatrix(cells=[], project_order=["p1"]),
        questions=(qt8,),
        standby_probes=(),
        all_candidates=(qt8,),
        template_ids_by_pq_id={qt8.pq_id: "QT-8"},
        grounding_modes_by_pq_id={qt8.pq_id: "repo_grounded"},
        fallback_pq_ids=frozenset(),
        skipped_candidates=(),
        candidate_count_considered=1,
        retained_count=1,
        skipped_count=0,
        zero_repo_fallback_used=False,
        elapsed_seconds=0.0,
        per_project_elapsed_seconds={},
        warnings=(),
    )

    ledger = EvidenceLedger()
    ev_cov = EvidenceItem(
        evidence_id="ev_cov_sql",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", f"t1:{qt8.expected_facts[0].fact_id}"),
        area="job_fit",
        level=2,
        anchors=[AnswerAnchor(turn=1, quote="SQL queries use sqlite3 parameterized statements in db.py."), sql_anchor],
        produced_by="test",
        turn_index=1,
        grounding=_grounding(qt8.expected_facts[0].fact_id),
    )
    assert ledger.append(ev_cov, val_ctx)

    # Also test an evidence_id referencing an uncovered/absent fact in Turn 2 (F-08)
    ev_uncov = EvidenceItem(
        evidence_id="ev_uncov",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t2:fact_docker"),
        area="job_fit",
        level=2,
        anchors=[AnswerAnchor(turn=2, quote="Vague ungrounded reply.")],
        produced_by="test",
        turn_index=2,
        grounding=_grounding("fact_docker"),
    )
    assert ledger.append(ev_uncov, val_ctx)

    engine = JudgmentEngine()
    state = engine.initialize_session(
        matched_records=(),
        verification=None,
        extraction=extraction,
        ranking=ranking,
        profiles={},
        ledger=ledger,
        validation_context=val_ctx,
        question_pool=pool,
    )

    # Turn 1: QT-8 for req_sql -> req_sql becomes evidenced; req_docker and req_comm MUST stay not_assessed!
    t1_asked = _make_asked_record(
        turn_index=1,
        asked_text=qt8.text,
        project_id=None,
        mapped_area="job_fit",
        facts=[f.model_copy(update={"grounding": _grounding(f.fact_id)}) for f in qt8.expected_facts],
    ).model_copy(update={"matched_pq_id": qt8.pq_id})
    links_t1 = engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=t1_asked,
            candidate_answer="SQL queries use sqlite3 parameterized statements in db.py.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id=qt8.expected_facts[0].fact_id, status="covered")],
                specificity="specific_correct",
                demonstrated=[qt8.expected_facts[0].fact_id],
                feedback=FeedbackContent(assessment="Covered SQL.", follow_up=None),
            ),
            evidence_ids=["ev_cov_sql"],
            matched_template_id="QT-8",
            matched_question_type="explain",
            matched_targets=["req_sql"],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert state.job_fit_assessments["req_sql"].assessment_status == "evidenced"
    assert state.job_fit_assessments["req_docker"].assessment_status == "not_assessed"
    assert state.job_fit_assessments["req_comm"].assessment_status == "not_assessed"
    assert all(l.semantic_relation == "model_labeled_supports" for l in links_t1)

    # Turn 2: Uncovered Docker question (fact status="absent") -> link stays unverified (F-08)
    links_t2 = engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text="This role requires docker. Where in App did you apply it and what would you improve?",
                project_id=None,
                mapped_area="job_fit",
                facts=[ExpectedFact(fact_id="fact_docker", text="Docker setup.", anchors=[sql_anchor], required=True, grounding=_grounding("fact_docker"))],
            ),
            candidate_answer="Vague ungrounded reply.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="fact_docker", status="absent")],
                specificity="vague",
                demonstrated=[],
                feedback=FeedbackContent(assessment="Uncovered.", follow_up=None),
            ),
            evidence_ids=["ev_uncov"],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert all(l.semantic_relation == "unverified" for l in links_t2)
    assert state.job_fit_assessments["req_docker"].assessment_status == "insufficient_evidence"

    # Turn 3: Neutral non-repository artifact without covered answer must NOT auto-evidence (F-08)
    prov_non_repo = register_evidence_provenance(
        state,
        anchor=None,
        evidence_id=None,
        origin_entity="design_notes.pdf",
        validation_context=val_ctx,
        source_origin_override="non_repo_artifact",
    )
    non_repo_link = build_evidence_claim_link(
        prov_non_repo,
        req_id="req_comm",
        dimension="job_fit",
        epistemic_capability="component_existence",
        semantic_relevance="topically_bound",
        semantic_relation="relevant_neutral",
        validation_method="artifact_attached",
        rationale="Neutral non-repo artifact attached.",
    )
    append_unique_link(state, non_repo_link)
    from ai_interviewer.judgment.job_fit import update_job_fit_from_turn

    update_job_fit_from_turn(
        state,
        TurnEvaluationRecord(
            turn_index=3,
            asked_record=_make_asked_record(
                turn_index=3,
                asked_text="Describe technical coordination.",
                project_id=None,
                mapped_area="job_fit",
                facts=[],
                insufficient_evidence=True,
            ),
            candidate_answer="Provided architecture notes.",
            answer_status="answered",
            evaluation=None,
            fallback_used=False,
        ),
        [non_repo_link],
        matching_req_ids=["req_comm"],
    )
    assert state.job_fit_assessments["req_comm"].assessment_status != "evidenced"


@pytest.mark.parametrize(
    ("repo_projects", "expected_status"),
    [
        (["project_a"], "insufficient_evidence"),
        (["project_a", "project_b"], "evidenced"),
    ],
)
def test_fix04a_job_fit_repo_and_answer_evidence_must_share_project(
    repo_projects: list[str], expected_status: str,
) -> None:
    """D7 must not combine a repo match for one project with an answer for another."""
    from ai_interviewer.judgment.job_fit import update_job_fit_from_turn

    fact = ExpectedFact(
        fact_id="req_fact",
        text="Explain the database query path.",
        required=True,
        grounding=_grounding("req_fact"),
    )
    state = JudgmentSessionState(
        job_fit_assessments={
            "req_sql": JobFitRequirementAssessment(
                req_id="req_sql",
                requirement_text="SQL query design",
                jd_anchor=JobDescriptionAnchor(quote="SQL query design"),
                skills=["sql"],
                evidence_policy="repository_demonstrable",
                linked_project_ids=repo_projects,
                repo_evidence_present=True,
                rationale="Seed repository evidence for regression test.",
            )
        },
        provenance_records={
            "answer_prov": EvidenceProvenanceRecord(
                provenance_id="answer_prov",
                artifact_fingerprint="answer-fingerprint",
                source_origin="candidate_answer",
                origin_entity="turn:1:answer",
                structural_valid=True,
            )
        },
    )
    answer_link = EvidenceClaimLink(
        link_id="answer_link",
        provenance_id="answer_prov",
        project_id="project_b",
        req_id="req_sql",
        dimension="job_fit",
        epistemic_capability="candidate_understanding",
        structural_valid=True,
        validation_method="test",
        rationale="Covered candidate explanation scoped to project B.",
    )
    turn = TurnEvaluationRecord(
        turn_index=1,
        asked_record=_make_asked_record(
            turn_index=1,
            asked_text="Explain the SQL query path in project B.",
            project_id="project_b",
            mapped_area="job_fit",
            facts=[fact],
        ),
        candidate_answer="The query uses a parameterized statement.",
        answer_status="answered",
        evaluation=Evaluation(
            fact_results=[FactResult(fact_id="req_fact", status="covered")],
            specificity="specific_correct",
            demonstrated=["req_fact"],
            feedback=FeedbackContent(assessment="Covered.", follow_up=None),
        ),
    )

    update_job_fit_from_turn(state, turn, [answer_link], matching_req_ids=["req_sql"])

    assessment = state.job_fit_assessments["req_sql"]
    assert assessment.assessment_status == expected_status
    assert assessment.repo_evidence_present is True  # aggregate presence is retained
    assert assessment.answer_explanation_present is (expected_status == "evidenced")
    assert ("project_b" in assessment.linked_project_ids) is (
        expected_status == "evidenced"
    )
    assert assessment.answer_explanation_project_ids == (
        ["project_b"] if expected_status == "evidenced" else []
    )


def test_fix04a_later_unrelated_project_turn_preserves_valid_job_fit_evidence() -> None:
    """A Project B turn cannot erase or borrow Project A's valid paired evidence."""
    from ai_interviewer.judgment.job_fit import update_job_fit_from_turn

    fact = ExpectedFact(
        fact_id="req_fact",
        text="Explain the query path.",
        required=True,
        grounding=_grounding("req_fact"),
    )
    state = JudgmentSessionState(
        job_fit_assessments={
            "req_sql": JobFitRequirementAssessment(
                req_id="req_sql",
                requirement_text="SQL query design",
                jd_anchor=JobDescriptionAnchor(quote="SQL query design"),
                skills=["sql"],
                evidence_policy="repository_demonstrable",
                linked_project_ids=["project_a"],
                repo_evidence_present=True,
                rationale="Project A has validated requirement-linked repository evidence.",
            )
        },
        provenance_records={
            "answer_a_prov": EvidenceProvenanceRecord(
                provenance_id="answer_a_prov",
                artifact_fingerprint="answer-a",
                source_origin="candidate_answer",
                origin_entity="turn:1:answer",
                structural_valid=True,
            ),
            "answer_b_prov": EvidenceProvenanceRecord(
                provenance_id="answer_b_prov",
                artifact_fingerprint="answer-b",
                source_origin="candidate_answer",
                origin_entity="turn:2:answer",
                structural_valid=True,
            ),
        },
    )

    def turn(index: int, project_id: str) -> TurnEvaluationRecord:
        return TurnEvaluationRecord(
            turn_index=index,
            asked_record=_make_asked_record(
                turn_index=index,
                asked_text=f"Explain the SQL query path in {project_id}.",
                project_id=project_id,
                mapped_area="job_fit",
                facts=[fact],
            ),
            candidate_answer=f"The parameterized query is in {project_id}.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="req_fact", status="covered")],
                specificity="specific_correct",
                demonstrated=["req_fact"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
        )

    def answer_link(index: int, project_id: str) -> EvidenceClaimLink:
        return EvidenceClaimLink(
            link_id=f"answer_link_{index}",
            provenance_id=f"answer_{project_id[-1]}_prov",
            project_id=project_id,
            req_id="req_sql",
            dimension="job_fit",
            epistemic_capability="candidate_understanding",
            structural_valid=True,
            validation_method="test",
            rationale=f"Candidate explanation scoped to {project_id}.",
        )

    update_job_fit_from_turn(
        state, turn(1, "project_a"), [answer_link(1, "project_a")], matching_req_ids=["req_sql"]
    )
    assert state.job_fit_assessments["req_sql"].assessment_status == "evidenced"

    update_job_fit_from_turn(
        state, turn(2, "project_b"), [answer_link(2, "project_b")], matching_req_ids=["req_sql"]
    )
    assessment = state.job_fit_assessments["req_sql"]
    assert assessment.assessment_status == "evidenced"
    assert assessment.linked_project_ids == ["project_a"]
    assert assessment.answer_explanation_project_ids == ["project_a"]


def test_f04_derivation_pointer_specificity_and_unresolved_sources(tmp_path: Path) -> None:
    """F-04: Derive pointer uniquely to exact matching bullet; CodeAnchor reads README; ambiguous->None."""
    repo_dir = tmp_path / "r1"
    _init_git_repo(
        repo_dir,
        {
            "README.md": "Title\nImplemented Redis cluster cache.\nOther line\n",
        },
    )
    b1 = "Built SQLite WAL engine."
    b2 = "Implemented Redis cluster cache."
    val_ctx = ValidationContext(
        repo_paths={"r1": repo_dir},
        resume_text=f"- {b1}\n- {b2}",
        answers={
            1: "Implemented Redis cluster cache.",
            2: "Completely unrelated explanation.",
        },
    )
    state = JudgmentSessionState()
    p1 = register_evidence_provenance(
        state,
        anchor=ResumeAnchor(quote=b1),
        evidence_id="ev_r1",
        origin_entity="resume:b1",
        validation_context=val_ctx,
        claim_id="c1",
    )
    p2 = register_evidence_provenance(
        state,
        anchor=ResumeAnchor(quote=b2),
        evidence_id="ev_r2",
        origin_entity="resume:b2",
        validation_context=val_ctx,
        claim_id="c2",
    )
    # CodeAnchor pointing specifically at line 2 of README.md must link strictly to p2 (NOT p1!)
    p_readme = register_evidence_provenance(
        state,
        anchor=CodeAnchor(repo="r1", path="README.md", start_line=2, end_line=2),
        evidence_id="ev_rm",
        origin_entity="r1:README.md",
        validation_context=val_ctx,
        resume_texts=[b1, b2],
    )
    assert p_readme.independence_status == "derived_or_duplicated"
    assert p_readme.derived_from_provenance_id == p2.provenance_id

    # Answer repeating b2 links strictly to p2; unique answer stays self_reported_only with None source
    p_ans_dup = register_evidence_provenance(
        state,
        anchor=AnswerAnchor(turn=1, quote=b2),
        evidence_id="ev_a1",
        origin_entity="turn:1",
        validation_context=val_ctx,
        resume_texts=[b1, b2],
    )
    assert p_ans_dup.independence_status == "derived_or_duplicated"
    assert p_ans_dup.derived_from_provenance_id == p2.provenance_id

    p_ans_unique = register_evidence_provenance(
        state,
        anchor=AnswerAnchor(turn=2, quote="Completely unrelated explanation."),
        evidence_id="ev_a2",
        origin_entity="turn:2",
        validation_context=val_ctx,
        resume_texts=[b1, b2],
    )
    assert p_ans_unique.independence_status == "self_reported_only"
    assert p_ans_unique.derived_from_provenance_id is None


def test_f05_f06_f07_exception_persistence_wording_guards_and_d4_partial_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-05/F-06/F-07: Persist fallback turns on grading error; block wording L2/routing leaks; D4 limits."""
    # F-05: Simulate grade_answer raising inside copilot.record() AND missing _current_asked_record
    params1 = _stage_candidate("candidate_01", tmp_path)
    copilot = AuthentIQCopilot()
    copilot.start(**params1)

    s1 = copilot.suggest()
    assert s1["question"] is not None
    copilot.asked(s1["question"])

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated grading crash")

    monkeypatch.setattr(copilot_mod, "grade_answer", _boom)
    fb = copilot.record("Technical explanation that triggers grading exception.")
    assert "assessment" in fb
    assert len(copilot.turn_evaluation_history) == 1
    assert copilot.turn_evaluation_history[0].fallback_used is True
    assert copilot.turn_evaluation_history[0].evaluation is None

    # Second turn where _current_asked_record became None before record()
    s2 = copilot.suggest()
    assert s2["question"] is not None
    copilot.asked(s2["question"])
    copilot._current_asked_record = None  # noqa: SLF001
    copilot.record("Follow-up answer after asked fallback.")
    assert len(copilot.turn_evaluation_history) == 2
    assert [t.turn_index for t in copilot.turn_evaluation_history] == [1, 2]
    assert copilot.turn_evaluation_history[1].fallback_used is True

    # F-06: "walk me through" on QT-1 / MT-06 hint MUST NOT jump Understanding to L2;
    # disagreement on interviewer_own stays unassigned rather than guessing.
    engine = JudgmentEngine()
    j_state = JudgmentSessionState()
    from ai_interviewer.judgment.models import ProjectAssessmentContext

    j_state.projects["p1"] = ProjectAssessmentContext(
        project_id="p1",
        project_name="App",
        repo_name="r1",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )
    j_state.understanding_assessments["p1"] = ProjectUnderstandingAssessment(
        project_id="p1", demonstrated_level=0, null_reason="not_assessed", rationale="init"
    )
    j_state.design_reasoning_assessments["p1"] = DesignReasoningAssessment(
        project_id="p1", demonstrated_level=0, null_reason="not_assessed", rationale="init"
    )
    f_u1 = ExpectedFact(fact_id="f_u1", text="Explain the role of save.", anchors=[], required=True)
    qt1_like = _make_asked_record(
        turn_index=1,
        asked_text="Walk me through what save does.",  # phrase must not inflate QT-1 to L2
        mapped_area="understanding",
        mapped_level=1,
        facts=[f_u1],
    )
    engine.record_turn_evaluation(
        j_state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=qt1_like,
            candidate_answer="save persists state.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_u1", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_u1"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            matched_template_id="QT-1",
            matched_question_type="explain",
        ),
        ledger=EvidenceLedger(),
        validation_context=ValidationContext(answers={1: "save persists state.", 2: "Ambiguous."}),
    )
    assert j_state.understanding_assessments["p1"].demonstrated_level == 1

    # Ambiguous MT-06 disagreement on interviewer_own question -> unassigned
    ambig_asked = _make_asked_record(
        turn_index=2,
        asked_text="Tell me about caching decisions.",
        mapped_area="design_reasoning",
        mapped_level=3,
        mt06_level=3,
        facts=[],
    ).model_copy(
        update={
            "source": "interviewer_own",
            "disagreement_detected": True,
            "disagreement_reason": "mt06_area_differs",
        }
    )
    engine.record_turn_evaluation(
        j_state,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=ambig_asked,
            candidate_answer="Ambiguous.",
            answer_status="answered",
            evaluation=None,
        ),
        ledger=EvidenceLedger(),
        validation_context=ValidationContext(answers={1: "save persists state.", 2: "Ambiguous."}),
    )
    assert 2 in j_state.unassigned_turn_evaluations

    # F-07: D4 6-case matrix
    matched_proj = MatchedProjectRecord(
        project=Project(
            project_id="p_d4", name="App", source_span=(0, 5), repo_name="r1", match_status="matched", build_status="success"
        ),
        extracted=ExtractedProjectRecord(
            project_id="p_d4",
            raw_title="App",
            unique_name="App",
            source_span=(0, 5),
            start_line=1,
            end_line=1,
            section_type="projects",
            extraction_source="deterministic_fallback",
        ),
    )

    def _d4_case(*, limits: list[str], parsed_files: int, matched_reqs: int, total_reqs: int, no_git: bool = False) -> str:
        prof = ProjectProfile(
            repo_name="r1",
            repository=Repository(
                repo_name="r1",
                file_count=max(parsed_files, 1),
                parsed_file_count=parsed_files,
                languages={"python": parsed_files} if parsed_files else {},
                limits=limits,  # type: ignore[arg-type]
                git=GitFacts(available=not no_git, commit_count=0 if no_git else 2),
                build=BuildFacts(status="success"),
            ),
        )
        rel = ProjectRelevanceRecord(
            project_id="p_d4",
            project_name="App",
            repo_name="r1",
            match_status="matched",
            relevance_score=0.5,
            relevance_rank=1,
            matched_requirement_count=matched_reqs,
            total_requirement_count=total_reqs,
            verified_fact_count=2,
            has_code_facts=True,
            has_build_facts=False,
            status_note="case",
            requirement_matches=(),
        )
        return derive_project_relevance_context(matched_proj, prof, rel).relevance_state

    assert _d4_case(limits=[], parsed_files=3, matched_reqs=0, total_reqs=0) == "inconclusive_verification"
    assert _d4_case(limits=["limited_analysis"], parsed_files=0, matched_reqs=0, total_reqs=2) == "inconclusive_verification"
    assert _d4_case(limits=["limited_analysis"], parsed_files=2, matched_reqs=0, total_reqs=2) == "inconclusive_verification"
    assert _d4_case(limits=["unsupported_language"], parsed_files=1, matched_reqs=0, total_reqs=2) == "inconclusive_verification"
    assert _d4_case(limits=[], parsed_files=3, matched_reqs=0, total_reqs=2) == "matched_but_irrelevant"
    assert _d4_case(limits=["no_git"], parsed_files=3, matched_reqs=1, total_reqs=2, no_git=True) == "matched_and_relevant"


# ---------------------------------------------------------------------------
# 7. T-5.1 Candidate-Level Understanding/Design, Snapshot & Real E2E Parity
# ---------------------------------------------------------------------------


def test_t51_candidate_level_understanding_design_and_area_assessments() -> None:
    """Compute candidate-level understanding & design_reasoning cleanly without ownership leakage."""
    from ai_interviewer.judgment.models import ProjectAssessmentContext

    engine = JudgmentEngine()

    def _base_state() -> JudgmentSessionState:
        st = JudgmentSessionState()
        for pid in ("p1", "p2"):
            st.projects[pid] = ProjectAssessmentContext(
                project_id=pid,
                project_name=f"Project {pid}",
                repo_name=f"repo_{pid}",
                match_status="matched",
                relevance_state="matched_and_relevant",
                build_status="success",
                evidence_quality_note="clean",
            )
            st.understanding_assessments[pid] = ProjectUnderstandingAssessment(
                project_id=pid,
                demonstrated_level=0,
                null_reason="not_assessed",
                supporting_link_ids=[],
                rationale="init",
            )
            st.design_reasoning_assessments[pid] = DesignReasoningAssessment(
                project_id=pid,
                demonstrated_level=0,
                null_reason="not_assessed",
                supporting_link_ids=[],
                rationale="init",
            )
        return st

    # 1. Zero turns -> not_assessed across candidate skills and unresolved ownership
    st0 = _base_state()
    res0 = engine.finalize_judgment(st0)
    assert res0.candidate_understanding is not None
    assert res0.candidate_understanding.internal_level == 0
    assert res0.candidate_understanding.external_level is None
    assert res0.candidate_understanding.null_reason == "not_assessed"
    assert res0.candidate_design_reasoning is not None
    assert res0.candidate_design_reasoning.internal_level == 0
    assert res0.candidate_design_reasoning.external_level is None
    assert res0.candidate_design_reasoning.null_reason == "not_assessed"
    area_map0 = {a.area: a for a in res0.candidate_area_assessments}
    assert area_map0["ownership"].internal_level == 0
    assert area_map0["ownership"].uncertainty == "unresolved_open_policy"
    assert area_map0["understanding"].internal_level == 0
    assert area_map0["understanding"].uncertainty == "not_assessed"

    # 2. Insufficient evidence -> B-07 insufficient_evidence preserved
    st_insuff = _base_state()
    st_insuff.understanding_assessments["p1"] = st_insuff.understanding_assessments["p1"].model_copy(
        update={"null_reason": "insufficient_evidence"}
    )
    res_insuff = engine.finalize_judgment(st_insuff)
    assert res_insuff.candidate_understanding is not None
    assert res_insuff.candidate_understanding.external_level is None
    assert res_insuff.candidate_understanding.null_reason == "insufficient_evidence"

    # 3. Not demonstrated -> B-07 not_demonstrated takes precedence over not_assessed/insufficient
    st_not_demo = _base_state()
    st_not_demo.understanding_assessments["p1"] = st_not_demo.understanding_assessments["p1"].model_copy(
        update={"null_reason": "insufficient_evidence"}
    )
    st_not_demo.understanding_assessments["p2"] = st_not_demo.understanding_assessments["p2"].model_copy(
        update={"null_reason": "not_demonstrated"}
    )
    res_not_demo = engine.finalize_judgment(st_not_demo)
    assert res_not_demo.candidate_understanding is not None
    assert res_not_demo.candidate_understanding.null_reason == "not_demonstrated"
    assert res_not_demo.verdict.verdict == "Inconclusive"

    # 4. Multi-project QT-2 understanding L2 on p1 + QT-4 design L4 on p2; ownership remains isolated
    st_multi = _base_state()
    ledger = EvidenceLedger()
    val_ctx = ValidationContext(
        answers={
            1: "p1 request flow routes through validator then writes store.",
            2: "If traffic doubles on p2 we partition shards across worker queues.",
        }
    )
    ans1 = EvidenceItem(
        evidence_id="ev_ans1",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_u2"),
        area="understanding",
        level=2,
        anchors=[AnswerAnchor(turn=1, quote="p1 request flow routes through validator then writes store.")],
        produced_by="grader",
        turn_index=1,
        grounding=_grounding("f_u2"),
    )
    ans2 = EvidenceItem(
        evidence_id="ev_ans2",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t2:f_dr4"),
        area="design_reasoning",
        level=4,
        anchors=[AnswerAnchor(turn=2, quote="If traffic doubles on p2 we partition shards across worker queues.")],
        produced_by="grader",
        turn_index=2,
        grounding=_grounding("f_dr4"),
    )
    assert ledger.append(ans1, val_ctx)
    assert ledger.append(ans2, val_ctx)
    f_u2 = ExpectedFact(fact_id="f_u2", text="Explain entry/start behavior and downstream handling.", anchors=[], required=True, grounding=_grounding("f_u2"))
    f_dr4 = ExpectedFact(fact_id="f_dr4", text="How module is impacted when traffic doubles.", anchors=[], required=True, grounding=_grounding("f_dr4"))
    engine.record_turn_evaluation(
        st_multi,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=_make_asked_record(
                turn_index=1,
                asked_text="Trace request flow in p1.",
                project_id="p1",
                mapped_area="understanding",
                mapped_level=2,
                facts=[f_u2],
            ),
            candidate_answer="p1 request flow routes through validator then writes store.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_u2", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_u2"],
                feedback=FeedbackContent(assessment="Clear trace.", follow_up=None),
            ),
            evidence_ids=[ans1.evidence_id],
            matched_template_id="QT-2",
            matched_question_type="trace",
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    engine.record_turn_evaluation(
        st_multi,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text="If traffic doubles on p2, what changes?",
                project_id="p2",
                mapped_area="design_reasoning",
                mapped_level=4,
                facts=[f_dr4],
            ),
            candidate_answer="If traffic doubles on p2 we partition shards across worker queues.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_dr4", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_dr4"],
                feedback=FeedbackContent(assessment="Sound adaptation.", follow_up=None),
            ),
            evidence_ids=[ans2.evidence_id],
            matched_template_id="QT-4",
            matched_question_type="adapt",
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    res_multi = engine.finalize_judgment(st_multi)
    assert isinstance(res_multi.candidate_understanding, CandidateSkillAssessment)
    assert res_multi.candidate_understanding.internal_level == 2
    assert res_multi.candidate_understanding.external_level == 2
    assert res_multi.candidate_understanding.null_reason is None
    assert ans1.evidence_id in res_multi.candidate_understanding.evidence_ids
    assert isinstance(res_multi.candidate_design_reasoning, CandidateSkillAssessment)
    assert res_multi.candidate_design_reasoning.internal_level == 4
    assert res_multi.candidate_design_reasoning.external_level == 4
    assert ans2.evidence_id in res_multi.candidate_design_reasoning.evidence_ids
    area_map = {a.area: a for a in res_multi.candidate_area_assessments}
    assert area_map["understanding"].internal_level == 2
    assert area_map["design_reasoning"].internal_level == 4
    assert area_map["ownership"].internal_level == 0
    assert area_map["ownership"].uncertainty == "unresolved_open_policy"
    assert res_multi.ownership_aggregation.external_ownership_level is None
    assert res_multi.contribution_assessments == []


def test_t51_snapshot_note_entries_and_mt09_diagnostic_provenance(tmp_path: Path) -> None:
    """Snapshot enriches structured note_entries; MT-09 anchors stay diagnostic only."""
    repo_dir = tmp_path / "repo_mt09"
    _init_git_repo(repo_dir, {"src/store.py": "def save_item():\n    return 1\n"})
    engine = JudgmentEngine()
    state = JudgmentSessionState()
    from ai_interviewer.judgment.models import ProjectAssessmentContext

    state.projects["p1"] = ProjectAssessmentContext(
        project_id="p1",
        project_name="Store",
        repo_name="r1",
        match_status="matched",
        relevance_state="matched_and_relevant",
        build_status="success",
        evidence_quality_note="clean",
    )
    state.understanding_assessments["p1"] = ProjectUnderstandingAssessment(
        project_id="p1", demonstrated_level=0, null_reason="not_assessed", rationale="init"
    )
    state.design_reasoning_assessments["p1"] = DesignReasoningAssessment(
        project_id="p1", demonstrated_level=0, null_reason="not_assessed", rationale="init"
    )
    ledger = EvidenceLedger()
    val_ctx = ValidationContext(
        repo_paths={"r1": repo_dir},
        answers={1: "save_item persists records synchronously."},
    )
    ans_ev = EvidenceItem(
        evidence_id="ev_mt09_ans1",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f1"),
        area="understanding",
        level=1,
        anchors=[AnswerAnchor(turn=1, quote="save_item persists records synchronously.")],
        produced_by="grader",
        turn_index=1,
        grounding=_grounding("f1"),
    )
    assert ledger.append(ans_ev, val_ctx)
    f1 = ExpectedFact(fact_id="f1", text="Explain purpose of save_item.", anchors=[], required=True, grounding=_grounding("f1"))
    engine.record_turn_evaluation(
        state,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=_make_asked_record(
                turn_index=1,
                asked_text="What does save_item do?",
                project_id="p1",
                mapped_area="understanding",
                mapped_level=1,
                facts=[f1],
            ),
            candidate_answer="save_item persists records synchronously.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f1", status="covered")],
                specificity="specific_correct",
                demonstrated=["f1"],
                feedback=FeedbackContent(assessment="Correct.", follow_up=None),
            ),
            assertion_verifications=[
                AssertionVerificationRecord(
                    assertion=AssertionItem(text="sync save_item", kind="storage"),
                    status="contradicted",
                    anchors=[CodeAnchor(repo="r1", path="src/store.py", start_line=1, end_line=2)],
                )
            ],
            evidence_ids=[ans_ev.evidence_id],
            matched_template_id="QT-1",
            matched_question_type="explain",
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    # MT-09 anchor was registered structurally without creating confirmed contradiction
    mt09_links = [l for l in state.evidence_links if l.validation_method == "mt09_assertion_structural"]
    assert len(mt09_links) == 1
    assert mt09_links[0].semantic_relation == "unverified"
    assert mt09_links[0].contradiction_status == "none"

    snap = engine.snapshot(state)
    assert snap.contradicted_entries == []
    assert any(
        isinstance(entry, SnapshotNoteEntry)
        and entry.bucket == "verified"
        and entry.dimension == "project_understanding"
        and ans_ev.evidence_id in entry.evidence_ids
        for entry in snap.note_entries
    )
    res = engine.finalize_judgment(state)
    assert res.verdict.verdict == "Inconclusive"
    assert res.not_author_gate_enabled is False


def test_t51_e2e_copilot_zero_turn_multi_project_and_ai_only_determinism(tmp_path: Path) -> None:
    """Verify full AuthentIQCopilot lifecycle (0-turn, ai_only candidate_06, determinism)."""
    # 1. 0-turn candidate_01 -> Inconclusive + not_assessed across all skills & job_fit
    params1 = _stage_candidate("candidate_01", tmp_path / "c01_zero")
    c0 = AuthentIQCopilot()
    c0.start(**params1)
    r0 = c0.finalize_judgment()
    assert r0 is not None
    assert r0.verdict.verdict == "Inconclusive"
    assert r0.not_author_gate_enabled is False
    assert r0.ownership_aggregation.external_ownership_level is None
    assert r0.candidate_understanding is not None
    assert r0.candidate_understanding.external_level is None
    assert r0.candidate_understanding.null_reason == "not_assessed"
    assert r0.candidate_design_reasoning is not None
    assert r0.candidate_design_reasoning.external_level is None
    assert r0.candidate_design_reasoning.null_reason == "not_assessed"
    assert all(jf.assessment_status == "not_assessed" for jf in r0.job_fit_assessments)
    assert all(not is_measured_record(h) for h in r0.heuristics)

    # 2. Multi-turn ai_only on candidate_06 (failed build repo) executed twice -> deterministic identical output
    import sys

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT_DIR))
    from harness import candidate as cand_mod

    def _run_ai_only_c06(run_tag: str) -> str:
        cand_obj = cand_mod.load_candidate(str(CANDIDATES_DIR / "candidate_06"))
        run_dir = tmp_path / run_tag
        run_dir.mkdir(parents=True, exist_ok=True)
        data_dir, _ref = cand_mod.prepare_run_folder(cand_obj, str(run_dir))
        params6 = cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode="ai_only")
        cp = AuthentIQCopilot()
        cp.start(**params6)
        turns_ran = 0
        for _ in range(4):
            sug = cp.suggest()
            if sug["question"] is None:
                break
            assert "QT-10" not in str(sug.get("reason", ""))
            cp.asked(sug["question"])
            cp.record(
                f"In {sug.get('project') or 'this project'}, the component handles state updates deterministically via explicit validation."
            )
            turns_ran += 1
        assert turns_ran >= 1
        snap = cp.judgment_snapshot()
        assert snap is not None
        assert snap.contradicted_entries == []
        res = cp.finalize_judgment()
        assert res is not None
        assert res.verdict.verdict == "Inconclusive"
        assert res.not_author_gate_enabled is False
        assert res.ownership_aggregation.external_ownership_level is None
        return res.model_dump_json()

    json_a = _run_ai_only_c06("c06_run_a")
    json_b = _run_ai_only_c06("c06_run_b")
    assert json_a == json_b


# ---------------------------------------------------------------------------
# 8. Stage 3A-1: Runtime Git Metadata Provenance Wiring & Safety Boundaries
# ---------------------------------------------------------------------------


def test_stage3a1_git_provenance_registration_validation_and_boundaries(tmp_path: Path) -> None:
    """Verify valid/missing/malformed Git metadata, non-PII, independence, and attribution gates."""
    repo_dir = tmp_path / "repo_r1"
    sha1 = _init_git_repo(repo_dir, {"src/store.py": "def save(x):\n    return x\n"})
    (repo_dir / "src" / "cli.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "second commit"], cwd=repo_dir, check=True, capture_output=True)
    sha2 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()

    val_ctx = ValidationContext(
        repo_paths={"r1": repo_dir},
        resume_text="Built storage engine and CLI runner.",
    )

    # 1. Valid Git metadata captured accurately without PII
    state_ok = JudgmentSessionState()
    good_facts = GitFacts(
        available=True,
        commit_count=2,
        distinct_author_count=1,
        bulk_commit_ratio=0.5,
        path_commits={"src/store.py": [sha1], "src/cli.py": [sha2]},
        author_match=1.0,
        anomalies=[],
    )
    recs = register_repo_git_metadata_provenance(
        state_ok,
        repo_name="r1",
        git_facts=good_facts,
        validation_context=val_ctx,
        claim_id="claim_1",
    )
    expected_shas = sorted([sha1, sha2])
    expected_fps = [canonical_artifact_fingerprint(CommitAnchor(repo="r1", commit=s)) for s in expected_shas]
    assert len(recs) == 2
    assert [r.artifact_fingerprint for r in recs] == expected_fps
    for sha_val, rec in zip(expected_shas, recs, strict=True):
        assert rec.source_origin == "repo_git_metadata"
        assert rec.independence_status == "identity_metadata_only"
        assert rec.epistemic_capabilities == []
        assert rec.structural_valid is True
        assert rec.reused_across_claim_ids == ["claim_1"]
        assert f"git_meta:r1:{sha_val}:" in rec.origin_entity
        assert "Test User" not in rec.origin_entity
        assert "test@example.com" not in rec.origin_entity
        assert "commits=2:authors=1:bulk=0.500:author_match=1.000" in rec.origin_entity

    # max_commits cap is honored deterministically
    state_capped = JudgmentSessionState()
    capped = register_repo_git_metadata_provenance(
        state_capped,
        repo_name="r1",
        git_facts=good_facts,
        validation_context=val_ctx,
        max_commits=1,
    )
    assert len(capped) == 1
    assert f"git_meta:r1:{expected_shas[0]}:" in capped[0].origin_entity

    # 2. Missing Git metadata handled conservatively (zero provenance records created)
    for missing_facts in (
        None,
        GitFacts(available=False),
        GitFacts(available=True, commit_count=0, path_commits={sha1: [sha1]}),
        GitFacts(available=True, commit_count=2, path_commits={}),
    ):
        st_missing = JudgmentSessionState()
        out_missing = register_repo_git_metadata_provenance(
            st_missing,
            repo_name="r1",
            git_facts=missing_facts,
            validation_context=val_ctx,
        )
        assert out_missing == ()
        assert st_missing.provenance_records == {}

    # 3. Malformed Git metadata cannot create structural_valid=True provenance records
    bad_shas = [
        GitFacts(available=True, commit_count=1, path_commits={"a.py": ["not-a-sha"]}),
        GitFacts(available=True, commit_count=1, path_commits={"b.py": ["abc123"]}),
        GitFacts(available=True, commit_count=1, path_commits={"c.py": ["0" * 40]}),
    ]
    for bf in bad_shas:
        st_bad = JudgmentSessionState()
        assert (
            register_repo_git_metadata_provenance(
                st_bad,
                repo_name="r1",
                git_facts=bf,
                validation_context=val_ctx,
            )
            == ()
        )
        assert all(not r.structural_valid for r in st_bad.provenance_records.values())

    malformed_objects: list[object] = [
        GitFacts.model_construct(
            available=True,
            commit_count=1,
            distinct_author_count=1,
            bulk_commit_ratio=0.0,
            path_commits={"src/store.py": [sha1]},
            author_match=float("nan"),
            anomalies=[],
        ),
        GitFacts.model_construct(
            available=True,
            commit_count=1,
            distinct_author_count=1,
            bulk_commit_ratio=0.0,
            path_commits={"src/store.py": [sha1]},
            author_match=1.5,
            anomalies=[],
        ),
        GitFacts.model_construct(
            available=True,
            commit_count=1,
            distinct_author_count=1,
            bulk_commit_ratio=0.0,
            path_commits={"src/store.py": [sha1]},
            author_match=True,
            anomalies=[],
        ),
        GitFacts.model_construct(
            available=True,
            commit_count=1,
            distinct_author_count=1,
            bulk_commit_ratio=-0.1,
            path_commits={"src/store.py": [sha1]},
            author_match=1.0,
            anomalies=[],
        ),
    ]
    for mf in malformed_objects:
        st_mf = JudgmentSessionState()
        assert (
            register_repo_git_metadata_provenance(
                st_mf,
                repo_name="r1",
                git_facts=mf,
                validation_context=val_ctx,
            )
            == ()
        )
        assert st_mf.provenance_records == {}

    # Blank repo_name or missing ValidationContext also produce zero valid records
    st_no_ctx = JudgmentSessionState()
    assert (
        register_repo_git_metadata_provenance(
            st_no_ctx,
            repo_name="  ",
            git_facts=good_facts,
            validation_context=val_ctx,
        )
        == ()
    )
    assert (
        register_repo_git_metadata_provenance(
            st_no_ctx,
            repo_name="r1",
            git_facts=good_facts,
            validation_context=None,
        )
        == ()
    )
    assert st_no_ctx.provenance_records == {}

    # 4-8. Multi-claim initialize_claims_and_contexts wiring + determinism + attribution boundaries
    ledger = EvidenceLedger()
    commit_ev = EvidenceItem(
        evidence_id="ev_commit_claim1",
        source_type="commit",
        polarity="supports",
        strength="weak",
        strength_rule_id="D08-CLAIM-COMMIT-WEAK",
        target=("project", "p1"),
        area="ownership",
        level=1,
        anchors=[CommitAnchor(repo="r1", commit=sha1)],
        produced_by="T-3.2/claims.verifier",
    )
    assert ledger.append(commit_ev, val_ctx)

    proj = Project(
        project_id="p1",
        name="StoreApp",
        source_span=(0, 10),
        repo_name="r1",
        match_status="matched",
        build_status="success",
    )
    matched_rec = MatchedProjectRecord(
        project=proj,
        extracted=ExtractedProjectRecord(
            project_id="p1",
            raw_title="StoreApp",
            unique_name="StoreApp",
            source_span=(0, 10),
            start_line=1,
            end_line=3,
            section_type="projects",
            bullets=(
                ResumeBulletSpan(
                    text="Built storage engine and CLI runner.",
                    quote="Built storage engine and CLI runner.",
                    start_char=0,
                    end_char=36,
                    start_line=2,
                    end_line=2,
                    anchor_valid=True,
                ),
            ),
            extraction_source="deterministic_fallback",
        ),
    )
    claim1 = ResumeClaim(
        claim_id="c_store",
        project_id="p1",
        quote="Built storage engine",
        claim_type="feature",
        state="verified",
        evidence_ids=["ev_commit_claim1"],
        reason_code="mt03_supports",
    )
    claim2 = ResumeClaim(
        claim_id="c_cli",
        project_id="p1",
        quote="Built CLI runner",
        claim_type="role",
        state="unclear",
        evidence_ids=[],
        reason_code="mt03_not_found",
    )
    verification = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=proj,
                repo_name="r1",
                match_status="matched",
                claims=(claim1, claim2),
                claim_records=(
                    VerifiedClaimRecord(
                        claim=claim1,
                        parent_bullet_text="Built storage engine and CLI runner.",
                        parent_bullet_quote="Built storage engine and CLI runner.",
                        atomized_via="fallback",
                        mt03_label="supports",
                        selected_excerpt_id=None,
                        evidence_items=(commit_ev,),
                        anchor_valid=True,
                    ),
                    VerifiedClaimRecord(
                        claim=claim2,
                        parent_bullet_text="Built storage engine and CLI runner.",
                        parent_bullet_quote="Built storage engine and CLI runner.",
                        atomized_via="fallback",
                        mt03_label="not_found",
                        selected_excerpt_id=None,
                        evidence_items=(),
                        anchor_valid=False,
                    ),
                ),
                evidence_items=(commit_ev,),
                mt02_calls_made=0,
                mt02_fallback_count=1,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={"p1": (claim1, claim2)},
        ledger=ledger,
        total_mt02_calls=0,
        total_mt03_calls=0,
    )
    profile = ProjectProfile(
        repo_name="r1",
        repository=Repository(
            repo_name="r1",
            file_count=2,
            parsed_file_count=2,
            languages={"python": 2},
            limits=[],
            git=good_facts,  # author_match=1.0, distinct_author_count=1
            build=BuildFacts(status="success"),
        ),
    )

    rel_rec = ProjectRelevanceRecord(
        project_id="p1",
        project_name="StoreApp",
        repo_name="r1",
        match_status="matched",
        relevance_score=1.0,
        relevance_rank=1,
        matched_requirement_count=0,
        total_requirement_count=0,
        verified_fact_count=1,
        has_code_facts=False,
        has_build_facts=True,
        status_note="ok",
        requirement_matches=(),
    )

    engine = JudgmentEngine()

    def _build_session() -> JudgmentSessionState:
        return engine.initialize_session(
            matched_records=[matched_rec],
            verification=verification,
            extraction=JDExtractionResult(
                requirements=(),
                extraction_source="empty",
                mt04_calls_made=0,
                mt04_fallback_used=False,
                mt04_error_reason=None,
                has_requirements_heading=False,
                jd_status="ok",
                jd_truncated=False,
                skipped_unassessable_quotes=(),
                skipped_ungrounded_quotes=(),
                injection_detected=False,
                injection_signals=(),
            ),
            ranking=RelevanceRankingResult(
                ordered_projects=(matched_rec,),
                relevance_records=(rel_rec,),
                records_by_project={"p1": rel_rec},
                requirements=(),
            ),
            profiles={"r1": profile},
            ledger=ledger,
            validation_context=val_ctx,
            question_pool=None,
        )

    st_a = _build_session()
    st_b = _build_session()
    assert st_a.provenance_records == st_b.provenance_records
    assert st_a.evidence_links == st_b.evidence_links
    assert st_a.attribution_assessments == st_b.attribution_assessments

    git_meta_recs = [r for r in st_a.provenance_records.values() if r.source_origin == "repo_git_metadata"]
    git_commit_recs = [r for r in st_a.provenance_records.values() if r.source_origin == "repo_git_commit"]
    assert len(git_meta_recs) == 2
    assert len(git_commit_recs) == 1
    for rec in git_meta_recs:
        assert rec.independence_status == "identity_metadata_only"
        assert rec.epistemic_capabilities == []
        assert len(rec.reused_across_claim_ids) == 2

    git_meta_links = [
        lnk
        for lnk in st_a.evidence_links
        if lnk.validation_method == "t5_1_stage3a1_git_metadata_structural"
    ]
    assert len(git_meta_links) == 4  # 2 commits x 2 claims
    assert all(lnk.independence_status == "identity_metadata_only" for lnk in git_meta_links)
    assert all(lnk.attribution_sufficiency == "insufficient_or_open" for lnk in git_meta_links)

    assert len(st_a.attribution_assessments) >= 1
    git_meta_link_ids = {lnk.link_id for lnk in git_meta_links}
    for attr in st_a.attribution_assessments.values():
        assert attr.state == "inconclusive"
        assert attr.corroboration_candidate_link_ids == []
        assert any(lid in git_meta_link_ids for lid in attr.derived_or_self_only_link_ids)

    res_a = engine.finalize_judgment(st_a)
    res_b = engine.finalize_judgment(st_b)
    assert res_a.model_dump_json() == res_b.model_dump_json()
    assert res_a.verdict.verdict == "Inconclusive"
    assert res_a.not_author_gate_enabled is False
    assert res_a.ownership_aggregation.external_ownership_level is None


def test_stage3a1_e2e_copilot_start_wires_git_metadata_deterministically(tmp_path: Path) -> None:
    """End-to-end runtime initialization via AuthentIQCopilot.start() wires repo_git_metadata safely."""
    params_base = _stage_candidate("candidate_01", tmp_path / "base")
    repo_dir = tmp_path / "custom_repo"
    sha = _init_git_repo(
        repo_dir,
        {
            "README.md": "# StoreApp\nCLI persistence engine.\n",
            "store.py": "def persist(record: dict) -> bool:\n    return bool(record)\n",
        },
    )
    resume_txt = tmp_path / "resume_test_user.txt"
    resume_txt.write_text(
        "Test User\ntest@example.com\n\n## Projects\n### StoreApp\n- Implemented store.py persistence module.\n",
        encoding="utf-8",
    )

    def _run_start() -> AuthentIQCopilot:
        cp = AuthentIQCopilot()
        base_repo = dict(params_base["repos"][0])  # type: ignore[index]
        base_repo["path"] = str(repo_dir)
        base_repo["url"] = str(repo_dir)
        repo_name = str(base_repo.get("name") or base_repo.get("repo") or "repo")
        builds = [dict(b, repo=repo_name) for b in params_base["build_results"]]  # type: ignore[arg-type]
        cp.start(
            resume={"pdf_path": params_base["resume"]["pdf_path"], "text_path": str(resume_txt)},  # type: ignore[index]
            repos=[base_repo],
            job_description=params_base["job_description"],  # type: ignore[arg-type]
            build_results=builds,
            mode="copilot",
        )
        return cp

    cp1 = _run_start()
    cp2 = _run_start()
    assert cp1.judgment_state is not None and cp2.judgment_state is not None
    assert cp1.judgment_state.provenance_records == cp2.judgment_state.provenance_records
    assert cp1.judgment_state.evidence_links == cp2.judgment_state.evidence_links

    git_meta = [
        rec
        for rec in cp1.judgment_state.provenance_records.values()
        if rec.source_origin == "repo_git_metadata"
    ]
    assert len(git_meta) == 1
    rec = git_meta[0]
    assert f":{sha}:" in rec.origin_entity
    assert rec.structural_valid is True
    assert rec.independence_status == "identity_metadata_only"
    assert rec.epistemic_capabilities == []
    assert "Test User" not in rec.origin_entity
    assert "test@example.com" not in rec.origin_entity
    assert "author_match=1.000" in rec.origin_entity

    for attr in cp1.judgment_state.attribution_assessments.values():
        assert attr.state == "inconclusive"
        assert attr.corroboration_candidate_link_ids == []

    res = cp1.finalize_judgment()
    assert res is not None
    assert res.verdict.verdict == "Inconclusive"
    assert res.not_author_gate_enabled is False
    assert res.ownership_aggregation.external_ownership_level is None

    rep = cp1.report()
    assert rep["verdict"] == "Inconclusive"
    assert rep["skills"]["ownership"]["level"] is None


# ---------------------------------------------------------------------------
# 9. Stage 3A-2A: Conservative Category, Participation, Scope Identity & Snapshot Unclear Fix
# ---------------------------------------------------------------------------


def test_stage3a2a_b09_category_and_participation_mode_classification() -> None:
    """Verify B-09 category, conservative participation mode, and boundary invariants."""
    assert B09_ILLUSTRATIVE_CATEGORIES == (
        "implementation",
        "integration",
        "debugging",
        "design",
        "testing",
        "technical_coordination",
        "substantive_technical_review",
    )

    # 1. Clear examples per B-09 illustrative categories
    assert classify_contribution_category("Implemented append-only WAL storage engine in Python") == "implementation"
    assert classify_contribution_category("Integrated Stripe webhook SDK with external OAuth provider") == "integration"
    assert classify_contribution_category("Debugged and fixed deadlock race condition in worker queue") == "debugging"
    assert classify_contribution_category("Designed sharded event schema and consensus architecture") == "design"
    assert classify_contribution_category("Wrote 61 unittest tests and integration tests for parser") == "testing"
    assert classify_contribution_category("Coordinated cross-team API migration rollout across three services") == "technical_coordination"
    assert classify_contribution_category("Conducted substantive code reviews and architecture reviews on PRs") == "substantive_technical_review"

    # 2. Ambiguous, multi-category, or non-contribution claims keep None
    for ambiguous_text in (
        "Worked on backend services for internal dashboards",
        "Responsible for team deliverables and execution",
        "Led backend engineering effort",
        "Python, SQLite, Docker, and Git",
        "Reduced p99 query latency by 40 percent",
        "Designed and implemented storage engine, integrated webhooks, and wrote unit tests",
        "Built payment service and integrated Stripe webhook",
        "   ",
    ):
        assert classify_contribution_category(ambiguous_text) is None

    # 3. Bare resume verbs MUST NOT auto-prove individual participation; misleading substrings stay conservative
    for verb_only in (
        "Built append-only storage engine",
        "Implemented REST API endpoints",
        "Designed consensus state machine",
        "Created migration runner",
        "Led payment backend service",
        "Validated team_id routing in steam telemetry pipeline with pair_lookup",
    ):
        mode, span = classify_participation_mode(verb_only)
        assert mode == "unclear"
        assert span is None

    # 4. Explicit collaborative wording sets "shared" cleanly
    for collab_text in (
        "Implemented parser with teammates",
        "Collaborated on the distributed lock manager",
        "Co-authored the transaction storage layer",
        "Pair programmed the request validator",
        "Built reporting CLI alongside teammates",
    ):
        mode, span = classify_participation_mode(collab_text)
        assert mode == "shared"
        assert span is None

    # Explicit individual wording only when unambiguous
    mode_solo, span_solo = classify_participation_mode("Sole author; individually built the JSON serializer")
    assert mode_solo == "individual"
    assert span_solo is None

    # 5. Mixed individual/shared clauses preserve "unclear" mode while keeping explicit attribution span
    mixed_text = "I personally implemented the WAL writer while collaborating with teammates on the REST API."
    mixed_mode, mixed_span = classify_participation_mode(mixed_text)
    assert mixed_mode == "unclear"
    assert mixed_span == "I personally implemented the WAL writer"


def test_stage3a2a_deterministic_scope_identity_project_isolation_and_snapshot_unclear() -> None:
    """Verify non-colliding scope IDs (>80 char shared prefix), project isolation, and snapshot unclear fix."""
    prefix = (
        "Implemented high-throughput deterministic query planner and validation engine for multi-tenant storage "
    )
    assert len(prefix) > 80
    quote_a = prefix + "using append-only shards in worker alpha."
    quote_b = prefix + "using append-only shards with teammates in worker beta."
    assert quote_a[:80] == quote_b[:80]

    proj1 = Project(
        project_id="p1",
        name="QueryEngine",
        source_span=(0, 10),
        repo_name="repo_1",
        match_status="matched",
        build_status="success",
    )
    proj2 = Project(
        project_id="p2",
        name="QueryEngineCopy",
        source_span=(0, 10),
        repo_name="repo_2",
        match_status="matched",
        build_status="success",
    )

    def _make_matched(proj: Project, b_a: str, b_b: str | None = None) -> MatchedProjectRecord:
        bullets = [
            ResumeBulletSpan(
                text=b_a,
                quote=b_a,
                start_char=0,
                end_char=len(b_a),
                start_line=1,
                end_line=1,
                anchor_valid=True,
            )
        ]
        if b_b is not None:
            bullets.append(
                ResumeBulletSpan(
                    text=b_b,
                    quote=b_b,
                    start_char=len(b_a) + 1,
                    end_char=len(b_a) + 1 + len(b_b),
                    start_line=2,
                    end_line=2,
                    anchor_valid=True,
                )
            )
        return MatchedProjectRecord(
            project=proj,
            extracted=ExtractedProjectRecord(
                project_id=proj.project_id,
                raw_title=proj.name,
                unique_name=proj.name,
                source_span=(0, 10),
                start_line=1,
                end_line=3,
                section_type="projects",
                bullets=tuple(bullets),
                extraction_source="deterministic_fallback",
            ),
        )

    matched_p1 = _make_matched(proj1, quote_a, quote_b)
    matched_p2 = _make_matched(proj2, quote_a)

    # claim_a: clear implementation, verified; claim_b: shared with teammates, unclear; claim_p2: separate project
    claim_a = ResumeClaim(
        claim_id="clm_alpha",
        project_id="p1",
        quote=quote_a,
        claim_type="feature",
        state="verified",
        evidence_ids=[],
        reason_code="mt03_supports",
    )
    claim_b = ResumeClaim(
        claim_id="clm_beta",
        project_id="p1",
        quote=quote_b,
        claim_type="outcome",  # claim_type must never replace B-09 classification
        state="unclear",
        evidence_ids=[],
        reason_code="mt03_not_found",
    )
    claim_p2 = ResumeClaim(
        claim_id="clm_p2_alpha",
        project_id="p2",
        quote=quote_a,
        claim_type="technology",  # claim_type must not dictate category
        state="unclear",
        evidence_ids=[],
        reason_code="mt03_not_found",
    )

    verification = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=proj1,
                repo_name="repo_1",
                match_status="matched",
                claims=(claim_a, claim_b),
                claim_records=(
                    VerifiedClaimRecord(
                        claim=claim_a,
                        parent_bullet_text=quote_a,
                        parent_bullet_quote=quote_a,
                        atomized_via="fallback",
                        mt03_label="supports",
                        selected_excerpt_id=None,
                        evidence_items=(),
                        anchor_valid=True,
                    ),
                    VerifiedClaimRecord(
                        claim=claim_b,
                        parent_bullet_text=quote_b,
                        parent_bullet_quote=quote_b,
                        atomized_via="fallback",
                        mt03_label="not_found",
                        selected_excerpt_id=None,
                        evidence_items=(),
                        anchor_valid=True,
                    ),
                ),
                evidence_items=(),
                mt02_calls_made=0,
                mt02_fallback_count=2,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
            ProjectVerificationResult(
                project=proj2,
                repo_name="repo_2",
                match_status="matched",
                claims=(claim_p2,),
                claim_records=(
                    VerifiedClaimRecord(
                        claim=claim_p2,
                        parent_bullet_text=quote_a,
                        parent_bullet_quote=quote_a,
                        atomized_via="fallback",
                        mt03_label="not_found",
                        selected_excerpt_id=None,
                        evidence_items=(),
                        anchor_valid=True,
                    ),
                ),
                evidence_items=(),
                mt02_calls_made=0,
                mt02_fallback_count=1,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={"p1": (claim_a, claim_b), "p2": (claim_p2,)},
        ledger=EvidenceLedger(),
        total_mt02_calls=0,
        total_mt03_calls=0,
    )

    val_ctx = ValidationContext(resume_text=f"{quote_a}\n{quote_b}")
    engine = JudgmentEngine()

    def _init() -> JudgmentSessionState:
        return engine.initialize_session(
            matched_records=[matched_p1, matched_p2],
            verification=verification,
            extraction=None,
            ranking=None,
            profiles={},
            ledger=EvidenceLedger(),
            validation_context=val_ctx,
            question_pool=None,
        )

    st1 = _init()
    st2 = _init()

    # Deterministic repeated initialization
    assert st1.atomic_claims == st2.atomic_claims
    assert st1.contribution_assessments == st2.contribution_assessments
    assert st1.attribution_assessments == st2.attribution_assessments

    # Three distinct non-colliding scope assessments across p1 (2 shared-prefix claims) and p2 (1 claim)
    assert len(st1.atomic_claims) == 3
    by_id = {c.claim_id: c for c in st1.atomic_claims}
    ca, cb, cp2 = by_id["clm_alpha"], by_id["clm_beta"], by_id["clm_p2_alpha"]

    assert ca.contribution_scope != cb.contribution_scope
    assert ca.contribution_scope != cp2.contribution_scope
    assert "#" in ca.contribution_scope and "#" in cb.contribution_scope
    assert ca.contribution_category == "implementation"
    assert ca.participation_mode == "unclear"  # "Implemented" verb never proves individual
    assert cb.contribution_category == "implementation"
    assert cb.participation_mode == "shared"  # "with teammates"
    assert cp2.contribution_category == "implementation"
    assert cp2.participation_mode == "unclear"

    assert len(st1.contribution_assessments) == 3
    assert len(st1.attribution_assessments) == 3
    for attr in st1.attribution_assessments.values():
        assert attr.state == "inconclusive"
        assert attr.corroboration_candidate_link_ids == []

    # Direct helper collision check with shared 80-char prefix
    sc_1 = build_deterministic_contribution_scope(
        project_id="p1",
        claim_id="clm_1",
        proposition_id="prop_1",
        claim_text=quote_a,
        repo_name="repo_1",
    )
    sc_2 = build_deterministic_contribution_scope(
        project_id="p1",
        claim_id="clm_2",
        proposition_id="prop_2",
        claim_text=quote_b,
        repo_name="repo_1",
    )
    assert sc_1 != sc_2

    # Unclassified ambiguous claim stores DEFAULT_SCOPE_CATEGORY in assessment map cleanly
    amb_state = JudgmentSessionState()
    amb_claim = ResumeClaim(
        claim_id="clm_amb",
        project_id="p_amb",
        quote="Worked on internal tooling and metrics",
        claim_type="feature",
        state="unclear",
        evidence_ids=[],
        reason_code="mt03_not_found",
    )
    amb_proj = Project(
        project_id="p_amb",
        name="Tooling",
        source_span=(0, 5),
        repo_name=None,
        match_status="unmatched",
        build_status="unknown",
    )
    amb_matched = _make_matched(amb_proj, amb_claim.quote)
    amb_verif = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=amb_proj,
                repo_name=None,
                match_status="unmatched",
                claims=(amb_claim,),
                claim_records=(
                    VerifiedClaimRecord(
                        claim=amb_claim,
                        parent_bullet_text=amb_claim.quote,
                        parent_bullet_quote=amb_claim.quote,
                        atomized_via="fallback",
                        mt03_label="not_found",
                        selected_excerpt_id=None,
                        evidence_items=(),
                        anchor_valid=True,
                    ),
                ),
                evidence_items=(),
                mt02_calls_made=0,
                mt02_fallback_count=1,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={"p_amb": (amb_claim,)},
        ledger=EvidenceLedger(),
        total_mt02_calls=0,
        total_mt03_calls=0,
    )
    initialize_claims_and_contexts(
        amb_state,
        matched_records=[amb_matched],
        verification=amb_verif,
        ranking=None,
        profiles={},
        ledger=EvidenceLedger(),
        validation_context=ValidationContext(resume_text=amb_claim.quote),
    )
    assert amb_state.atomic_claims[0].contribution_category is None
    amb_proc = next(iter(amb_state.contribution_assessments.values()))
    assert amb_proc.contribution_category == DEFAULT_SCOPE_CATEGORY
    assert amb_proc.demonstrated_process_level == 0

    # JudgmentSnapshot regression: active 'unclear' atomic claims appear in unclear_entries & note_entries
    snap = engine.snapshot(st1)
    assert any(
        f"Unverified/unconfirmed claim in p1 (unclear): {quote_b}" == entry
        for entry in snap.unclear_entries
    )
    assert any(
        isinstance(note, SnapshotNoteEntry)
        and note.bucket == "unclear"
        and note.dimension == "claim_verification"
        and note.project_id == "p1"
        and quote_b in note.text
        for note in snap.note_entries
    )
    assert any(
        isinstance(note, SnapshotNoteEntry)
        and note.bucket == "verified"
        and note.dimension == "claim_verification"
        and note.project_id == "p1"
        and quote_a in note.text
        for note in snap.note_entries
    )

    res = engine.finalize_judgment(st1)
    assert res.verdict.verdict == "Inconclusive"
    assert res.not_author_gate_enabled is False
    assert res.ownership_aggregation.external_ownership_level is None


# ---------------------------------------------------------------------------
# 10. Stage 3A-2B: Cross-Turn Claim Routing & EvidenceClaimLink Consistency
# ---------------------------------------------------------------------------


def test_stage3a2b_single_and_multi_claim_routing_qt5_qt6_topic_change_and_links(tmp_path: Path) -> None:
    """Verify single-claim non-blinding, QT-5/QT-6 isolation, topic change, interviewer_own, & dedup links."""
    repo_dir = tmp_path / "repo_r1"
    sha1 = _init_git_repo(
        repo_dir,
        {
            "src/store.py": "def save_row(row):\n    return row\n",
            "src/cli.py": "def main():\n    return 0\n",
        },
    )
    (repo_dir / "src" / "store.py").write_text("def save_row(row):\n    return dict(row)\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "update save_row"], cwd=repo_dir, check=True, capture_output=True)
    sha2 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()

    from ai_interviewer.judgment import resolve_ownership_turn_target

    engine = JudgmentEngine()

    def _build_two_claim_session() -> tuple[JudgmentSessionState, EvidenceLedger, ValidationContext]:
        val_ctx = ValidationContext(
            repo_paths={"r1": repo_dir},
            resume_text=(
                "Built SQLite persistence engine in store.py.\n"
                "Built CLI argument runner in cli.py."
            ),
            answers={
                1: "Deploy uses standard Linux scripts.",
                2: "Initial version supported saving records cleanly and hit an early EOF bug.",
                3: "In commit two, store.py switched to copy rows before saving; prior commit mutated caller dict.",
                4: "Yes, sqlite store uses append-only transactions.",
                5: "Configured CSS layout grids.",
                6: "Yes I personally tested save_row edge cases.",
            },
        )
        ledger = EvidenceLedger()
        ev_store = EvidenceItem(
            evidence_id="ev_code_store",
            source_type="code",
            polarity="supports",
            strength="moderate",
            strength_rule_id="D08-CLAIM-CODE-MODERATE",
            target=("project", "p1"),
            area="ownership",
            level=2,
            anchors=[CodeAnchor(repo="r1", path="src/store.py", start_line=1, end_line=2)],
            produced_by="T-3.2/claims.verifier",
        )
        ev_commit = EvidenceItem(
            evidence_id="ev_commit_store",
            source_type="commit",
            polarity="supports",
            strength="weak",
            strength_rule_id="D08-CLAIM-COMMIT-WEAK",
            target=("project", "p1"),
            area="ownership",
            level=1,
            anchors=[CommitAnchor(repo="r1", commit=sha2)],
            produced_by="T-3.2/claims.verifier",
        )
        ev_cli = EvidenceItem(
            evidence_id="ev_code_cli",
            source_type="code",
            polarity="supports",
            strength="moderate",
            strength_rule_id="D08-CLAIM-CODE-MODERATE",
            target=("project", "p1"),
            area="ownership",
            level=2,
            anchors=[CodeAnchor(repo="r1", path="src/cli.py", start_line=1, end_line=2)],
            produced_by="T-3.2/claims.verifier",
        )
        for ev in (ev_store, ev_commit, ev_cli):
            assert ledger.append(ev, val_ctx)

        proj = Project(
            project_id="p1",
            name="App",
            source_span=(0, 10),
            repo_name="r1",
            match_status="matched",
            build_status="success",
        )
        matched = MatchedProjectRecord(
            project=proj,
            extracted=ExtractedProjectRecord(
                project_id="p1",
                raw_title="App",
                unique_name="App",
                source_span=(0, 10),
                start_line=1,
                end_line=3,
                section_type="projects",
                bullets=(
                    ResumeBulletSpan(
                        text="Built SQLite persistence engine in store.py.",
                        quote="Built SQLite persistence engine in store.py.",
                        start_char=0,
                        end_char=42,
                        start_line=1,
                        end_line=1,
                        anchor_valid=True,
                    ),
                    ResumeBulletSpan(
                        text="Built CLI argument runner in cli.py.",
                        quote="Built CLI argument runner in cli.py.",
                        start_char=43,
                        end_char=79,
                        start_line=2,
                        end_line=2,
                        anchor_valid=True,
                    ),
                ),
                extraction_source="deterministic_fallback",
            ),
        )
        c_store = ResumeClaim(
            claim_id="clm_store",
            project_id="p1",
            quote="Built SQLite persistence engine in store.py.",
            claim_type="feature",
            state="verified",
            evidence_ids=["ev_code_store", "ev_commit_store"],
            reason_code="verified_via_code",
        )
        c_cli = ResumeClaim(
            claim_id="clm_cli",
            project_id="p1",
            quote="Built CLI argument runner in cli.py.",
            claim_type="feature",
            state="verified",
            evidence_ids=["ev_code_cli"],
            reason_code="verified_via_code",
        )
        verif = ClaimsVerificationResult(
            projects=(
                ProjectVerificationResult(
                    project=proj,
                    repo_name="r1",
                    match_status="matched",
                    claims=(c_store, c_cli),
                    claim_records=(
                        VerifiedClaimRecord(
                            claim=c_store,
                            parent_bullet_text=c_store.quote,
                            parent_bullet_quote=c_store.quote,
                            atomized_via="fallback",
                            mt03_label="supports",
                            selected_excerpt_id=None,
                            evidence_items=(ev_store, ev_commit),
                            anchor_valid=True,
                        ),
                        VerifiedClaimRecord(
                            claim=c_cli,
                            parent_bullet_text=c_cli.quote,
                            parent_bullet_quote=c_cli.quote,
                            atomized_via="fallback",
                            mt03_label="supports",
                            selected_excerpt_id=None,
                            evidence_items=(ev_cli,),
                            anchor_valid=True,
                        ),
                    ),
                    evidence_items=(ev_store, ev_commit, ev_cli),
                    mt02_calls_made=0,
                    mt02_fallback_count=2,
                    mt03_calls_made=0,
                    mt03_fallback_count=0,
                    truncated=False,
                ),
            ),
            claims_by_project={"p1": (c_store, c_cli)},
            ledger=ledger,
            total_mt02_calls=0,
            total_mt03_calls=0,
        )
        profile = ProjectProfile(
            repo_name="r1",
            repository=Repository(
                repo_name="r1",
                file_count=2,
                parsed_file_count=2,
                languages={"python": 2},
                limits=[],
                # Stage 3A-1 repo_git_metadata spans BOTH commits on the repo; QT-5 must NOT blur across claims
                git=GitFacts(
                    available=True,
                    commit_count=2,
                    distinct_author_count=1,
                    bulk_commit_ratio=0.5,
                    path_commits={"src/store.py": [sha1, sha2], "src/cli.py": [sha1]},
                    author_match=1.0,
                    anomalies=[],
                ),
                build=BuildFacts(status="success"),
            ),
        )
        st = engine.initialize_session(
            matched_records=[matched],
            verification=verif,
            extraction=None,
            ranking=None,
            profiles={"r1": profile},
            ledger=ledger,
            validation_context=val_ctx,
            question_pool=None,
        )
        return st, ledger, val_ctx

    # Case 1 & 2: Single-claim project with unrelated vs genuinely matching ownership questions
    st_single, ledger_s, val_ctx_s = _build_two_claim_session()
    # Keep only clm_store active in p1
    st_single.atomic_claims = [c for c in st_single.atomic_claims if c.claim_id == "clm_store"]
    c_only = st_single.atomic_claims[0]
    k_only = scope_key("p1", c_only.contribution_category or DEFAULT_SCOPE_CATEGORY, c_only.contribution_scope)

    ans_unrel = EvidenceItem(
        evidence_id="ev_ans_unrel",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_unrel"),
        area="ownership",
        level=1,
        anchors=[AnswerAnchor(turn=1, quote="Deploy uses standard Linux scripts.")],
        produced_by="test",
        turn_index=1,
        grounding=_grounding("f_unrel"),
    )
    assert ledger_s.append(ans_unrel, val_ctx_s)
    f_unrel = ExpectedFact(
        fact_id="f_unrel",
        text="Explain how kubernetes was configured or integrated within r1.",
        anchors=[],
        required=True,
    )
    links_unrel = engine.record_turn_evaluation(
        st_single,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=_make_asked_record(
                turn_index=1,
                asked_text="How did you set up kubernetes ingress in deploy/k8s.yaml?",
                mapped_area="ownership",
                facts=[f_unrel],
            ),
            candidate_answer="Deploy uses standard Linux scripts.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_unrel", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_unrel"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            evidence_ids=[ans_unrel.evidence_id],
            matched_targets=["p1", "deploy/k8s.yaml"],
        ),
        ledger=ledger_s,
        validation_context=val_ctx_s,
    )
    # 1. Single unrelated claim MUST NOT be updated; link must NOT invent claim-specific fields
    assert 1 in st_single.unassigned_turn_evaluations
    assert st_single.contribution_assessments[k_only].demonstrated_process_level == 0
    assert st_single.contribution_assessments[k_only].level_1_what.status == "not_assessed"
    assert len(links_unrel) == 1
    assert links_unrel[0].claim_id is None
    assert links_unrel[0].proposition_id is None
    assert links_unrel[0].contribution_scope is None

    # 2. Single-claim genuinely matching question CAN update the claim + keeps link consistent
    ans_match = EvidenceItem(
        evidence_id="ev_ans_match",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t2:f_match"),
        area="ownership",
        level=2,
        anchors=[AnswerAnchor(turn=2, quote="Initial version supported saving records cleanly and hit an early EOF bug.")],
        produced_by="test",
        turn_index=2,
        grounding=_grounding("f_match"),
    )
    assert ledger_s.append(ans_match, val_ctx_s)
    f_match = ExpectedFact(
        fact_id="f_match",
        text="Explain how sqlite was configured or integrated within r1.",
        anchors=[CodeAnchor(repo="r1", path="src/store.py", start_line=1, end_line=2)],
        required=True,
        grounding=_grounding("f_match"),
    )
    links_match = engine.record_turn_evaluation(
        st_single,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text="How did you configure sqlite persistence in App?",
                mapped_area="ownership",
                facts=[f_match],
            ),
            candidate_answer="Initial version supported saving records cleanly and hit an early EOF bug.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_match", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_match"],
                feedback=FeedbackContent(assessment="Clear.", follow_up=None),
            ),
            evidence_ids=[ans_match.evidence_id],
            matched_targets=["p1", "sqlite"],
        ),
        ledger=ledger_s,
        validation_context=val_ctx_s,
    )
    assert 2 not in st_single.unassigned_turn_evaluations
    assert st_single.contribution_assessments[k_only].level_2_how.status == "demonstrated"
    assert len(links_match) == 1
    assert links_match[0].claim_id == c_only.claim_id
    assert links_match[0].proposition_id == c_only.proposition_id
    assert links_match[0].contribution_category == c_only.contribution_category
    assert links_match[0].contribution_scope == c_only.contribution_scope

    # Cases 3, 4, 5, 6, 8, 9, 10, 11, 12 on full two-claim session
    st, ledger, val_ctx = _build_two_claim_session()
    c_store = next(c for c in st.atomic_claims if c.claim_id == "clm_store")
    c_cli = next(c for c in st.atomic_claims if c.claim_id == "clm_cli")
    k_store = scope_key("p1", c_store.contribution_category or DEFAULT_SCOPE_CATEGORY, c_store.contribution_scope)
    k_cli = scope_key("p1", c_cli.contribution_category or DEFAULT_SCOPE_CATEGORY, c_cli.contribution_scope)
    k_proj = scope_key("p1", DEFAULT_SCOPE_CATEGORY, "p1")

    # 5. QT-6 project-wide history question on multi-claim project -> updates ONLY project scope, never claim scopes
    f_qt6_init = ExpectedFact(
        fact_id="f_qt6_1",
        text=f"Describe what the initial version of App around commit {sha1[:8]} supported.",
        anchors=[CommitAnchor(repo="r1", commit=sha1)],
        required=True,
        grounding=_grounding("f_qt6_1"),
    )
    ans_qt6 = EvidenceItem(
        evidence_id="ev_ans_qt6",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t2:f_qt6_1"),
        area="ownership",
        level=1,
        anchors=[AnswerAnchor(turn=2, quote="Initial version supported saving records cleanly and hit an early EOF bug.")],
        produced_by="test",
        turn_index=2,
        grounding=_grounding("f_qt6_1"),
    )
    assert ledger.append(ans_qt6, val_ctx)
    links_qt6 = engine.record_turn_evaluation(
        st,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=_make_asked_record(
                turn_index=2,
                asked_text=f"At commit {sha1[:8]}, what did the initial version of App support?",
                mapped_area="ownership",
                facts=[f_qt6_init],
            ),
            candidate_answer="Initial version supported saving records cleanly and hit an early EOF bug.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_qt6_1", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_qt6_1"],
                feedback=FeedbackContent(assessment="Clear.", follow_up=None),
            ),
            evidence_ids=[ans_qt6.evidence_id],
            matched_template_id="QT-6",
            matched_question_type="history",
            matched_targets=[sha1[:8]],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert 2 not in st.unassigned_turn_evaluations
    assert st.contribution_assessments[k_proj].level_1_what.status == "demonstrated"
    assert st.contribution_assessments[k_store].demonstrated_process_level == 0
    assert st.contribution_assessments[k_cli].demonstrated_process_level == 0
    assert links_qt6[0].claim_id is None
    assert links_qt6[0].proposition_id is None
    assert links_qt6[0].contribution_scope == "p1"

    # 6 & 10 & 12. QT-5 path/commit question preserves provenance targeting -> resolves c_store ONLY;
    # links remain consistent and repeated processing does NOT duplicate links!
    f_qt5_prob = ExpectedFact(
        fact_id="f_qt5_p",
        text=f"Describe the problem addressed in src/store.py at commit {sha2[:8]}.",
        anchors=[CommitAnchor(repo="r1", commit=sha2), CodeAnchor(repo="r1", path="src/store.py", start_line=1, end_line=2)],
        required=True,
        grounding=_grounding("f_qt5_p"),
    )
    ans_qt5 = EvidenceItem(
        evidence_id="ev_ans_qt5",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t3:f_qt5_p"),
        area="ownership",
        level=1,
        anchors=[AnswerAnchor(turn=3, quote="In commit two, store.py switched to copy rows before saving; prior commit mutated caller dict.")],
        produced_by="test",
        turn_index=3,
        grounding=_grounding("f_qt5_p"),
    )
    assert ledger.append(ans_qt5, val_ctx)
    qt5_turn = TurnEvaluationRecord(
        turn_index=3,
        asked_record=_make_asked_record(
            turn_index=3,
            asked_text=f"In commit {sha2[:8]}, what problem did src/store.py solve?",
            mapped_area="ownership",
            facts=[f_qt5_prob],
        ),
        candidate_answer="In commit two, store.py switched to copy rows before saving; prior commit mutated caller dict.",
        answer_status="answered",
        evaluation=Evaluation(
            fact_results=[FactResult(fact_id="f_qt5_p", status="covered")],
            specificity="specific_correct",
            demonstrated=["f_qt5_p"],
            feedback=FeedbackContent(assessment="Clear.", follow_up=None),
        ),
        evidence_ids=[ans_qt5.evidence_id],
        matched_template_id="QT-5",
        matched_question_type="history",
        matched_targets=[sha2[:8], "src/store.py"],
    )
    links_qt5_first = engine.record_turn_evaluation(st, qt5_turn, ledger=ledger, validation_context=val_ctx)
    count_links_after_first = len(st.evidence_links)
    links_qt5_second = engine.record_turn_evaluation(st, qt5_turn, ledger=ledger, validation_context=val_ctx)
    assert len(st.evidence_links) == count_links_after_first  # 12. zero duplicate links
    assert links_qt5_first[0].link_id == links_qt5_second[0].link_id
    assert links_qt5_first[0].claim_id == c_store.claim_id
    assert links_qt5_first[0].proposition_id == c_store.proposition_id
    assert links_qt5_first[0].contribution_category == c_store.contribution_category
    assert links_qt5_first[0].contribution_scope == c_store.contribution_scope
    assert st.contribution_assessments[k_store].level_1_what.status == "demonstrated"
    assert st.contribution_assessments[k_cli].level_1_what.status == "not_assessed"
    assert st.attribution_assessments[k_store].state == "inconclusive"
    assert st.attribution_assessments[k_store].corroboration_candidate_link_ids == []
    assert links_qt5_first[0].link_id in st.attribution_assessments[k_store].derived_or_self_only_link_ids

    # 3. Multiple claims with explicit claim_id targets ONLY that claim (c_cli)
    f_cli = ExpectedFact(
        fact_id="f_cli",
        text="Explain how cli was configured or integrated within r1.",
        anchors=[],
        required=True,
    )
    engine.record_turn_evaluation(
        st,
        TurnEvaluationRecord(
            turn_index=4,
            asked_record=_make_asked_record(
                turn_index=4,
                asked_text="Yes, describe runner behavior in App.",
                mapped_area="ownership",
                facts=[f_cli],
            ),
            candidate_answer="Yes, sqlite store uses append-only transactions.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_cli", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_cli"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            matched_template_id="QT-7",
            matched_targets=["p1", "cli", c_cli.claim_id],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert st.contribution_assessments[k_cli].level_2_how.status == "demonstrated"
    assert st.contribution_assessments[k_store].level_2_how.status == "not_assessed"

    # 4 & 11. Multiple claims with ambiguous targets -> unassigned & NO claim-specific link fields
    f_amb_multi = ExpectedFact(
        fact_id="f_amb_m",
        text="Identify where python was built in App.",
        anchors=[],
        required=True,
        grounding=_grounding("f_amb_m"),
    )
    ans_amb = EvidenceItem(
        evidence_id="ev_ans_amb",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_amb_m"),
        area="ownership",
        level=1,
        anchors=[AnswerAnchor(turn=1, quote="Deploy uses standard Linux scripts.")],
        produced_by="test",
        turn_index=1,
        grounding=_grounding("f_amb_m"),
    )
    assert ledger.append(ans_amb, val_ctx)
    links_amb = engine.record_turn_evaluation(
        st,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=_make_asked_record(
                turn_index=1,
                asked_text="Where did you write code in App?",
                mapped_area="ownership",
                facts=[f_amb_multi],
            ),
            candidate_answer="Deploy uses standard Linux scripts.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_amb_m", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_amb_m"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            evidence_ids=[ans_amb.evidence_id],
            matched_targets=["p1"],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert 1 in st.unassigned_turn_evaluations
    assert links_amb[0].claim_id is None
    assert links_amb[0].proposition_id is None
    assert links_amb[0].contribution_scope is None

    # 8a & 8b. Topic-changed turns: validate retained targets against actual turn content
    # 8a: drifted topic ("CSS layout grids") with stale sqlite/store targets -> unassigned!
    f_drift = ExpectedFact(
        fact_id="f_drift",
        text="Explain how CSS layout grids were configured.",
        anchors=[],
        required=True,
    )
    drifted_asked = _make_asked_record(
        turn_index=5,
        asked_text="How did you tune CSS layout grids?",
        mapped_area="ownership",
        facts=[f_drift],
    ).model_copy(
        update={
            "source": "suggested_modified",
            "topic_changed": True,
            "matched_targets": ["p1", "sqlite", c_store.claim_id],
        }
    )
    links_drift = engine.record_turn_evaluation(
        st,
        TurnEvaluationRecord(
            turn_index=5,
            asked_record=drifted_asked,
            candidate_answer="Configured CSS layout grids.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_drift", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_drift"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            matched_targets=["p1", "sqlite", c_store.claim_id],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert 5 in st.unassigned_turn_evaluations
    assert st.contribution_assessments[k_store].level_2_how.status == "not_assessed"
    assert all(lnk.claim_id is None for lnk in links_drift)

    # 8b: topic_changed=True but actual asked question IS still about sqlite/store -> validated!
    kept_asked = _make_asked_record(
        turn_index=6,
        asked_text="Walk me through how sqlite save_row works in src/store.py?",
        mapped_area="ownership",
        facts=[f_match],
    ).model_copy(
        update={
            "source": "suggested_modified",
            "topic_changed": True,
            "matched_targets": ["p1", "sqlite", c_store.claim_id],
        }
    )
    links_kept = engine.record_turn_evaluation(
        st,
        TurnEvaluationRecord(
            turn_index=6,
            asked_record=kept_asked,
            candidate_answer="Yes I personally tested save_row edge cases.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_match", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_match"],
                feedback=FeedbackContent(assessment="Covered.", follow_up=None),
            ),
            matched_targets=["p1", "sqlite", c_store.claim_id],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert 6 not in st.unassigned_turn_evaluations
    assert st.contribution_assessments[k_store].level_2_how.status == "demonstrated"
    assert links_kept[0].claim_id == c_store.claim_id
    assert links_kept[0].contribution_scope == c_store.contribution_scope

    # 9. interviewer_own probes: NEVER update candidate ownership assessment
    own_asked = _make_asked_record(
        turn_index=7,
        asked_text="Did you personally build sqlite persistence in src/store.py?",
        mapped_area="ownership",
        facts=[f_match],
    ).model_copy(update={"source": "interviewer_own", "topic_changed": True})
    own_turn = TurnEvaluationRecord(
        turn_index=7,
        asked_record=own_asked,
        candidate_answer="Yes.",
        answer_status="answered",
        evaluation=None,
    )
    res_claim, _cat, _scope, _mode, own_err = resolve_ownership_turn_target(st, own_turn)
    assert res_claim is None
    assert own_err == "interviewer_own_not_ownership_evidence"
    links_own = engine.record_turn_evaluation(st, own_turn, ledger=ledger, validation_context=val_ctx)
    assert 7 in st.unassigned_turn_evaluations
    assert links_own == () or all(lnk.claim_id is None for lnk in links_own)

    # Final safety invariant: attribution remains inconclusive & NotAuthor disabled
    final_res = engine.finalize_judgment(st)
    assert final_res.verdict.verdict == "Inconclusive"
    assert final_res.not_author_gate_enabled is False
    assert final_res.ownership_aggregation.external_ownership_level is None


def test_stage3a2b_qt7_targets_and_asked_handler_target_flow(tmp_path: Path) -> None:
    """Verify QT-7 emits claim_id only when unambiguous, and AskedTurnRecord retains matched_targets."""
    from ai_interviewer.claims.matcher import ProjectMatchResult
    from ai_interviewer.evaluator.asked_handler import handle_asked_question
    from ai_interviewer.llm_gateway import LLMGateway, MockLLMRuntime
    from ai_interviewer.models import RepoInput
    from ai_interviewer.planner.pool_builder import build_question_pool
    from ai_interviewer.planner.selector import AdaptiveSelectorState, SelectedSuggestion
    from ai_interviewer.repo_intel.profiler import profile_repository

    repo_dir = tmp_path / "qt7_repo"
    _init_git_repo(
        repo_dir,
        {
            "db.py": "import sqlite3\ndef init_db():\n    return sqlite3.connect(':memory:')\n",
            "redis_cache.py": "def get_redis():\n    return 'redis'\n",
        },
    )
    b1 = "Built sqlite engine using redis cache."
    b2 = "Built service runner using redis cache."
    val_ctx = ValidationContext(repo_paths={"r1": repo_dir}, resume_text=f"{b1}\n{b2}")
    proj = Project(
        project_id="p_qt7",
        name="MultiClaimApp",
        source_span=(0, 10),
        repo_name="r1",
        match_status="matched",
        build_status="success",
    )
    matched = MatchedProjectRecord(
        project=proj,
        extracted=ExtractedProjectRecord(
            project_id="p_qt7",
            raw_title="MultiClaimApp",
            unique_name="MultiClaimApp",
            source_span=(0, 10),
            start_line=1,
            end_line=3,
            section_type="projects",
            bullets=(
                ResumeBulletSpan(text=b1, quote=b1, start_char=0, end_char=len(b1), start_line=1, end_line=1, anchor_valid=True),
                ResumeBulletSpan(text=b2, quote=b2, start_char=len(b1) + 1, end_char=len(b1) + 1 + len(b2), start_line=2, end_line=2, anchor_valid=True),
            ),
            extraction_source="deterministic_fallback",
        ),
    )
    c_sql = ResumeClaim(claim_id="clm_unique_sqlite", project_id="p_qt7", quote=b1, claim_type="feature", state="verified", evidence_ids=[], reason_code="ok")
    c_cli = ResumeClaim(claim_id="clm_unique_cli", project_id="p_qt7", quote=b2, claim_type="feature", state="verified", evidence_ids=[], reason_code="ok")
    verif = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=proj,
                repo_name="r1",
                match_status="matched",
                claims=(c_sql, c_cli),
                claim_records=(
                    VerifiedClaimRecord(claim=c_sql, parent_bullet_text=b1, parent_bullet_quote=b1, atomized_via="fallback", mt03_label="supports", selected_excerpt_id=None, evidence_items=(), anchor_valid=True),
                    VerifiedClaimRecord(claim=c_cli, parent_bullet_text=b2, parent_bullet_quote=b2, atomized_via="fallback", mt03_label="supports", selected_excerpt_id=None, evidence_items=(), anchor_valid=True),
                ),
                evidence_items=(),
                mt02_calls_made=0,
                mt02_fallback_count=2,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={"p_qt7": (c_sql, c_cli)},
        ledger=EvidenceLedger(),
        total_mt02_calls=0,
        total_mt03_calls=0,
    )
    prof = profile_repository(RepoInput(name="r1", url=str(repo_dir), path=str(repo_dir)))
    pool = build_question_pool(
        matched=ProjectMatchResult(projects=(matched,)),
        profiles={"r1": prof},
        validation_context=val_ctx,
        verification=verif,
    )
    all_qt7 = [
        q for q in (*pool.questions, *pool.all_candidates)
        if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-7"
    ]
    qt7_sqlite = [q for q in all_qt7 if "sqlite" in q.targets]
    qt7_redis = [q for q in all_qt7 if "redis" in q.targets]
    assert qt7_sqlite and "clm_unique_sqlite" in qt7_sqlite[0].targets
    # Shared 'redis' spans both claims -> MUST NOT fabricate/guess either claim_id
    assert qt7_redis and not any(t.startswith("clm_") for t in qt7_redis[0].targets)

    # QT-6 must NEVER contain claim identifiers
    all_qt6 = [
        q for q in (*pool.questions, *pool.all_candidates)
        if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-6"
    ]
    assert all_qt6 and not any(t.startswith("clm_") for t in all_qt6[0].targets)

    # AskedTurnRecord retains matched_targets on suggested_verbatim AND topic_changed suggested_modified
    sel_state = AdaptiveSelectorState.from_question_pool(pool)
    sugg = SelectedSuggestion(
        question=qt7_sqlite[0],
        reason=qt7_sqlite[0].reason,
        directive="need_order",
        template_id="QT-7",
        is_repo_grounded=True,
        grounding_mode="repo_grounded",
    )
    gw = LLMGateway(runtime=MockLLMRuntime())
    out_v = handle_asked_question(
        asked_question=qt7_sqlite[0].text,
        turn_index=1,
        outstanding=sugg,
        pool=pool,
        selector_state=sel_state,
        matched_records=[matched],
        profiles={"r1": prof},
        validation_context=val_ctx,
        gateway=gw,
    )
    assert out_v.record.matched_targets == list(qt7_sqlite[0].targets)

    out_mod = handle_asked_question(
        asked_question="Your resume states sqlite in MultiClaimApp. How was sqlite configured in db.py?",
        turn_index=2,
        outstanding=sugg,
        pool=pool,
        selector_state=sel_state,
        matched_records=[matched],
        profiles={"r1": prof},
        validation_context=val_ctx,
        gateway=gw,
    )
    assert out_mod.record.source == "suggested_modified"
    assert out_mod.record.topic_changed is True
    assert out_mod.record.matched_targets == list(qt7_sqlite[0].targets)


def test_stage3a2c_compound_decomposition_rules_safety_dedup_and_determinism(tmp_path: Path) -> None:
    """Verify conservative B-18/B-19 compound splitting, safety, dedup, non-split guards, and determinism."""
    # 1. Required positive splits
    bullet_a = "Built the authentication API, implemented Redis caching, and achieved 10x query throughput."
    assert decompose_compound_claim_clauses(bullet_a) == (
        "Built the authentication API",
        "implemented Redis caching",
        "achieved 10x query throughput",
    )

    bullet_b = (
        "Designed authentication middleware with teammates and independently implemented "
        "the Redis session cache."
    )
    assert decompose_compound_claim_clauses(bullet_b) == (
        "Designed authentication middleware with teammates",
        "independently implemented the Redis session cache",
    )

    assert decompose_compound_claim_clauses(
        "Built the GraphQL gateway; wrote integration tests with pytest."
    ) == (
        "Built the GraphQL gateway",
        "wrote integration tests with pytest",
    )

    # 2. Required non-split guards (tech lists, single action + tools, shared-object VPs, modifiers)
    non_splits = (
        "Used Python, SQLite, and Docker.",
        "Built a REST API with FastAPI and pytest.",
        "Developed a CLI using argparse and SQLite.",
        "Designed and implemented the Redis session cache.",
        "Built a fast, automated recovery service.",
    )
    for phrase in non_splits:
        clauses = decompose_compound_claim_clauses(phrase)
        assert len(clauses) == 1, f"Must not split non-compound phrase: {phrase!r} -> {clauses!r}"

    # 3. Within-bullet duplicate clause deduplication
    assert decompose_compound_claim_clauses(
        "Built the authentication API, built the authentication API, and implemented Redis caching."
    ) == (
        "Built the authentication API",
        "implemented Redis caching",
    )
    assert decompose_compound_claim_clauses(
        "Built the authentication API; built the authentication API."
    ) == ("Built the authentication API",)

    # 4. End-to-end initialize_claims_and_contexts:
    #    - 1 immutable OriginalClaimRecord per bullet
    #    - Example A splits into 3 child AtomicClaimRecords with isolated assessments
    #    - Example B separates shared vs individual mode while keeping attribution inconclusive
    #    - Verified parent compound claim NEVER transfers verified status or evidence links to children
    #    - Non-split verified claim keeps upstream_state == "verified" and parent evidence link
    #    - Duplicate clauses across compound bullets are deduplicated cleanly without suppressing
    #      an already-isolated unsplit claim
    proj_id = "proj_compound"
    repo_dir = tmp_path / "r_compound"
    _init_git_repo(
        repo_dir,
        {
            "src/auth.py": "def authenticate(tok: str) -> bool:\n    return bool(tok)\n",
            "src/redis_cache.py": "def cache_get(key: str) -> str | None:\n    return None\n",
            "src/api.py": "def app_route() -> dict:\n    return {'ok': True}\n",
        },
    )
    bullet_c = "Built a REST API with FastAPI and pytest."
    bullet_d = "Implemented Redis caching and added rate limiting."
    bullet_e = "Wrote custom telemetry exporters"
    resume_text = "\n".join((bullet_a, bullet_b, bullet_c, bullet_d, bullet_e))
    val_ctx = ValidationContext(repo_paths={"r_compound": repo_dir}, resume_text=resume_text)

    proj = Project(
        project_id=proj_id,
        name="CompoundApp",
        source_span=(0, 11),
        match_status="matched",
        repo_name="r_compound",
        build_status="success",
    )

    bullets = (
        ResumeBulletSpan(text=bullet_a, quote=bullet_a, start_char=0, end_char=len(bullet_a), start_line=1, end_line=1, anchor_valid=True),
        ResumeBulletSpan(text=bullet_b, quote=bullet_b, start_char=0, end_char=len(bullet_b), start_line=2, end_line=2, anchor_valid=True),
        ResumeBulletSpan(text=bullet_c, quote=bullet_c, start_char=0, end_char=len(bullet_c), start_line=3, end_line=3, anchor_valid=True),
        ResumeBulletSpan(text=bullet_d, quote=bullet_d, start_char=0, end_char=len(bullet_d), start_line=4, end_line=4, anchor_valid=True),
        ResumeBulletSpan(text=bullet_e, quote=bullet_e, start_char=0, end_char=len(bullet_e), start_line=5, end_line=5, anchor_valid=True),
    )
    matched = MatchedProjectRecord(
        project=proj,
        extracted=ExtractedProjectRecord(
            project_id=proj_id,
            raw_title="CompoundApp",
            unique_name="CompoundApp",
            source_span=(0, 11),
            start_line=1,
            end_line=6,
            section_type="projects",
            bullets=bullets,
            extraction_source="deterministic_fallback",
        ),
    )

    ledger = EvidenceLedger()
    ev_auth = EvidenceItem(
        evidence_id="ev_auth_compound",
        source_type="code",
        polarity="supports",
        strength="moderate",
        strength_rule_id="D08-CLAIM-CODE-MODERATE",
        target=("project", proj_id),
        area="ownership",
        level=2,
        anchors=[
            CodeAnchor(repo="r_compound", path="src/auth.py", start_line=1, end_line=2),
            CodeAnchor(repo="r_compound", path="src/redis_cache.py", start_line=1, end_line=2),
        ],
        produced_by="T-3.2/claims.verifier",
    )
    ev_api = EvidenceItem(
        evidence_id="ev_api_single",
        source_type="code",
        polarity="supports",
        strength="moderate",
        strength_rule_id="D08-CLAIM-CODE-MODERATE",
        target=("project", proj_id),
        area="ownership",
        level=2,
        anchors=[CodeAnchor(repo="r_compound", path="src/api.py", start_line=1, end_line=2)],
        produced_by="T-3.2/claims.verifier",
    )
    assert ledger.append(ev_auth, val_ctx)
    assert ledger.append(ev_api, val_ctx)

    parent_a_id = "clm_parent_a"
    parent_b_id = "clm_parent_b"
    single_c_id = "clm_single_c"
    parent_d_id = "clm_parent_d"
    single_e_id = "clm_single_e"

    c_a = ResumeClaim(claim_id=parent_a_id, project_id=proj_id, quote=bullet_a, claim_type="feature", state="verified", evidence_ids=[ev_auth.evidence_id], reason_code="verified_via_code")
    c_b = ResumeClaim(claim_id=parent_b_id, project_id=proj_id, quote=bullet_b, claim_type="feature", state="verified", evidence_ids=[ev_auth.evidence_id], reason_code="verified_via_code")
    c_c = ResumeClaim(claim_id=single_c_id, project_id=proj_id, quote=bullet_c, claim_type="feature", state="verified", evidence_ids=[ev_api.evidence_id], reason_code="verified_via_code")
    c_d = ResumeClaim(claim_id=parent_d_id, project_id=proj_id, quote=bullet_d, claim_type="feature", state="unclear", evidence_ids=[], reason_code="unverified")
    c_e = ResumeClaim(claim_id=single_e_id, project_id=proj_id, quote=bullet_e, claim_type="feature", state="verified", evidence_ids=[], reason_code="verified")

    ver_records = (
        VerifiedClaimRecord(
            claim=c_a,
            parent_bullet_text=bullet_a,
            parent_bullet_quote=bullet_a,
            atomized_via="fallback",
            mt03_label="supports",
            selected_excerpt_id="ex_auth",
            evidence_items=(ev_auth,),
            anchor_valid=True,
        ),
        VerifiedClaimRecord(
            claim=c_b,
            parent_bullet_text=bullet_b,
            parent_bullet_quote=bullet_b,
            atomized_via="mt02",
            mt03_label="supports",
            selected_excerpt_id="ex_auth",
            evidence_items=(ev_auth,),
            anchor_valid=True,
        ),
        VerifiedClaimRecord(
            claim=c_c,
            parent_bullet_text=bullet_c,
            parent_bullet_quote=bullet_c,
            atomized_via="fallback",
            mt03_label="supports",
            selected_excerpt_id="ex_api",
            evidence_items=(ev_api,),
            anchor_valid=True,
        ),
        VerifiedClaimRecord(
            claim=c_d,
            parent_bullet_text=bullet_d,
            parent_bullet_quote=bullet_d,
            atomized_via="fallback",
            mt03_label="inconclusive",
            selected_excerpt_id=None,
            evidence_items=(),
            anchor_valid=True,
        ),
        VerifiedClaimRecord(
            claim=c_e,
            parent_bullet_text=bullet_e,
            parent_bullet_quote=bullet_e,
            atomized_via="fallback",
            mt03_label="supports",
            selected_excerpt_id=None,
            evidence_items=(),
            anchor_valid=True,
        ),
    )
    verification = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=proj,
                repo_name="r_compound",
                match_status="matched",
                claims=(c_a, c_b, c_c, c_d, c_e),
                claim_records=ver_records,
                evidence_items=(ev_auth, ev_api),
                mt02_calls_made=0,
                mt02_fallback_count=4,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={proj_id: (c_a, c_b, c_c, c_d, c_e)},
        ledger=ledger,
        total_mt02_calls=0,
        total_mt03_calls=0,
    )

    def _run_init() -> JudgmentSessionState:
        st = JudgmentSessionState()
        initialize_claims_and_contexts(
            st,
            matched_records=[matched],
            verification=verification,
            ranking=None,
            profiles={},
            ledger=ledger,
            validation_context=val_ctx,
        )
        return st

    state1 = _run_init()
    state2 = _run_init()

    # Deterministic IDs, scopes, and assessments across repeated runs
    assert state1.original_claims == state2.original_claims
    assert state1.atomic_claims == state2.atomic_claims
    assert sorted(state1.contribution_assessments.keys()) == sorted(
        state2.contribution_assessments.keys()
    )
    assert sorted(state1.attribution_assessments.keys()) == sorted(
        state2.attribution_assessments.keys()
    )

    # Exactly 1 OriginalClaimRecord per bullet (5 bullets -> 5 original claims)
    assert len(state1.original_claims) == 5
    orig_by_raw = {o.raw_text: o for o in state1.original_claims}

    # Total AtomicClaimRecords:
    # - bullet_a -> 3 children
    # - bullet_b -> 2 children
    # - bullet_c -> 1 unsplit claim (clm_single_c)
    # - bullet_d -> "Implemented Redis caching" deduplicated against bullet_a child 2 -> only "added rate limiting"
    # - bullet_e -> 1 unsplit claim (clm_single_e)
    # Total = 8 unique atoms
    assert len(state1.atomic_claims) == 8
    by_text = {c.claim_text: c for c in state1.atomic_claims}

    # Example A checks
    c_auth = by_text["Built the authentication API"]
    c_redis = by_text["implemented Redis caching"]
    c_perf = by_text["achieved 10x query throughput"]
    orig_a_id = orig_by_raw[bullet_a].original_claim_id
    for ch in (c_auth, c_redis, c_perf):
        assert ch.original_claim_id == orig_a_id
        assert ch.parent_claim_id == orig_a_id
        # Critical verification safety: parent verified status NEVER inherited by split children
        assert ch.upstream_state == "unclear"

    assert len({c_auth.claim_id, c_redis.claim_id, c_perf.claim_id}) == 3
    assert len({c_auth.proposition_id, c_redis.proposition_id, c_perf.proposition_id}) == 3
    assert len({c_auth.contribution_scope, c_redis.contribution_scope, c_perf.contribution_scope}) == 3

    assert c_auth.contribution_category == "implementation"
    assert c_redis.contribution_category == "implementation"
    assert c_perf.contribution_category is None

    # Parent evidence links MUST NOT be copied onto split children or marked supports
    split_ids = {c_auth.claim_id, c_redis.claim_id, c_perf.claim_id}
    assert not any(link.claim_id in split_ids for link in state1.evidence_links)
    for ch in (c_auth, c_redis, c_perf):
        cat_key = ch.contribution_category or DEFAULT_SCOPE_CATEGORY
        skey = scope_key(proj_id, cat_key, ch.contribution_scope)
        attr = state1.attribution_assessments[skey]
        assert attr.state == "inconclusive"
        assert attr.implementation_only_link_ids == []

    # Example B checks (shared vs individual isolated cleanly; attribution stays inconclusive)
    c_design = by_text["Designed authentication middleware with teammates"]
    c_cache = by_text["independently implemented the Redis session cache"]
    orig_b_id = orig_by_raw[bullet_b].original_claim_id
    assert c_design.original_claim_id == orig_b_id
    assert c_cache.original_claim_id == orig_b_id
    assert c_design.contribution_category == "design"
    assert c_design.participation_mode == "shared"
    assert c_cache.contribution_category == "implementation"
    assert c_cache.participation_mode == "individual"
    assert c_cache.candidate_specific_attribution == "independently implemented the Redis session cache"
    assert c_design.upstream_state == "unclear"
    assert c_cache.upstream_state == "unclear"
    for ch in (c_design, c_cache):
        cat_key = ch.contribution_category or DEFAULT_SCOPE_CATEGORY
        skey = scope_key(proj_id, cat_key, ch.contribution_scope)
        assert state1.attribution_assessments[skey].state == "inconclusive"

    # Unsplit non-compound verified claim preserves original claim_id, verified state, and link
    c_single_c = by_text[bullet_c]
    assert c_single_c.claim_id == single_c_id
    assert c_single_c.upstream_state == "verified"
    assert any(link.claim_id == single_c_id for link in state1.evidence_links)

    # Duplicate across compound bullets preserved as 1 atom for "implemented Redis caching"
    c_rate = by_text["added rate limiting"]
    assert c_rate.original_claim_id == orig_by_raw[bullet_d].original_claim_id
    assert [c for c in state1.atomic_claims if c.claim_text.lower() == "implemented redis caching"] == [c_redis]


def test_stage3a2c_compound_children_cross_turn_routing_isolation(tmp_path: Path) -> None:
    """Verify QT-7 targets route cleanly to the matching split child while ambiguous/QT-6 turns stay isolated."""
    from ai_interviewer.judgment.levels import resolve_ownership_turn_target

    repo_dir = tmp_path / "r_split"
    _init_git_repo(repo_dir, {"src/core.py": "def run():\n    return 1\n"})
    proj_id = "proj_route_split"
    bullet_a = "Built the authentication API, implemented Redis caching, and achieved 10x query throughput."
    ans_1 = "I implemented Redis caching using TTL-bounded hash keys and write-through invalidation."
    ans_2 = "I handled the core request wrapper."
    ans_3 = "Initially it was a single Flask file before we split out auth and cache services."
    val_ctx = ValidationContext(
        repo_paths={"r_split": repo_dir},
        resume_text=bullet_a,
        answers={1: ans_1, 2: ans_2, 3: ans_3},
    )
    ledger = EvidenceLedger()
    for tidx, quote in ((1, ans_1), (2, ans_2), (3, ans_3)):
        ev_ans = EvidenceItem(
            evidence_id=f"ev_ans_{tidx}",
            source_type="answer",
            polarity="supports",
            strength="moderate",
            strength_rule_id="TEST",
            target=("turn", f"t{tidx}"),
            area="ownership",
            level=2,
            anchors=[AnswerAnchor(turn=tidx, quote=quote)],
            produced_by="test",
            turn_index=tidx,
            grounding=_grounding(f"t{tidx}"),
        )
        assert ledger.append(ev_ans, val_ctx)

    proj = Project(
        project_id=proj_id,
        name="SplitRouteApp",
        source_span=(0, 13),
        match_status="matched",
        repo_name="r_split",
        build_status="success",
    )
    matched = MatchedProjectRecord(
        project=proj,
        extracted=ExtractedProjectRecord(
            project_id=proj_id,
            raw_title="SplitRouteApp",
            unique_name="SplitRouteApp",
            source_span=(0, 13),
            start_line=1,
            end_line=2,
            section_type="projects",
            bullets=(
                ResumeBulletSpan(
                    text=bullet_a,
                    quote=bullet_a,
                    start_char=0,
                    end_char=len(bullet_a),
                    start_line=1,
                    end_line=1,
                    anchor_valid=True,
                ),
            ),
            extraction_source="deterministic_fallback",
        ),
    )
    parent_clm_id = "clm_parent_route"
    c_parent = ResumeClaim(
        claim_id=parent_clm_id,
        project_id=proj_id,
        quote=bullet_a,
        claim_type="feature",
        state="unclear",
        evidence_ids=[],
        reason_code="unverified",
    )
    ver = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=proj,
                repo_name="r_split",
                match_status="matched",
                claims=(c_parent,),
                claim_records=(
                    VerifiedClaimRecord(
                        claim=c_parent,
                        parent_bullet_text=bullet_a,
                        parent_bullet_quote=bullet_a,
                        atomized_via="fallback",
                        mt03_label="inconclusive",
                        selected_excerpt_id=None,
                        evidence_items=(),
                        anchor_valid=True,
                    ),
                ),
                evidence_items=(),
                mt02_calls_made=0,
                mt02_fallback_count=1,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={proj_id: (c_parent,)},
        ledger=ledger,
        total_mt02_calls=0,
        total_mt03_calls=0,
    )

    engine = JudgmentEngine()
    state = engine.initialize_session(
        matched_records=[matched],
        verification=ver,
        extraction=None,
        ranking=None,
        profiles={},
        ledger=ledger,
        validation_context=val_ctx,
        question_pool=None,
    )
    assert len(state.atomic_claims) == 3
    by_text = {c.claim_text: c for c in state.atomic_claims}
    auth_claim = by_text["Built the authentication API"]
    redis_claim = by_text["implemented Redis caching"]
    perf_claim = by_text["achieved 10x query throughput"]

    # Turn 1: QT-7 specifically probing 'redis' routes ONLY to redis_claim
    fact_redis = ExpectedFact(
        fact_id="f_redis_how",
        text="Implementation details and mechanism of Redis caching in SplitRouteApp.",
        anchors=[ResumeAnchor(quote=bullet_a)],
        required=True,
    )
    state.fact_roles_by_id["f_redis_how"] = "QT-7:claim_setup"
    state.template_by_pq_id["pq_1"] = "QT-7"
    turn_redis = TurnEvaluationRecord(
        turn_index=1,
        asked_record=_make_asked_record(
            turn_index=1,
            asked_text="How did you implement Redis caching in SplitRouteApp?",
            project_id=proj_id,
            mapped_area="ownership",
            mapped_level=2,
            facts=[fact_redis],
        ),
        candidate_answer=ans_1,
        answer_status="answered",
        evaluation=Evaluation(
            fact_results=[FactResult(fact_id="f_redis_how", status="covered")],
            specificity="specific_correct",
            demonstrated=["f_redis_how"],
            feedback=FeedbackContent(assessment="Explained TTL and invalidation mechanics.", follow_up=None),
        ),
        evidence_ids=["ev_ans_1"],
        matched_targets=[proj_id, "redis", parent_clm_id],
    )

    resolved_clm, _cat, _scope, _mode, err = resolve_ownership_turn_target(state, turn_redis)
    assert err is None
    assert resolved_clm is not None
    assert resolved_clm.claim_id == redis_claim.claim_id

    links_1 = engine.record_turn_evaluation(
        state,
        turn_redis,
        ledger=ledger,
        validation_context=val_ctx,
    )
    redis_proc = state.contribution_assessments[
        scope_key(proj_id, "implementation", redis_claim.contribution_scope)
    ]
    auth_proc = state.contribution_assessments[
        scope_key(proj_id, "implementation", auth_claim.contribution_scope)
    ]
    perf_proc = state.contribution_assessments[
        scope_key(proj_id, DEFAULT_SCOPE_CATEGORY, perf_claim.contribution_scope)
    ]
    assert redis_proc.level_2_how.status == "demonstrated"
    assert auth_proc.level_2_how.status == "not_assessed"
    assert perf_proc.level_2_how.status == "not_assessed"
    assert links_1 and any(
        link.claim_id == redis_claim.claim_id
        and link.contribution_scope == redis_claim.contribution_scope
        and link.proposition_id == redis_claim.proposition_id
        for link in links_1
    )

    # Turn 2: Ambiguous QT-5 turn without disambiguating signal stays unassigned
    fact_ambig = ExpectedFact(
        fact_id="f_ambig_l1",
        text="Which exact module changes in core.py were your own contribution?",
        anchors=[CodeAnchor(repo="r_split", path="src/core.py", start_line=1, end_line=2)],
        required=True,
    )
    state.fact_roles_by_id["f_ambig_l1"] = "QT-5:commit_problem"
    state.template_by_pq_id["pq_2"] = "QT-5"
    turn_ambig = TurnEvaluationRecord(
        turn_index=2,
        asked_record=_make_asked_record(
            turn_index=2,
            asked_text="In core.py, what part of SplitRouteApp did you contribute?",
            project_id=proj_id,
            mapped_area="ownership",
            mapped_level=1,
            facts=[fact_ambig],
        ),
        candidate_answer=ans_2,
        answer_status="answered",
        evaluation=Evaluation(
            fact_results=[FactResult(fact_id="f_ambig_l1", status="covered")],
            specificity="specific_correct",
            demonstrated=["f_ambig_l1"],
            feedback=FeedbackContent(assessment="Clear statement.", follow_up=None),
        ),
        evidence_ids=["ev_ans_2"],
        matched_targets=[proj_id, "src/core.py"],
    )
    links_2 = engine.record_turn_evaluation(
        state,
        turn_ambig,
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert 2 in state.unassigned_turn_evaluations
    assert resolve_ownership_turn_target(state, turn_ambig)[4] == "ambiguous_claim_scope_target"
    assert links_2 and all(link.claim_id is None for link in links_2)
    assert auth_proc.level_1_what.status == "not_assessed"
    assert perf_proc.level_1_what.status == "not_assessed"

    # Turn 3: Project-wide QT-6 stays project-level without corrupting any split child
    fact_qt6 = ExpectedFact(
        fact_id="f_qt6_hist",
        text="What the initial version of SplitRouteApp looked like before major changes.",
        anchors=[],
        required=True,
    )
    state.fact_roles_by_id["f_qt6_hist"] = "QT-6:initial_scope"
    state.template_by_pq_id["pq_3"] = "QT-6"
    turn_qt6 = TurnEvaluationRecord(
        turn_index=3,
        asked_record=_make_asked_record(
            turn_index=3,
            asked_text="What did the initial version of SplitRouteApp support?",
            project_id=proj_id,
            mapped_area="ownership",
            mapped_level=1,
            facts=[fact_qt6],
        ),
        candidate_answer=ans_3,
        answer_status="answered",
        evaluation=Evaluation(
            fact_results=[FactResult(fact_id="f_qt6_hist", status="covered")],
            specificity="specific_correct",
            demonstrated=["f_qt6_hist"],
            feedback=FeedbackContent(assessment="Described initial version.", follow_up=None),
        ),
        evidence_ids=["ev_ans_3"],
        matched_targets=[proj_id],
    )
    resolved_qt6, _cat6, _scope6, _mode6, err_qt6 = resolve_ownership_turn_target(state, turn_qt6)
    assert resolved_qt6 is None and err_qt6 is None
    engine.record_turn_evaluation(
        state,
        turn_qt6,
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert state.contribution_assessments[
        scope_key(proj_id, "implementation", auth_claim.contribution_scope)
    ].level_1_what.status == "not_assessed"
    assert state.contribution_assessments[
        scope_key(proj_id, "implementation", redis_claim.contribution_scope)
    ].level_1_what.status == "not_assessed"
    assert state.contribution_assessments[
        scope_key(proj_id, DEFAULT_SCOPE_CATEGORY, perf_claim.contribution_scope)
    ].level_1_what.status == "not_assessed"
    assert state.contribution_assessments[
        scope_key(proj_id, "implementation", auth_claim.contribution_scope)
    ].level_4_historical_evolution.status == "not_assessed"


def test_stage3a2c_clarification_idempotency_superseding_provenance_and_conflicts(
    tmp_path: Path,
) -> None:
    """Verify Stage 3A-2C-1B B-20/B-21/D3 clarification idempotency, superseding isolation, provenance, & conflicts."""
    from ai_interviewer.judgment.levels import _get_or_create_scope_assessments
    from ai_interviewer.report_rank.notes_renderer import render_notes

    repo_dir = tmp_path / "r_clar"
    _init_git_repo(repo_dir, {"src/cache.py": "def get_cache():\n    return {}\n"})

    orig_bullet = "Designed the distributed auth architecture with teammates."
    clar_ans_3 = "I personally wrote pytest regression tests for Redis cache failover."
    clar_ans_4 = "Clarified that I handled unit tests across the cache module with teammates."
    conflict_ans_5 = "My teammates implemented the eviction logic while I reviewed the PRs."
    invalid_ans_quote = "I fabricated a completely unrecorded feature."

    val_ctx = ValidationContext(
        repo_paths={"r_clar": repo_dir},
        resume_text=orig_bullet,
        answers={
            3: clar_ans_3,
            4: clar_ans_4,
            5: conflict_ans_5,
        },
    )
    ledger = EvidenceLedger()
    ev_code = EvidenceItem(
        evidence_id="ev_clar_code",
        source_type="code",
        polarity="supports",
        strength="moderate",
        strength_rule_id="D08-CLAIM-CODE-MODERATE",
        target=("project", "p1"),
        area="ownership",
        level=2,
        anchors=[CodeAnchor(repo="r_clar", path="src/cache.py", start_line=1, end_line=2)],
        produced_by="T-3.2/claims.verifier",
    )
    assert ledger.append(ev_code, val_ctx)

    def _build_seed_state() -> tuple[JudgmentSessionState, str, str, str]:
        st = JudgmentSessionState()
        st.projects["p1"] = ProjectAssessmentContext(
            project_id="p1",
            project_name="ClarApp",
            repo_name="r_clar",
            match_status="matched",
            relevance_state="matched_and_relevant",
            build_status="success",
            matched_requirement_count=1,
            total_requirement_count=1,
            verified_fact_count=1,
            evidence_quality_note="Matched repo with clean verification.",
        )
        st.projects["p2"] = ProjectAssessmentContext(
            project_id="p2",
            project_name="OtherApp",
            repo_name=None,
            match_status="unmatched",
            relevance_state="unmatched",
            build_status="unknown",
            evidence_quality_note="Unmatched other project.",
        )
        orig_rec = OriginalClaimRecord(
            original_claim_id="orig_p1_auth",
            project_id="p1",
            source_origin="candidate_resume",
            raw_text=orig_bullet,
            source_anchor=ResumeAnchor(quote=orig_bullet),
            created_turn=0,
            decomposition_method="deterministic_fallback",
        )
        st.original_claims.append(orig_rec)

        old_scope = build_deterministic_contribution_scope(
            project_id="p1",
            claim_id="clm_old_auth",
            proposition_id="prop_old_auth",
            claim_text=orig_bullet,
            repo_name="r_clar",
        )
        old_claim = AtomicClaimRecord(
            claim_id="clm_old_auth",
            parent_claim_id="orig_p1_auth",
            original_claim_id="orig_p1_auth",
            project_id="p1",
            proposition_id="prop_old_auth",
            claim_text=orig_bullet,
            claim_type="feature",
            contribution_category="design",
            contribution_scope=old_scope,
            participation_mode="shared",
            candidate_specific_attribution=None,
            supersedes_claim_id=None,
            active=True,
            decomposition_validated=True,
            upstream_state="verified",
        )
        unrelated_scope = build_deterministic_contribution_scope(
            project_id="p1",
            claim_id="clm_unrelated",
            proposition_id="prop_unrelated",
            claim_text="Built background cron runner",
            repo_name="r_clar",
        )
        unrelated_claim = AtomicClaimRecord(
            claim_id="clm_unrelated",
            parent_claim_id="orig_p1_cron",
            original_claim_id="orig_p1_cron",
            project_id="p1",
            proposition_id="prop_unrelated",
            claim_text="Built background cron runner",
            claim_type="feature",
            contribution_category="implementation",
            contribution_scope=unrelated_scope,
            participation_mode="unclear",
            candidate_specific_attribution=None,
            supersedes_claim_id=None,
            active=True,
            decomposition_validated=True,
            upstream_state="unclear",
        )
        p2_scope = build_deterministic_contribution_scope(
            project_id="p2",
            claim_id="clm_p2",
            proposition_id="prop_p2",
            claim_text="Built analytics ETL",
            repo_name=None,
        )
        p2_claim = AtomicClaimRecord(
            claim_id="clm_p2",
            parent_claim_id="orig_p2",
            original_claim_id="orig_p2",
            project_id="p2",
            proposition_id="prop_p2",
            claim_text="Built analytics ETL",
            claim_type="feature",
            contribution_category="implementation",
            contribution_scope=p2_scope,
            participation_mode="unclear",
            candidate_specific_attribution=None,
            supersedes_claim_id=None,
            active=True,
            decomposition_validated=True,
            upstream_state="unclear",
        )
        st.atomic_claims.extend([old_claim, unrelated_claim, p2_claim])

        old_proc, old_attr = _get_or_create_scope_assessments(
            st,
            project_id="p1",
            contribution_category="design",
            contribution_scope=old_scope,
            participation_mode="shared",
            claim_id=old_claim.claim_id,
        )
        old_key = scope_key("p1", "design", old_scope)
        st.contribution_assessments[old_key] = old_proc.model_copy(
            update={
                "level_1_what": old_proc.level_1_what.model_copy(
                    update={"status": "demonstrated", "null_reason": None}
                ),
                "uncapped_level": 1,
                "demonstrated_process_level": 1,
                "null_reason": None,
            }
        )
        code_prov = register_evidence_provenance(
            st,
            anchor=CodeAnchor(repo="r_clar", path="src/cache.py", start_line=1, end_line=2),
            evidence_id="ev_clar_code",
            origin_entity="p1:ev_clar_code:a0",
            validation_context=val_ctx,
            claim_id=old_claim.claim_id,
        )
        hist_link = append_unique_link(
            st,
            build_evidence_claim_link(
                code_prov,
                evidence_id="ev_clar_code",
                claim_id=old_claim.claim_id,
                project_id="p1",
                contribution_category="design",
                contribution_scope=old_scope,
                proposition_id="prop_old_auth",
                dimension="attribution_confidence",
                epistemic_capability="component_existence",
                validation_method="test_seed",
                rationale="Historical link on prior claim.",
            ),
        )
        st.attribution_assessments[old_key] = old_attr.model_copy(
            update={"implementation_only_link_ids": [hist_link.link_id]}
        )

        _get_or_create_scope_assessments(
            st,
            project_id="p1",
            contribution_category="implementation",
            contribution_scope=unrelated_scope,
            participation_mode="unclear",
            claim_id=unrelated_claim.claim_id,
        )
        _get_or_create_scope_assessments(
            st,
            project_id="p2",
            contribution_category="implementation",
            contribution_scope=p2_scope,
            participation_mode="unclear",
            claim_id=p2_claim.claim_id,
        )
        return st, old_scope, unrelated_scope, p2_scope

    # --- Determinism check: build and execute same sequence twice ---
    st1, old_scope, unrelated_scope, p2_scope = _build_seed_state()
    st2, _, _, _ = _build_seed_state()

    anchor_valid_3 = AnswerAnchor(turn=3, quote=clar_ans_3)

    # Without updated_scope: records event cleanly without fabricating superseding claim
    ev_no_scope = record_clarification_event(
        st1,
        project_id="p1",
        target_claim_id="clm_old_auth",
        turn_index=2,
        trigger="ambiguous_scope",
        neutral_prompt_text="Can you clarify which part you owned?",
        clarification_text="Still checking notes on auth scope.",
        resolution_status="insufficient_answer",
        rationale="Initial clarification did not narrow scope.",
        updated_scope=None,
    )
    assert len(st1.clarification_events) == 1
    assert len(st1.atomic_claims) == 3
    assert st1.atomic_claims[0].active is True

    # Test 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12:
    # Superseding event with valid Anchor + Stage 3A-2A reclassification + replay idempotency
    for target_state in (st1, st2):
        # Process twice cleanly to verify idempotency (#1, #2)
        for _ in range(2):
            ev_sup = record_clarification_event(
                target_state,
                project_id="p1",
                target_claim_id="clm_old_auth",
                turn_index=3,
                trigger="broader_than_evidenced",
                neutral_prompt_text="Which concrete part of the project did you work on?",
                clarification_text=clar_ans_3,
                resolution_status="resolved_scoped_down",
                rationale="Candidate scoped contribution down to pytest regression tests.",
                clarification_anchor=anchor_valid_3,
                updated_scope="redis_cache_regression_tests",
                event_id="clar_explicit_t3",
                validation_context=val_ctx,
            )

    # Assert #16 deterministic equality across st2 run vs first pass
    ev1_t3 = [e for e in st1.clarification_events if e.event_id == "clar_explicit_t3"]
    ev2_t3 = [e for e in st2.clarification_events if e.event_id == "clar_explicit_t3"]
    assert len(ev1_t3) == 1 and ev1_t3 == ev2_t3  # #1: processed twice -> 1 event

    # #2: No duplicate superseding claim created
    sup_claims_1 = [c for c in st1.atomic_claims if c.supersedes_claim_id == "clm_old_auth"]
    sup_claims_2 = [c for c in st2.atomic_claims if c.supersedes_claim_id == "clm_old_auth"]
    assert len(sup_claims_1) == 1
    assert sup_claims_1 == sup_claims_2  # #6, #16: deterministic IDs & propositions
    new_clm = sup_claims_1[0]
    assert new_clm.claim_id != "clm_old_auth"
    assert new_clm.proposition_id != "prop_old_auth"
    assert new_clm.contribution_scope.startswith("redis_cache_regression_tests#")
    assert new_clm.contribution_scope != "redis_cache_regression_tests"

    # #4 & #5: Original claim unchanged; previous atomic claim retained & marked inactive
    assert len(st1.original_claims) == 1
    assert st1.original_claims[0].raw_text == orig_bullet
    old_clm_after = next(c for c in st1.atomic_claims if c.claim_id == "clm_old_auth")
    assert old_clm_after.active is False
    assert old_clm_after.upstream_state == "verified"

    # #7 & #8: Stage 3A-2A reclassified category & participation_mode, NEVER inheriting old verified state
    assert new_clm.contribution_category == "testing"  # reclassified from "design" -> "testing"
    assert new_clm.participation_mode == "individual"  # reclassified from "shared" -> "individual"
    assert new_clm.candidate_specific_attribution == clar_ans_3.rstrip(".")
    assert new_clm.upstream_state == "unclear"  # NEVER inherited old verified state

    # #9 & #10: Separate assessments initialized cleanly; historical assessments untouched
    old_key = scope_key("p1", "design", old_scope)
    new_key = scope_key("p1", "testing", new_clm.contribution_scope)
    assert new_key != old_key
    new_proc = st1.contribution_assessments[new_key]
    new_attr = st1.attribution_assessments[new_key]
    assert new_proc.demonstrated_process_level == 0
    assert new_proc.null_reason == "not_assessed"
    assert new_attr.state == "inconclusive"
    assert new_attr.corroboration_candidate_link_ids == []

    hist_proc = st1.contribution_assessments[old_key]
    hist_attr = st1.attribution_assessments[old_key]
    assert hist_proc.demonstrated_process_level == 1
    assert hist_proc.level_1_what.status == "demonstrated"
    assert len(hist_attr.implementation_only_link_ids) == 1

    # #11 & #12: Clarification anchor tracked strictly as self_reported_only, never corroboration
    clar_provs = [
        p for p in st1.provenance_records.values() if p.source_origin == "candidate_clarification"
    ]
    assert len(clar_provs) == 1
    cprov = clar_provs[0]
    assert cprov.structural_valid is True
    assert cprov.independence_status == "self_reported_only"
    assert new_clm.claim_id in cprov.reused_across_claim_ids
    clar_links = [l for l in st1.evidence_links if l.provenance_id == cprov.provenance_id]
    assert len(clar_links) == 1
    assert clar_links[0].claim_id == new_clm.claim_id
    assert clar_links[0].independence_status == "self_reported_only"
    assert clar_links[0].link_id in new_attr.derived_or_self_only_link_ids
    assert clar_links[0].link_id not in new_attr.corroboration_candidate_link_ids
    assert new_attr.state == "inconclusive"

    # Also verify ambiguous clarification preserves contribution_category=None & participation_mode="unclear" (#7)
    record_clarification_event(
        st1,
        project_id="p1",
        target_claim_id=new_clm.claim_id,
        turn_index=4,
        trigger="candidate_correction",
        neutral_prompt_text="Anything else to add?",
        clarification_text="Worked on the module telemetry and metrics outcomes.",
        resolution_status="resolved_consistent",
        rationale="Ambiguous wording preserves None/unclear.",
        updated_scope="module_metrics",
    )
    ambig_sup = next(c for c in st1.atomic_claims if c.supersedes_claim_id == new_clm.claim_id)
    assert ambig_sup.contribution_category is None
    assert ambig_sup.participation_mode == "unclear"
    assert ambig_sup.upstream_state == "unclear"

    # #3: Conflicting operation on same event_id rejected explicitly without overwriting history
    with pytest.raises(ValueError, match="Conflicting clarification event content"):
        record_clarification_event(
            st1,
            project_id="p1",
            target_claim_id="clm_old_auth",
            turn_index=3,
            trigger="broader_than_evidenced",
            neutral_prompt_text="Which concrete part of the project did you work on?",
            clarification_text="Different conflicting clarification wording.",
            resolution_status="resolved_scoped_down",
            rationale="Attempted overwrite.",
            clarification_anchor=anchor_valid_3,
            updated_scope="redis_cache_regression_tests",
            event_id="clar_explicit_t3",
            validation_context=val_ctx,
        )
    assert len([e for e in st1.clarification_events if e.event_id == "clar_explicit_t3"]) == 1

    # #13: Invalid clarification anchor creates NO provenance / link while preserving event text
    prov_count_before = len(st1.provenance_records)
    link_count_before = len(st1.evidence_links)
    ev_invalid_anc = record_clarification_event(
        st1,
        project_id="p1",
        target_claim_id="clm_unrelated",
        turn_index=4,
        trigger="apparent_conflict",
        neutral_prompt_text="Clarify cron runner scope.",
        clarification_text="Unvalidated anchor quote statement.",
        resolution_status="insufficient_answer",
        rationale="Testing invalid anchor resilience.",
        clarification_anchor=AnswerAnchor(turn=9, quote=invalid_ans_quote),
        validation_context=val_ctx,
    )
    assert ev_invalid_anc in st1.clarification_events
    assert ev_invalid_anc.clarification_text == "Unvalidated anchor quote statement."
    assert len(st1.provenance_records) == prov_count_before
    assert len(st1.evidence_links) == link_count_before

    # #14 & #15: Unresolved material conflict isolates strictly to affected scope + renders in snapshot & notes
    ev_conflict = record_clarification_event(
        st1,
        project_id="p1",
        target_claim_id=new_clm.claim_id,
        turn_index=5,
        trigger="apparent_conflict",
        neutral_prompt_text="Clarify PR review vs implementation responsibility.",
        clarification_text=conflict_ans_5,
        resolution_status="unresolved_material_conflict",
        rationale="Conflicting responsibility accounts preserved.",
        clarification_anchor=AnswerAnchor(turn=5, quote=conflict_ans_5),
        validation_context=val_ctx,
    )
    assert ev_conflict.prior_statement_ref == new_clm.claim_text
    assert ev_conflict.prior_anchor == ResumeAnchor(quote=orig_bullet)
    assert ev_conflict.clarification_anchor == AnswerAnchor(turn=5, quote=conflict_ans_5)

    affected_attr = st1.attribution_assessments[new_key]
    assert affected_attr.state == "inconclusive"
    assert affected_attr.sufficiency_status == "unresolved_conflict"
    assert affected_attr.null_or_inconclusive_reason == "unresolved_material_conflict"
    assert ev_conflict.event_id in affected_attr.unresolved_conflict_ids

    # Unrelated scopes and projects MUST stay clean (#14)
    unrelated_attr = st1.attribution_assessments[scope_key("p1", "implementation", unrelated_scope)]
    p2_attr = st1.attribution_assessments[scope_key("p2", "implementation", p2_scope)]
    assert unrelated_attr.unresolved_conflict_ids == []
    assert unrelated_attr.sufficiency_status == "insufficient_or_open"
    assert p2_attr.unresolved_conflict_ids == []
    assert hist_attr.unresolved_conflict_ids == []

    # #15: Snapshot and notes expose unresolved clarification conflict in unclear (never contradicted / Not Author)
    engine = JudgmentEngine()
    snap = engine.snapshot(st1)
    assert any("Unresolved conflict in p1" in item for item in snap.unclear_entries)
    assert any(
        entry.dimension == "clarification" and entry.bucket == "unclear"
        for entry in snap.note_entries
    )
    assert snap.contradicted_entries == []

    notes_res = render_notes(
        snapshot=snap,
        ledger=ledger,
        validation_context=val_ctx,
        has_answered_turn=True,
    )
    assert any("Unresolved conflict in p1" in item["text"] for item in notes_res.notes["unclear"])
    assert notes_res.notes["contradicted"] == []

    final = engine.finalize_judgment(st1)
    assert final.verdict.verdict == "Inconclusive"
    assert final.not_author_gate_enabled is False
    assert final.ownership_aggregation.external_ownership_level is None


def test_stage3a2c_duplicate_clauses_across_different_bullets_preserve_parents(
    tmp_path: Path,
) -> None:
    """Verify duplicate clause deduplication across distinct resume bullets retains all OriginalClaimRecords & parent provenance."""
    repo_dir = tmp_path / "r_dup_parents"
    _init_git_repo(
        repo_dir,
        {
            "src/auth.py": "def login():\n    return True\n",
            "src/limiter.py": "def check_rate():\n    return True\n",
        },
    )
    proj_id = "proj_dup_parents"
    b1 = "Built the authentication API and implemented Redis caching."
    b2 = "Implemented Redis caching and added rate limiting."
    val_ctx = ValidationContext(repo_paths={"r_dup_parents": repo_dir}, resume_text=f"{b1}\n{b2}")

    ledger = EvidenceLedger()
    ev_1 = EvidenceItem(
        evidence_id="ev_dup_b1",
        source_type="code",
        polarity="supports",
        strength="moderate",
        strength_rule_id="D08-CLAIM-CODE-MODERATE",
        target=("project", proj_id),
        area="ownership",
        level=2,
        anchors=[CodeAnchor(repo="r_dup_parents", path="src/auth.py", start_line=1, end_line=2)],
        produced_by="T-3.2/claims.verifier",
    )
    ev_2 = EvidenceItem(
        evidence_id="ev_dup_b2",
        source_type="code",
        polarity="supports",
        strength="moderate",
        strength_rule_id="D08-CLAIM-CODE-MODERATE",
        target=("project", proj_id),
        area="ownership",
        level=2,
        anchors=[CodeAnchor(repo="r_dup_parents", path="src/limiter.py", start_line=1, end_line=2)],
        produced_by="T-3.2/claims.verifier",
    )
    assert ledger.append(ev_1, val_ctx)
    assert ledger.append(ev_2, val_ctx)

    proj = Project(
        project_id=proj_id,
        name="DupParentApp",
        source_span=(0, 12),
        match_status="matched",
        repo_name="r_dup_parents",
        build_status="success",
    )
    matched = MatchedProjectRecord(
        project=proj,
        extracted=ExtractedProjectRecord(
            project_id=proj_id,
            raw_title="DupParentApp",
            unique_name="DupParentApp",
            source_span=(0, 12),
            start_line=1,
            end_line=3,
            section_type="projects",
            bullets=(
                ResumeBulletSpan(text=b1, quote=b1, start_char=0, end_char=len(b1), start_line=1, end_line=1, anchor_valid=True),
                ResumeBulletSpan(text=b2, quote=b2, start_char=0, end_char=len(b2), start_line=2, end_line=2, anchor_valid=True),
            ),
            extraction_source="deterministic_fallback",
        ),
    )
    c1 = ResumeClaim(claim_id="clm_b1_parent", project_id=proj_id, quote=b1, claim_type="feature", state="verified", evidence_ids=[ev_1.evidence_id], reason_code="verified")
    c2 = ResumeClaim(claim_id="clm_b2_parent", project_id=proj_id, quote=b2, claim_type="feature", state="verified", evidence_ids=[ev_2.evidence_id], reason_code="verified")
    ver = ClaimsVerificationResult(
        projects=(
            ProjectVerificationResult(
                project=proj,
                repo_name="r_dup_parents",
                match_status="matched",
                claims=(c1, c2),
                claim_records=(
                    VerifiedClaimRecord(claim=c1, parent_bullet_text=b1, parent_bullet_quote=b1, atomized_via="fallback", mt03_label="supports", selected_excerpt_id="ex1", evidence_items=(ev_1,), anchor_valid=True),
                    VerifiedClaimRecord(claim=c2, parent_bullet_text=b2, parent_bullet_quote=b2, atomized_via="fallback", mt03_label="supports", selected_excerpt_id="ex2", evidence_items=(ev_2,), anchor_valid=True),
                ),
                evidence_items=(ev_1, ev_2),
                mt02_calls_made=0,
                mt02_fallback_count=2,
                mt03_calls_made=0,
                mt03_fallback_count=0,
                truncated=False,
            ),
        ),
        claims_by_project={proj_id: (c1, c2)},
        ledger=ledger,
        total_mt02_calls=0,
        total_mt03_calls=0,
    )

    state = JudgmentSessionState()
    initialize_claims_and_contexts(
        state,
        matched_records=[matched],
        verification=ver,
        ranking=None,
        profiles={},
        ledger=ledger,
        validation_context=val_ctx,
    )

    # Both OriginalClaimRecords are preserved untouched
    assert len(state.original_claims) == 2
    orig_by_text = {o.raw_text: o.original_claim_id for o in state.original_claims}
    assert set(orig_by_text.keys()) == {b1, b2}
    orig_1 = orig_by_text[b1]
    orig_2 = orig_by_text[b2]
    assert orig_1 != orig_2

    # Deduplicated atoms: "Built the authentication API" (orig_1), "implemented Redis caching" (once),
    # and "added rate limiting" (orig_2)
    assert len(state.atomic_claims) == 3
    atoms_by_lower = {c.claim_text.lower(): c for c in state.atomic_claims}
    assert atoms_by_lower["built the authentication api"].original_claim_id == orig_1
    assert atoms_by_lower["added rate limiting"].original_claim_id == orig_2
    assert len([c for c in state.atomic_claims if c.claim_text.lower() == "implemented redis caching"]) == 1

    # Both parents retain their respective ledger evidence provenance links
    provs_by_ev = {p.evidence_id: p for p in state.provenance_records.values() if p.evidence_id}
    assert orig_1 in provs_by_ev[ev_1.evidence_id].reused_across_claim_ids
    assert orig_2 in provs_by_ev[ev_2.evidence_id].reused_across_claim_ids


def test_qt8_job_fit_routing_respects_authoritative_route_and_rejects_drift(tmp_path: Path) -> None:
    """QT-8 resolves job_fit even on MT-06 area drift; non-QT-8 and invalid req IDs are rejected."""
    repo_dir = tmp_path / "repo_jf"
    _init_git_repo(repo_dir, {"app.py": "import sqlite3\ndef run():\n    return sqlite3.connect(':memory:')\n"})

    req_sql = JobRequirement(
        req_id="req_sql",
        text="SQLite persistence",
        jd_quote="SQLite persistence",
        assessable=True,
        skills=["sqlite"],
    )
    extraction = JDExtractionResult(
        requirements=(req_sql,),
        extraction_source="deterministic_fallback",
        mt04_calls_made=0,
        mt04_fallback_used=False,
        mt04_error_reason=None,
        has_requirements_heading=True,
        jd_status="ok",
        jd_truncated=False,
        skipped_unassessable_quotes=(),
        skipped_ungrounded_quotes=(),
        injection_detected=False,
        injection_signals=(),
    )
    matched = MatchedProjectRecord(
        project=Project(
            project_id="p_jf",
            name="App",
            source_span=(0, 10),
            repo_name="repo_jf",
            match_status="matched",
            build_status="success",
        ),
        extracted=ExtractedProjectRecord(
            project_id="p_jf",
            raw_title="App",
            unique_name="App",
            source_span=(0, 10),
            start_line=1,
            end_line=2,
            section_type="projects",
            bullets=(),
            extraction_source="deterministic_fallback",
        ),
    )
    ranking = RelevanceRankingResult(
        relevance_records=(
            ProjectRelevanceRecord(
                project_id="p_jf",
                project_name="App",
                repo_name="repo_jf",
                match_status="matched",
                relevance_score=1.0,
                relevance_rank=1,
                matched_requirement_count=1,
                total_requirement_count=1,
                verified_fact_count=1,
                has_code_facts=True,
                has_build_facts=False,
                status_note="sql matched",
                requirement_matches=(
                    RequirementMatchDetail(
                        req_id="req_sql",
                        requirement="SQLite persistence",
                        jd_quote="SQLite persistence",
                        matched=True,
                        coverage=1.0,
                        matched_fact_descriptions=("app.py",),
                        anchors=(CodeAnchor(repo="repo_jf", path="app.py", start_line=1, end_line=3),),
                    ),
                ),
            ),
        ),
        ordered_projects=(matched,),
        records_by_project={},
        requirements=extraction.requirements,
    )
    val_ctx = ValidationContext(
        repo_paths={"repo_jf": repo_dir},
        jd_text="SQLite persistence",
        answers={
            1: "Used sqlite3 in app.py to persist records cleanly.",
            2: "Used sqlite3 in app.py with parameterized queries.",
            3: "run connects to an in-memory sqlite database.",
            4: "We used custom binary storage.",
        },
    )
    ledger = EvidenceLedger()
    engine = JudgmentEngine()

    def _make_state_and_ev(turn_idx: int, fact_id: str, quote: str) -> tuple[JudgmentSessionState, str]:
        st = engine.initialize_session(
            matched_records=[matched],
            verification=None,
            extraction=extraction,
            ranking=ranking,
            profiles={},
            ledger=ledger,
            validation_context=val_ctx,
        )
        st.template_by_pq_id["pq_qt8"] = "QT-8"
        st.template_by_pq_id["pq_qt1"] = "QT-1"
        st.fact_roles_by_id[fact_id] = "QT-8:job_fit"
        ev = EvidenceItem(
            evidence_id=f"ev_jf_{turn_idx}",
            source_type="answer",
            polarity="supports",
            strength="moderate",
            strength_rule_id="TEST",
            target=("turn", f"t{turn_idx}:{fact_id}"),
            area="job_fit",
            level=2,
            anchors=[
                AnswerAnchor(turn=turn_idx, quote=quote),
                CodeAnchor(repo="repo_jf", path="app.py", start_line=1, end_line=3),
            ],
            produced_by="grader",
            turn_index=turn_idx,
            grounding=_grounding(fact_id),
        )
        assert ledger.append(ev, val_ctx)
        return st, ev.evidence_id

    # 1. QT-8 suggested question with correct MT-06 classification
    st1, ev1 = _make_state_and_ev(1, "f_jf_1", "Used sqlite3 in app.py to persist records cleanly.")
    asked1 = _make_asked_record(
        turn_index=1,
        asked_text="Where did you apply SQLite persistence?",
        project_id="p_jf",
        mapped_area="job_fit",
        mapped_level=2,
        facts=[ExpectedFact(fact_id="f_jf_1", text="Explains SQLite usage in app.py", anchors=[CodeAnchor(repo="repo_jf", path="app.py", start_line=1, end_line=3)], required=True, grounding=_grounding("f_jf_1"))],
    ).model_copy(update={"matched_pq_id": "pq_qt8", "matched_targets": ["req_sql"]})
    engine.record_turn_evaluation(
        st1,
        TurnEvaluationRecord(
            turn_index=1,
            asked_record=asked1,
            candidate_answer="Used sqlite3 in app.py to persist records cleanly.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_jf_1", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_jf_1"],
                feedback=FeedbackContent(assessment="Covered", follow_up=None),
            ),
            evaluation_provenance="runtime_declared",
            evidence_ids=[ev1],
            matched_template_id="QT-8",
            matched_targets=["req_sql"],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert st1.job_fit_assessments["req_sql"].assessment_status == "evidenced"

    # 2. QT-8 suggested-modified question with incorrect MT-06 area ("understanding")
    st2, ev2 = _make_state_and_ev(2, "f_jf_2", "Used sqlite3 in app.py with parameterized queries.")
    asked2 = _make_asked_record(
        turn_index=2,
        asked_text="Tell me about your SQLite persistence layer in App.",
        project_id="p_jf",
        mapped_area="understanding",
        mapped_level=2,
        facts=[ExpectedFact(fact_id="f_jf_2", text="Explains SQLite usage in app.py", anchors=[CodeAnchor(repo="repo_jf", path="app.py", start_line=1, end_line=3)], required=True, grounding=_grounding("f_jf_2"))],
    ).model_copy(
        update={
            "source": "suggested_modified",
            "matched_pq_id": "pq_qt8",
            "topic_changed": False,
            "matched_targets": ["req_sql"],
        }
    )
    links2 = engine.record_turn_evaluation(
        st2,
        TurnEvaluationRecord(
            turn_index=2,
            asked_record=asked2,
            candidate_answer="Used sqlite3 in app.py with parameterized queries.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_jf_2", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_jf_2"],
                feedback=FeedbackContent(assessment="Covered", follow_up=None),
            ),
            evaluation_provenance="runtime_declared",
            evidence_ids=[ev2],
            matched_template_id="QT-8",
            matched_targets=["req_sql"],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert st2.job_fit_assessments["req_sql"].assessment_status == "evidenced"
    assert all(lk.dimension == "job_fit" for lk in links2)

    # 3. Non-QT-8 turn (QT-1) incorrectly classified by MT-06 as job_fit -> must NOT update job_fit
    st3, ev3 = _make_state_and_ev(3, "f_u_3", "run connects to an in-memory sqlite database.")
    st3.fact_roles_by_id["f_u_3"] = "QT-1:understanding"
    asked3 = _make_asked_record(
        turn_index=3,
        asked_text="What does run do in App?",
        project_id="p_jf",
        mapped_area="job_fit",
        mapped_level=1,
        facts=[ExpectedFact(fact_id="f_u_3", text="Explains run function", anchors=[CodeAnchor(repo="repo_jf", path="app.py", start_line=1, end_line=3)], required=True, grounding=_grounding("f_u_3"))],
    ).model_copy(
        update={
            "source": "suggested_modified",
            "matched_pq_id": "pq_qt1",
            "topic_changed": False,
        }
    )
    engine.record_turn_evaluation(
        st3,
        TurnEvaluationRecord(
            turn_index=3,
            asked_record=asked3,
            candidate_answer="run connects to an in-memory sqlite database.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_u_3", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_u_3"],
                feedback=FeedbackContent(assessment="Covered", follow_up=None),
            ),
            evaluation_provenance="runtime_declared",
            evidence_ids=[ev3],
            matched_template_id="QT-1",
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert st3.job_fit_assessments["req_sql"].assessment_status == "not_assessed"

    # 4. QT-8 turn with invalid/missing requirement ID and no token match -> unassigned cleanly
    st4, ev4 = _make_state_and_ev(4, "f_jf_4", "We used custom binary storage.")
    asked4 = _make_asked_record(
        turn_index=4,
        asked_text="Where did you apply distributed consensus?",
        project_id="p_jf",
        mapped_area="job_fit",
        mapped_level=2,
        facts=[ExpectedFact(fact_id="f_jf_4", text="Explains storage choice", anchors=[CodeAnchor(repo="repo_jf", path="app.py", start_line=1, end_line=3)], required=True)],
    ).model_copy(update={"matched_pq_id": "pq_qt8", "matched_targets": ["req_nonexistent"]})
    engine.record_turn_evaluation(
        st4,
        TurnEvaluationRecord(
            turn_index=4,
            asked_record=asked4,
            candidate_answer="We used custom binary storage.",
            answer_status="answered",
            evaluation=Evaluation(
                fact_results=[FactResult(fact_id="f_jf_4", status="covered")],
                specificity="specific_correct",
                demonstrated=["f_jf_4"],
                feedback=FeedbackContent(assessment="Covered", follow_up=None),
            ),
            evaluation_provenance="runtime_declared",
            evidence_ids=[ev4],
            matched_template_id="QT-8",
            matched_targets=["req_nonexistent"],
        ),
        ledger=ledger,
        validation_context=val_ctx,
    )
    assert st4.job_fit_assessments["req_sql"].assessment_status == "not_assessed"
    assert 4 in st4.unassigned_turn_evaluations



