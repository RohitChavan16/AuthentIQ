"""Unit tests for all 17 internal AuthentIQ Pydantic v2 domain models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_interviewer.models import (
    AnswerAnchor,
    AreaAssessment,
    AssertionItem,
    BuildAnchor,
    BuildFacts,
    BuildResultInput,
    CodeAnchor,
    CodeSymbol,
    CommitAnchor,
    Evaluation,
    EvidenceItem,
    ExpectedFact,
    FactResult,
    FeedbackContent,
    GitFacts,
    HeuristicRecord,
    InterviewInput,
    JobDescriptionAnchor,
    JobFitScore,
    JobRequirement,
    PlannedQuestion,
    Project,
    RankingEntry,
    RepoInput,
    Repository,
    ResumeAnchor,
    ResumeClaim,
    TierKeys,
    Turn,
    Verdict,
)


def _sample_code_anchor() -> CodeAnchor:
    return CodeAnchor(repo="tlawng-raft", path="src/raft.py", start_line=10, end_line=25)


def _sample_git_facts() -> GitFacts:
    return GitFacts(
        available=True,
        commit_count=14,
        distinct_author_count=1,
        bulk_commit_ratio=0.25,
        path_commits={"src/raft.py": ["a1b2c3d", "e4f5a6b"]},
        author_match=1.0,
        anomalies=[],
    )


def _sample_build_facts() -> BuildFacts:
    return BuildFacts(
        status="success",
        build_exit_code=0,
        run_exit_code=0,
        error_refs=[],
        run_output_ref="run_output.txt:1",
        mapped_paths=["src/raft.py"],
    )


def _sample_evaluation() -> Evaluation:
    return Evaluation(
        fact_results=[FactResult(fact_id="f1", status="covered")],
        specificity="specific_correct",
        demonstrated=["ev_001"],
        assertions=[AssertionItem(text="uses AppendEntries RPC", kind="mechanism")],
        manipulation_flags=[],
        fallback_used=False,
        feedback=FeedbackContent(
            assessment="Accurately described leader election and log replication.",
            follow_up=None,
        ),
    )


def test_valid_construction_of_all_17_core_models() -> None:
    """All 17 documented internal models construct cleanly with valid data."""
    interview_input = InterviewInput(
        mode="copilot",
        resume_text="Built Raft consensus in Python.",
        resume_pdf_path="/data/resume.pdf",
        jd_text="Seeking distributed systems engineer.",
        repos=[
            RepoInput(
                name="tlawng-raft",
                url="https://gitforge.example/u/tlawng-raft",
                path="/data/repos/tlawng-raft",
            )
        ],
        build_results=[
            BuildResultInput(
                repo="tlawng-raft",
                status="success",
                environment="python:3.11",
                build_command="pytest",
                build_exit_code=0,
                build_log_path="/data/build.log",
                run_command="python -m raft",
                run_exit_code=0,
                run_output_path="/data/run_output.txt",
            )
        ],
    )
    assert interview_input.mode == "copilot"

    project = Project(
        project_id="proj_001",
        name="tlawng-raft",
        source_span=(0, 31),
        technologies=["Python", "asyncio"],
        repo_name="tlawng-raft",
        match_score=0.95,
        match_reasons=["exact repo name match"],
        match_status="matched",
        relevance_score=0.9,
        relevance_rank=1,
        build_status="success",
    )
    assert project.match_status == "matched"

    git_facts = _sample_git_facts()
    build_facts = _sample_build_facts()
    repository = Repository(
        repo_name="tlawng-raft",
        file_count=10,
        parsed_file_count=9,
        languages={"python": 9, "markdown": 1},
        limits=["limited_analysis"],
        git=git_facts,
        build=build_facts,
    )
    assert repository.git.commit_count == 14

    symbol = CodeSymbol(
        symbol_id="sym_001",
        repo_name="tlawng-raft",
        path="src/raft.py",
        name="RaftNode",
        kind="class",
        start_line=1,
        end_line=120,
        content_hash="0123456789ab",
        rank_score=0.88,
    )
    assert symbol.end_line == 120

    claim = ResumeClaim(
        claim_id="clm_001",
        project_id="proj_001",
        quote="Built Raft consensus in Python.",
        claim_type="feature",
        state="verified",
        evidence_ids=["ev_001"],
        reason_code="code_and_build_match",
    )
    assert claim.state == "verified"

    req = JobRequirement(
        req_id="req_001",
        text="Implement fault-tolerant distributed state machines",
        jd_quote="Implement fault-tolerant distributed state machines",
        assessable=True,
        skills=["raft", "distributed-systems"],
    )
    assert req.assessable is True

    evidence = EvidenceItem(
        evidence_id="ev_001",
        source_type="code",
        polarity="supports",
        strength="strong",
        strength_rule_id="RULE_OWN_COMMIT",
        target=("project", "proj_001"),
        area="ownership",
        level=2,
        anchors=[
            _sample_code_anchor(),
            CommitAnchor(repo="tlawng-raft", commit="a1b2c3d"),
            BuildAnchor(repo="tlawng-raft", quote="3 passed"),
            AnswerAnchor(turn=1, quote="AppendEntries handles log repair"),
            ResumeAnchor(quote="Built Raft consensus in Python."),
            JobDescriptionAnchor(quote="distributed state machines"),
        ],
        produced_by="evaluator",
        turn_index=1,
    )
    assert len(evidence.anchors) == 6

    question = PlannedQuestion(
        pq_id="pq_001",
        project_id="proj_001",
        area="understanding",
        level=2,
        question_type="how",
        text="Walk me through what happens in tlawng-raft from request_vote to commit.",
        reason="Checks level 2 execution flow across src/raft.py.",
        anchors=[_sample_code_anchor()],
        expected_facts=[
            ExpectedFact(
                fact_id="f1",
                text="Uses AppendEntries RPC for heartbeat and replication",
                anchors=[_sample_code_anchor()],
                required=True,
            )
        ],
        targets=["proj_001"],
        followup_of=None,
        status="pending",
    )
    assert question.status == "pending"

    evaluation = _sample_evaluation()
    turn = Turn(
        turn_id="t1",
        asked_text=question.text,
        source="suggested_verbatim",
        matched_pq_id="pq_001",
        similarity=1.0,
        area="understanding",
        level=2,
        answer_text="AppendEntries handles heartbeat and log replication.",
        answer_status="answered",
        evaluation=evaluation,
    )
    assert turn.turn_id == "t1"

    area_assessment = AreaAssessment(
        area="understanding",
        project_id="proj_001",
        internal_level=2,
        evidence_ids=["ev_001"],
        ceiling=None,
        uncertainty=None,
    )
    assert area_assessment.internal_level == 2

    job_fit = JobFitScore(
        req_id="req_001",
        requirement=req.text,
        jd_quote=req.jd_quote,
        internal_level=2,
        verified=True,
        evidence_ids=["ev_001"],
    )
    assert job_fit.verified is True

    verdict = Verdict(
        verdict="Author",
        project_id="proj_001",
        evidence_ids=["ev_001"],
        reason="Process details corroborated by commit history.",
    )
    assert verdict.verdict == "Author"

    heuristic = HeuristicRecord(
        heuristic_id="H-03",
        name="Bulk commit file share",
        raw_value=0.25,
        threshold=0.85,
        verdict_text="normal commit distribution",
        source="provisional",
    )
    assert heuristic.heuristic_id == "H-03"

    ranking_entry = RankingEntry(
        position=1,
        candidate_id="candidate_01",
        tier_keys=TierKeys(
            ownership_class="Author",
            jobfit_lower=2.0,
            jobfit_upper=3.0,
            understanding=3,
            design_reasoning=2,
        ),
        uncertainty_note=None,
        reason="Verified author of tlawng-raft with strong job_fit evidence.",
        report_hash="fedcba987654",
    )
    assert ranking_entry.position == 1


def test_job_requirement_has_no_tier_field_and_rejects_tier_input() -> None:
    """D-019: JobRequirement must not expose or accept a requirement tier field."""
    assert "tier" not in JobRequirement.model_fields

    with pytest.raises(ValidationError):
        JobRequirement(
            req_id="req_001",
            text="Python",
            jd_quote="Python",
            assessable=True,
            skills=["python"],
            tier="must-have",  # type: ignore[call-arg]
        )


def test_missing_required_fields_rejected() -> None:
    """Omitting required fields fails validation."""
    with pytest.raises(ValidationError):
        JobRequirement(req_id="r1", text="Python")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Verdict()  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        EvidenceItem(evidence_id="e1")  # type: ignore[call-arg]


def test_strict_types_reject_coercion_and_bool_for_int() -> None:
    """Strict validation rejects string->int, float->int, bool->int, and list->tuple."""
    # Float passed where integer is required (e.g., level=2.0 or start_line=1.0)
    with pytest.raises(ValidationError):
        CodeAnchor(repo="r", path="p.py", start_line=1.0, end_line=2)  # type: ignore[arg-type]

    # Boolean passed where SkillLevel/InternalLevel/int is expected (True == 1 trap)
    with pytest.raises(ValidationError):
        AreaAssessment(area="ownership", internal_level=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        EvidenceItem(
            evidence_id="ev_1",
            source_type="code",
            polarity="supports",
            strength="strong",
            strength_rule_id="R1",
            target=("project", "p1"),
            area="ownership",
            level=True,  # type: ignore[arg-type]
            produced_by="evaluator",
        )

    # String passed where bool/int is expected
    with pytest.raises(ValidationError):
        GitFacts(available="true")  # type: ignore[arg-type]

    # List passed where tuple is required in Python validation mode
    with pytest.raises(ValidationError):
        Project(
            project_id="p1",
            name="proj",
            source_span=[0, 5],  # type: ignore[arg-type]
            match_status="unmatched",
            build_status="unknown",
        )


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (
            InterviewInput,
            {"mode": "invalid", "resume_text": "", "resume_pdf_path": "a.pdf", "jd_text": ""},
        ),
        (
            ResumeClaim,
            {
                "claim_id": "c1",
                "project_id": "p1",
                "quote": "Built API",
                "claim_type": "feature",
                "state": "unverifiable",  # internal model uses "unclear", not "unverifiable"
                "reason_code": "none",
            },
        ),
        (
            Verdict,
            {"verdict": "Maybe"},
        ),
        (
            HeuristicRecord,
            {
                "heuristic_id": "H-01",
                "name": "Match",
                "raw_value": 0.5,
                "threshold": 0.7,
                "verdict_text": "Author",  # forbidden verdict word
                "source": "provisional",
            },
        ),
        (
            PlannedQuestion,
            {
                "pq_id": "pq1",
                "area": "ownership",
                "level": 1,
                "question_type": "history",
                "text": "Line 1\nLine 2",  # must be single-line
                "reason": "Valid reason",
            },
        ),
        (
            CommitAnchor,
            {"repo": "r", "commit": "NOTHEX!"},
        ),
        (
            Turn,
            {
                "turn_id": "t11",  # max 10 turns (t1..t10)
                "asked_text": "Why?",
                "source": "interviewer_own",
                "similarity": 0.0,
                "area": "ownership",
                "level": 1,
                "answer_text": "Because.",
                "answer_status": "answered",
            },
        ),
    ],
)
def test_invalid_enums_and_domain_constraints_rejected(factory, kwargs) -> None:
    """Invalid enum literals, single-line violations, and pattern errors fail."""
    with pytest.raises(ValidationError):
        factory(**kwargs)


def test_optional_vs_nullable_fields() -> None:
    """Optional defaults and explicit None behave distinctly for nullable vs non-nullable fields."""
    # Optional defaults populated cleanly
    git = GitFacts(available=False)
    assert git.commit_count == 0
    assert git.author_match is None
    assert git.path_commits == {}

    # Turn allows evaluation=None before record() completes
    turn = Turn(
        turn_id="t1",
        asked_text="What does this do?",
        source="suggested_verbatim",
        matched_pq_id=None,
        similarity=1.0,
        area="understanding",
        level=1,
        answer_text="",
        answer_status="empty",
        evaluation=None,
    )
    assert turn.evaluation is None

    # Non-nullable field rejects None
    with pytest.raises(ValidationError):
        Project(
            project_id="p1",
            name=None,  # type: ignore[arg-type]
            source_span=(0, 5),
            match_status="unmatched",
            build_status="unknown",
        )


def test_cross_field_and_nested_invariants() -> None:
    """Nested validation and cross-field bounds catch malformed structures."""
    # end_line < start_line
    with pytest.raises(ValidationError):
        CodeSymbol(
            symbol_id="s1",
            repo_name="r",
            path="a.py",
            name="fn",
            kind="function",
            start_line=20,
            end_line=10,
            content_hash="abc",
            rank_score=0.5,
        )

    # parsed_file_count > file_count
    with pytest.raises(ValidationError):
        Repository(
            repo_name="r",
            file_count=3,
            parsed_file_count=5,
            git=GitFacts(available=False),
            build=BuildFacts(status="unknown"),
        )

    # answer_status == "empty" with non-empty text
    with pytest.raises(ValidationError):
        Turn(
            turn_id="t1",
            asked_text="Why?",
            source="suggested_verbatim",
            similarity=1.0,
            area="ownership",
            level=1,
            answer_text="Actually I wrote it",
            answer_status="empty",
        )

    # jobfit_upper < jobfit_lower
    with pytest.raises(ValidationError):
        TierKeys(
            ownership_class="Inconclusive",
            jobfit_lower=3.0,
            jobfit_upper=2.0,
            understanding=2,
            design_reasoning=1,
        )


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_nan_and_infinity_rejected_in_models_and_json(bad_num: float) -> None:
    """NaN and +/-Infinity are rejected in float fields, scalar unions, and JSON."""
    with pytest.raises(ValidationError):
        Project(
            project_id="p1",
            name="proj",
            source_span=(0, 5),
            match_score=bad_num,
            match_status="unmatched",
            build_status="unknown",
        )

    with pytest.raises(ValidationError):
        HeuristicRecord(
            heuristic_id="H-01",
            name="Match",
            raw_value=bad_num,
            threshold=0.5,
            verdict_text="below threshold",
            source="provisional",
        )

    with pytest.raises(ValidationError):
        HeuristicRecord.model_validate_json(
            '{"heuristic_id":"H-01","name":"Match","raw_value":NaN,'
            '"threshold":0.5,"verdict_text":"below","source":"provisional"}'
        )


def test_json_serialization_and_deserialization_round_trip() -> None:
    """Models round-trip cleanly via model_dump_json() and model_validate_json()."""
    original = Project(
        project_id="proj_abc",
        name="campus-eats",
        source_span=(12, 64),
        technologies=["JavaScript", "Express"],
        repo_name="campus-eats",
        match_score=0.92,
        match_reasons=["url match"],
        match_status="matched",
        relevance_score=0.85,
        relevance_rank=1,
        build_status="success",
    )

    raw_json = original.model_dump_json()
    restored = Project.model_validate_json(raw_json)
    assert restored == original

    original_turn = Turn(
        turn_id="t3",
        asked_text="Why did you choose Express middleware here?",
        source="suggested_modified",
        matched_pq_id="pq_003",
        similarity=0.84,
        area="design_reasoning",
        level=3,
        answer_text="To validate JWT tokens before route handlers.",
        answer_status="answered",
        evaluation=_sample_evaluation(),
    )
    restored_turn = Turn.model_validate_json(original_turn.model_dump_json())
    assert restored_turn == original_turn
