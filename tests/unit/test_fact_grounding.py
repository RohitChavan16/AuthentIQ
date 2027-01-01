"""Unit tests for evidence-grounded ExpectedFact validation (Priority 1)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from ai_interviewer.copilot import _build_turn_evidence
from ai_interviewer.evaluator.asked_handler import AskedTurnRecord
from ai_interviewer.evaluator.grader import grade_answer
from ai_interviewer.llm_gateway import (
    BuiltPrompt,
    CancellationToken,
    GenerationConfig,
    LLMGateway,
    MockLLMRuntime,
    RankedExcerpt,
    RawGeneration,
)
from ai_interviewer.models import (
    AnswerAnchor,
    CodeAnchor,
    EvidenceItem,
    ExpectedFact,
    FactGroundingResult,
    FactResult,
)
from ai_interviewer.state_evidence import (
    EvidenceLedger,
    FactGroundingValidator,
    ValidationContext,
    build_lexical_fallback_grounding,
    deduplicate_grounded_facts,
    validate_evidence_item,
    validate_planned_fact_grounding,
)


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Author"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "author@example.com"], cwd=repo_dir, check=True, capture_output=True)
    for rel, content in files.items():
        fpath = repo_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def _make_context(tmp_path: Path) -> ValidationContext:
    alpha_dir = tmp_path / "alpha"
    _init_git_repo(
        alpha_dir,
        {
            "alpha/storage.py": (
                "import sqlite3\n\n"
                "def save_record(db_path: str, payload: str) -> None:\n"
                "    conn = sqlite3.connect(db_path)\n"
                "    conn.execute('INSERT INTO items VALUES (?)', (payload,))\n"
                "    conn.commit()\n"
                "    conn.close()\n"
            ),
            "alpha/auth.py": (
                "def verify_token(token: str) -> bool:\n"
                "    return token.startswith('tok_')\n"
            ),
            "alpha/big.py": "\n".join(f"x_{i} = {i}  # {'a' * 200}" for i in range(120)) + "\n",
        },
    )
    beta_dir = tmp_path / "beta"
    _init_git_repo(
        beta_dir,
        {
            "beta/render.js": "function drawFrame(ctx) { ctx.clearRect(0, 0, 100, 100); }\n",
        },
    )
    return ValidationContext(
        repo_paths={"alpha": alpha_dir, "beta": beta_dir},
        answers={1: "save_record opens sqlite3.connect and inserts payload into items."},
    )


def _ev01_gateway(payload: dict[str, object]) -> LLMGateway:
    return LLMGateway(
        runtime=MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(
                text=json.dumps(payload),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        )
    )


def test_structural_and_scope_validation(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    validator = FactGroundingValidator()
    gw = _ev01_gateway(
        {
            "status": "supported",
            "supporting_excerpt_ids": ["ex_1"],
            "contradicting_excerpt_ids": [],
            "supporting_span": "L3-L7",
            "explanation": "Supported.",
        }
    )

    # Empty evidence list -> structural failure
    empty_fact = ExpectedFact(fact_id="f_empty", text="Some claim.", anchors=[], required=True)
    res_empty = validator.validate_fact(empty_fact, validation_context=ctx, gateway=gw)
    assert res_empty.grounding is not None
    assert res_empty.grounding.structural_valid is False
    assert res_empty.grounding.structural_status == "empty_evidence"
    assert res_empty.grounding.assessable is False

    # Missing excerpt ID -> structural failure
    anc_alpha = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    fact = ExpectedFact(fact_id="f_1", text="Uses sqlite3.", anchors=[anc_alpha], required=True)
    res_missing = validator.validate_fact(
        fact,
        validation_context=ctx,
        expected_repo_name="alpha",
        excerpts=[RankedExcerpt(excerpt_id="ex_missing", source_type="code", content="...")],
        anchors_by_excerpt_id={},
        gateway=gw,
    )
    assert res_missing.grounding is not None
    assert res_missing.grounding.structural_valid is False
    assert res_missing.grounding.structural_status == "missing_excerpt"
    assert res_missing.grounding.assessable is False

    # Invalid anchor line range -> structural failure
    bad_anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=1, end_line=999)
    res_invalid = validator.validate_fact(
        ExpectedFact(fact_id="f_bad", text="Uses sqlite3.", anchors=[bad_anc], required=True),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=gw,
    )
    assert res_invalid.grounding is not None
    assert res_invalid.grounding.structural_valid is False
    assert res_invalid.grounding.structural_status == "invalid_anchor"

    # Scope mismatch (anchor belongs to beta, expected alpha) -> structural failure
    beta_anc = CodeAnchor(repo="beta", path="beta/render.js", start_line=1, end_line=1)
    res_scope = validator.validate_fact(
        ExpectedFact(fact_id="f_scope", text="Draws frame.", anchors=[beta_anc], required=True),
        validation_context=ctx,
        expected_project_id="proj_alpha",
        expected_repo_name="alpha",
        gateway=gw,
    )
    assert res_scope.grounding is not None
    assert res_scope.grounding.structural_valid is False
    assert res_scope.grounding.structural_status == "scope_mismatch"
    assert res_scope.grounding.assessable is False


def test_semantic_support_classifications(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    validator = FactGroundingValidator()
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    ex = RankedExcerpt(excerpt_id="ex_1", source_type="code", content="untrusted placeholder")
    fact = ExpectedFact(
        fact_id="f_sql",
        text="save_record connects to SQLite and inserts payload into items.",
        anchors=[anc],
        required=True,
    )

    # Supported
    res_sup = validator.validate_fact(
        fact,
        validation_context=ctx,
        expected_project_id="proj_alpha",
        expected_repo_name="alpha",
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_1": anc},
        gateway=_ev01_gateway(
            {
                "status": "supported",
                "supporting_excerpt_ids": ["ex_1"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "sqlite3.connect(db_path)",
                "explanation": "Excerpt directly shows sqlite3.connect and INSERT into items.",
            }
        ),
    )
    assert res_sup.grounding is not None
    assert res_sup.grounding.structural_valid is True
    assert res_sup.grounding.semantic_status == "supported"
    assert res_sup.grounding.assessable is True
    assert res_sup.grounding.full_coverage_allowed is True

    # Partially supported -> assessable=True, full_coverage_allowed=False
    res_part = validator.validate_fact(
        fact,
        validation_context=ctx,
        expected_repo_name="alpha",
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_1": anc},
        gateway=_ev01_gateway(
            {
                "status": "partially_supported",
                "supporting_excerpt_ids": ["ex_1"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "sqlite3.connect(db_path)",
                "explanation": "Shows SQLite insert, but not retry logic.",
            }
        ),
    )
    assert res_part.grounding is not None
    assert res_part.grounding.semantic_status == "partially_supported"
    assert res_part.grounding.assessable is True
    assert res_part.grounding.full_coverage_allowed is False

    # Unsupported (unrelated excerpt) -> assessable=False
    res_unsup = validator.validate_fact(
        fact,
        validation_context=ctx,
        expected_repo_name="alpha",
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_1": anc},
        gateway=_ev01_gateway(
            {
                "status": "unsupported",
                "supporting_excerpt_ids": [],
                "contradicting_excerpt_ids": [],
                "supporting_span": None,
                "explanation": "Excerpt does not mention Redis.",
            }
        ),
    )
    assert res_unsup.grounding is not None
    assert res_unsup.grounding.structural_valid is True
    assert res_unsup.grounding.semantic_status == "unsupported"
    assert res_unsup.grounding.assessable is False

    # Contradicted (mixed support + contradiction) -> contradiction_detected=True, assessable=False
    anc2 = CodeAnchor(repo="alpha", path="alpha/auth.py", start_line=1, end_line=2)
    ex2 = RankedExcerpt(excerpt_id="ex_2", source_type="code", content="auth")
    res_con = validator.validate_fact(
        fact,
        validation_context=ctx,
        expected_repo_name="alpha",
        excerpts=[ex, ex2],
        anchors_by_excerpt_id={"ex_1": anc, "ex_2": anc2},
        gateway=_ev01_gateway(
            {
                "status": "partially_supported",
                "supporting_excerpt_ids": ["ex_1"],
                "contradicting_excerpt_ids": ["ex_2"],
                "supporting_span": "L3-L7",
                "explanation": "ex_1 supports part while ex_2 contradicts.",
            }
        ),
    )
    assert res_con.grounding is not None
    assert res_con.grounding.semantic_status == "contradicted"
    assert res_con.grounding.contradiction_detected is True
    assert res_con.grounding.assessable is False


def test_truncated_malformed_timeout_and_fallback_fail_closed(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    validator = FactGroundingValidator()

    # Truncated excerpt (>16KB) -> insufficient_evidence even if model claims supported
    big_anc = CodeAnchor(repo="alpha", path="alpha/big.py", start_line=1, end_line=120)
    res_trunc = validator.validate_fact(
        ExpectedFact(fact_id="f_big", text="Defines 120 variables.", anchors=[big_anc], required=True),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=_ev01_gateway(
            {
                "status": "supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "x_0",
                "explanation": "Supported.",
            }
        ),
    )
    assert res_trunc.grounding is not None
    assert res_trunc.grounding.semantic_status == "insufficient_evidence"
    assert res_trunc.grounding.failure_reason == "truncated_excerpt"
    assert res_trunc.grounding.assessable is False

    # Malformed JSON / unknown excerpt ID -> fail closed
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    fact = ExpectedFact(fact_id="f_1", text="Uses sqlite3.", anchors=[anc], required=True)
    bad_gw = LLMGateway(
        runtime=MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(text="{bad json", finish_reason="stop")
        )
    )
    res_bad = validator.validate_fact(fact, validation_context=ctx, gateway=bad_gw)
    assert res_bad.grounding is not None
    assert res_bad.grounding.semantic_status == "unvalidated"
    assert res_bad.grounding.assessable is False

    # Model cites unknown excerpt_id -> rejected by gateway & fails closed
    fake_id_gw = _ev01_gateway(
        {
            "status": "supported",
            "supporting_excerpt_ids": ["ex_invented"],
            "contradicting_excerpt_ids": [],
            "supporting_span": "L1",
            "explanation": "Invented.",
        }
    )
    res_fake = validator.validate_fact(fact, validation_context=ctx, gateway=fake_id_gw)
    assert res_fake.grounding is not None
    assert res_fake.grounding.assessable is False

    # Timeout -> fail closed
    slow_gw = LLMGateway(
        runtime=MockLLMRuntime(
            responder=lambda _p, _c: (
                time.sleep(0.2),
                RawGeneration(text="{}", finish_reason="stop"),
            )[1]
        ),
        default_timeout_seconds=0.05,
    )
    res_to = validator.validate_fact(fact, validation_context=ctx, gateway=slow_gw, timeout_seconds=0.05)
    assert res_to.grounding is not None
    assert res_to.grounding.semantic_status == "unvalidated"
    assert res_to.grounding.assessable is False

    # Lexical fallback -> non-assessable
    lex = build_lexical_fallback_grounding(fact, project_id="proj_alpha", repo_name="alpha")
    assert lex.grounding is not None
    assert lex.grounding.validation_method == "lexical_fallback"
    assert lex.grounding.semantic_status == "insufficient_evidence"
    assert lex.grounding.assessable is False


def test_ledger_and_grader_enforce_grounding(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    ans_anc = AnswerAnchor(turn=1, quote="sqlite3.connect")

    unsupported_grounding = FactGroundingResult(
        fact_id="f_unsup",
        structural_valid=True,
        structural_status="valid",
        semantic_status="unsupported",
        assessable=False,
        full_coverage_allowed=False,
        explanation="Unrelated excerpt.",
        validation_method="llm_semantic",
    )
    bad_ev = EvidenceItem(
        evidence_id="ev_bad_1",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_unsup"),
        area="understanding",
        level=2,
        anchors=[ans_anc, anc],
        produced_by="test",
        turn_index=1,
        grounding=unsupported_grounding,
    )
    assert validate_evidence_item(bad_ev, ctx).valid is False
    ledger = EvidenceLedger()
    assert ledger.append(bad_ev, ctx) is False
    assert len(ledger) == 0

    # Grader excludes non-assessable facts & caps partially_supported facts
    partial_grounding = FactGroundingResult(
        fact_id="f_part",
        structural_valid=True,
        structural_status="valid",
        semantic_status="partially_supported",
        assessable=True,
        full_coverage_allowed=False,
        verified_excerpt_ids=["ex_1"],
        explanation="Partial support only.",
        validation_method="llm_semantic",
    )
    asked = AskedTurnRecord(
        turn_index=1,
        asked_text="How does save_record persist data?",
        source="interviewer_own",
        similarity=0.0,
        h02_calibrated=False,
        topic_changed=True,
        classification_scope="technical_mapped",
        mapped_project_id="proj_alpha",
        mapped_area="understanding",
        mapped_level=2,
        grounding_mode="repo_grounded",
        checklist_mode="adhoc_mt07",
        expected_facts=[
            ExpectedFact(fact_id="f_unsup", text="Uses Redis.", anchors=[anc], required=True, grounding=unsupported_grounding),
            ExpectedFact(fact_id="f_part", text="Opens sqlite3.", anchors=[anc], required=True, grounding=partial_grounding),
        ],
    )
    mt08_gw = LLMGateway(
        runtime=MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": "f_part", "status": "covered"}],
                        "specificity": "specific_correct",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        )
    )
    graded = grade_answer(asked, "save_record opens sqlite3.connect.", gateway=mt08_gw)
    assert [r.fact_id for r in graded.output.fact_results] == ["f_part"]
    assert graded.output.fact_results[0].status == "partial"
    assert graded.output.specificity == "vague"


def test_deduplicate_and_planned_grounding(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    anc1 = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    anc2 = CodeAnchor(repo="alpha", path="alpha/auth.py", start_line=1, end_line=2)
    f1 = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f1", text="Explain save_record.", anchors=[anc1], required=False),
        validation_context=ctx,
        expected_project_id="proj_alpha",
        expected_repo_name="alpha",
        is_deterministic_template=True,
    )
    f2 = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f2", text="Explain save_record.", anchors=[anc2], required=True),
        validation_context=ctx,
        expected_project_id="proj_alpha",
        expected_repo_name="alpha",
        is_deterministic_template=True,
    )
    assert f1.grounding is not None and f1.grounding.semantic_status == "supported"
    deduped = deduplicate_grounded_facts([f1, f2])
    assert len(deduped) == 1
    assert len(deduped[0].anchors) == 2
    assert deduped[0].required is True


def test_missing_grounding_cannot_bypass_grader_evidence_or_ledger(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    ans_anc = AnswerAnchor(turn=1, quote="sqlite3.connect")

    # 1. ExpectedFact with grounding=None cannot enter grader
    ungrounded_fact = ExpectedFact(
        fact_id="f_none",
        text="Opens sqlite3 connection.",
        anchors=[anc],
        required=True,
        grounding=None,
    )
    asked = AskedTurnRecord(
        turn_index=1,
        asked_text="How does save_record persist data?",
        source="interviewer_own",
        similarity=0.0,
        h02_calibrated=False,
        topic_changed=True,
        classification_scope="technical_mapped",
        mapped_project_id="proj_alpha",
        mapped_area="understanding",
        mapped_level=2,
        grounding_mode="repo_grounded",
        checklist_mode="adhoc_mt07",
        expected_facts=[ungrounded_fact],
    )
    mt08_gw = LLMGateway(
        runtime=MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [{"fact_id": "f_none", "status": "covered"}],
                        "specificity": "specific_correct",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        )
    )
    graded = grade_answer(asked, "save_record opens sqlite3.connect.", gateway=mt08_gw)
    assert graded.evaluation_invoked is False
    assert graded.output.fact_results == []

    # 2. _build_turn_evidence skips ExpectedFact with grounding=None
    built_ev = _build_turn_evidence(
        record=asked,
        candidate_answer="save_record opens sqlite3.connect.",
        fact_results=[FactResult(fact_id="f_none", status="covered")],
        fallback_used=False,
        evaluation_provenance="runtime_declared",
        validation_context=ctx,
    )
    assert built_ev == []

    # 3. EvidenceItem(source_type="answer", grounding=None) is rejected by validator & ledger
    ungrounded_ev = EvidenceItem(
        evidence_id="ev_none_1",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="TEST",
        target=("turn", "t1:f_none"),
        area="understanding",
        level=2,
        anchors=[ans_anc, anc],
        produced_by="test",
        turn_index=1,
        grounding=None,
    )
    assert validate_evidence_item(ungrounded_ev, ctx).valid is False
    ledger = EvidenceLedger()
    assert ledger.append(ungrounded_ev, ctx) is False
    assert len(ledger) == 0


def test_planned_question_semantic_grounding_jwt_examples(tmp_path: Path) -> None:
    repo_dir = tmp_path / "auth_repo"
    _init_git_repo(
        repo_dir,
        {
            "auth.py": (
                "def get_token(request):\n"
                "    token = request.headers.get('Authorization')\n"
                "    return token\n"
            ),
            "validate_only.py": (
                "def handle(token):\n"
                "    if not verify_signature(token):\n"
                "        raise ValueError('invalid')\n"
            ),
        },
    )
    ctx = ValidationContext(repo_paths={"auth_repo": repo_dir})
    auth_anc = CodeAnchor(repo="auth_repo", path="auth.py", start_line=1, end_line=3)
    val_anc = CodeAnchor(repo="auth_repo", path="validate_only.py", start_line=1, end_line=3)

    # Without gateway, arbitrary behavioral claims are NOT marked supported
    det_res = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f_jwt_sig", text="The function verifies JWT signatures.", anchors=[auth_anc], required=True),
        validation_context=ctx,
        expected_repo_name="auth_repo",
    )
    assert det_res.grounding is not None
    assert det_res.grounding.semantic_status == "insufficient_evidence"
    assert det_res.grounding.assessable is False

    # With EV-01 semantic verification on the 4 exact JWT scenarios:
    def _jwt_responder(prompt: BuiltPrompt, _cfg: GenerationConfig) -> RawGeneration:
        text = prompt.user_content
        if "verifies JWT signatures" in text:
            payload = {
                "status": "unsupported",
                "supporting_excerpt_ids": [],
                "contradicting_excerpt_ids": [],
                "supporting_span": None,
                "explanation": "Code only reads Authorization header; no signature verification.",
            }
        elif "extracts an Authorization token" in text:
            payload = {
                "status": "supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "token = request.headers.get('Authorization')",
                "explanation": "Directly extracts Authorization header.",
            }
        elif "verifies token expiration" in text:
            payload = {
                "status": "unsupported",
                "supporting_excerpt_ids": [],
                "contradicting_excerpt_ids": [],
                "supporting_span": None,
                "explanation": "Code only extracts token; no expiration check.",
            }
        else:
            payload = {
                "status": "partially_supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "verify_signature(token)",
                "explanation": "Validates token, but does not attach user to request.",
            }
        return RawGeneration(text=json.dumps(payload), finish_reason="stop", evaluation_provenance="runtime_declared")

    gw = LLMGateway(runtime=MockLLMRuntime(responder=_jwt_responder))
    r1 = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f1", text="The function verifies JWT signatures.", anchors=[auth_anc], required=True),
        validation_context=ctx, expected_repo_name="auth_repo", gateway=gw,
    )
    r2 = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f2", text="The function extracts an Authorization token.", anchors=[auth_anc], required=True),
        validation_context=ctx, expected_repo_name="auth_repo", gateway=gw,
    )
    r3 = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f3", text="The function verifies token expiration.", anchors=[auth_anc], required=True),
        validation_context=ctx, expected_repo_name="auth_repo", gateway=gw,
    )
    r4 = validate_planned_fact_grounding(
        ExpectedFact(fact_id="f4", text="The function validates the token and attaches the user to the request.", anchors=[val_anc], required=True),
        validation_context=ctx, expected_repo_name="auth_repo", gateway=gw,
    )
    assert r1.grounding is not None and r1.grounding.semantic_status == "unsupported"
    assert r2.grounding is not None and r2.grounding.semantic_status == "supported" and r2.grounding.full_coverage_allowed
    assert r3.grounding is not None and r3.grounding.semantic_status in ("unsupported", "insufficient_evidence")
    assert r4.grounding is not None and r4.grounding.semantic_status == "partially_supported" and not r4.grounding.full_coverage_allowed


def test_aggregate_grounding_budget_and_cancellation(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    facts = [
        ExpectedFact(fact_id=f"f_{i}", text=f"Fact {i} uses sqlite3.", anchors=[anc], required=True)
        for i in range(4)
    ]

    init_calls = 0

    class SlowSingleInitRuntime(MockLLMRuntime):
        def initialize(self) -> None:
            nonlocal init_calls
            init_calls += 1
            super().initialize()

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
            time.sleep(0.12)
            return super().generate(prompt, config)

    gw = LLMGateway(runtime=SlowSingleInitRuntime())
    validator = FactGroundingValidator()
    t0 = time.monotonic()
    validated, diag = validator.validate_facts(
        facts,
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=gw,
        total_budget_seconds=0.22,
        per_call_cap_seconds=0.20,
    )
    elapsed = time.monotonic() - t0
    assert init_calls == 1
    assert elapsed < 2.0
    assert diag["budget_exhausted"] is True
    assert any(
        f.grounding is not None and f.grounding.failure_reason == "grounding_budget_exhausted"
        for f in validated
    )
    # No unvalidated fact is promoted
    for f in validated:
        if f.grounding is not None and f.grounding.semantic_status == "unvalidated":
            assert f.grounding.assessable is False

    # Cancellation token stops before calling EV-01
    token = CancellationToken()
    token.cancel()
    cancelled_res, cancel_diag = validator.validate_facts(
        facts[:2],
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=gw,
        cancellation_token=token,
    )
    assert cancel_diag["cancelled"] is True
    assert all(
        f.grounding is not None and f.grounding.failure_reason == "grounding_cancelled" and not f.grounding.assessable
        for f in cancelled_res
    )


def test_ev01_bounds_truncated_excerpt_payload_while_preserving_contradiction(tmp_path: Path) -> None:
    """EV-01 receives a bounded prefix on large files without losing truncation or contradiction."""
    from ai_interviewer.state_evidence.grounding import DEFAULT_EV01_MAX_EXCERPT_BYTES

    ctx = _make_context(tmp_path)
    validator = FactGroundingValidator()
    big_anc = CodeAnchor(repo="alpha", path="alpha/big.py", start_line=1, end_line=120)

    seen_lengths: list[int] = []

    def _recording_gateway(status: str, *, sup: list[str] | None = None, con: list[str] | None = None) -> LLMGateway:
        def _resp(prompt, _cfg):
            seen_lengths.append(len(prompt.user_content.encode("utf-8")))
            return RawGeneration(
                text=json.dumps(
                    {
                        "status": status,
                        "supporting_excerpt_ids": sup or [],
                        "contradicting_excerpt_ids": con or [],
                        "supporting_span": None,
                        "explanation": "Checked bounded prefix.",
                    }
                ),
                finish_reason="stop",
            )

        return LLMGateway(runtime=MockLLMRuntime(responder=_resp))

    # Truncated file with model claiming supported -> bounded payload, downgraded to insufficient_evidence
    res_sup = validator.validate_fact(
        ExpectedFact(fact_id="f_big_sup", text="Defines 120 variables.", anchors=[big_anc], required=True),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=_recording_gateway("supported", sup=["anc_0"]),
    )
    assert len(seen_lengths) == 1
    assert seen_lengths[0] <= DEFAULT_EV01_MAX_EXCERPT_BYTES + 1024
    assert res_sup.grounding is not None
    assert res_sup.grounding.semantic_status == "insufficient_evidence"
    assert res_sup.grounding.failure_reason == "truncated_excerpt"

    # Truncated file where visible prefix contradicts claim -> contradiction is still preserved
    res_con = validator.validate_fact(
        ExpectedFact(fact_id="f_big_con", text="Uses MongoDB.", anchors=[big_anc], required=True),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=_recording_gateway("contradicted", con=["anc_0"]),
    )
    assert res_con.grounding is not None
    assert res_con.grounding.semantic_status == "contradicted"
    assert res_con.grounding.contradiction_detected is True


def test_ev01_generic_abstraction_insufficient_evidence_never_promotes(tmp_path: Path) -> None:
    """Generic storage/client abstractions judged insufficient_evidence are never assessable."""
    ctx = _make_context(tmp_path)
    validator = FactGroundingValidator()
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=3, end_line=7)
    res = validator.validate_fact(
        ExpectedFact(
            fact_id="f_ambig",
            text="process_item writes records to PostgreSQL.",
            anchors=[anc],
            required=True,
        ),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=_ev01_gateway(
            {
                "status": "insufficient_evidence",
                "supporting_excerpt_ids": [],
                "contradicting_excerpt_ids": [],
                "supporting_span": None,
                "explanation": "Excerpt does not name PostgreSQL.",
            }
        ),
    )
    assert res.grounding is not None
    assert res.grounding.semantic_status == "insufficient_evidence"
    assert res.grounding.assessable is False
    assert res.grounding.full_coverage_allowed is False


@pytest.mark.parametrize(
    ("code", "fact_text", "expected_missing"),
    [
        (
            "def process_item(store, item):\n    return store.put(item)\n",
            "process_item writes records to PostgreSQL.",
            "PostgreSQL",
        ),
        (
            "def save(db, row):\n    return db.execute(row)\n",
            "save persists rows in MySQL.",
            "MySQL",
        ),
        (
            "def put_val(cache, k, v):\n    return cache.set(k, v)\n",
            "put_val stores entries in Redis.",
            "Redis",
        ),
        (
            "def emit(queue, msg):\n    return queue.publish(msg)\n",
            "emit publishes events to Kafka.",
            "Kafka",
        ),
        (
            "def call_svc(client, req):\n    return client.send(req)\n",
            "call_svc communicates over gRPC.",
            "gRPC",
        ),
    ],
)
def test_ev01_claim_completeness_rejects_ungrounded_named_technology_even_if_model_says_supported(
    tmp_path: Path,
    code: str,
    fact_text: str,
    expected_missing: str,
) -> None:
    """Generic abstractions cannot establish unmentioned named technologies as supported."""
    repo_dir = tmp_path / "repo_generic"
    _init_git_repo(repo_dir, {"app/mod.py": code})
    ctx = ValidationContext(repo_paths={"repo": repo_dir})
    anc = CodeAnchor(repo="repo", path="app/mod.py", start_line=1, end_line=2)
    fact = ExpectedFact(fact_id="f_gen", text=fact_text, anchors=[anc], required=True)

    res = FactGroundingValidator().validate_fact(
        fact,
        validation_context=ctx,
        expected_repo_name="repo",
        gateway=_ev01_gateway(
            {
                "status": "supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "line 2",
                "explanation": "Excerpt performs the generic operation.",
            }
        ),
    )
    assert res.grounding is not None
    assert res.grounding.semantic_status == "insufficient_evidence"
    assert res.grounding.failure_reason == "ungrounded_claim_component"
    assert res.grounding.assessable is False
    assert res.grounding.full_coverage_allowed is False
    assert expected_missing in (res.grounding.explanation or "")


def test_ev01_claim_completeness_preserves_legitimate_supported_and_partial(tmp_path: Path) -> None:
    """Named technologies present in cited excerpts remain supported; partial_support is preserved."""
    ctx = _make_context(tmp_path)
    validator = FactGroundingValidator()
    anc = CodeAnchor(repo="alpha", path="alpha/storage.py", start_line=1, end_line=7)

    # SQLite in claim matches import sqlite3 / sqlite3.connect in excerpt -> supported preserved
    res_sup = validator.validate_fact(
        ExpectedFact(
            fact_id="f_sqlite",
            text="save_record connects to SQLite and inserts payload.",
            anchors=[anc],
            required=True,
        ),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=_ev01_gateway(
            {
                "status": "supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "sqlite3.connect(db_path)",
                "explanation": "Connects to sqlite3 and inserts payload.",
            }
        ),
    )
    assert res_sup.grounding is not None
    assert res_sup.grounding.semantic_status == "supported"
    assert res_sup.grounding.full_coverage_allowed is True

    # partially_supported is preserved even when a named detail is absent
    res_part = validator.validate_fact(
        ExpectedFact(
            fact_id="f_part",
            text="save_record connects to SQLite and logs to Datadog.",
            anchors=[anc],
            required=True,
        ),
        validation_context=ctx,
        expected_repo_name="alpha",
        gateway=_ev01_gateway(
            {
                "status": "partially_supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "sqlite3.connect(db_path)",
                "explanation": "Connects to sqlite3, but Datadog logging is absent.",
            }
        ),
    )
    assert res_part.grounding is not None
    assert res_part.grounding.semantic_status == "partially_supported"
    assert res_part.grounding.assessable is True
    assert res_part.grounding.full_coverage_allowed is False


def test_ev01_claim_completeness_handles_imports_and_snake_case_identifiers(tmp_path: Path) -> None:
    """Technologies in imports and snake_case orchestrator names remain supported."""
    repo_dir = tmp_path / "repo_imports"
    _init_git_repo(
        repo_dir,
        {
            "app/cache.py": "import redis\ndef put_item(client, k, v):\n    return client.set(k, v)\n",
            "app/auth.py": "def verify_token(tok: str) -> bool:\n    return tok.startswith('tok_')\n",
        },
    )
    ctx = ValidationContext(repo_paths={"repo": repo_dir})
    validator = FactGroundingValidator()

    # Technology named in import statement -> supported preserved
    res_imp = validator.validate_fact(
        ExpectedFact(
            fact_id="f_redis",
            text="put_item caches entries in Redis.",
            anchors=[CodeAnchor(repo="repo", path="app/cache.py", start_line=1, end_line=3)],
            required=True,
        ),
        validation_context=ctx,
        expected_repo_name="repo",
        gateway=_ev01_gateway(
            {
                "status": "supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "import redis",
                "explanation": "Imports redis.",
            }
        ),
    )
    assert res_imp.grounding is not None
    assert res_imp.grounding.semantic_status == "supported"
    assert res_imp.grounding.full_coverage_allowed is True

    # snake_case orchestrator name (handle_request) absent from leaf excerpt -> not falsely flagged
    res_snake = validator.validate_fact(
        ExpectedFact(
            fact_id="f_snake",
            text="handle_request validates tokens via verify_token.",
            anchors=[CodeAnchor(repo="repo", path="app/auth.py", start_line=1, end_line=2)],
            required=True,
        ),
        validation_context=ctx,
        expected_repo_name="repo",
        gateway=_ev01_gateway(
            {
                "status": "supported",
                "supporting_excerpt_ids": ["anc_0"],
                "contradicting_excerpt_ids": [],
                "supporting_span": "def verify_token",
                "explanation": "Defines verify_token.",
            }
        ),
    )
    assert res_snake.grounding is not None
    assert res_snake.grounding.semantic_status == "supported"
    assert res_snake.grounding.full_coverage_allowed is True
