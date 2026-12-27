"""Unit tests for Priority 3 atomic, evidence-grounded ExpectedFact checklists."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ai_interviewer.evaluator.asked_handler import (
    PendingChecklistSpec,
    resolve_adhoc_checklist,
)
from ai_interviewer.evaluator.grader import grade_answer
from ai_interviewer.llm_gateway import (
    BuiltPrompt,
    GenerationConfig,
    LLMGateway,
    MockLLMRuntime,
    RankedExcerpt,
    RawGeneration,
)
from ai_interviewer.models import CodeAnchor, ExpectedFact, FactGroundingResult
from ai_interviewer.planner.templates import make_expected_fact
from ai_interviewer.state_evidence import (
    ValidationContext,
    deduplicate_grounded_facts,
)


def _init_repo(repo_dir: Path, files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Author"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "author@example.com"], cwd=repo_dir, check=True, capture_output=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def test_atomic_fact_categories_ids_and_deduplication(tmp_path: Path) -> None:
    anc1 = CodeAnchor(repo="auth", path="middleware.py", start_line=1, end_line=5)
    anc2 = CodeAnchor(repo="auth", path="middleware.py", start_line=6, end_line=10)

    f1 = make_expected_fact(
        pq_seed="s1",
        fact_tag="t1",
        text="The middleware extracts the token from the Authorization header.",
        anchors=[anc1],
        required=True,
        category="security",
        parent_pq_id="pq_123",
    )
    # Near-duplicate wording variation (missing leading article & trailing period)
    f1_dup = make_expected_fact(
        pq_seed="s2",
        fact_tag="t2",
        text="middleware extracts token from Authorization header",
        anchors=[anc2],
        required=False,
        category="security",
    )
    # Distinct technical claim mentioning same component -> MUST NOT be merged
    f2 = make_expected_fact(
        pq_seed="s3",
        fact_tag="t3",
        text="The middleware verifies the JWT signature.",
        anchors=[anc2],
        required=True,
        category="security",
    )

    assert f1.category == "security"
    assert f1.parent_pq_id == "pq_123"
    deduped = deduplicate_grounded_facts([f1, f1_dup, f2])
    assert len(deduped) == 2
    assert len(deduped[0].anchors) == 2
    assert deduped[0].required is True
    assert deduped[1].text == "The middleware verifies the JWT signature."


def test_adhoc_mt07_atomic_checklist_with_metadata_and_ev01(tmp_path: Path) -> None:
    repo_dir = tmp_path / "auth"
    _init_repo(
        repo_dir,
        {
            "middleware.py": (
                "def auth_middleware(request):\n"
                "    token = request.headers.get('Authorization')\n"
                "    payload = verify_jwt_signature(token)\n"
                "    check_expiration(payload)\n"
                "    request.user = payload['sub']\n"
            )
        },
    )
    ctx = ValidationContext(repo_paths={"auth": repo_dir})
    anc = CodeAnchor(repo="auth", path="middleware.py", start_line=1, end_line=5)
    ex = RankedExcerpt(excerpt_id="ex_mw", source_type="code", content="")
    pending = PendingChecklistSpec(
        question_text="Explain how auth_middleware works.",
        project_id="proj_auth",
        repo_name="auth",
        project_name="AuthService",
        area="understanding",
        level=2,
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_mw": anc},
        reasons_by_excerpt_id={"ex_mw": "symbol_match"},
    )

    seen_mt07_prompts: list[str] = []

    def _responder(prompt: BuiltPrompt, _cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-07":
            seen_mt07_prompts.append(prompt.user_content)
            return RawGeneration(
                text=json.dumps(
                    {
                        "facts": [
                            {
                                "text": "Extracts the token from request.headers Authorization.",
                                "excerpt_ids": ["ex_mw"],
                                "required": True,
                                "category": "data_flow",
                            },
                            {
                                "text": "Verifies the JWT signature with verify_jwt_signature.",
                                "excerpt_ids": ["ex_mw"],
                                "required": True,
                                "category": "security",
                            },
                            {
                                "text": "Uses Redis rate limiting on failed logins.",
                                "excerpt_ids": ["ex_mw"],
                                "required": False,
                                "category": "security",
                            },
                        ]
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "EV-01":
            if "Redis rate limiting" in prompt.user_content:
                payload = {
                    "status": "unsupported",
                    "supporting_excerpt_ids": [],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": None,
                    "explanation": "Excerpt does not mention Redis or rate limiting.",
                }
            else:
                payload = {
                    "status": "supported",
                    "supporting_excerpt_ids": ["ex_mw"],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": "L2-L4",
                    "explanation": "Directly present in middleware.py.",
                }
            return RawGeneration(
                text=json.dumps(payload),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(text="{}", finish_reason="stop")

    gw = LLMGateway(runtime=MockLLMRuntime(responder=_responder))
    facts, mode, calls, _ = resolve_adhoc_checklist(
        pending, gateway=gw, validation_context=ctx
    )
    assert mode == "adhoc_mt07"
    assert calls == 1
    assert seen_mt07_prompts and "target_area" in seen_mt07_prompts[0]
    assert len(facts) == 2
    assert [f.category for f in facts] == ["data_flow", "security"]
    assert all(f.grounding is not None and f.grounding.semantic_status == "supported" for f in facts)


def test_partial_answer_against_atomic_checklist_preserves_partial_coverage(tmp_path: Path) -> None:
    anc = CodeAnchor(repo="auth", path="middleware.py", start_line=1, end_line=5)

    def _grounded(fid: str, text: str) -> ExpectedFact:
        return ExpectedFact(
            fact_id=fid,
            text=text,
            anchors=[anc],
            required=True,
            category="security",
            grounding=FactGroundingResult(
                fact_id=fid,
                structural_valid=True,
                structural_status="valid",
                semantic_status="supported",
                assessable=True,
                full_coverage_allowed=True,
                validation_method="llm_semantic",
            ),
        )

    from ai_interviewer.evaluator.asked_handler import AskedTurnRecord

    rec = AskedTurnRecord(
        turn_index=1,
        asked_text="Explain how auth_middleware works.",
        source="interviewer_own",
        similarity=0.0,
        h02_calibrated=False,
        topic_changed=True,
        classification_scope="technical_mapped",
        mapped_project_id="proj_auth",
        mapped_area="understanding",
        mapped_level=2,
        grounding_mode="repo_grounded",
        checklist_mode="adhoc_mt07",
        expected_facts=[
            _grounded("f1", "Extracts token from Authorization header."),
            _grounded("f2", "Verifies token signature."),
            _grounded("f3", "Checks token expiration."),
            _grounded("f4", "Attaches authenticated user to request."),
        ],
    )
    gw = LLMGateway(
        runtime=MockLLMRuntime(
            responder=lambda _p, _c: RawGeneration(
                text=json.dumps(
                    {
                        "fact_results": [
                            {"fact_id": "f1", "status": "covered"},
                            {"fact_id": "f2", "status": "covered"},
                            {"fact_id": "f3", "status": "absent"},
                            {"fact_id": "f4", "status": "absent"},
                        ],
                        "specificity": "vague",
                        "manipulation_flags": [],
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        )
    )
    graded = grade_answer(
        rec,
        "The middleware reads the Authorization header and verifies the token signature.",
        gateway=gw,
    )
    statuses = {r.fact_id: r.status for r in graded.output.fact_results}
    assert statuses == {"f1": "covered", "f2": "covered", "f3": "absent", "f4": "absent"}
    assert graded.output.specificity == "vague"


def test_required_optional_safeguards_in_adhoc_checklist(tmp_path: Path) -> None:
    repo_dir = tmp_path / "auth"
    _init_repo(
        repo_dir,
        {
            "middleware.py": (
                "def auth_middleware(request):\n"
                "    token = request.headers.get('Authorization')\n"
                "    return verify_sig(token)\n"
            )
        },
    )
    ctx = ValidationContext(repo_paths={"auth": repo_dir})
    anc = CodeAnchor(repo="auth", path="middleware.py", start_line=1, end_line=3)
    ex = RankedExcerpt(excerpt_id="ex_mw", source_type="code", content="")
    pending = PendingChecklistSpec(
        question_text="Explain how auth_middleware works.",
        project_id="proj_auth",
        repo_name="auth",
        excerpts=[ex],
        anchors_by_excerpt_id={"ex_mw": anc},
        reasons_by_excerpt_id={"ex_mw": "symbol_match"},
    )

    def _responder(prompt: BuiltPrompt, _cfg: GenerationConfig) -> RawGeneration:
        if prompt.task_id == "MT-07":
            return RawGeneration(
                text=json.dumps(
                    {
                        "facts": [
                            {
                                "text": "Partially supported claim marked required by model.",
                                "excerpt_ids": ["ex_mw"],
                                "required": True,
                                "category": "security",
                            },
                            {
                                "text": "Extracts token from Authorization header marked optional by model.",
                                "excerpt_ids": ["ex_mw"],
                                "required": False,
                                "category": "data_flow",
                            },
                        ]
                    }
                ),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if prompt.task_id == "EV-01":
            if "Partially supported" in prompt.user_content:
                payload = {
                    "status": "partially_supported",
                    "supporting_excerpt_ids": ["ex_mw"],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": "L2",
                    "explanation": "Only partially supported.",
                }
            else:
                payload = {
                    "status": "supported",
                    "supporting_excerpt_ids": ["ex_mw"],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": "L2",
                    "explanation": "Fully supported.",
                }
            return RawGeneration(
                text=json.dumps(payload),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(text="{}", finish_reason="stop")

    gw = LLMGateway(runtime=MockLLMRuntime(responder=_responder))
    facts, mode, _, _ = resolve_adhoc_checklist(pending, gateway=gw, validation_context=ctx)
    assert mode == "adhoc_mt07"
    assert len(facts) == 2
    # Partially supported fact downgraded to required=False; fully supported fact promoted to required=True
    assert facts[0].required is False
    assert facts[1].required is True


def test_deduplication_preserves_negation_numbers_and_distinct_operations() -> None:
    anc1 = CodeAnchor(repo="auth", path="middleware.py", start_line=1, end_line=3)
    anc2 = CodeAnchor(repo="auth", path="middleware.py", start_line=4, end_line=6)

    cases = [
        # Positive vs negative
        (
            "The function caches valid tokens for requests in memory.",
            "The function never caches valid tokens for requests in memory.",
        ),
        # Negation difference
        (
            "Token signature validation is enabled for incoming requests.",
            "Token signature validation is not enabled for incoming requests.",
        ),
        # Numeric difference
        (
            "Retries failed requests up to 3 times before raising error.",
            "Retries failed requests up to 5 times before raising error.",
        ),
        # Different technical operations / identifiers
        (
            "Calls verify_token before storing the validated order record.",
            "Calls validate_token before storing the validated order record.",
        ),
        # Similar wording with different meanings
        (
            "Reads the authentication token from request headers.",
            "Writes the authentication token to response headers.",
        ),
    ]
    for i, (t1, t2) in enumerate(cases):
        f1 = make_expected_fact(pq_seed=f"c{i}", fact_tag="a", text=t1, anchors=[anc1], required=True)
        f2 = make_expected_fact(pq_seed=f"c{i}", fact_tag="b", text=t2, anchors=[anc2], required=True)
        assert len(deduplicate_grounded_facts([f1, f2])) == 2, f"Should not merge: {t1!r} vs {t2!r}"

    # Duplicate wording with different anchors + optional/required -> merged preserving both anchors and required=True
    d1 = make_expected_fact(
        pq_seed="d",
        fact_tag="1",
        text="Extracts the token from the Authorization header.",
        anchors=[anc1],
        required=False,
        category="data_flow",
    )
    d2 = make_expected_fact(
        pq_seed="d",
        fact_tag="2",
        text="extracts token from Authorization header",
        anchors=[anc2],
        required=True,
        category="data_flow",
    )
    merged = deduplicate_grounded_facts([d1, d2])
    assert len(merged) == 1
    assert len(merged[0].anchors) == 2
    assert merged[0].required is True

