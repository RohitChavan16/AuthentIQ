"""Priority 2: Ownership Evidence Routing Validation (QT-7 suggested_verbatim vs interviewer_own)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.judgment import (
    JudgmentEngine,
    TurnEvaluationRecord,
    resolve_ownership_turn_target,
    scope_key,
)
from ai_interviewer.llm_gateway.prompts import BuiltPrompt
from ai_interviewer.llm_gateway.runtime import (
    GenerationConfig,
    MockLLMRuntime,
    RawGeneration,
    _parse_prompt_blocks,
)
from ai_interviewer.models import (
    AnswerAnchor,
    EvidenceItem,
    Evaluation,
    ExpectedFact,
    FactResult,
    FeedbackContent,
)
from ai_interviewer.planner.selector import SelectedSuggestion


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(repo: Path, files: dict[str, str], *, message: str = "initial commit") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "author@example.com")
    _git(repo, "config", "user.name", "Author")
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)


def _ownership_responder(prompt: BuiltPrompt, _config: GenerationConfig) -> RawGeneration:
    blocks = _parse_prompt_blocks(prompt.user_content)
    payload = MockLLMRuntime._build_deterministic_payload(prompt.task_id, blocks)  # noqa: SLF001
    return RawGeneration(text=json.dumps(payload), finish_reason="stop", evaluation_provenance="runtime_declared")


class _NonMockTestRuntime(MockLLMRuntime):
    """Test runtime with its own generate() so copilot.record() exercises real MT-08/MT-09 grading."""

    @property
    def runtime_id(self) -> str:
        return "local_test_runtime"

    def __init__(self) -> None:
        super().__init__(responder=_ownership_responder)

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        return super().generate(prompt, config).model_copy(
            update={"evaluation_provenance": "runtime_declared"}
        )


def test_planned_qt7_suggested_verbatim_routes_ownership_evidence_to_target_claim(tmp_path: Path) -> None:
    """Planned QT-7 suggested_verbatim question routes grounded answer evidence to its AtomicClaimRecord."""
    alpha_repo = tmp_path / "alpha_store"
    _init_repo(
        alpha_repo,
        {
            "src/store.py": (
                "import sqlite3\n\n"
                "def init_db(path: str) -> sqlite3.Connection:\n"
                "    conn = sqlite3.connect(path)\n"
                "    conn.execute('CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)')\n"
                "    return conn\n"
            ),
            "src/cli.py": "def main() -> None:\n    print('ok')\n",
        },
    )
    beta_repo = tmp_path / "beta_tools"
    _init_repo(
        beta_repo,
        {"src/worker.py": "def run_worker() -> str:\n    return 'done'\n"},
    )

    resume_txt = (
        "PROJECTS\n"
        "AlphaStore\n"
        "- Built sqlite storage engine in src/store.py with table initialization.\n"
        "- Built command line interface runner in src/cli.py.\n"
        "\n"
        "BetaTools\n"
        "- Built background worker queue in src/worker.py.\n"
    )
    resume_path = tmp_path / "resume.txt"
    resume_pdf = tmp_path / "resume.pdf"
    jd_path = tmp_path / "job_description.md"
    resume_path.write_text(resume_txt, encoding="utf-8")
    resume_pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    jd_path.write_text("Backend engineer with Python, sqlite, and CLI experience.\n", encoding="utf-8")

    copilot = AuthentIQCopilot(runtime=_NonMockTestRuntime())
    copilot.start(
        resume={"pdf_path": str(resume_pdf), "text_path": str(resume_path)},
        repos=[
            {"name": "alpha_store", "url": str(alpha_repo), "path": str(alpha_repo)},
            {"name": "beta_tools", "url": str(beta_repo), "path": str(beta_repo)},
        ],
        job_description={"path": str(jd_path)},
        build_results=[],
        mode="copilot",
    )

    prep = copilot._preparation  # noqa: SLF001
    assert prep is not None and prep.question_pool is not None
    pool = prep.question_pool

    qt7_candidates = [
        q
        for q in (*pool.questions, *pool.all_candidates)
        if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-7"
        and "sqlite" in q.targets
        and any(t.startswith("clm_") for t in q.targets)
    ]
    assert qt7_candidates, "Expected a planned QT-7 question targeting sqlite and an AtomicClaimRecord"
    qt7_q = qt7_candidates[0]
    target_claim_id = next(t for t in qt7_q.targets if t.startswith("clm_"))

    # Call suggest() to transition state machine READY -> SUGGESTED, then present the planned QT-7 question.
    copilot.suggest()
    copilot._outstanding_suggestion = SelectedSuggestion(  # noqa: SLF001
        question=qt7_q,
        reason=qt7_q.reason,
        directive="need_order",
        template_id="QT-7",
        is_repo_grounded=True,
        grounding_mode="repo_grounded",
    )
    copilot.asked(qt7_q.text)
    asked_rec = copilot.current_asked_record
    assert asked_rec is not None
    assert asked_rec.source == "suggested_verbatim"
    assert asked_rec.mapped_area == "ownership"
    assert asked_rec.mapped_level == 2
    assert target_claim_id in asked_rec.matched_targets

    answer_text = (
        "In src/store.py, init_db connects via sqlite3.connect(path) and creates the kv table "
        "with primary key k and text value v."
    )
    copilot.record(answer_text)

    j_state = copilot._judgment_state  # noqa: SLF001
    assert j_state is not None
    assert 1 not in j_state.unassigned_turn_evaluations

    target_claim = next(c for c in j_state.atomic_claims if c.claim_id == target_claim_id)
    target_scope = scope_key(
        target_claim.project_id,
        target_claim.contribution_category or "implementation",
        target_claim.contribution_scope,
    )
    target_proc = j_state.contribution_assessments[target_scope]
    assert (
        target_proc.level_1_what.status == "demonstrated"
        or target_proc.level_2_how.status == "demonstrated"
    ), f"Expected target claim ownership assessment to advance, got: {target_proc}"

    # Grounded answer evidence is linked specifically to target_claim_id.
    claim_links = [lnk for lnk in j_state.evidence_links if lnk.claim_id == target_claim_id]
    assert claim_links, "Expected JudgmentEvidenceLink(s) attached to the target AtomicClaimRecord"
    linked_ev = [
        item
        for item in copilot._adapter._ledger.items()  # noqa: SLF001
        if item.evidence_id in {lnk.evidence_id for lnk in claim_links}
        and any(isinstance(a, AnswerAnchor) for a in item.anchors)
    ]
    assert linked_ev, "Expected grounded AnswerAnchor EvidenceItem linked to the target claim"

    # Unrelated claims and unrelated projects must NOT receive turn-1 answer evidence links.
    turn1_ev_ids = {
        item.evidence_id
        for item in copilot._adapter._ledger.items()  # noqa: SLF001
        if any(isinstance(a, AnswerAnchor) and a.turn == 1 for a in item.anchors)
    }
    unrelated_claims = [c for c in j_state.atomic_claims if c.claim_id != target_claim_id]
    assert unrelated_claims
    for other in unrelated_claims:
        other_scope = scope_key(
            other.project_id,
            other.contribution_category or "implementation",
            other.contribution_scope,
        )
        assert j_state.contribution_assessments[other_scope].level_2_how.status == "not_assessed"
        assert not any(
            lnk.claim_id == other.claim_id and lnk.evidence_id in turn1_ev_ids
            for lnk in j_state.evidence_links
        )

    # External ownership level and final verdict remain unchanged (policy gates intact).
    report = copilot.report()
    assert report["verdict"] == "Inconclusive"
    assert report["skills"]["ownership"]["level"] is None


def test_interviewer_own_rejection_remains_intact_and_unassigned(tmp_path: Path) -> None:
    """Confirm interviewer_own ownership questions remain rejected with interviewer_own_not_ownership_evidence."""
    alpha_repo = tmp_path / "alpha_store"
    _init_repo(
        alpha_repo,
        {
            "src/store.py": (
                "import sqlite3\n\n"
                "def init_db(path: str) -> sqlite3.Connection:\n"
                "    return sqlite3.connect(path)\n"
            ),
        },
    )
    resume_txt = "PROJECTS\nAlphaStore\n- Built sqlite storage engine in src/store.py.\n"
    resume_path = tmp_path / "resume.txt"
    resume_pdf = tmp_path / "resume.pdf"
    jd_path = tmp_path / "job_description.md"
    resume_path.write_text(resume_txt, encoding="utf-8")
    resume_pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    jd_path.write_text("Backend engineer with Python and sqlite.\n", encoding="utf-8")

    copilot = AuthentIQCopilot(runtime=_NonMockTestRuntime())
    copilot.start(
        resume={"pdf_path": str(resume_pdf), "text_path": str(resume_path)},
        repos=[{"name": "alpha_store", "url": str(alpha_repo), "path": str(alpha_repo)}],
        job_description={"path": str(jd_path)},
        build_results=[],
        mode="copilot",
    )
    copilot.suggest()
    copilot.asked("Did you personally write the sqlite storage engine in AlphaStore?")
    asked_rec = copilot.current_asked_record
    assert asked_rec is not None
    assert asked_rec.source == "interviewer_own"

    copilot.record("Yes, I personally wrote the sqlite storage engine.")
    j_state = copilot._judgment_state  # noqa: SLF001
    assert j_state is not None
    turn_rec = next(t for t in copilot.turn_evaluation_history if t.turn_index == 1)
    if turn_rec.asked_record.mapped_area == "ownership":
        resolved_claim, _cat, _scope, _mode, err = resolve_ownership_turn_target(j_state, turn_rec)
        assert resolved_claim is None
        assert err == "interviewer_own_not_ownership_evidence"
        assert 1 in j_state.unassigned_turn_evaluations
    turn1_ev_ids = {
        item.evidence_id
        for item in copilot._adapter._ledger.items()  # noqa: SLF001
        if any(isinstance(a, AnswerAnchor) and a.turn == 1 for a in item.anchors)
    }
    assert not any(
        lnk.claim_id is not None and lnk.evidence_id in turn1_ev_ids
        for lnk in j_state.evidence_links
    )
