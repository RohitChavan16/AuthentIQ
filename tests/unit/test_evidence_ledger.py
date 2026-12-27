"""Unit tests for append-only EvidenceLedger (T-1.4)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ai_interviewer.models import (
    AnswerAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceItem,
    FactGroundingResult,
    ResumeAnchor,
)
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_context(tmp_path: Path) -> tuple[ValidationContext, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "main.py")
    _git(repo, "commit", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD")

    ctx = ValidationContext(
        repo_paths={"repo": repo},
        resume_text="Implemented run() in main.py.",
        jd_text="Requires Python experience.",
        answers={1: "run returns 1 deterministically."},
    )
    return ctx, sha


def _make_item(
    evidence_id: str,
    *,
    area: str = "understanding",
    anchors: list | None = None,
    source_type: str = "code",
    turn_index: int | None = None,
) -> EvidenceItem:
    grounding = (
        FactGroundingResult(
            fact_id="f_test",
            structural_valid=True,
            structural_status="valid",
            semantic_status="supported",
            assessable=True,
            full_coverage_allowed=True,
            validation_method="deterministic_template",
        )
        if source_type == "answer"
        else None
    )
    return EvidenceItem(
        evidence_id=evidence_id,
        source_type=source_type,  # type: ignore[arg-type]
        polarity="supports",
        strength="moderate",
        strength_rule_id="RULE_TEST",
        target=("project", "proj_1"),
        area=area,  # type: ignore[arg-type]
        level=1,
        anchors=anchors or [ResumeAnchor(quote="Implemented run()")],
        produced_by="test",
        turn_index=turn_index,
        grounding=grounding,
    )


def test_ledger_inserts_valid_and_preserves_insertion_order(tmp_path: Path, capsys) -> None:
    """Valid items append in order and emit nothing to stdout."""
    ctx, sha = _make_context(tmp_path)
    ledger = EvidenceLedger()

    ev1 = _make_item(
        "ev_1",
        area="understanding",
        anchors=[CodeAnchor(repo="repo", path="main.py", start_line=1, end_line=2)],
    )
    ev2 = _make_item(
        "ev_2",
        area="ownership",
        source_type="answer",
        turn_index=1,
        anchors=[
            CommitAnchor(repo="repo", commit=sha),
            AnswerAnchor(turn=1, quote="returns 1 deterministically"),
        ],
    )

    assert ledger.append(ev1, ctx) is True
    assert ledger.append(ev2, ctx) is True
    assert len(ledger) == 2
    assert [item.evidence_id for item in ledger.items()] == ["ev_1", "ev_2"]
    assert [item.evidence_id for item in ledger.by_area("ownership")] == ["ev_2"]
    assert [item.evidence_id for item in ledger.by_target("project", "proj_1")] == ["ev_1", "ev_2"]

    captured = capsys.readouterr()
    assert captured.out == ""


def test_ledger_drops_invalid_logs_stderr_and_continues_processing(tmp_path: Path, capsys) -> None:
    """Invalid items are dropped with stderr diagnostic; subsequent valid items succeed."""
    ctx, _sha = _make_context(tmp_path)
    ledger = EvidenceLedger()

    invalid_missing_file = _make_item(
        "ev_bad_1",
        anchors=[CodeAnchor(repo="repo", path="missing.py", start_line=1, end_line=1)],
    )
    # Multi-anchor item where first anchor is valid and second is invalid: must NOT partially insert.
    invalid_partial = _make_item(
        "ev_bad_2",
        anchors=[
            CodeAnchor(repo="repo", path="main.py", start_line=1, end_line=2),
            ResumeAnchor(quote="Nonexistent resume claim"),
        ],
    )
    invalid_brief_answer = _make_item(
        "ev_bad_3",
        source_type="answer",
        turn_index=1,
        anchors=[AnswerAnchor(turn=1, quote="returns 1")],
    )
    valid_after = _make_item(
        "ev_good",
        anchors=[ResumeAnchor(quote="Implemented run() in main.py.")],
    )

    assert ledger.append(invalid_missing_file, ctx) is False
    assert ledger.append(invalid_partial, ctx) is False
    assert ledger.append(invalid_brief_answer, ctx, in_brief=True) is False
    assert len(ledger) == 0

    # Subsequent valid item still inserts cleanly.
    assert ledger.append(valid_after, ctx) is True
    assert len(ledger) == 1
    assert [item.evidence_id for item in ledger] == ["ev_good"]

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ev_bad_1" in captured.err
    assert "ev_bad_2" in captured.err
    assert "ev_bad_3" in captured.err


def test_answer_quote_anchor_validation_is_syntactic_not_semantic(tmp_path: Path) -> None:
    """Valid answer/code anchors pass, even when code is unrelated to the answer claim.

    This records the validator boundary: relation is inherited from the
    ExpectedFact/checklist pairing, not proven by EvidenceLedger itself.
    """
    ctx, _sha = _make_context(tmp_path)
    ctx.set_answer(2, "The cache expires after ten seconds.")
    ledger = EvidenceLedger()
    unrelated = _make_item(
        "ev_unrelated_but_resolvable",
        source_type="answer",
        turn_index=2,
        anchors=[
            AnswerAnchor(turn=2, quote="cache expires after ten seconds"),
            CodeAnchor(repo="repo", path="main.py", start_line=1, end_line=2),
        ],
    )
    relevant = _make_item(
        "ev_relevant",
        source_type="answer",
        turn_index=1,
        anchors=[
            AnswerAnchor(turn=1, quote="run returns 1 deterministically"),
            CodeAnchor(repo="repo", path="main.py", start_line=1, end_line=2),
        ],
    )
    invalid_quote = _make_item(
        "ev_invalid_answer_quote",
        source_type="answer",
        turn_index=1,
        anchors=[
            AnswerAnchor(turn=1, quote="not in the candidate answer"),
            CodeAnchor(repo="repo", path="main.py", start_line=1, end_line=2),
        ],
    )
    out_of_range = _make_item(
        "ev_out_of_range_code",
        source_type="answer",
        turn_index=1,
        anchors=[
            AnswerAnchor(turn=1, quote="run returns 1 deterministically"),
            CodeAnchor(repo="repo", path="main.py", start_line=99, end_line=100),
        ],
    )
    missing_code = _make_item(
        "ev_missing_code",
        source_type="answer",
        turn_index=1,
        anchors=[
            AnswerAnchor(turn=1, quote="run returns 1 deterministically"),
            CodeAnchor(repo="repo", path="missing.py", start_line=1, end_line=1),
        ],
    )

    assert ledger.append(unrelated, ctx) is True
    assert ledger.append(relevant, ctx) is True
    assert ledger.append(invalid_quote, ctx) is False
    assert ledger.append(out_of_range, ctx) is False
    assert ledger.append(missing_code, ctx) is False
    assert ledger.append(unrelated, ctx) is False  # duplicate ID is rejected
    assert [item.evidence_id for item in ledger.items()] == ["ev_unrelated_but_resolvable", "ev_relevant"]


def test_ledger_is_append_only_and_rejects_duplicates_and_mutation(tmp_path: Path, capsys) -> None:
    """Accepted evidence cannot be replaced, deleted, or mutated through public API."""
    ctx, _sha = _make_context(tmp_path)
    ledger = EvidenceLedger()

    for forbidden_attr in ("clear", "remove", "pop", "replace", "__setitem__", "__delitem__"):
        assert not hasattr(ledger, forbidden_attr)

    ev = _make_item("ev_1", anchors=[ResumeAnchor(quote="Implemented run()")])
    assert ledger.append(ev, ctx) is True

    # Mutating caller's input or returned defensive copy does not mutate stored item.
    ev.anchors.clear()
    retrieved = ledger.get("ev_1")
    assert retrieved is not None
    assert len(retrieved.anchors) == 1
    retrieved.anchors.clear()
    assert len(ledger.items()[0].anchors) == 1

    # Duplicate evidence_id is dropped without overwriting.
    dup = _make_item("ev_1", area="design_reasoning", anchors=[ResumeAnchor(quote="Implemented run()")])
    assert ledger.append(dup, ctx) is False
    assert len(ledger) == 1
    assert ledger.get("ev_1").area == "understanding"  # type: ignore[union-attr]

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "duplicate" in captured.err.lower()


def test_ledger_handles_unexpected_internal_error_without_raising(tmp_path: Path, monkeypatch, capsys) -> None:
    """Unexpected validator exceptions are caught, logged to stderr, and drop the item."""
    ctx, _sha = _make_context(tmp_path)
    ledger = EvidenceLedger()
    ev = _make_item("ev_err", anchors=[ResumeAnchor(quote="Implemented run()")])

    def _boom(*_args, **_kwargs):
        raise RuntimeError("unexpected internal failure")

    monkeypatch.setattr("ai_interviewer.state_evidence.ledger.validate_evidence_item", _boom)

    assert ledger.append(ev, ctx) is False
    assert len(ledger) == 0

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unexpected" in captured.err.lower()
