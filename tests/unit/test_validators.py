"""Unit tests for reference-compatible evidence validators (T-1.4)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_interviewer.models import (
    AnswerAnchor,
    BuildAnchor,
    CodeAnchor,
    CommitAnchor,
    EvidenceItem,
    JobDescriptionAnchor,
    ResumeAnchor,
)
from ai_interviewer.state_evidence.validators import (
    MAX_PATH_BYTES,
    ValidationContext,
    is_commit_id,
    normalize,
    path_problem,
    validate_anchor,
    validate_evidence_item,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"


def _load_kit_reference():
    """Import starter-kit/harness/reference.py without writing bytecode into starter-kit/."""
    prev_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import reference as kit_ref

        return kit_ref
    finally:
        sys.dont_write_bytecode = prev_flag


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


def _init_temp_repo(base_dir: Path, name: str = "demo-repo") -> tuple[Path, str, str]:
    """Create a temporary git repo with branch main and an unreachable side-branch commit."""
    repo = base_dir / name
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev User")

    src = repo / "src"
    src.mkdir()
    (src / "app.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (repo / "empty.txt").write_bytes(b"")
    (repo / "no_newline.txt").write_text("only_one_line", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    main_commit = _git(repo, "rev-parse", "HEAD")

    # Add an uncommitted working-tree file (must NOT validate against main).
    (src / "uncommitted.py").write_text("secret = 1\n", encoding="utf-8")

    # Create a commit on a separate branch NOT merged into main.
    _git(repo, "checkout", "-b", "side-branch")
    (src / "side.py").write_text("side = 1\n", encoding="utf-8")
    _git(repo, "add", "src/side.py")
    _git(repo, "commit", "-m", "side branch commit")
    side_commit = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "main")
    return repo, main_commit, side_commit


def test_parity_with_starter_kit_reference_helpers(tmp_path: Path) -> None:
    """normalize, is_commit_id, path_problem, and Reference match starter-kit verbatim."""
    kit_ref = _load_kit_reference()

    samples = [
        "  hello \t\r\n  world   ",
        "\n\t  a   b\nc  ",
        "",
        "   ",
    ]
    for text in samples:
        assert normalize(text) == kit_ref.normalize(text)

    for cid in ("a1b2c3d", "0" * 40, "a1b2c3", "A1B2C3D", "zzzzzzz", "0" * 41):
        assert is_commit_id(cid) == kit_ref.is_commit_id(cid)

    paths = [
        "src/app.py",
        "/src/app.py",
        "src//app.py",
        "src/app.py/",
        "./src/app.py",
        "src/../app.py",
        "bad\0path.py",
        "a" * (MAX_PATH_BYTES + 1),
    ]
    for path in paths:
        assert (path_problem(path) is None) == (kit_ref.path_problem(path) is None)

    # Also test bare clone layout under reference/repos/<repo>.git like harness Reference()
    repo, main_commit, side_commit = _init_temp_repo(tmp_path)
    run_dir = tmp_path / "run_01"
    bare_dir = run_dir / "reference" / "repos" / "demo-repo.git"
    bare_dir.parent.mkdir(parents=True)
    _git(tmp_path, "clone", "--bare", str(repo), str(bare_dir))

    kit_reference = kit_ref.Reference(str(run_dir))
    ctx = ValidationContext(repo_paths={"demo-repo": repo})

    assert ctx.line_count("demo-repo", "src/app.py")[0] == kit_reference.line_count("demo-repo", "src/app.py")[0] == 3
    assert ctx.line_count("demo-repo", "empty.txt")[0] == kit_reference.line_count("demo-repo", "empty.txt")[0] == 0
    assert ctx.line_count("demo-repo", "no_newline.txt")[0] == kit_reference.line_count("demo-repo", "no_newline.txt")[0] == 1
    assert (ctx.commit_problem("demo-repo", main_commit) is None) == (kit_reference.commit_problem("demo-repo", main_commit) is None)
    assert (ctx.commit_problem("demo-repo", side_commit) is None) == (kit_reference.commit_problem("demo-repo", side_commit) is None)


def test_code_evidence_validation_cases(tmp_path: Path) -> None:
    """Validate valid/missing/uncommitted files, invalid paths, line bounds, and git failures."""
    repo, _main_commit, _side_commit = _init_temp_repo(tmp_path)
    missing_repo = tmp_path / "not-a-repo"
    missing_repo.mkdir()

    ctx = ValidationContext(repo_paths={"demo-repo": repo, "broken-repo": missing_repo})

    # Valid code anchor
    assert validate_anchor(
        CodeAnchor(repo="demo-repo", path="src/app.py", start_line=1, end_line=3),
        ctx,
    ).valid is True

    # Uncommitted file present only in working tree must be rejected
    res_uncommitted = validate_anchor(
        CodeAnchor(repo="demo-repo", path="src/uncommitted.py", start_line=1, end_line=1),
        ctx,
    )
    assert res_uncommitted.valid is False

    # Missing file on main
    res_missing = validate_anchor(
        CodeAnchor(repo="demo-repo", path="src/does_not_exist.py", start_line=1, end_line=1),
        ctx,
    )
    assert res_missing.valid is False

    # End line beyond file length (app.py has 3 lines)
    res_oob = validate_anchor(
        CodeAnchor(repo="demo-repo", path="src/app.py", start_line=1, end_line=4),
        ctx,
    )
    assert res_oob.valid is False

    # 0-byte empty file rejects lines 1..1
    res_empty = validate_anchor(
        CodeAnchor(repo="demo-repo", path="empty.txt", start_line=1, end_line=1),
        ctx,
    )
    assert res_empty.valid is False

    # Invalid paths rejected
    for bad_path in ("/src/app.py", "src/../app.py", "./src/app.py", "src//app.py", "src/app.py/", "a\0b"):
        res_path = validate_anchor(
            CodeAnchor(repo="demo-repo", path=bad_path, start_line=1, end_line=1),
            ctx,
        )
        assert res_path.valid is False

    # Model rejects start_line < 1 and start_line > end_line
    with pytest.raises(ValidationError):
        CodeAnchor(repo="demo-repo", path="src/app.py", start_line=0, end_line=1)
    with pytest.raises(ValidationError):
        CodeAnchor(repo="demo-repo", path="src/app.py", start_line=3, end_line=2)

    # Defensive check even if constructed via model_construct
    bad_range = CodeAnchor.model_construct(
        type="code", repo="demo-repo", path="src/app.py", start_line=3, end_line=2
    )
    assert validate_anchor(bad_range, ctx).valid is False

    # Git failure on non-git directory
    assert validate_anchor(
        CodeAnchor(repo="broken-repo", path="src/app.py", start_line=1, end_line=1),
        ctx,
    ).valid is False


def test_commit_evidence_validation_cases(tmp_path: Path) -> None:
    """Validate reachable commits, short hashes, unreachable side commits, and git failures."""
    repo, main_commit, side_commit = _init_temp_repo(tmp_path)
    broken = tmp_path / "broken"
    broken.mkdir()
    ctx = ValidationContext(repo_paths={"demo-repo": repo, "broken": broken})

    # Full and 7-char short commit on main pass
    assert validate_anchor(CommitAnchor(repo="demo-repo", commit=main_commit), ctx).valid is True
    assert validate_anchor(CommitAnchor(repo="demo-repo", commit=main_commit[:7]), ctx).valid is True

    # Non-existent commit hash fails
    assert validate_anchor(CommitAnchor(repo="demo-repo", commit="deadbeef"), ctx).valid is False

    # Side-branch commit not ancestor of main fails
    res_side = validate_anchor(CommitAnchor(repo="demo-repo", commit=side_commit), ctx)
    assert res_side.valid is False
    assert res_side.reason is not None and "main" in res_side.reason

    # Invalid commit format rejected by model and defensive validator
    with pytest.raises(ValidationError):
        CommitAnchor(repo="demo-repo", commit="nothex!")
    bad_hash = CommitAnchor.model_construct(type="commit", repo="demo-repo", commit="123")
    assert validate_anchor(bad_hash, ctx).valid is False

    # Git command failure on non-git dir
    assert validate_anchor(CommitAnchor(repo="broken", commit=main_commit), ctx).valid is False


def test_text_evidence_normalization_case_sensitivity_and_context(tmp_path: Path) -> None:
    """Test exact case-sensitive normalized matching for build, resume, jd, and answer."""
    ctx = ValidationContext(
        repo_paths={"demo-repo": tmp_path},
        resume_text="Built   a Raft\nconsensus\tengine in Python.",
        jd_text="Requirements:\n- Distributed   systems\n  experience",
        build_texts={
            "demo-repo": [
                "Compiling...\n3   tests\tpassed",
                "Server started on port 8080",
            ]
        },
        answers={
            1: "Used  AppendEntries\nfor   log replication.",
            2: "",
            3: "   \t\n  ",
        },
    )

    # Exact & whitespace-normalized matches succeed
    assert validate_anchor(
        ResumeAnchor(quote="Built a Raft\tconsensus   engine"),
        ctx,
    ).valid is True
    assert validate_anchor(
        JobDescriptionAnchor(quote="Distributed systems\nexperience"),
        ctx,
    ).valid is True
    assert validate_anchor(
        BuildAnchor(repo="demo-repo", quote="3 tests passed"),
        ctx,
    ).valid is True
    assert validate_anchor(
        BuildAnchor(repo="demo-repo", quote="port 8080"),
        ctx,
    ).valid is True
    # BuildAnchor without quote validates repo build status as a whole
    assert validate_anchor(BuildAnchor(repo="demo-repo", quote=None), ctx).valid is True

    # Case mismatch MUST fail
    assert validate_anchor(
        ResumeAnchor(quote="built a raft consensus engine"),
        ctx,
    ).valid is False
    assert validate_anchor(
        AnswerAnchor(turn=1, quote="used appendentries"),
        ctx,
    ).valid is False

    # Missing substring MUST fail
    assert validate_anchor(
        JobDescriptionAnchor(quote="Kubernetes operator"),
        ctx,
    ).valid is False

    # Answer validation in allowed context vs brief context
    valid_answer = AnswerAnchor(turn=1, quote="AppendEntries for log replication")
    assert validate_anchor(valid_answer, ctx, in_brief=False).valid is True
    brief_res = validate_anchor(valid_answer, ctx, in_brief=True)
    assert brief_res.valid is False
    assert brief_res.reason is not None and "brief" in brief_res.reason

    # Empty / whitespace-only answers cannot be quoted
    assert validate_anchor(AnswerAnchor(turn=2, quote="anything"), ctx).valid is False
    assert validate_anchor(AnswerAnchor(turn=3, quote="anything"), ctx).valid is False

    # Unrecorded future turn cannot be cited
    assert validate_anchor(AnswerAnchor(turn=4, quote="future"), ctx).valid is False

    # Item-level brief check rejects source_type='answer' even with non-answer anchor
    item = EvidenceItem(
        evidence_id="ev_brief_bad",
        source_type="answer",
        polarity="supports",
        strength="moderate",
        strength_rule_id="R1",
        target=("project", "p1"),
        area="understanding",
        level=1,
        anchors=[ResumeAnchor(quote="Built a Raft")],
        produced_by="evaluator",
        turn_index=1,
    )
    assert validate_evidence_item(item, ctx, in_brief=True).valid is False


def test_git_missing_executable_handled_gracefully(tmp_path: Path, monkeypatch) -> None:
    """Missing git binary fails validation cleanly without raising exceptions."""
    repo, main_commit, _ = _init_temp_repo(tmp_path)
    ctx = ValidationContext(repo_paths={"demo-repo": repo})

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)

    def _raise_oserror(*_args, **_kwargs):
        raise OSError("git binary missing")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)

    assert validate_anchor(
        CodeAnchor(repo="demo-repo", path="src/app.py", start_line=1, end_line=1),
        ctx,
    ).valid is False
    assert validate_anchor(
        CommitAnchor(repo="demo-repo", commit=main_commit),
        ctx,
    ).valid is False
