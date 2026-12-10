"""Unit tests for Phase 2 T-2.2 repository intelligence (git & build inspectors)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ai_interviewer.ingest import IngestLimits, IdentityTokens, load_start_inputs
from ai_interviewer.models import BuildFacts, GitFacts
from ai_interviewer.repo_intel import (
    compute_bulk_commit_ratio,
    compute_weak_author_match,
    inspect_build_result,
    inspect_build_results,
    inspect_git_repo,
    inspect_git_repos,
)


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    return env


def _git(cwd: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=_git_env(),
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def _commit_as(
    repo: Path,
    name: str,
    email: str,
    message: str,
    *,
    allow_empty: bool = False,
) -> str:
    cmd = ["-c", f"user.name={name}", "-c", f"user.email={email}", "commit"]
    if allow_empty:
        cmd.append("--allow-empty")
    cmd.extend(["-m", message])
    _git(repo, *cmd)
    return _git(repo, "rev-parse", "HEAD").decode("ascii").strip()


# ---------------------------------------------------------------------------
# Git Inspector Tests
# ---------------------------------------------------------------------------


def test_multi_commit_main_branch_authoritative_and_deterministic(tmp_path: Path, capsys) -> None:
    """Multi-commit inspection reads main only, computes per-path history, and is deterministic."""
    repo = tmp_path / "proj"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("print('v1')\n", encoding="utf-8")
    (repo / "README.md").write_text("# Proj\n", encoding="utf-8")
    _git(repo, "add", "src/app.py", "README.md")
    c1 = _commit_as(repo, "Alice Dev", "alice@example.com", "init")

    (repo / "src" / "app.py").write_text("print('v2')\n", encoding="utf-8")
    (repo / "src" / "util.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "src/app.py", "src/util.py")
    c2 = _commit_as(repo, "Alice Dev", "alice@example.com", "add util")

    # Create a separate non-main branch and dirty uncommitted working-tree file
    _git(repo, "checkout", "-b", "feature")
    (repo / "feature_only.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "feature_only.py")
    _commit_as(repo, "Other Person", "other@example.com", "feature commit")
    _git(repo, "checkout", "main")
    (repo / "uncommitted_dirty.py").write_text("dirty = True\n", encoding="utf-8")

    r1 = inspect_git_repo("proj", repo)
    r2 = inspect_git_repo("proj", repo)
    assert r1.model_dump(exclude={"elapsed_seconds"}) == r2.model_dump(exclude={"elapsed_seconds"})

    assert r1.status == "ok"
    assert isinstance(r1.git_facts, GitFacts)
    assert r1.git_facts.available is True
    assert r1.git_facts.commit_count == 2
    assert r1.git_facts.distinct_author_count == 1
    assert r1.regular_files == ("README.md", "src/app.py", "src/util.py")
    assert "feature_only.py" not in r1.regular_files
    assert "uncommitted_dirty.py" not in r1.regular_files

    assert r1.git_facts.path_commits["README.md"] == [c1]
    assert r1.git_facts.path_commits["src/app.py"] == [c2, c1]
    assert r1.git_facts.path_commits["src/util.py"] == [c2]
    # 2 of 3 main files touched per commit -> bulk_commit_ratio == 2/3
    assert abs(r1.git_facts.bulk_commit_ratio - round(2 / 3, 6)) < 1e-6
    assert capsys.readouterr().out == ""


def test_single_commit_squashed_and_multiple_authors_counts(tmp_path: Path) -> None:
    """Single-commit repo yields bulk_commit_ratio=1.0; author counts normalize case."""
    squashed = tmp_path / "squashed"
    squashed.mkdir()
    _git(squashed, "init", "-b", "main")
    (squashed / "a.py").write_text("a = 1\n", encoding="utf-8")
    (squashed / "b.py").write_text("b = 2\n", encoding="utf-8")
    _git(squashed, "add", "a.py", "b.py")
    c_only = _commit_as(squashed, "Bob", "bob@example.com", "bulk import")

    res_sq = inspect_git_repo("squashed", squashed)
    assert res_sq.status == "ok"
    assert res_sq.git_facts.commit_count == 1
    assert res_sq.git_facts.bulk_commit_ratio == 1.0
    assert "single_commit_history" in res_sq.git_facts.anomalies
    assert res_sq.git_facts.path_commits == {"a.py": [c_only], "b.py": [c_only]}

    # Multi-author with same author appearing multiple times & different casing
    multi = tmp_path / "multi"
    multi.mkdir()
    _git(multi, "init", "-b", "main")
    for idx, (name, email) in enumerate(
        [
            ("Alice", "alice@example.com"),
            ("ALICE", "ALICE@EXAMPLE.COM"),
            ("Alice", "alice@example.com"),
            ("Bob", "bob@example.com"),
        ],
        start=1,
    ):
        (multi / f"f{idx}.py").write_text(f"v = {idx}\n", encoding="utf-8")
        _git(multi, "add", f"f{idx}.py")
        _commit_as(multi, name, email, f"c{idx}")

    res_multi = inspect_git_repo("multi", multi)
    assert res_multi.status == "ok"
    assert res_multi.git_facts.commit_count == 4
    assert res_multi.git_facts.distinct_author_count == 2
    assert res_multi.git_facts.bulk_commit_ratio == 0.25


def test_missing_corrupted_empty_and_missing_main_repos(tmp_path: Path) -> None:
    """Missing, non-git, corrupted, empty, and missing-main repos degrade safely."""
    missing = inspect_git_repo("missing", tmp_path / "does_not_exist")
    assert missing.status == "missing"
    assert missing.git_facts.available is False

    not_dir = tmp_path / "file.txt"
    not_dir.write_text("hello", encoding="utf-8")
    not_dir_res = inspect_git_repo("not_dir", not_dir)
    assert not_dir_res.status == "broken"
    assert not_dir_res.git_facts.available is False

    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    non_git_res = inspect_git_repo("non_git", non_git)
    assert non_git_res.status == "broken"
    assert "no_git" in non_git_res.limits_triggered

    corrupt = tmp_path / "corrupt_git"
    corrupt.mkdir()
    (corrupt / ".git").write_text("not a valid gitdir", encoding="utf-8")
    corrupt_res = inspect_git_repo("corrupt", corrupt)
    assert corrupt_res.status == "broken"
    assert corrupt_res.git_facts.available is False

    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    _git(empty_repo, "init", "-b", "main")
    empty_res = inspect_git_repo("empty_repo", empty_repo)
    assert empty_res.status == "empty"
    assert empty_res.git_facts.available is False

    no_main = tmp_path / "no_main"
    no_main.mkdir()
    _git(no_main, "init", "-b", "develop")
    (no_main / "readme.txt").write_text("hi\n", encoding="utf-8")
    _git(no_main, "add", "readme.txt")
    _commit_as(no_main, "Dev", "dev@example.com", "init develop")
    no_main_res = inspect_git_repo("no_main", no_main)
    assert no_main_res.status == "no_main"
    assert no_main_res.git_facts.available is False


def test_unusual_filenames_symlinks_submodules_and_non_utf8_paths(tmp_path: Path) -> None:
    """Git inspector handles spaces/tabs/newlines, skips symlinks/submodules & non-UTF-8 paths."""
    repo = tmp_path / "weird"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    blob_sha = _git(repo, "hash-object", "-w", "--stdin", input_bytes=b"print(1)\n").decode("ascii").strip()
    link_sha = _git(repo, "hash-object", "-w", "--stdin", input_bytes=b"/etc/passwd").decode("ascii").strip()
    # Arbitrary valid 40-hex SHA for submodule gitlink entry (160000)
    sub_sha = "1234567890abcdef1234567890abcdef12345678"

    # Build a git tree directly via mktree -z so paths with spaces, tabs,
    # non-UTF-8 bytes, symlink (120000), and submodule (160000) work on any OS filesystem.
    sub_tree_entries = b"".join(
        [
            f"100644 blob {blob_sha}\tfile\tname.py\x00".encode("utf-8"),
        ]
    )
    sub_tree_sha = _git(repo, "mktree", "-z", input_bytes=sub_tree_entries).decode("ascii").strip()

    tree_entries = b"".join(
        [
            f"040000 tree {sub_tree_sha}\tdir with spaces\x00".encode("utf-8"),
            f"100755 blob {blob_sha}\tquoted \"file\" name.sh\x00".encode("utf-8"),
            b"100644 blob " + blob_sha.encode("ascii") + b"\tbad_\xff_path.py\x00",
            f"120000 blob {link_sha}\tevil_symlink\x00".encode("utf-8"),
            f"160000 commit {sub_sha}\tvendor_sub\x00".encode("utf-8"),
        ]
    )
    tree_sha = _git(repo, "mktree", "-z", input_bytes=tree_entries).decode("ascii").strip()
    env = _git_env()
    env["GIT_AUTHOR_NAME"] = "Dev"
    env["GIT_AUTHOR_EMAIL"] = "dev@example.com"
    env["GIT_COMMITTER_NAME"] = "Dev"
    env["GIT_COMMITTER_EMAIL"] = "dev@example.com"
    commit_sha = subprocess.run(
        ["git", "commit-tree", tree_sha, "-m", "weird tree"],
        cwd=str(repo),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout.decode("ascii").strip()
    _git(repo, "update-ref", "refs/heads/main", commit_sha)

    res = inspect_git_repo("weird", repo)
    assert res.status == "ok"
    assert res.skipped_symlinks == 1
    assert res.skipped_submodules == 1
    assert res.non_utf8_paths_skipped >= 1
    assert res.regular_files == ("dir with spaces/file\tname.py", 'quoted "file" name.sh')
    assert "evil_symlink" not in res.regular_files
    assert "vendor_sub" not in res.regular_files
    assert res.git_facts.path_commits["dir with spaces/file\tname.py"] == [commit_sha]
    assert res.git_facts.path_commits['quoted "file" name.sh'] == [commit_sha]
    assert any("symlinks_skipped:1" in a for a in res.git_facts.anomalies)
    assert any("submodules_skipped:1" in a for a in res.git_facts.anomalies)


def test_git_subprocess_timeout_and_batch_isolation(tmp_path: Path, monkeypatch) -> None:
    """Git timeouts fail cleanly; one broken repo does not stop sibling inspection."""
    good = tmp_path / "good"
    good.mkdir()
    _git(good, "init", "-b", "main")
    (good / "main.py").write_text("pass\n", encoding="utf-8")
    _git(good, "add", "main.py")
    _commit_as(good, "Dev", "dev@example.com", "init")

    batch = inspect_git_repos(
        [
            {"name": "broken_one", "path": str(tmp_path / "absent")},
            {"name": "good_one", "path": str(good)},
        ]
    )
    assert len(batch) == 2
    assert batch[0].status == "missing"
    assert batch[0].git_facts.available is False
    assert batch[1].status == "ok"
    assert batch[1].git_facts.available is True

    # Simulate timeout on git subprocess
    def _timeout_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["git"], timeout=0.1)

    monkeypatch.setattr("ai_interviewer.repo_intel.git_inspector.subprocess.run", _timeout_run)
    timed = inspect_git_repo("good_one", good, timeout_seconds=0.1)
    assert timed.status == "timeout"
    assert timed.git_facts.available is False
    assert "timeout" in timed.limits_triggered


def test_weak_author_match_behavior_and_privacy(tmp_path: Path, capsys) -> None:
    """Weak author match handles missing/partial identity and never logs raw identity."""
    repo = tmp_path / "auth"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _commit_as(repo, "Anjali Nambiar", "anjali.nambiar@mailbox.example", "c1")
    (repo / "b.py").write_text("b = 2\n", encoding="utf-8")
    _git(repo, "add", "b.py")
    _commit_as(repo, "External Contributor", "other@example.com", "c2")

    # Missing identity -> None
    r_none = inspect_git_repo("auth", repo, identity=None)
    assert r_none.git_facts.author_match is None

    # Empty identity -> None
    r_empty = inspect_git_repo("auth", repo, identity=IdentityTokens())
    assert r_empty.git_facts.author_match is None

    # Full match on 1 of 2 commits -> 0.5
    full_id = IdentityTokens(
        candidate_name="Anjali Nambiar",
        name_tokens=("Anjali", "Nambiar"),
        emails=("anjali.nambiar@mailbox.example",),
    )
    r_full = inspect_git_repo("auth", repo, identity=full_id)
    assert r_full.git_facts.author_match == 0.5

    # Partial token match (only last name known, email unknown)
    partial_id = IdentityTokens(name_tokens=("Nambiar",))
    r_partial = inspect_git_repo("auth", repo, identity=partial_id)
    assert r_partial.git_facts.author_match == 0.425

    # Mismatch
    mismatch_id = IdentityTokens(
        candidate_name="Different Candidate",
        name_tokens=("Different", "Candidate"),
        emails=("diff@example.com",),
    )
    r_mismatch = inspect_git_repo("auth", repo, identity=mismatch_id)
    assert r_mismatch.git_facts.author_match == 0.0

    # Empty commits list -> None
    assert compute_weak_author_match([], full_id) is None
    assert compute_bulk_commit_ratio([], frozenset({"a.py"})) == 0.0

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Anjali" not in captured.err
    assert "anjali.nambiar@mailbox.example" not in captured.err


# ---------------------------------------------------------------------------
# Build Inspector Tests
# ---------------------------------------------------------------------------


def test_build_success_success_and_success_with_run_failure(tmp_path: Path) -> None:
    """Distinguishes clean build+run success from build success with non-zero run exit."""
    b_ok = tmp_path / "b_ok.log"
    b_ok.write_text("python -m compileall app.py\n", encoding="utf-8")
    r_ok = tmp_path / "r_ok.txt"
    r_ok.write_text("Ran 12 tests in 0.02s\n52 passed, 0 failed\nOK\n", encoding="utf-8")

    res_ok = inspect_build_result(
        {
            "repo": "svc",
            "status": "success",
            "environment": "python:3.11-slim",
            "build_command": "python -m compileall app.py",
            "build_exit_code": 0,
            "build_log_path": str(b_ok),
            "run_command": "python -m unittest",
            "run_exit_code": 0,
            "run_output_path": str(r_ok),
        }
    )
    assert isinstance(res_ok.build_facts, BuildFacts)
    assert res_ok.build_facts.status == "success"
    assert res_ok.build_facts.build_exit_code == 0
    assert res_ok.build_facts.run_exit_code == 0
    assert res_ok.run_failed is False
    assert res_ok.status_discrepancy is None
    assert res_ok.build_facts.error_refs == []
    assert res_ok.build_facts.run_output_ref == "Ran 12 tests in 0.02s"

    # Build succeeded (exit 0), but run failed (exit 1) with Python traceback
    r_fail = tmp_path / "r_fail.txt"
    r_fail.write_text(
        "Traceback (most recent call last):\n"
        '  File "/usr/lib/python3.11/unittest/case.py", line 57, in run\n'
        '  File "src/handler.py", line 42, in handle\n'
        "    raise ValueError('bad')\n"
        "ValueError: bad\n"
        "FAILED (failures=1)\n",
        encoding="utf-8",
    )
    res_run_fail = inspect_build_result(
        {
            "repo": "svc",
            "status": "success",
            "environment": "python:3.11-slim",
            "build_command": "python -m compileall src",
            "build_exit_code": 0,
            "build_log_path": str(b_ok),
            "run_command": "python -m unittest",
            "run_exit_code": 1,
            "run_output_path": str(r_fail),
        },
        known_repo_files=["src/handler.py", "README.md"],
    )
    assert res_run_fail.build_facts.status == "success"
    assert res_run_fail.build_facts.build_exit_code == 0
    assert res_run_fail.build_facts.run_exit_code == 1
    assert res_run_fail.run_failed is True
    assert "ValueError: bad" in res_run_fail.build_facts.error_refs
    assert "FAILED (failures=1)" in res_run_fail.build_facts.error_refs
    assert len(res_run_fail.traceback_lines) >= 3
    assert res_run_fail.build_facts.mapped_paths == ["src/handler.py"]
    assert "/usr/lib/python3.11/unittest/case.py" in res_run_fail.external_paths_ignored


def test_build_failure_null_run_fields_and_path_filtering(tmp_path: Path) -> None:
    """Failed build preserves null run fields and separates repo paths from external paths."""
    b_log = tmp_path / "ember_build.log"
    b_log.write_text(
        "g++ -std=c++17 -c -o src/table.o src/table.cpp\n"
        "src/table.cpp:5:10: fatal error: core.hpp: No such file or directory\n"
        "/usr/include/c++/14/iostream:12: error: missing header\n"
        "../outside/secret.hpp:1: error: bad include\n"
        "make: *** [Makefile:13: src/table.o] Error 1\n",
        encoding="utf-8",
    )
    res = inspect_build_result(
        {
            "repo": "emberkv",
            "status": "failure",
            "environment": "gcc:14.2.0",
            "build_command": "make",
            "build_exit_code": 2,
            "build_log_path": str(b_log),
            "run_command": None,
            "run_exit_code": None,
            "run_output_path": None,
        },
        known_repo_files=["Makefile", "src/table.cpp", "README.md"],
    )
    assert res.build_facts.status == "failure"
    assert res.build_facts.build_exit_code == 2
    assert res.build_facts.run_exit_code is None
    assert res.build_facts.run_output_ref is None
    assert res.status_discrepancy is None
    assert any("fatal error: core.hpp" in e for e in res.build_facts.error_refs)
    assert res.build_facts.mapped_paths == ["src/table.cpp", "Makefile"]
    assert "/usr/include/c++/14/iostream" in res.external_paths_ignored
    assert "../outside/secret.hpp" in res.external_paths_ignored


def test_missing_empty_truncated_invalid_utf8_logs_via_t21_loader(tmp_path: Path) -> None:
    """Reuses T-2.1 loader for missing, empty, invalid UTF-8, and truncated build logs."""
    bad_utf8_log = tmp_path / "bad.log"
    bad_utf8_log.write_bytes(b"error: \xff\xfe\x00\x07 bad build log exceeding cap\n")

    empty_run = tmp_path / "empty_run.txt"
    empty_run.write_text("   \n", encoding="utf-8")

    # Pre-loaded via T-2.1 ingest loader with tiny truncation cap
    loaded = load_start_inputs(
        resume_text_path=str(tmp_path / "missing_resume.txt"),
        resume_pdf_path=str(tmp_path / "missing.pdf"),
        job_description_path=str(tmp_path / "missing_jd.md"),
        build_results=[
            {
                "repo": "alpha",
                "status": "success",
                "build_exit_code": 0,
                "run_exit_code": 0,
                "build_log_path": str(bad_utf8_log),
                "run_output_path": str(empty_run),
            },
            {
                "repo": "beta",
                "status": "success",
                "build_exit_code": 0,
                "run_exit_code": 0,
                "build_log_path": str(tmp_path / "absent.log"),
                "run_output_path": str(tmp_path / "absent_run.txt"),
            },
        ],
        limits=IngestLimits(max_build_log_bytes=20, max_build_log_chars=18),
    )

    inspected = inspect_build_results(loaded.build_results)
    assert len(inspected) == 2

    alpha, beta = inspected
    assert alpha.build_log_truncated is True
    assert "build_log_truncated" in alpha.warnings
    assert "build_log_malformed" in alpha.warnings
    assert "run_output_empty" in alpha.warnings
    assert alpha.build_facts.run_output_ref is None  # empty run output never becomes success ref

    assert "build_log_missing" in beta.warnings
    assert "run_output_missing" in beta.warnings
    assert beta.build_facts.run_output_ref is None


def test_malformed_build_entries_and_status_exit_code_discrepancies(tmp_path: Path) -> None:
    """Contradictory exit codes and malformed entries are exposed without silent rewriting."""
    ok_log = tmp_path / "b.log"
    ok_log.write_text("error: compile failed\n", encoding="utf-8")

    contradictory = inspect_build_result(
        {
            "repo": "lying_repo",
            "status": "success",
            "build_exit_code": 2,
            "build_log_path": str(ok_log),
            "run_exit_code": None,
            "run_output_path": None,
        }
    )
    # Preserves supplied status & exit code while flagging discrepancy explicitly
    assert contradictory.build_facts.status == "success"
    assert contradictory.build_facts.build_exit_code == 2
    assert contradictory.status_discrepancy is not None
    assert "build_exit_code=2" in contradictory.status_discrepancy
    assert any("build_status_discrepancy" in e for e in contradictory.build_facts.error_refs)

    batch = inspect_build_results(
        [
            "not_a_mapping",  # type: ignore[list-item]
            {"repo": "weird", "status": "maybe", "build_exit_code": True, "build_log_path": ""},
        ]
    )
    assert len(batch) == 2
    assert batch[0].malformed_entry is True
    assert batch[0].build_facts.status == "unknown"
    assert batch[1].malformed_entry is True
    assert batch[1].build_facts.status == "unknown"
    assert batch[1].build_facts.build_exit_code is None
