"""Read-only Git repository inspector on branch ``main`` (``repo_intel.git_inspector``).

Inspects unpacked candidate Git repositories strictly via read-only subprocess
calls with ``["git", "-c", "safe.directory=*", "-C", repo_path, ...]``.
Never executes candidate code (``D-007``), never reads working-tree files in
place of ``main``, skips symlinks (``120000``) and submodules (``160000``),
and never logs raw candidate identity attributes.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_interviewer.ingest.scrubber import IdentityTokens
from ai_interviewer.models import GitFacts, NonEmptyText, RepoInput
from ai_interviewer.state_evidence.validators import is_commit_id, path_problem

_LOGGER = logging.getLogger("ai_interviewer.repo_intel.git_inspector")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.propagate = False

DEFAULT_GIT_TIMEOUT_SECONDS = 15.0
_REGULAR_FILE_MODES = frozenset({"100644", "100755"})
_SYMLINK_MODE = "120000"
_SUBMODULE_MODE = "160000"

GitInspectionStatus = Literal[
    "ok",
    "missing",
    "no_main",
    "empty",
    "broken",
    "timeout",
]


class _RepoIntelModel(BaseModel):
    """Strict finite Pydantic base model for repo_intel T-2.2 metadata."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
        frozen=True,
    )


class GitBlobReadError(RuntimeError):
    """Raised when reading a committed ``main`` blob fails unexpectedly."""


class GitBlobTimeoutError(GitBlobReadError):
    """Raised when a Git blob or batch read exceeds its timeout/deadline."""


class BlobTooLargeError(ValueError):
    """Raised before reading a blob when its committed size exceeds ``max_bytes``."""


class GitTreeEntry(_RepoIntelModel):
    """One regular file entry committed on branch ``main``."""

    path: NonEmptyText
    mode: Literal["100644", "100755"]
    object_sha: NonEmptyText
    size_bytes: int | None = Field(default=None, ge=0)


class GitCommitInfo(_RepoIntelModel):
    """Deterministic metadata for one commit reachable from ``main``."""

    commit_hash: NonEmptyText
    author_name: str
    author_email: str
    timestamp_unix: int = Field(ge=0)
    timestamp_iso: str
    changed_paths: tuple[str, ...] = ()


class GitInspectionResult(_RepoIntelModel):
    """Structured outcome of inspecting one Git repository on ``main``."""

    repo_name: NonEmptyText
    repo_path: str | None = None
    status: GitInspectionStatus
    git_facts: GitFacts
    tree_entries: tuple[GitTreeEntry, ...] = ()
    regular_files: tuple[str, ...] = ()
    commits: tuple[GitCommitInfo, ...] = ()
    skipped_symlinks: int = Field(default=0, ge=0)
    skipped_submodules: int = Field(default=0, ge=0)
    non_utf8_paths_skipped: int = Field(default=0, ge=0)
    limits_triggered: tuple[str, ...] = ()
    error_detail: str | None = None
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def _git_env() -> dict[str, str]:
    """Build deterministic isolated Git subprocess environment matching ``gitutil.py``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    return env


def _run_git(
    repo_path: Path,
    args: Sequence[str],
    *,
    timeout_seconds: float,
) -> tuple[subprocess.CompletedProcess[bytes] | None, bool, str | None]:
    """Run a read-only Git command with ``-c safe.directory=*`` and bounded timeout."""
    command = [
        "git",
        "-c",
        "safe.directory=*",
        "-C",
        str(repo_path),
        "--literal-pathspecs",
        *args,
    ]
    try:
        proc = subprocess.run(
            command,
            env=_git_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
            check=False,
        )
        return proc, False, None
    except subprocess.TimeoutExpired:
        return None, True, f"git {args[0] if args else ''} timed out after {timeout_seconds:.1f}s"
    except (OSError, ValueError) as exc:
        return None, False, f"git execution failed: {exc}"


def _is_malformed_repo_path(repo_path: object) -> tuple[bool, str | None]:
    if not isinstance(repo_path, (str, Path)):
        return True, f"Repository path must be str or Path, got {type(repo_path).__name__}"
    raw = str(repo_path)
    if not raw.strip():
        return True, "Repository path is blank"
    if "\x00" in raw:
        return True, "Repository path contains embedded NUL byte"
    return False, None


def _parse_ls_tree_main(
    stdout: bytes,
) -> tuple[tuple[GitTreeEntry, ...], int, int, int]:
    """Parse ``git ls-tree -r -l -z main`` output into regular-file entries and skip counts."""
    entries: list[GitTreeEntry] = []
    seen_paths: set[str] = set()
    skipped_symlinks = 0
    skipped_submodules = 0
    non_utf8_paths = 0

    for raw_entry in stdout.split(b"\x00"):
        if not raw_entry:
            continue
        meta_bytes, sep, path_bytes = raw_entry.partition(b"\t")
        if not sep:
            continue
        meta_parts = meta_bytes.split()
        if len(meta_parts) < 3:
            continue
        mode = meta_parts[0].decode("ascii", "replace")
        obj_type = meta_parts[1].decode("ascii", "replace")
        obj_sha = meta_parts[2].decode("ascii", "replace")
        size_bytes: int | None = None
        if len(meta_parts) >= 4:
            raw_size = meta_parts[3].decode("ascii", "replace")
            if raw_size.isdigit():
                size_bytes = int(raw_size)

        if mode == _SYMLINK_MODE:
            skipped_symlinks += 1
            continue
        if mode == _SUBMODULE_MODE:
            skipped_submodules += 1
            continue
        if mode not in _REGULAR_FILE_MODES or obj_type != "blob":
            continue

        try:
            decoded_path = path_bytes.decode("utf-8", "strict")
        except UnicodeDecodeError:
            non_utf8_paths += 1
            continue

        if not decoded_path or path_problem(decoded_path) is not None:
            continue
        if decoded_path in seen_paths:
            continue
        seen_paths.add(decoded_path)
        entries.append(
            GitTreeEntry(
                path=decoded_path,
                mode=mode,  # type: ignore[arg-type]
                object_sha=obj_sha,
                size_bytes=size_bytes,
            )
        )

    entries.sort(key=lambda item: item.path)
    return tuple(entries), skipped_symlinks, skipped_submodules, non_utf8_paths


def _parse_git_log_main(
    stdout: bytes,
) -> tuple[tuple[GitCommitInfo, ...], int, bool]:
    """Parse ``git log main --root -m --no-renames --name-only -z`` output.

    Commits are deduplicated by ``commit_hash`` (merging changed paths when ``-m``
    emits multiple parent diffs for a merge commit) while preserving deterministic
    traversal order.
    """
    ordered_hashes: list[str] = []
    commit_headers: dict[str, tuple[str, str, int, str]] = {}
    commit_paths: dict[str, list[str]] = {}
    seen_commit_paths: dict[str, set[str]] = {}
    non_utf8_paths = 0
    has_empty_commit = False

    for raw_record in stdout.split(b"\x1e"):
        if not raw_record:
            continue
        header_bytes, sep, paths_bytes = raw_record.partition(b"\x1f\x00")
        if not sep:
            continue
        fields = header_bytes.split(b"\x1f")
        if len(fields) < 5:
            continue

        commit_hash = fields[0].decode("ascii", "replace").strip().lower()
        if not is_commit_id(commit_hash):
            continue
        author_name = fields[1].decode("utf-8", "replace").strip()
        author_email = fields[2].decode("utf-8", "replace").strip()
        raw_ts = fields[3].decode("ascii", "replace").strip()
        ts_unix = int(raw_ts) if raw_ts.isdigit() else 0
        ts_iso = fields[4].decode("utf-8", "replace").strip()

        if commit_hash not in commit_headers:
            ordered_hashes.append(commit_hash)
            commit_headers[commit_hash] = (author_name, author_email, ts_unix, ts_iso)
            commit_paths[commit_hash] = []
            seen_commit_paths[commit_hash] = set()

        # Git emits a single leading '\n' before the first changed path under tformat + -z.
        trimmed_paths = paths_bytes[1:] if paths_bytes.startswith(b"\n") else paths_bytes
        raw_paths = [p for p in trimmed_paths.split(b"\x00") if p]
        if not raw_paths:
            has_empty_commit = True
            continue

        for raw_path in raw_paths:
            try:
                decoded = raw_path.decode("utf-8", "strict")
            except UnicodeDecodeError:
                non_utf8_paths += 1
                continue
            if decoded and path_problem(decoded) is None:
                if decoded not in seen_commit_paths[commit_hash]:
                    seen_commit_paths[commit_hash].add(decoded)
                    commit_paths[commit_hash].append(decoded)

    commits = tuple(
        GitCommitInfo(
            commit_hash=h,
            author_name=commit_headers[h][0],
            author_email=commit_headers[h][1],
            timestamp_unix=commit_headers[h][2],
            timestamp_iso=commit_headers[h][3],
            changed_paths=tuple(commit_paths[h]),
        )
        for h in ordered_hashes
    )
    return commits, non_utf8_paths, has_empty_commit


def compute_bulk_commit_ratio(
    commits: Sequence[GitCommitInfo],
    main_files: frozenset[str],
) -> float:
    """Compute H-03 ``bulk_commit_ratio``: largest commit share of ``main`` files.

    Defined deterministically as:
    ``max_c(|changed_paths(c) ∩ main_files| / |main_files|)`` in ``[0.0, 1.0]``.
    Returns ``0.0`` when ``main`` has no regular files or no commits.
    """
    total_files = len(main_files)
    if total_files == 0 or not commits:
        return 0.0
    max_ratio = 0.0
    for commit in commits:
        if not commit.changed_paths:
            continue
        overlap = len(main_files.intersection(commit.changed_paths))
        ratio = overlap / total_files
        if ratio > max_ratio:
            max_ratio = ratio
    return round(min(1.0, max(0.0, max_ratio)), 6)


def _extract_profile_handles(profile_urls: Sequence[str]) -> tuple[str, ...]:
    handles: list[str] = []
    for url in profile_urls:
        cleaned = re.sub(r"^https?://", "", url, flags=re.IGNORECASE).strip("/")
        parts = [p for p in cleaned.split("/") if p]
        if parts:
            handle = parts[-1].strip().lower()
            if len(handle) >= 3:
                handles.append(handle)
    return tuple(dict.fromkeys(handles))


def _tokenize_alnum(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if len(tok) >= 3}


def compute_weak_author_match(
    commits: Sequence[GitCommitInfo],
    identity: IdentityTokens | None,
) -> float | None:
    """Compute optional weak consistency signal between T-2.1 identity and Git authors.

    Returns ``None`` when identity tokens or Git author metadata are unavailable.
    Never logs raw identity or author strings and never infers authorship or
    non-authorship from this signal alone.
    """
    if identity is None:
        return None
    norm_emails = {e.strip().lower() for e in identity.emails if e.strip()}
    email_locals = {e.split("@", 1)[0] for e in norm_emails if "@" in e and len(e.split("@", 1)[0]) >= 3}
    full_name = identity.candidate_name.strip().lower() if identity.candidate_name else ""
    name_tokens = {t.strip().lower() for t in identity.name_tokens if len(t.strip()) >= 3}
    if not name_tokens and full_name:
        name_tokens = _tokenize_alnum(full_name)
    profile_handles = set(_extract_profile_handles(identity.profile_urls))

    if not (norm_emails or full_name or name_tokens or profile_handles):
        return None

    usable_commits = [c for c in commits if c.author_name.strip() or c.author_email.strip()]
    if not usable_commits:
        return None

    scores: list[float] = []
    for commit in usable_commits:
        git_name = commit.author_name.strip().lower()
        git_email = commit.author_email.strip().lower()
        git_email_local = git_email.split("@", 1)[0] if "@" in git_email else ""
        git_tokens = _tokenize_alnum(git_name) | _tokenize_alnum(git_email_local)

        if git_email and git_email in norm_emails:
            scores.append(1.0)
        elif full_name and git_name == full_name:
            scores.append(1.0)
        elif (git_email_local and git_email_local in (email_locals | profile_handles)) or (
            git_name and git_name in profile_handles
        ):
            scores.append(0.9)
        elif name_tokens:
            overlap = name_tokens & git_tokens
            if len(overlap) == len(name_tokens):
                scores.append(0.85)
            elif overlap:
                scores.append(0.5)
            else:
                scores.append(0.0)
        else:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4)


def _count_distinct_authors(commits: Sequence[GitCommitInfo]) -> int:
    authors: set[tuple[str, str]] = set()
    for commit in commits:
        name = commit.author_name.strip().lower()
        email = commit.author_email.strip().lower()
        if not name and not email:
            continue
        authors.add((name, email))
    return len(authors)


def _failed_result(
    *,
    repo_name: str,
    repo_path_str: str | None,
    status: GitInspectionStatus,
    anomaly: str,
    limit_tag: str,
    error_detail: str,
    started_at: float,
) -> GitInspectionResult:
    return GitInspectionResult(
        repo_name=repo_name,
        repo_path=repo_path_str,
        status=status,
        git_facts=GitFacts(available=False, anomalies=[anomaly]),
        limits_triggered=(limit_tag,),
        error_detail=error_detail,
        elapsed_seconds=round(max(0.0, time.monotonic() - started_at), 6),
    )


def inspect_git_repo(
    repo_name: str,
    repo_path: str | Path,
    *,
    identity: IdentityTokens | None = None,
    timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> GitInspectionResult:
    """Inspect a single unpacked Git repository strictly read-only on branch ``main``."""
    started_at = time.monotonic()
    malformed, path_err = _is_malformed_repo_path(repo_path)
    repo_path_str = str(repo_path) if isinstance(repo_path, (str, Path)) else None
    if malformed:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="missing",
            anomaly="invalid_repo_path",
            limit_tag="broken",
            error_detail=path_err or "Invalid repository path",
            started_at=started_at,
        )

    target = Path(repo_path)
    try:
        if not target.exists():
            return _failed_result(
                repo_name=repo_name,
                repo_path_str=repo_path_str,
                status="missing",
                anomaly="missing_repo_path",
                limit_tag="no_git",
                error_detail="Repository path does not exist",
                started_at=started_at,
            )
        if not target.is_dir():
            return _failed_result(
                repo_name=repo_name,
                repo_path_str=repo_path_str,
                status="broken",
                anomaly="repo_path_not_directory",
                limit_tag="broken",
                error_detail="Repository path is not a directory",
                started_at=started_at,
            )
    except OSError as exc:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="broken",
            anomaly="repo_stat_failed",
            limit_tag="broken",
            error_detail=f"Repository stat failed: {exc}",
            started_at=started_at,
        )

    # 1. Confirm repository is a valid Git repo and has commits on branch `main`.
    inside_proc, timed_out, err = _run_git(
        target, ["rev-parse", "--is-inside-work-tree"], timeout_seconds=timeout_seconds
    )
    if timed_out:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="timeout",
            anomaly="git_timeout",
            limit_tag="timeout",
            error_detail=err or "git rev-parse timed out",
            started_at=started_at,
        )
    if inside_proc is None or inside_proc.returncode != 0:
        stderr_txt = inside_proc.stderr.decode("utf-8", "replace").strip() if inside_proc else err
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="broken",
            anomaly="not_a_git_repository",
            limit_tag="no_git",
            error_detail=stderr_txt or "Not a valid git repository",
            started_at=started_at,
        )

    # Check if repository has any commits at all vs missing `main`.
    main_proc, timed_out, err = _run_git(
        target, ["rev-parse", "--verify", "--quiet", "main^{commit}"], timeout_seconds=timeout_seconds
    )
    if timed_out:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="timeout",
            anomaly="git_timeout",
            limit_tag="timeout",
            error_detail=err or "git rev-parse main timed out",
            started_at=started_at,
        )
    if main_proc is None or main_proc.returncode != 0:
        head_proc, head_to, _ = _run_git(
            target, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"], timeout_seconds=timeout_seconds
        )
        if head_to:
            return _failed_result(
                repo_name=repo_name,
                repo_path_str=repo_path_str,
                status="timeout",
                anomaly="git_timeout",
                limit_tag="timeout",
                error_detail="git rev-parse HEAD timed out",
                started_at=started_at,
            )
        if head_proc is not None and head_proc.returncode != 0:
            # Check if any branch exists or repo is completely empty (unborn HEAD)
            refs_proc, _, _ = _run_git(target, ["show-ref"], timeout_seconds=timeout_seconds)
            if refs_proc is not None and not refs_proc.stdout.strip():
                return _failed_result(
                    repo_name=repo_name,
                    repo_path_str=repo_path_str,
                    status="empty",
                    anomaly="empty_git_repository",
                    limit_tag="no_git",
                    error_detail="Repository has zero commits",
                    started_at=started_at,
                )
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="no_main",
            anomaly="missing_main_branch",
            limit_tag="no_git",
            error_detail="Branch main does not exist or has no commits",
            started_at=started_at,
        )

    # 2. Commit count on `main`.
    count_proc, timed_out, err = _run_git(
        target, ["rev-list", "--count", "main"], timeout_seconds=timeout_seconds
    )
    if timed_out:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="timeout",
            anomaly="git_timeout",
            limit_tag="timeout",
            error_detail=err or "git rev-list timed out",
            started_at=started_at,
        )
    if count_proc is None or count_proc.returncode != 0:
        stderr_txt = count_proc.stderr.decode("utf-8", "replace").strip() if count_proc else err
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="broken",
            anomaly="git_rev_list_failed",
            limit_tag="broken",
            error_detail=stderr_txt or "git rev-list failed",
            started_at=started_at,
        )

    count_text = count_proc.stdout.decode("ascii", "replace").strip()
    if not count_text.isdigit():
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="broken",
            anomaly="invalid_commit_count",
            limit_tag="broken",
            error_detail=f"Unexpected rev-list output: {count_text!r}",
            started_at=started_at,
        )
    commit_count = int(count_text)
    if commit_count == 0:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="empty",
            anomaly="empty_main_branch",
            limit_tag="no_git",
            error_detail="Branch main has 0 commits",
            started_at=started_at,
        )

    # 3. Tree on `main` (`ls-tree -r -l -z main`).
    tree_proc, timed_out, err = _run_git(
        target, ["ls-tree", "-r", "-l", "-z", "main"], timeout_seconds=timeout_seconds
    )
    if timed_out:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="timeout",
            anomaly="git_timeout",
            limit_tag="timeout",
            error_detail=err or "git ls-tree timed out",
            started_at=started_at,
        )
    if tree_proc is None or tree_proc.returncode != 0:
        stderr_txt = tree_proc.stderr.decode("utf-8", "replace").strip() if tree_proc else err
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="broken",
            anomaly="git_ls_tree_failed",
            limit_tag="broken",
            error_detail=stderr_txt or "git ls-tree failed",
            started_at=started_at,
        )

    tree_entries, skipped_symlinks, skipped_submodules, tree_non_utf8 = _parse_ls_tree_main(
        tree_proc.stdout
    )
    regular_files = tuple(entry.path for entry in tree_entries)
    main_file_set = frozenset(regular_files)

    # 4. Commit metadata & changed paths on `main`.
    log_proc, timed_out, err = _run_git(
        target,
        [
            "log",
            "main",
            "--root",
            "-m",
            "--no-renames",
            "--name-only",
            "-z",
            "--format=tformat:%x1e%H%x1f%an%x1f%ae%x1f%at%x1f%aI%x1f",
        ],
        timeout_seconds=timeout_seconds,
    )
    if timed_out:
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="timeout",
            anomaly="git_timeout",
            limit_tag="timeout",
            error_detail=err or "git log timed out",
            started_at=started_at,
        )
    if log_proc is None or log_proc.returncode != 0:
        stderr_txt = log_proc.stderr.decode("utf-8", "replace").strip() if log_proc else err
        return _failed_result(
            repo_name=repo_name,
            repo_path_str=repo_path_str,
            status="broken",
            anomaly="git_log_failed",
            limit_tag="broken",
            error_detail=stderr_txt or "git log failed",
            started_at=started_at,
        )

    commits, log_non_utf8, has_empty_commit = _parse_git_log_main(log_proc.stdout)

    # 5. Per-path commit lists (for all regular UTF-8 paths present on `main`).
    path_commits: dict[str, list[str]] = {path: [] for path in regular_files}
    for commit in commits:
        for path in commit.changed_paths:
            if path in path_commits:
                path_commits[path].append(commit.commit_hash)

    distinct_author_count = _count_distinct_authors(commits)
    bulk_commit_ratio = compute_bulk_commit_ratio(commits, main_file_set)
    author_match = compute_weak_author_match(commits, identity)

    anomalies: list[str] = []
    if commit_count == 1:
        anomalies.append("single_commit_history")
    if not regular_files:
        anomalies.append("no_regular_files_on_main")
    if skipped_symlinks > 0:
        anomalies.append(f"symlinks_skipped:{skipped_symlinks}")
    if skipped_submodules > 0:
        anomalies.append(f"submodules_skipped:{skipped_submodules}")
    non_utf8_total = tree_non_utf8 + log_non_utf8
    if non_utf8_total > 0:
        anomalies.append(f"non_utf8_paths_skipped:{non_utf8_total}")
    if has_empty_commit:
        anomalies.append("empty_commits_present")
    if len(commits) != commit_count:
        anomalies.append(f"commit_count_mismatch:{commit_count}!={len(commits)}")

    if not regular_files and commit_count > 0:
        _LOGGER.warning("Repository %r on main has 0 regular UTF-8 files", repo_name)

    return GitInspectionResult(
        repo_name=repo_name,
        repo_path=repo_path_str,
        status="ok",
        git_facts=GitFacts(
            available=True,
            commit_count=commit_count,
            distinct_author_count=distinct_author_count,
            bulk_commit_ratio=bulk_commit_ratio,
            path_commits=path_commits,
            author_match=author_match,
            anomalies=anomalies,
        ),
        tree_entries=tree_entries,
        regular_files=regular_files,
        commits=commits,
        skipped_symlinks=skipped_symlinks,
        skipped_submodules=skipped_submodules,
        non_utf8_paths_skipped=non_utf8_total,
        limits_triggered=(),
        elapsed_seconds=round(max(0.0, time.monotonic() - started_at), 6),
    )


def inspect_git_repos(
    repos: Sequence[RepoInput | Mapping[str, Any]],
    *,
    identity: IdentityTokens | None = None,
    timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> tuple[GitInspectionResult, ...]:
    """Inspect multiple repositories independently; one broken repo never halts others."""
    results: list[GitInspectionResult] = []
    for idx, repo in enumerate(repos):
        if isinstance(repo, RepoInput):
            name = repo.name
            path: object = repo.path
        elif isinstance(repo, Mapping):
            raw_name = repo.get("name")
            name = raw_name if isinstance(raw_name, str) and raw_name.strip() else f"repo_{idx}"
            path = repo.get("path")
        else:
            results.append(
                _failed_result(
                    repo_name=f"repo_{idx}",
                    repo_path_str=None,
                    status="broken",
                    anomaly="invalid_repo_descriptor",
                    limit_tag="broken",
                    error_detail=f"Unsupported repo descriptor type: {type(repo).__name__}",
                    started_at=time.monotonic(),
                )
            )
            continue
        results.append(
            inspect_git_repo(
                name,
                path,  # type: ignore[arg-type]
                identity=identity,
                timeout_seconds=timeout_seconds,
            )
        )
    return tuple(results)


_OBJECT_ID_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_BATCH_HEADER_RE = re.compile(rb"^([0-9a-fA-F]{40,64}) ([a-z]+) (\d+)\r?\n$")
_MAX_BATCH_STDERR_BYTES = 16 * 1024
_MAX_OVERSIZED_DRAIN_BYTES = 64 * 1024 * 1024


def _validate_timeout_budget(timeout_seconds: float) -> float:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}")
    return float(timeout_seconds)


def _read_exact_stream(stream: BinaryIO, count: int) -> bytes:
    """Read strictly *count* bytes from *stream*, raising ``GitBlobReadError`` on early EOF."""
    remaining = count
    chunks: list[bytes] = []
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise GitBlobReadError(
                f"Unexpected EOF reading git cat-file --batch payload ({count - remaining}/{count} bytes)"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _discard_exact_stream(stream: BinaryIO, count: int) -> None:
    """Consume and discard *count* bytes in bounded chunks to keep batch framing synced."""
    remaining = count
    while remaining > 0:
        chunk = stream.read(min(65536, remaining))
        if not chunk:
            raise GitBlobReadError(
                f"Unexpected EOF discarding oversized git cat-file --batch payload ({count - remaining}/{count} bytes)"
            )
        remaining -= len(chunk)


class GitBatchBlobReader:
    """Bounded persistent ``git cat-file --batch`` reader for committed blobs.

    Starts at most one read-only ``git cat-file --batch`` process on demand,
    drains ``stderr`` on a background thread to avoid pipe deadlocks, reads
    exact byte lengths regardless of binary NULs or embedded newlines, enforces
    ``max_bytes`` before buffering oversized payloads, and cleans up on timeout
    or exit.
    """

    def __init__(
        self,
        repo_path: str | Path,
        *,
        timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
        deadline_monotonic: float | None = None,
    ) -> None:
        malformed, path_err = _is_malformed_repo_path(repo_path)
        if malformed:
            raise GitBlobReadError(path_err or "Invalid repository path")
        target = Path(repo_path)
        if not target.is_dir():
            raise GitBlobReadError(f"Repository path is not an accessible directory: {repo_path!r}")

        self._repo_path = target
        self._timeout_seconds = _validate_timeout_budget(timeout_seconds)
        self._deadline_monotonic = deadline_monotonic
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_chunks: list[bytes] = []
        self._stderr_bytes = 0
        self._stderr_thread: threading.Thread | None = None
        self._closed = False
        self._broken = False

    @property
    def is_closed(self) -> bool:
        """Return True after ``close()`` has been called."""
        return self._closed

    @property
    def is_usable(self) -> bool:
        """Return True while the reader has not been closed or broken."""
        return not self._closed and not self._broken

    def __enter__(self) -> GitBatchBlobReader:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def _stderr_text(self) -> str:
        return b"".join(self._stderr_chunks).decode("utf-8", "replace").strip()

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._closed:
            raise GitBlobReadError("GitBatchBlobReader is closed")
        if self._broken:
            raise GitBlobReadError("GitBatchBlobReader stream failed on an earlier read")
        if self._proc is not None:
            return self._proc

        command = [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(self._repo_path),
            "--literal-pathspecs",
            "cat-file",
            "--batch",
        ]
        try:
            proc = subprocess.Popen(
                command,
                env=_git_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except (OSError, ValueError) as exc:
            self._broken = True
            raise GitBlobReadError(f"git cat-file --batch execution failed: {exc}") from exc

        if proc.stdin is None or proc.stdout is None or proc.stderr is None:
            self._proc = proc
            self.close()
            raise GitBlobReadError("git cat-file --batch failed to open stdio pipes")

        def _drain_stderr() -> None:
            stderr = proc.stderr
            if stderr is None:
                return
            try:
                while True:
                    chunk = stderr.read(4096)
                    if not chunk:
                        break
                    if self._stderr_bytes < _MAX_BATCH_STDERR_BYTES:
                        keep = chunk[: _MAX_BATCH_STDERR_BYTES - self._stderr_bytes]
                        self._stderr_chunks.append(keep)
                        self._stderr_bytes += len(keep)
            except (OSError, ValueError):
                pass

        thread = threading.Thread(target=_drain_stderr, daemon=True)
        thread.start()
        self._proc = proc
        self._stderr_thread = thread
        return proc

    def read_blob(
        self,
        object_id: str,
        *,
        max_bytes: int | None = None,
        timeout_seconds: float | None = None,
    ) -> bytes | None:
        """Read raw bytes for committed *object_id* through the active batch process."""
        if not isinstance(object_id, str) or _OBJECT_ID_RE.fullmatch(object_id) is None:
            raise ValueError(f"Invalid git object id {object_id!r}")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")

        op_timeout = self._timeout_seconds if timeout_seconds is None else _validate_timeout_budget(timeout_seconds)
        if self._deadline_monotonic is not None:
            remaining = self._deadline_monotonic - time.monotonic()
            if remaining <= 0:
                self.close()
                raise GitBlobTimeoutError("Repository blob batch deadline reached")
            op_timeout = min(op_timeout, remaining)
        op_timeout = max(0.05, op_timeout)

        proc = self._ensure_started()
        assert proc.stdin is not None
        assert proc.stdout is not None

        timed_out = threading.Event()

        def _kill_on_timeout() -> None:
            timed_out.set()
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass

        timer = threading.Timer(op_timeout, _kill_on_timeout)
        timer.daemon = True
        timer.start()
        try:
            proc.stdin.write(object_id.encode("ascii") + b"\n")
            proc.stdin.flush()

            header_line = proc.stdout.readline()
            if timed_out.is_set():
                raise GitBlobTimeoutError(f"git cat-file --batch timed out reading {object_id!r}")
            if not header_line or not header_line.endswith(b"\n"):
                stderr_txt = self._stderr_text()
                raise GitBlobReadError(
                    stderr_txt or f"Unexpected EOF from git cat-file --batch for {object_id!r}"
                )

            stripped = header_line[:-1].rstrip(b"\r")
            if stripped == f"{object_id} missing".encode("ascii") or stripped.endswith(b" missing"):
                return None
            if stripped.endswith(b" ambiguous"):
                raise GitBlobReadError(f"Ambiguous git object id {object_id!r}")

            match = _BATCH_HEADER_RE.fullmatch(header_line)
            if match is None:
                decoded = stripped.decode("utf-8", "replace")
                raise GitBlobReadError(f"Malformed git cat-file --batch header for {object_id!r}: {decoded!r}")

            obj_type = match.group(2)
            size = int(match.group(3))

            if obj_type != b"blob":
                if size <= _MAX_OVERSIZED_DRAIN_BYTES:
                    _discard_exact_stream(proc.stdout, size + 1)
                    if timed_out.is_set():
                        raise GitBlobTimeoutError(f"git cat-file --batch timed out skipping non-blob {object_id!r}")
                else:
                    self._broken = True
                    self.close()
                return None

            if max_bytes is not None and size > max_bytes:
                if size <= _MAX_OVERSIZED_DRAIN_BYTES:
                    _discard_exact_stream(proc.stdout, size)
                    trailer = _read_exact_stream(proc.stdout, 1)
                    if trailer != b"\n":
                        raise GitBlobReadError(f"Malformed git cat-file --batch delimiter for {object_id!r}")
                else:
                    self._broken = True
                    self.close()
                raise BlobTooLargeError(
                    f"Blob {object_id!r} size {size} bytes exceeds limit {max_bytes} bytes"
                )

            payload = _read_exact_stream(proc.stdout, size)
            trailer = _read_exact_stream(proc.stdout, 1)
            if timed_out.is_set():
                raise GitBlobTimeoutError(f"git cat-file --batch timed out reading {object_id!r}")
            if trailer != b"\n":
                raise GitBlobReadError(f"Malformed git cat-file --batch trailing delimiter for {object_id!r}")
            return payload
        except BlobTooLargeError:
            raise
        except GitBlobTimeoutError:
            self._broken = True
            self.close()
            raise
        except (OSError, ValueError, GitBlobReadError) as exc:
            if timed_out.is_set():
                self._broken = True
                self.close()
                raise GitBlobTimeoutError(f"git cat-file --batch timed out reading {object_id!r}") from exc
            self._broken = True
            self.close()
            if isinstance(exc, GitBlobReadError):
                raise
            stderr_txt = self._stderr_text()
            raise GitBlobReadError(stderr_txt or f"git cat-file --batch failed for {object_id!r}: {exc}") from exc
        finally:
            timer.cancel()

    def close(self) -> None:
        """Close stdin gracefully and terminate/reap the batch subprocess cleanly."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
            for stream_name in ("stdin",):
                stream = getattr(proc, stream_name, None)
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
            for stream_name in ("stdout", "stderr"):
                stream = getattr(proc, stream_name, None)
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
        thread = self._stderr_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)


def read_main_blobs_batch(
    repo_path: str | Path,
    object_ids: Sequence[str],
    *,
    max_bytes: int | None = None,
    timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
    deadline_monotonic: float | None = None,
) -> dict[str, bytes | None]:
    """Read multiple unique committed *object_ids* in order via one ``git cat-file --batch`` process."""
    ordered_unique: list[str] = []
    seen: set[str] = set()
    for obj_id in object_ids:
        if obj_id not in seen:
            seen.add(obj_id)
            ordered_unique.append(obj_id)
    if not ordered_unique:
        return {}

    results: dict[str, bytes | None] = {}
    with GitBatchBlobReader(
        repo_path,
        timeout_seconds=timeout_seconds,
        deadline_monotonic=deadline_monotonic,
    ) as reader:
        for obj_id in ordered_unique:
            results[obj_id] = reader.read_blob(obj_id, max_bytes=max_bytes)
    return results


def read_main_blob(
    repo_path: str | Path,
    path: str,
    *,
    max_bytes: int | None = None,
    timeout_seconds: float = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> bytes | None:
    """Read raw bytes of a committed regular file on ``main`` without touching working tree.

    Returns ``None`` if *path* does not exist on ``main`` or is not a regular file
    (e.g., symlink ``120000`` or submodule ``160000``).
    Raises:
        ValueError: if *path* violates repository-relative path rules or *max_bytes* < 0.
        BlobTooLargeError: if the committed blob size exceeds *max_bytes* (checked
            via ``ls-tree -l`` before reading blob contents into memory).
        GitBlobReadError: if the repository is inaccessible, Git times out, or
            an unexpected Git error occurs (never silently converted to ``None``).
    """
    malformed, path_err = _is_malformed_repo_path(repo_path)
    if malformed:
        raise GitBlobReadError(path_err or "Invalid repository path")
    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")

    rel_err = path_problem(path)
    if rel_err is not None:
        raise ValueError(f"Invalid repository path {path!r}: {rel_err}")

    target = Path(repo_path)
    if not target.is_dir():
        raise GitBlobReadError(f"Repository path is not an accessible directory: {repo_path!r}")

    tree_proc, timed_out, err = _run_git(
        target,
        ["ls-tree", "-l", "-z", "main", "--", path],
        timeout_seconds=timeout_seconds,
    )
    if timed_out:
        raise GitBlobTimeoutError(err or f"git ls-tree timed out reading {path!r}")
    if tree_proc is None or tree_proc.returncode != 0:
        stderr_txt = tree_proc.stderr.decode("utf-8", "replace").strip() if tree_proc else err
        raise GitBlobReadError(stderr_txt or f"git ls-tree failed for {path!r}")

    entry_path_bytes = path.encode("utf-8")
    matched_mode: str | None = None
    matched_type: str | None = None
    matched_size: int | None = None
    for raw_entry in tree_proc.stdout.split(b"\x00"):
        if not raw_entry:
            continue
        meta_bytes, sep, item_path_bytes = raw_entry.partition(b"\t")
        if not sep or item_path_bytes != entry_path_bytes:
            continue
        meta_parts = meta_bytes.split()
        if len(meta_parts) >= 3:
            matched_mode = meta_parts[0].decode("ascii", "replace")
            matched_type = meta_parts[1].decode("ascii", "replace")
        if len(meta_parts) >= 4:
            raw_size = meta_parts[3].decode("ascii", "replace")
            if raw_size.isdigit():
                matched_size = int(raw_size)
        break

    if matched_mode is None:
        return None
    if matched_mode not in _REGULAR_FILE_MODES or matched_type != "blob":
        return None

    if max_bytes is not None and matched_size is not None and matched_size > max_bytes:
        raise BlobTooLargeError(
            f"Blob {path!r} size {matched_size} bytes exceeds limit {max_bytes} bytes"
        )

    blob_proc, timed_out, err = _run_git(
        target,
        ["cat-file", "blob", f"main:{path}"],
        timeout_seconds=timeout_seconds,
    )
    if timed_out:
        raise GitBlobTimeoutError(err or f"git cat-file timed out reading {path!r}")
    if blob_proc is None or blob_proc.returncode != 0:
        stderr_txt = blob_proc.stderr.decode("utf-8", "replace").strip() if blob_proc else err
        raise GitBlobReadError(stderr_txt or f"git cat-file failed for {path!r}")

    if max_bytes is not None and len(blob_proc.stdout) > max_bytes:
        raise BlobTooLargeError(
            f"Blob {path!r} byte length {len(blob_proc.stdout)} exceeds limit {max_bytes}"
        )
    return blob_proc.stdout


__all__ = [
    "DEFAULT_GIT_TIMEOUT_SECONDS",
    "BlobTooLargeError",
    "GitBatchBlobReader",
    "GitBlobReadError",
    "GitBlobTimeoutError",
    "GitCommitInfo",
    "GitInspectionResult",
    "GitInspectionStatus",
    "GitTreeEntry",
    "compute_bulk_commit_ratio",
    "compute_weak_author_match",
    "inspect_git_repo",
    "inspect_git_repos",
    "read_main_blob",
    "read_main_blobs_batch",
]
