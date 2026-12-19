"""Deterministic ``main``-branch repository file scanner (``repo_intel.scanner``).

Selects eligible regular files (modes ``100644`` / ``100755``) committed on
``main`` via ``git_inspector`` without ever touching the working tree, executing
candidate files, or following symlinks/submodules. Enforces centralized
provisional H-11 resource caps derived from sample-repository measurements.
"""

from __future__ import annotations

import logging
import posixpath
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field

from ai_interviewer.models import NonEmptyText
from ai_interviewer.repo_intel.git_inspector import (
    BlobTooLargeError,
    GitBatchBlobReader,
    GitBlobReadError,
    GitBlobTimeoutError,
    GitInspectionResult,
    _OBJECT_ID_RE,
    _RepoIntelModel,
    inspect_git_repo,
    read_main_blob,
)

_LOGGER = logging.getLogger("ai_interviewer.repo_intel.scanner")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.propagate = False

# Centralized provisional H-11 engineering defaults (calibrated=False; H-11 remains TBD E-11/E-12).
# Measured max across 12 sample repos (candidate_01..06):
#   files=25 (campus-eats), total_bytes=64,711 B (campus-eats), largest_file=12,229 B (ApiServer.java).
PROVISIONAL_MAX_FILES_PER_REPO = 500
_MAX_BATCH_RESTARTS = 2
_MAX_CONSECUTIVE_BLOB_FAILURES = 3
PROVISIONAL_MAX_FILE_BYTES = 256 * 1024  # 262,144 bytes
PROVISIONAL_MAX_TOTAL_BYTES_PER_REPO = 4 * 1024 * 1024  # 4,194,304 bytes
REPO_SOFT_TIMEOUT_SECONDS = 40.0
TOTAL_REPO_TIMEOUT_SECONDS = 90.0
H11_CAPS_SOURCE = "provisional engineering default (H-11 TBD E-11/E-12, calibrated=False)"

SkipReason = Literal[
    "vendored_or_dependency_dir",
    "lockfile",
    "minified_or_generated",
    "binary_extension",
    "binary_content",
    "file_size_cap",
    "file_count_cap",
    "total_bytes_cap",
    "missing_blob",
    "git_read_error",
    "timeout",
]

_SKIP_DIR_NAMES = frozenset(
    {
        "node_modules",
        "vendor",
        "third_party",
        "3rdparty",
        "bower_components",
        "pods",
        "carthage",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".gradle",
        ".next",
        ".nuxt",
        "dist",
        "target",
        "coverage",
    }
)

_LOCKFILE_NAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "podfile.lock",
        "uv.lock",
        "shrinkwrap.json",
        "npm-shrinkwrap.json",
        "flake.lock",
        "bun.lock",
        "bun.lockb",
    }
)

_MINIFIED_OR_GENERATED_SUFFIXES = (
    ".min.js",
    ".min.mjs",
    ".min.cjs",
    ".min.css",
    ".bundle.js",
    ".chunk.js",
    ".js.map",
    ".css.map",
    "_pb2.py",
    "_pb2_grpc.py",
    ".pb.go",
    ".g.dart",
)

_BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".webp",
        ".tiff",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".jar",
        ".war",
        ".ear",
        ".class",
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".obj",
        ".a",
        ".lib",
        ".wasm",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".eot",
        ".mp3",
        ".mp4",
        ".wav",
        ".avi",
        ".mov",
        ".mkv",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".onnx",
        ".gguf",
        ".lockb",
    }
)

_CPP_INDICATORS = frozenset({".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"})

_EXT_TO_LANGUAGE: dict[str, str] = {
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".py": "python",
    ".pyw": "python",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".go": "go",
    ".rs": "rust",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".sql": "sql",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".swift": "swift",
    ".cs": "csharp",
    ".lua": "lua",
    ".pl": "perl",
    ".r": "r",
    ".dart": "dart",
    ".ex": "elixir",
    ".exs": "elixir",
    ".hs": "haskell",
    ".zig": "zig",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".xml": "xml",
    ".txt": "text",
    ".csv": "text",
    ".log": "text",
}

_FILENAME_TO_LANGUAGE: dict[str, str] = {
    "makefile": "makefile",
    "gnumakefile": "makefile",
    "dockerfile": "dockerfile",
    "license": "text",
    "copying": "text",
    ".gitignore": "text",
    ".dockerignore": "text",
    ".gitattributes": "text",
}


class H11ResourceCaps(_RepoIntelModel):
    """Centralized provisional H-11 resource caps (calibrated=False)."""

    max_files_per_repo: int = Field(default=PROVISIONAL_MAX_FILES_PER_REPO, ge=1)
    max_file_bytes: int = Field(default=PROVISIONAL_MAX_FILE_BYTES, ge=1)
    max_total_bytes_per_repo: int = Field(default=PROVISIONAL_MAX_TOTAL_BYTES_PER_REPO, ge=1)
    repo_timeout_seconds: float = Field(default=REPO_SOFT_TIMEOUT_SECONDS, gt=0.0)
    total_timeout_seconds: float = Field(default=TOTAL_REPO_TIMEOUT_SECONDS, gt=0.0)
    source: NonEmptyText = H11_CAPS_SOURCE


DEFAULT_H11_CAPS = H11ResourceCaps()


class ScannedFile(_RepoIntelModel):
    """One eligible regular file selected from Git branch ``main``."""

    path: NonEmptyText
    mode: Literal["100644", "100755"]
    object_sha: NonEmptyText
    size_bytes: int = Field(ge=0)
    language: NonEmptyText
    content_bytes: bytes


class SkippedFileRecord(_RepoIntelModel):
    """Record explaining why a regular file on ``main`` was skipped."""

    path: NonEmptyText
    reason: SkipReason
    size_bytes: int | None = Field(default=None, ge=0)
    detail: str | None = None


class RepoScanResult(_RepoIntelModel):
    """Complete deterministic scan result for one repository on ``main``."""

    repo_name: NonEmptyText
    repo_path: str | None = None
    git_available: bool
    total_regular_files_discovered: int = Field(default=0, ge=0)
    total_source_bytes_discovered: int = Field(default=0, ge=0)
    selected_files: tuple[ScannedFile, ...] = ()
    skipped_files: tuple[SkippedFileRecord, ...] = ()
    skip_reason_counts: dict[str, int] = Field(default_factory=dict)
    language_counts: dict[str, int] = Field(default_factory=dict)
    total_selected_files: int = Field(default=0, ge=0)
    total_selected_bytes: int = Field(default=0, ge=0)
    skipped_symlinks: int = Field(default=0, ge=0)
    skipped_submodules: int = Field(default=0, ge=0)
    non_utf8_paths_skipped: int = Field(default=0, ge=0)
    excluded_by_caps_count: int = Field(default=0, ge=0)
    truncated: bool = False
    limited_analysis: bool = False
    limits_triggered: tuple[str, ...] = ()
    caps_applied: H11ResourceCaps = DEFAULT_H11_CAPS
    errors: tuple[str, ...] = ()
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def classify_language(path: str, *, repo_has_cpp: bool = False) -> str:
    """Classify source/text language deterministically from a POSIX repo path."""
    base = posixpath.basename(path).lower()
    if base in _FILENAME_TO_LANGUAGE:
        return _FILENAME_TO_LANGUAGE[base]
    _, ext = posixpath.splitext(base)
    if ext == ".h":
        return "cpp" if repo_has_cpp else "c"
    if ext in _EXT_TO_LANGUAGE:
        return _EXT_TO_LANGUAGE[ext]
    return "unknown"


def _static_skip_reason(path: str) -> SkipReason | None:
    """Return skip reason based on normalized repo-relative path alone, or None."""
    parts = [seg.lower() for seg in path.split("/") if seg]
    if any(seg in _SKIP_DIR_NAMES for seg in parts[:-1]):
        return "vendored_or_dependency_dir"
    base = parts[-1] if parts else path.lower()
    if base in _LOCKFILE_NAMES:
        return "lockfile"
    if any(base.endswith(suffix) for suffix in _MINIFIED_OR_GENERATED_SUFFIXES):
        return "minified_or_generated"
    if ".generated." in base:
        return "minified_or_generated"
    _, ext = posixpath.splitext(base)
    if ext in _BINARY_EXTENSIONS:
        return "binary_extension"
    return None


def _looks_binary_content(raw_bytes: bytes) -> bool:
    """Match Git's NUL-byte binary heuristic over the leading 8 KiB."""
    return b"\x00" in raw_bytes[:8192]


def scan_repository(
    git_result: GitInspectionResult,
    *,
    caps: H11ResourceCaps | None = None,
    deadline_monotonic: float | None = None,
) -> RepoScanResult:
    """Select and load eligible ``main``-branch blobs up to H-11 resource caps."""
    started_at = time.monotonic()
    active_caps = caps or DEFAULT_H11_CAPS
    effective_deadline = started_at + active_caps.repo_timeout_seconds
    if deadline_monotonic is not None:
        effective_deadline = min(effective_deadline, deadline_monotonic)

    if git_result.status != "ok" or not git_result.git_facts.available or not git_result.repo_path:
        return RepoScanResult(
            repo_name=git_result.repo_name,
            repo_path=git_result.repo_path,
            git_available=False,
            skipped_symlinks=git_result.skipped_symlinks,
            skipped_submodules=git_result.skipped_submodules,
            non_utf8_paths_skipped=git_result.non_utf8_paths_skipped,
            limited_analysis=True,
            limits_triggered=tuple(git_result.limits_triggered) or ("no_git",),
            caps_applied=active_caps,
            errors=(git_result.error_detail or f"Git unavailable: {git_result.status}",),
            elapsed_seconds=round(max(0.0, time.monotonic() - started_at), 6),
        )

    entries = sorted(git_result.tree_entries, key=lambda item: item.path)
    repo_has_cpp = any(
        posixpath.splitext(e.path.lower())[1] in _CPP_INDICATORS for e in entries
    )

    total_discovered_bytes = sum(e.size_bytes for e in entries if e.size_bytes is not None)
    selected: list[ScannedFile] = []
    skipped: list[SkippedFileRecord] = []
    skip_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    errors: list[str] = []
    limits_triggered: list[str] = []

    selected_bytes = 0
    excluded_by_caps = 0
    truncated = False
    limited_analysis = git_result.non_utf8_paths_skipped > 0
    batch_timeout_seconds = min(15.0, active_caps.repo_timeout_seconds)

    def _is_reader_usable(reader: GitBatchBlobReader | None) -> bool:
        if reader is None:
            return False
        usable = getattr(reader, "is_usable", None)
        if isinstance(usable, bool):
            return usable
        return not getattr(reader, "_closed", False) and not getattr(reader, "_broken", False)

    def _discard_reader(reader: GitBatchBlobReader | None) -> None:
        if reader is None:
            return
        try:
            reader.close()
        except (OSError, ValueError):
            pass

    batch_reader: GitBatchBlobReader | None = None
    batch_restarts = 0
    batch_disabled = False
    consecutive_failures = 0
    abort_remaining_reads = False

    try:
        for entry in entries:
            static_reason = _static_skip_reason(entry.path)
            if static_reason is not None:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason=static_reason,
                        size_bytes=entry.size_bytes,
                    )
                )
                skip_counts[static_reason] += 1
                continue

            if time.monotonic() >= effective_deadline:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="timeout",
                        size_bytes=entry.size_bytes,
                        detail="Repository scan time cap reached",
                    )
                )
                skip_counts["timeout"] += 1
                excluded_by_caps += 1
                truncated = True
                limited_analysis = True
                if "timeout" not in limits_triggered:
                    limits_triggered.append("timeout")
                continue

            if entry.size_bytes is not None and entry.size_bytes > active_caps.max_file_bytes:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="file_size_cap",
                        size_bytes=entry.size_bytes,
                        detail=f"Exceeds max_file_bytes={active_caps.max_file_bytes}",
                    )
                )
                skip_counts["file_size_cap"] += 1
                excluded_by_caps += 1
                truncated = True
                limited_analysis = True
                continue

            if len(selected) >= active_caps.max_files_per_repo:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="file_count_cap",
                        size_bytes=entry.size_bytes,
                        detail=f"Exceeds max_files_per_repo={active_caps.max_files_per_repo}",
                    )
                )
                skip_counts["file_count_cap"] += 1
                excluded_by_caps += 1
                truncated = True
                limited_analysis = True
                continue

            if (
                entry.size_bytes is not None
                and selected_bytes + entry.size_bytes > active_caps.max_total_bytes_per_repo
            ):
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="total_bytes_cap",
                        size_bytes=entry.size_bytes,
                        detail=f"Exceeds max_total_bytes_per_repo={active_caps.max_total_bytes_per_repo}",
                    )
                )
                skip_counts["total_bytes_cap"] += 1
                excluded_by_caps += 1
                truncated = True
                limited_analysis = True
                continue

            if abort_remaining_reads:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="git_read_error",
                        size_bytes=entry.size_bytes,
                        detail="Aborted remaining reads after repeated repository failures",
                    )
                )
                skip_counts["git_read_error"] += 1
                truncated = True
                limited_analysis = True
                continue

            if batch_reader is not None and not _is_reader_usable(batch_reader):
                _discard_reader(batch_reader)
                batch_reader = None
                batch_restarts += 1
                if batch_restarts > _MAX_BATCH_RESTARTS:
                    batch_disabled = True

            remaining_time = max(0.25, effective_deadline - time.monotonic())
            blob_bytes: bytes | None = None
            blob_handled = False
            use_batch = (
                _OBJECT_ID_RE.fullmatch(entry.object_sha) is not None
                and not batch_disabled
            )
            if use_batch:
                if batch_reader is None:
                    batch_reader = GitBatchBlobReader(
                        git_result.repo_path,
                        timeout_seconds=batch_timeout_seconds,
                        deadline_monotonic=effective_deadline,
                    )
                try:
                    blob_bytes = batch_reader.read_blob(
                        entry.object_sha,
                        max_bytes=active_caps.max_file_bytes,
                        timeout_seconds=min(15.0, remaining_time),
                    )
                    if not _is_reader_usable(batch_reader):
                        _discard_reader(batch_reader)
                        batch_reader = None
                        batch_restarts += 1
                        if batch_restarts > _MAX_BATCH_RESTARTS:
                            batch_disabled = True
                    consecutive_failures = 0
                    blob_handled = True
                except GitBlobTimeoutError:
                    _discard_reader(batch_reader)
                    batch_reader = None
                    # Stop relying on the hung batch process for the remainder of this scan.
                    batch_disabled = True
                    skipped.append(
                        SkippedFileRecord(
                            path=entry.path,
                            reason="timeout",
                            size_bytes=entry.size_bytes,
                            detail="Repository scan time cap reached",
                        )
                    )
                    skip_counts["timeout"] += 1
                    excluded_by_caps += 1
                    truncated = True
                    limited_analysis = True
                    if "timeout" not in limits_triggered:
                        limits_triggered.append("timeout")
                    continue
                except BlobTooLargeError as exc:
                    if not _is_reader_usable(batch_reader):
                        _discard_reader(batch_reader)
                        batch_reader = None
                        batch_restarts += 1
                        if batch_restarts > _MAX_BATCH_RESTARTS:
                            batch_disabled = True
                    skipped.append(
                        SkippedFileRecord(
                            path=entry.path,
                            reason="file_size_cap",
                            size_bytes=entry.size_bytes,
                            detail=str(exc),
                        )
                    )
                    skip_counts["file_size_cap"] += 1
                    excluded_by_caps += 1
                    truncated = True
                    limited_analysis = True
                    consecutive_failures = 0
                    continue
                except GitBlobReadError as exc:
                    _discard_reader(batch_reader)
                    batch_reader = None
                    batch_restarts += 1
                    if batch_restarts > _MAX_BATCH_RESTARTS:
                        batch_disabled = True
                    _LOGGER.warning(
                        "Batch blob read failed for %r in %r; attempting controlled fallback: %s",
                        entry.path,
                        git_result.repo_name,
                        exc,
                    )

            if not blob_handled:
                now = time.monotonic()
                if now >= effective_deadline:
                    skipped.append(
                        SkippedFileRecord(
                            path=entry.path,
                            reason="timeout",
                            size_bytes=entry.size_bytes,
                            detail="Repository scan time cap reached",
                        )
                    )
                    skip_counts["timeout"] += 1
                    excluded_by_caps += 1
                    truncated = True
                    limited_analysis = True
                    if "timeout" not in limits_triggered:
                        limits_triggered.append("timeout")
                    continue
                fallback_remaining = max(0.25, effective_deadline - now)
                try:
                    blob_bytes = read_main_blob(
                        git_result.repo_path,
                        entry.path,
                        max_bytes=active_caps.max_file_bytes,
                        timeout_seconds=min(15.0, fallback_remaining),
                    )
                    consecutive_failures = 0
                except GitBlobTimeoutError:
                    skipped.append(
                        SkippedFileRecord(
                            path=entry.path,
                            reason="timeout",
                            size_bytes=entry.size_bytes,
                            detail="Repository scan time cap reached",
                        )
                    )
                    skip_counts["timeout"] += 1
                    excluded_by_caps += 1
                    truncated = True
                    limited_analysis = True
                    if "timeout" not in limits_triggered:
                        limits_triggered.append("timeout")
                    continue
                except BlobTooLargeError as exc:
                    skipped.append(
                        SkippedFileRecord(
                            path=entry.path,
                            reason="file_size_cap",
                            size_bytes=entry.size_bytes,
                            detail=str(exc),
                        )
                    )
                    skip_counts["file_size_cap"] += 1
                    excluded_by_caps += 1
                    truncated = True
                    limited_analysis = True
                    consecutive_failures = 0
                    continue
                except GitBlobReadError as exc:
                    _LOGGER.warning("Blob read failed for %r in %r: %s", entry.path, git_result.repo_name, exc)
                    skipped.append(
                        SkippedFileRecord(
                            path=entry.path,
                            reason="git_read_error",
                            size_bytes=entry.size_bytes,
                            detail=str(exc),
                        )
                    )
                    skip_counts["git_read_error"] += 1
                    errors.append(f"{entry.path}: {exc}")
                    limited_analysis = True
                    consecutive_failures += 1
                    if consecutive_failures >= _MAX_CONSECUTIVE_BLOB_FAILURES:
                        abort_remaining_reads = True
                        truncated = True
                    continue

            if blob_bytes is None:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="missing_blob",
                        size_bytes=entry.size_bytes,
                        detail="Blob missing or non-regular on main",
                    )
                )
                skip_counts["missing_blob"] += 1
                limited_analysis = True
                continue

            actual_size = len(blob_bytes)
            if selected_bytes + actual_size > active_caps.max_total_bytes_per_repo:
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="total_bytes_cap",
                        size_bytes=actual_size,
                        detail=f"Exceeds max_total_bytes_per_repo={active_caps.max_total_bytes_per_repo}",
                    )
                )
                skip_counts["total_bytes_cap"] += 1
                excluded_by_caps += 1
                truncated = True
                limited_analysis = True
                continue

            if _looks_binary_content(blob_bytes):
                skipped.append(
                    SkippedFileRecord(
                        path=entry.path,
                        reason="binary_content",
                        size_bytes=actual_size,
                    )
                )
                skip_counts["binary_content"] += 1
                continue

            lang = classify_language(entry.path, repo_has_cpp=repo_has_cpp)
            selected.append(
                ScannedFile(
                    path=entry.path,
                    mode=entry.mode,
                    object_sha=entry.object_sha,
                    size_bytes=actual_size,
                    language=lang,
                    content_bytes=blob_bytes,
                )
            )
            selected_bytes += actual_size
            lang_counts[lang] += 1
    finally:
        _discard_reader(batch_reader)

    if truncated and "truncated" not in limits_triggered:
        limits_triggered.append("truncated")
    if limited_analysis and "limited_analysis" not in limits_triggered:
        limits_triggered.append("limited_analysis")

    return RepoScanResult(
        repo_name=git_result.repo_name,
        repo_path=git_result.repo_path,
        git_available=True,
        total_regular_files_discovered=len(entries),
        total_source_bytes_discovered=total_discovered_bytes,
        selected_files=tuple(selected),
        skipped_files=tuple(skipped),
        skip_reason_counts=dict(sorted(skip_counts.items())),
        language_counts=dict(sorted(lang_counts.items())),
        total_selected_files=len(selected),
        total_selected_bytes=selected_bytes,
        skipped_symlinks=git_result.skipped_symlinks,
        skipped_submodules=git_result.skipped_submodules,
        non_utf8_paths_skipped=git_result.non_utf8_paths_skipped,
        excluded_by_caps_count=excluded_by_caps,
        truncated=truncated,
        limited_analysis=limited_analysis,
        limits_triggered=tuple(limits_triggered),
        caps_applied=active_caps,
        errors=tuple(errors),
        elapsed_seconds=round(max(0.0, time.monotonic() - started_at), 6),
    )


def scan_repo_path(
    repo_name: str,
    repo_path: str | Path,
    *,
    caps: H11ResourceCaps | None = None,
) -> RepoScanResult:
    """Convenience wrapper running ``inspect_git_repo`` followed by ``scan_repository``."""
    active_caps = caps or DEFAULT_H11_CAPS
    git_res = inspect_git_repo(
        repo_name,
        repo_path,
        timeout_seconds=min(15.0, active_caps.repo_timeout_seconds),
    )
    return scan_repository(git_res, caps=active_caps)


def scan_repositories(
    git_results: Sequence[GitInspectionResult],
    *,
    caps: H11ResourceCaps | None = None,
) -> tuple[RepoScanResult, ...]:
    """Scan multiple repositories sequentially under the 90 s total budget."""
    active_caps = caps or DEFAULT_H11_CAPS
    total_deadline = time.monotonic() + active_caps.total_timeout_seconds
    return tuple(
        scan_repository(git_res, caps=active_caps, deadline_monotonic=total_deadline)
        for git_res in git_results
    )


__all__ = [
    "DEFAULT_H11_CAPS",
    "H11_CAPS_SOURCE",
    "PROVISIONAL_MAX_FILES_PER_REPO",
    "PROVISIONAL_MAX_FILE_BYTES",
    "PROVISIONAL_MAX_TOTAL_BYTES_PER_REPO",
    "REPO_SOFT_TIMEOUT_SECONDS",
    "TOTAL_REPO_TIMEOUT_SECONDS",
    "H11ResourceCaps",
    "RepoScanResult",
    "ScannedFile",
    "SkipReason",
    "SkippedFileRecord",
    "classify_language",
    "scan_repo_path",
    "scan_repositories",
    "scan_repository",
]
