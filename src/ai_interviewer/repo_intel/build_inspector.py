"""Build-result and log inspector producing ``BuildFacts`` (``repo_intel.build_inspector``).

Reuses T-2.1 ``ingest.loader`` (``BuildLogLoaded``, ``load_bounded_text``) so file
reading, UTF-8 ``errors="replace"`` decoding, control-character stripping, and
size-cap truncation remain single-sourced. Preserves supplied ``status`` and
exit codes faithfully without silently rewriting contradictions, and ignores
external/unsafe paths outside the repository.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from pydantic import Field

from ai_interviewer.ingest.loader import (
    DEFAULT_MAX_BUILD_LOG_BYTES,
    DEFAULT_MAX_BUILD_LOG_CHARS,
    BuildLogLoaded,
    IngestLimits,
    LoadedText,
    load_bounded_text,
)
from ai_interviewer.models import BuildFacts, BuildResultInput, BuildStatus
from ai_interviewer.repo_intel.git_inspector import _RepoIntelModel
from ai_interviewer.state_evidence.validators import path_problem

_LOGGER = logging.getLogger("ai_interviewer.repo_intel.build_inspector")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.propagate = False

_MAX_ERROR_REFS = 25
_MAX_TRACEBACK_LINES = 40
_MAX_LINE_LEN = 240
_MAX_RUN_OUTPUT_REF_LEN = 200

_ERROR_LINE_RE = re.compile(
    r"(?:"
    r"\bfatal error:"
    r"|\berror:"
    r"|\btraceback\b"
    r"|\b[A-Za-z_]*Error\b:"
    r"|\b[A-Za-z_]*Exception\b:"
    r"|\bundefined reference to\b"
    r"|\bsegmentation fault\b"
    r"|\bcompilation terminated\b"
    r"|\bmake(?:\[\d+\])?:\s*\*\*\*"
    r"|\bASSERTION\b"
    r"|\bFAILED\b"
    r"|\bFAIL:"
    r"|\bcommand not found\b"
    r"|\bno such file or directory\b"
    r")",
    re.IGNORECASE,
)

_ZERO_FAILURE_SUMMARY_RE = re.compile(
    r"\b0\s+(?:failed|failures?|errors?)\b",
    re.IGNORECASE,
)
_NONZERO_FAILURE_RE = re.compile(
    r"\b[1-9]\d*\s+(?:failed|failures?|errors?)\b",
    re.IGNORECASE,
)

_TRACEBACK_START_RE = re.compile(r"^\s*Traceback \(most recent call last\):", re.IGNORECASE)
_PY_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line \d+')
_JVM_JS_FRAME_RE = re.compile(r"^\s*at\s+\S+.*(?:\([^)]+:\d+(?::\d+)?\)|\S+:\d+:\d+)")
_COLON_LOC_PATH_RE = re.compile(
    r"(?:^|[\s(\['\"])((?:[A-Za-z]:)?[A-Za-z0-9_.+/\\-]+?):(\d+)(?::\d+)?(?::|\s|$)"
)
_QUOTED_PATH_RE = re.compile(r'["\']([^"\']+)["\']')
_CANDIDATE_FILE_EXT_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\."
    r"(?:py|c|cc|cpp|cxx|h|hh|hpp|java|js|mjs|cjs|ts|tsx|jsx|go|rs|sh|rb|php|sql|json|toml|ya?ml|xml|md|txt))"
    r"(?![A-Za-z0-9_.-])"
)
_MAKEFILE_REF_RE = re.compile(r"\b((?:[A-Za-z0-9_.-]+/)*(?:Makefile|CMakeLists\.txt|build\.sh))\b")
_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


class BuildInspectionResult(_RepoIntelModel):
    """Structured inspection result wrapping ``BuildFacts`` and diagnostics."""

    repo: str
    build_facts: BuildFacts
    build_log_status: str
    run_output_status: str | None = None
    build_log_truncated: bool = False
    run_output_truncated: bool = False
    run_failed: bool = False
    malformed_entry: bool = False
    status_discrepancy: str | None = None
    traceback_lines: tuple[str, ...] = ()
    external_paths_ignored: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def _normalize_line(line: str, max_len: int = _MAX_LINE_LEN) -> str:
    compact = re.sub(r"[ \t\r\n]+", " ", line).strip()
    if len(compact) > max_len:
        return compact[: max_len - 3] + "..."
    return compact


def _extract_error_and_traceback_lines(text: str) -> tuple[list[str], list[str]]:
    """Extract deterministic error refs and traceback lines from cleaned log text."""
    if not text.strip():
        return [], []

    error_refs: list[str] = []
    seen_errors: set[str] = set()
    traceback_lines: list[str] = []
    seen_tb: set[str] = set()
    in_py_traceback = False

    def _add_error(raw: str) -> None:
        norm = _normalize_line(raw)
        if norm and norm not in seen_errors and len(error_refs) < _MAX_ERROR_REFS:
            seen_errors.add(norm)
            error_refs.append(norm)

    def _add_tb(raw: str) -> None:
        norm = _normalize_line(raw)
        if norm and norm not in seen_tb and len(traceback_lines) < _MAX_TRACEBACK_LINES:
            seen_tb.add(norm)
            traceback_lines.append(norm)

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            in_py_traceback = False
            continue

        if _TRACEBACK_START_RE.match(raw_line):
            in_py_traceback = True
            _add_tb(stripped)
            _add_error(stripped)
            continue

        if in_py_traceback:
            if _PY_FRAME_RE.match(raw_line) or raw_line.startswith((" ", "\t")):
                _add_tb(stripped)
                continue
            # Exception line closing the Python traceback block
            _add_tb(stripped)
            _add_error(stripped)
            in_py_traceback = False
            continue

        if _JVM_JS_FRAME_RE.match(raw_line):
            _add_tb(stripped)
            continue

        if _ERROR_LINE_RE.search(stripped):
            if _ZERO_FAILURE_SUMMARY_RE.search(stripped) and not _NONZERO_FAILURE_RE.search(stripped):
                continue
            _add_error(stripped)

    return error_refs, traceback_lines


def _classify_path_candidate(
    raw_candidate: str,
    known_repo_files: frozenset[str] | None,
) -> tuple[str | None, str | None]:
    """Return ``(repo_relative_path, ignored_external_path)``."""
    cand = raw_candidate.strip().strip("'\"()[]{}").rstrip(".,;:")
    if not cand or _URL_RE.match(cand):
        return None, None

    # Detect external absolute or traversal paths explicitly before normalizing.
    if cand.startswith(("/", "~/")) or _WINDOWS_DRIVE_RE.match(cand):
        return None, cand

    posix_cand = cand.replace("\\", "/")
    while posix_cand.startswith("./"):
        posix_cand = posix_cand[2:]

    if not posix_cand:
        return None, None
    if posix_cand.startswith("/") or any(seg == ".." for seg in posix_cand.split("/")):
        return None, cand

    if path_problem(posix_cand) is not None:
        return None, cand

    if known_repo_files is not None:
        if posix_cand in known_repo_files:
            return posix_cand, None
        return None, None

    return posix_cand, None


def _extract_paths_from_lines(
    lines: Sequence[str],
    known_repo_files: frozenset[str] | None,
) -> tuple[list[str], list[str]]:
    """Extract repo-relative paths and record ignored external paths."""
    mapped: list[str] = []
    seen_mapped: set[str] = set()
    external: list[str] = []
    seen_external: set[str] = set()

    def _consider(raw_token: str) -> None:
        rel, ext = _classify_path_candidate(raw_token, known_repo_files)
        if rel and rel not in seen_mapped:
            seen_mapped.add(rel)
            mapped.append(rel)
        elif ext and ext not in seen_external:
            seen_external.add(ext)
            external.append(ext)

    for line in lines:
        py_match = _PY_FRAME_RE.match(line)
        if py_match:
            _consider(py_match.group(1))
        for m in _COLON_LOC_PATH_RE.finditer(line):
            _consider(m.group(1))
        for m in _MAKEFILE_REF_RE.finditer(line):
            _consider(m.group(1))
        for m in _CANDIDATE_FILE_EXT_RE.finditer(line):
            _consider(m.group(1))
        for m in _QUOTED_PATH_RE.finditer(line):
            inner = m.group(1)
            if "/" in inner or "\\" in inner or "." in inner:
                _consider(inner)

    return mapped, external


def _extract_run_output_ref(run_output: LoadedText | None) -> str | None:
    if run_output is None or run_output.missing or run_output.empty:
        return None
    for line in run_output.clean_text.splitlines():
        norm = _normalize_line(line, max_len=_MAX_RUN_OUTPUT_REF_LEN)
        if norm:
            return norm
    return None


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _inspect_loaded_or_raw(
    *,
    repo: str,
    status: BuildStatus,
    build_exit_code: int | None,
    run_command: str | None,
    run_exit_code: int | None,
    run_output_path_present: bool,
    build_log: LoadedText,
    run_output: LoadedText | None,
    malformed_entry: bool,
    extra_warnings: list[str],
    known_repo_files: Collection[str] | None,
    started_at: float,
) -> BuildInspectionResult:
    warnings = list(extra_warnings)

    # Check status vs exit-code / nullable-run-field consistency without rewriting status.
    discrepancy: str | None = None
    if status == "success" and build_exit_code is not None and build_exit_code != 0:
        discrepancy = f"status='success' contradicts build_exit_code={build_exit_code}"
    elif status == "failure" and build_exit_code == 0:
        discrepancy = "status='failure' contradicts build_exit_code=0"
    elif status == "failure" and (
        run_command is not None or run_exit_code is not None or run_output_path_present
    ):
        discrepancy = "status='failure' has unexpected non-null run fields"
    elif status == "success" and run_exit_code is None:
        discrepancy = "status='success' has null run_exit_code"

    if discrepancy is not None:
        warnings.append(f"discrepancy:{discrepancy}")

    run_failed = run_exit_code is not None and run_exit_code != 0
    if run_failed:
        warnings.append(f"run_failed:run_exit_code={run_exit_code}")

    if build_log.missing:
        warnings.append("build_log_missing")
    elif build_log.empty:
        warnings.append("build_log_empty")
    if build_log.malformed:
        warnings.append("build_log_malformed")
    if build_log.truncated:
        warnings.append("build_log_truncated")

    if run_output is not None:
        if run_output.missing:
            warnings.append("run_output_missing")
        elif run_output.empty:
            warnings.append("run_output_empty")
        if run_output.malformed:
            warnings.append("run_output_malformed")
        if run_output.truncated:
            warnings.append("run_output_truncated")
    elif status == "success":
        warnings.append("run_output_absent_despite_success_status")

    build_errors, build_tb = _extract_error_and_traceback_lines(build_log.clean_text)
    run_errors: list[str] = []
    run_tb: list[str] = []
    if run_output is not None and not run_output.empty:
        run_errors, run_tb = _extract_error_and_traceback_lines(run_output.clean_text)

    combined_errors: list[str] = []
    seen_err: set[str] = set()
    for item in [*build_errors, *run_errors]:
        if item not in seen_err and len(combined_errors) < _MAX_ERROR_REFS:
            seen_err.add(item)
            combined_errors.append(item)

    if discrepancy is not None and len(combined_errors) < _MAX_ERROR_REFS:
        tag = f"build_status_discrepancy: {discrepancy}"
        if tag not in seen_err:
            seen_err.add(tag)
            combined_errors.append(tag)

    combined_tb: list[str] = []
    seen_tb: set[str] = set()
    for item in [*build_tb, *run_tb]:
        if item not in seen_tb and len(combined_tb) < _MAX_TRACEBACK_LINES:
            seen_tb.add(item)
            combined_tb.append(item)

    known_set = frozenset(known_repo_files) if known_repo_files is not None else None
    path_scan_lines = [
        *combined_errors,
        *combined_tb,
        *(build_log.clean_text.splitlines() if status == "failure" or discrepancy else ()),
        *(run_output.clean_text.splitlines() if run_output is not None and run_failed else ()),
    ]
    mapped_paths, external_paths = _extract_paths_from_lines(path_scan_lines, known_set)

    run_output_ref = _extract_run_output_ref(run_output)

    build_facts = BuildFacts(
        status=status,
        build_exit_code=build_exit_code,
        run_exit_code=run_exit_code,
        error_refs=combined_errors,
        run_output_ref=run_output_ref,
        mapped_paths=mapped_paths,
    )

    return BuildInspectionResult(
        repo=repo,
        build_facts=build_facts,
        build_log_status=build_log.status,
        run_output_status=run_output.status if run_output is not None else None,
        build_log_truncated=build_log.truncated,
        run_output_truncated=run_output.truncated if run_output is not None else False,
        run_failed=run_failed,
        malformed_entry=malformed_entry,
        status_discrepancy=discrepancy,
        traceback_lines=tuple(combined_tb),
        external_paths_ignored=tuple(external_paths),
        warnings=tuple(warnings),
        elapsed_seconds=round(max(0.0, time.monotonic() - started_at), 6),
    )


def inspect_build_result(
    entry: BuildLogLoaded | BuildResultInput | Mapping[str, Any],
    *,
    known_repo_files: Collection[str] | None = None,
    limits: IngestLimits | None = None,
) -> BuildInspectionResult:
    """Inspect one build result (pre-loaded ``BuildLogLoaded`` or raw input) into ``BuildFacts``."""
    started_at = time.monotonic()
    active_limits = limits or IngestLimits()

    if isinstance(entry, BuildLogLoaded):
        return _inspect_loaded_or_raw(
            repo=entry.repo,
            status=entry.build_status,
            build_exit_code=entry.build_exit_code,
            run_command=None,
            run_exit_code=entry.run_exit_code,
            run_output_path_present=entry.run_output is not None,
            build_log=entry.build_log,
            run_output=entry.run_output,
            malformed_entry=False,
            extra_warnings=[],
            known_repo_files=known_repo_files,
            started_at=started_at,
        )

    if isinstance(entry, BuildResultInput):
        build_log = load_bounded_text(
            entry.build_log_path,
            source_origin="build_log",
            max_bytes=active_limits.max_build_log_bytes,
            max_chars=active_limits.max_build_log_chars,
        )
        run_output = (
            load_bounded_text(
                entry.run_output_path,
                source_origin="run_output",
                max_bytes=active_limits.max_build_log_bytes,
                max_chars=active_limits.max_build_log_chars,
            )
            if entry.run_output_path is not None
            else None
        )
        return _inspect_loaded_or_raw(
            repo=entry.repo,
            status=entry.status,
            build_exit_code=entry.build_exit_code,
            run_command=entry.run_command,
            run_exit_code=entry.run_exit_code,
            run_output_path_present=entry.run_output_path is not None,
            build_log=build_log,
            run_output=run_output,
            malformed_entry=False,
            extra_warnings=[],
            known_repo_files=known_repo_files,
            started_at=started_at,
        )

    if not isinstance(entry, Mapping):
        _LOGGER.warning("Malformed build_result entry of type %s", type(entry).__name__)
        empty_log = LoadedText(
            source_origin="build_log",
            status="malformed",
            missing=True,
            empty=True,
            malformed=True,
            error_detail="Malformed non-mapping build_result entry",
        )
        return _inspect_loaded_or_raw(
            repo="unknown",
            status="unknown",
            build_exit_code=None,
            run_command=None,
            run_exit_code=None,
            run_output_path_present=False,
            build_log=empty_log,
            run_output=None,
            malformed_entry=True,
            extra_warnings=["malformed_build_result_entry"],
            known_repo_files=known_repo_files,
            started_at=started_at,
        )

    extra_warnings: list[str] = []
    malformed_entry = False

    raw_repo = entry.get("repo")
    if isinstance(raw_repo, str) and raw_repo.strip():
        repo = raw_repo.strip()
    else:
        repo = "unknown"
        malformed_entry = True
        extra_warnings.append("missing_or_invalid_repo_name")

    raw_status = entry.get("status")
    if raw_status in ("success", "failure"):
        status: BuildStatus = raw_status
    else:
        status = "unknown"
        malformed_entry = True
        extra_warnings.append(f"invalid_build_status:{raw_status!r}")

    raw_build_code = entry.get("build_exit_code")
    if _is_strict_int(raw_build_code):
        build_exit_code: int | None = raw_build_code
    else:
        build_exit_code = None
        if raw_build_code is not None or status in ("success", "failure"):
            malformed_entry = True
            extra_warnings.append("missing_or_invalid_build_exit_code")

    raw_run_cmd = entry.get("run_command")
    run_command = raw_run_cmd if isinstance(raw_run_cmd, str) and raw_run_cmd.strip() else None

    raw_run_code = entry.get("run_exit_code")
    if raw_run_code is None:
        run_exit_code: int | None = None
    elif _is_strict_int(raw_run_code):
        run_exit_code = raw_run_code
    else:
        run_exit_code = None
        malformed_entry = True
        extra_warnings.append("invalid_run_exit_code")

    raw_build_log_path = entry.get("build_log_path")
    build_log = load_bounded_text(
        raw_build_log_path,
        source_origin="build_log",
        max_bytes=active_limits.max_build_log_bytes,
        max_chars=active_limits.max_build_log_chars,
    )

    raw_run_output_path = entry.get("run_output_path")
    run_output = (
        load_bounded_text(
            raw_run_output_path,
            source_origin="run_output",
            max_bytes=active_limits.max_build_log_bytes,
            max_chars=active_limits.max_build_log_chars,
        )
        if raw_run_output_path is not None
        else None
    )

    return _inspect_loaded_or_raw(
        repo=repo,
        status=status,
        build_exit_code=build_exit_code,
        run_command=run_command,
        run_exit_code=run_exit_code,
        run_output_path_present=raw_run_output_path is not None,
        build_log=build_log,
        run_output=run_output,
        malformed_entry=malformed_entry,
        extra_warnings=extra_warnings,
        known_repo_files=known_repo_files,
        started_at=started_at,
    )


def inspect_build_results(
    entries: Sequence[BuildLogLoaded | BuildResultInput | Mapping[str, Any]],
    *,
    known_repo_files_by_repo: Mapping[str, Collection[str]] | None = None,
    limits: IngestLimits | None = None,
) -> tuple[BuildInspectionResult, ...]:
    """Inspect multiple build-result entries independently without halting on errors."""
    active_limits = limits or IngestLimits()
    results: list[BuildInspectionResult] = []
    for entry in entries:
        if isinstance(entry, (BuildLogLoaded, BuildResultInput)):
            repo_key: str | None = entry.repo
        elif isinstance(entry, Mapping):
            raw = entry.get("repo")
            repo_key = raw.strip() if isinstance(raw, str) and raw.strip() else None
        else:
            repo_key = None

        known_files = (
            known_repo_files_by_repo.get(repo_key)
            if known_repo_files_by_repo is not None and repo_key is not None
            else None
        )
        results.append(
            inspect_build_result(
                entry,
                known_repo_files=known_files,
                limits=active_limits,
            )
        )
    return tuple(results)


def unknown_build_facts() -> BuildFacts:
    """Return a conservative ``BuildFacts`` when a repo has no build-result entry."""
    return BuildFacts(status="unknown")


__all__ = [
    "BuildInspectionResult",
    "inspect_build_result",
    "inspect_build_results",
    "unknown_build_facts",
]
