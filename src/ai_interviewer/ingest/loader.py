"""Read-only L0 input hygiene and bounded text ingestion (``ingest.loader``).

Implements Layer L0 controls (``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §2):
- Strictly read-only file access respecting harness-supplied paths.
- UTF-8 decoding with ``errors="replace"`` matching ``starter-kit/harness/reference.py``.
- Control-character stripping (C0/C1, bidi overrides, zero-width obfuscation) while
  preserving standard whitespace (``\\n``, ``\\r``, ``\\t``) in ``clean_text``.
- Bounded reads with explicit missing, empty, malformed, and truncation metadata.
- Read-only ``resume.pdf_path`` fallback check (header/size only, no OCR/PDF parsing)
  triggered solely when ``resume.text_path`` yields empty or missing text.
- Zero execution of candidate scripts, files, or binaries (``D-007``).
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_interviewer.models import BuildResultInput, NonEmptyText

_LOGGER = logging.getLogger("ai_interviewer.ingest.loader")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.propagate = False

# Provisional L0 byte/char caps (aligned with H-11 TBD pending E-11/E-12 calibration).
DEFAULT_MAX_RESUME_BYTES = 128 * 1024
DEFAULT_MAX_RESUME_CHARS = 64_000
DEFAULT_MAX_JD_BYTES = 128 * 1024
DEFAULT_MAX_JD_CHARS = 64_000
DEFAULT_MAX_BUILD_LOG_BYTES = 512 * 1024
DEFAULT_MAX_BUILD_LOG_CHARS = 128_000

_PDF_MAGIC = b"%PDF-"

_ZERO_WIDTH_AND_BIDI = frozenset(
    {
        "\u200b",  # ZERO WIDTH SPACE
        "\u200c",  # ZERO WIDTH NON-JOINER
        "\u200d",  # ZERO WIDTH JOINER
        "\u200e",  # LEFT-TO-RIGHT MARK
        "\u200f",  # RIGHT-TO-LEFT MARK
        "\u202a",  # LEFT-TO-RIGHT EMBEDDING
        "\u202b",  # RIGHT-TO-LEFT EMBEDDING
        "\u202c",  # POP DIRECTIONAL FORMATTING
        "\u202d",  # LEFT-TO-RIGHT OVERRIDE
        "\u202e",  # RIGHT-TO-LEFT OVERRIDE
        "\u2060",  # WORD JOINER
        "\u2066",  # LEFT-TO-RIGHT ISOLATE
        "\u2067",  # RIGHT-TO-LEFT ISOLATE
        "\u2068",  # FIRST STRONG ISOLATE
        "\u2069",  # POP DIRECTIONAL ISOLATE
        "\ufeff",  # ZERO WIDTH NO-BREAK SPACE / BOM
    }
)

_LINE_SEPARATORS = ("\u2028", "\u2029")
INVISIBLE_FORMAT_CHARS: frozenset[str] = _ZERO_WIDTH_AND_BIDI | {"\u00ad"}


def strip_invisible_format_chars(text: str) -> tuple[str, tuple[int, ...]]:
    """Strip zero-width, soft-hyphen, and bidi format chars, mapping indices to *text*."""
    cleaned_chars: list[str] = []
    index_map: list[int] = []
    for idx, ch in enumerate(text):
        if ch in INVISIBLE_FORMAT_CHARS:
            continue
        cleaned_chars.append(ch)
        index_map.append(idx)
    return "".join(cleaned_chars), tuple(index_map)

TrustZone = Literal["untrusted"]
SourceOrigin = Literal["resume", "resume_pdf", "job_description", "build_log", "run_output"]
LoadStatus = Literal["ok", "missing", "empty", "malformed", "unreadable", "truncated"]
PdfFallbackStatus = Literal[
    "not_needed",
    "available_unparsed",
    "missing",
    "empty",
    "malformed",
    "unreadable",
]


class _IngestModel(BaseModel):
    """Strict finite Pydantic base model for ingest data structures."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
        frozen=True,
    )


class IngestLimits(_IngestModel):
    """Configurable L0 size limits for text ingestion."""

    max_resume_bytes: int = Field(default=DEFAULT_MAX_RESUME_BYTES, ge=1)
    max_resume_chars: int = Field(default=DEFAULT_MAX_RESUME_CHARS, ge=1)
    max_jd_bytes: int = Field(default=DEFAULT_MAX_JD_BYTES, ge=1)
    max_jd_chars: int = Field(default=DEFAULT_MAX_JD_CHARS, ge=1)
    max_build_log_bytes: int = Field(default=DEFAULT_MAX_BUILD_LOG_BYTES, ge=1)
    max_build_log_chars: int = Field(default=DEFAULT_MAX_BUILD_LOG_CHARS, ge=1)


class LoadedText(_IngestModel):
    """Result of L0 read-only bounded loading and hygiene for one text file."""

    source_origin: SourceOrigin
    trust_zone: TrustZone = "untrusted"
    path: str | None = None
    status: LoadStatus
    raw_text: str = ""
    clean_text: str = ""
    missing: bool = False
    empty: bool = False
    malformed: bool = False
    truncated: bool = False
    truncation_reason: str | None = None
    original_byte_length: int = Field(default=0, ge=0)
    kept_byte_length: int = Field(default=0, ge=0)
    kept_char_length: int = Field(default=0, ge=0)
    utf8_replacement_count: int = Field(default=0, ge=0)
    stripped_control_count: int = Field(default=0, ge=0)
    error_detail: str | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> LoadedText:
        if self.truncated and not self.truncation_reason:
            raise ValueError("truncated=True requires truncation_reason")
        return self


class PdfFallbackInfo(_IngestModel):
    """Read-only fallback check result for ``resume.pdf_path``."""

    checked: bool
    path: str | None = None
    status: PdfFallbackStatus
    exists: bool = False
    size_bytes: int = Field(default=0, ge=0)
    has_pdf_header: bool = False
    note: str


class BuildLogLoaded(_IngestModel):
    """Loaded build and optional run output texts for one repository."""

    repo: NonEmptyText
    build_status: Literal["success", "failure"]
    build_exit_code: int
    run_exit_code: int | None = None
    build_log: LoadedText
    run_output: LoadedText | None = None


class IngestLoadResult(_IngestModel):
    """Complete L0 output for all ``start()`` text inputs."""

    resume: LoadedText
    resume_pdf_fallback: PdfFallbackInfo
    job_description: LoadedText
    build_results: tuple[BuildLogLoaded, ...] = ()
    limits_applied: IngestLimits


def strip_prohibited_controls(text: str) -> tuple[str, int]:
    """Strip prohibited C0/C1, bidi, and zero-width characters while keeping tabs/newlines.

    Standard line breaks (``\\r\\n`` and lone ``\\r``) are normalized to ``\\n`` so
    line offsets remain uniform across platforms; Unicode line/paragraph
    separators (U+2028, U+2029) are also mapped to ``\\n`` and counted.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    stripped_count = 0
    for ch in normalized:
        code = ord(ch)
        if ch in _LINE_SEPARATORS:
            out.append("\n")
            stripped_count += 1
        elif ch in ("\n", "\t"):
            out.append(ch)
        elif code < 0x20 or 0x7F <= code <= 0x9F or ch in _ZERO_WIDTH_AND_BIDI:
            stripped_count += 1
        else:
            out.append(ch)
    return "".join(out), stripped_count


def _is_malformed_path_str(raw_path: object) -> tuple[bool, str | None]:
    if not isinstance(raw_path, str):
        return True, f"Path must be a string, got {type(raw_path).__name__}"
    if not raw_path.strip():
        return True, "Path is empty or whitespace-only"
    if "\x00" in raw_path:
        return True, "Path contains embedded NUL byte"
    return False, None


def _file_size_or_none(path_obj: Path) -> int | None:
    try:
        return path_obj.stat().st_size
    except OSError:
        return None


def load_bounded_text(
    path: object,
    *,
    source_origin: SourceOrigin,
    max_bytes: int,
    max_chars: int,
) -> LoadedText:
    """Safely load a text file read-only with UTF-8 replacement, hygiene, and caps."""
    malformed_path, path_err = _is_malformed_path_str(path)
    path_str = path if isinstance(path, str) else None
    if malformed_path:
        return LoadedText(
            source_origin=source_origin,
            path=path_str,
            status="malformed",
            missing=True,
            empty=True,
            malformed=True,
            error_detail=path_err,
        )

    assert isinstance(path, str)
    target = Path(path)

    try:
        if not target.exists():
            return LoadedText(
                source_origin=source_origin,
                path=path,
                status="missing",
                missing=True,
                empty=True,
                error_detail="File does not exist",
            )
        if not target.is_file():
            return LoadedText(
                source_origin=source_origin,
                path=path,
                status="malformed",
                missing=False,
                empty=True,
                malformed=True,
                error_detail="Path is not a regular file",
            )
    except OSError as exc:
        _LOGGER.warning("Cannot stat %s (%s): %s", source_origin, path, exc)
        return LoadedText(
            source_origin=source_origin,
            path=path,
            status="unreadable",
            missing=False,
            empty=True,
            malformed=True,
            error_detail=f"Stat failed: {exc}",
        )

    stat_size = _file_size_or_none(target)
    try:
        with open(target, "rb") as handle:
            chunk = handle.read(max_bytes + 1)
    except (OSError, ValueError) as exc:
        _LOGGER.warning("Cannot read %s (%s): %s", source_origin, path, exc)
        return LoadedText(
            source_origin=source_origin,
            path=path,
            status="unreadable",
            missing=False,
            empty=True,
            malformed=True,
            error_detail=f"Read failed: {exc}",
        )

    byte_truncated = len(chunk) > max_bytes
    kept_bytes = chunk[:max_bytes] if byte_truncated else chunk
    original_byte_length = stat_size if stat_size is not None else len(chunk)

    if not kept_bytes:
        return LoadedText(
            source_origin=source_origin,
            path=path,
            status="empty",
            missing=False,
            empty=True,
            original_byte_length=0,
            kept_byte_length=0,
            kept_char_length=0,
        )

    # Decode exact UTF-8 with replacement matching reference.py.
    raw_text = kept_bytes.decode("utf-8", "replace")
    replacement_count = raw_text.count("\ufffd")
    cleaned_text, stripped_controls = strip_prohibited_controls(raw_text)

    char_truncated = len(cleaned_text) > max_chars
    if char_truncated:
        cleaned_text = cleaned_text[:max_chars]

    truncated = byte_truncated or char_truncated
    reasons: list[str] = []
    if byte_truncated:
        reasons.append(f"byte length {original_byte_length} exceeded cap {max_bytes}")
    if char_truncated:
        reasons.append(f"character length exceeded cap {max_chars}")
    truncation_reason = "; ".join(reasons) if reasons else None

    is_empty = not cleaned_text.strip()
    is_malformed = replacement_count > 0 or stripped_controls > 0

    if truncated:
        status: LoadStatus = "truncated"
    elif is_empty:
        status = "empty"
    elif is_malformed:
        status = "malformed"
    else:
        status = "ok"

    return LoadedText(
        source_origin=source_origin,
        path=path,
        status=status,
        raw_text=raw_text,
        clean_text=cleaned_text,
        missing=False,
        empty=is_empty,
        malformed=is_malformed,
        truncated=truncated,
        truncation_reason=truncation_reason,
        original_byte_length=original_byte_length,
        kept_byte_length=len(kept_bytes),
        kept_char_length=len(cleaned_text),
        utf8_replacement_count=replacement_count,
        stripped_control_count=stripped_controls,
    )


def check_pdf_fallback(
    pdf_path: object,
    *,
    resume_text_is_empty: bool,
) -> PdfFallbackInfo:
    """Perform read-only PDF availability/header check only when text input is empty.

    AuthentIQ does not bundle OCR or PDF text-extraction libraries, and
    ``starter-kit/harness/reference.py`` validates ``resume`` quotes solely
    against ``resume.txt``. When ``resume.txt`` is empty or missing, this helper
    checks ``resume.pdf_path`` safely (existence, size, ``%PDF-`` magic header)
    and records structured status without executing anything.
    """
    path_str = pdf_path if isinstance(pdf_path, str) else None
    if not resume_text_is_empty:
        return PdfFallbackInfo(
            checked=False,
            path=path_str,
            status="not_needed",
            exists=False,
            size_bytes=0,
            has_pdf_header=False,
            note="resume.txt is non-empty; PDF fallback not triggered.",
        )

    malformed_path, path_err = _is_malformed_path_str(pdf_path)
    if malformed_path:
        return PdfFallbackInfo(
            checked=True,
            path=path_str,
            status="malformed",
            exists=False,
            size_bytes=0,
            has_pdf_header=False,
            note=f"PDF fallback path is invalid: {path_err}.",
        )

    assert isinstance(pdf_path, str)
    target = Path(pdf_path)
    try:
        if not target.exists():
            return PdfFallbackInfo(
                checked=True,
                path=pdf_path,
                status="missing",
                exists=False,
                size_bytes=0,
                has_pdf_header=False,
                note="resume.txt was empty/missing and fallback PDF does not exist.",
            )
        if not target.is_file():
            return PdfFallbackInfo(
                checked=True,
                path=pdf_path,
                status="malformed",
                exists=False,
                size_bytes=0,
                has_pdf_header=False,
                note="Fallback PDF path is not a regular file.",
            )
        size_bytes = target.stat().st_size
        with open(target, "rb") as handle:
            header = handle.read(len(_PDF_MAGIC))
    except (OSError, ValueError) as exc:
        _LOGGER.warning("Cannot inspect PDF fallback %s: %s", pdf_path, exc)
        return PdfFallbackInfo(
            checked=True,
            path=pdf_path,
            status="unreadable",
            exists=False,
            size_bytes=0,
            has_pdf_header=False,
            note=f"Fallback PDF could not be read: {exc}.",
        )

    if size_bytes == 0 or not header:
        return PdfFallbackInfo(
            checked=True,
            path=pdf_path,
            status="empty",
            exists=True,
            size_bytes=0,
            has_pdf_header=False,
            note="Fallback PDF file exists but is empty (0 bytes).",
        )

    has_header = header == _PDF_MAGIC
    if not has_header:
        return PdfFallbackInfo(
            checked=True,
            path=pdf_path,
            status="malformed",
            exists=True,
            size_bytes=size_bytes,
            has_pdf_header=False,
            note="Fallback PDF does not begin with %PDF- signature.",
        )

    return PdfFallbackInfo(
        checked=True,
        path=pdf_path,
        status="available_unparsed",
        exists=True,
        size_bytes=size_bytes,
        has_pdf_header=True,
        note=(
            "Valid %PDF- fallback file present, but no PDF/OCR extraction dependency "
            "is enabled; resume text remains empty."
        ),
    )


def _load_single_build_result(
    entry: BuildResultInput | Mapping[str, Any],
    limits: IngestLimits,
) -> BuildLogLoaded | None:
    if isinstance(entry, BuildResultInput):
        repo = entry.repo
        status = entry.status
        build_exit_code = entry.build_exit_code
        run_exit_code = entry.run_exit_code
        build_log_path: object = entry.build_log_path
        run_output_path: object = entry.run_output_path
    elif isinstance(entry, Mapping):
        raw_repo = entry.get("repo")
        if not isinstance(raw_repo, str) or not raw_repo.strip():
            return None
        repo = raw_repo
        raw_status = entry.get("status")
        status = "success" if raw_status == "success" else "failure"
        raw_build_code = entry.get("build_exit_code")
        build_exit_code = (
            raw_build_code
            if isinstance(raw_build_code, int) and not isinstance(raw_build_code, bool)
            else (0 if status == "success" else 1)
        )
        raw_run_code = entry.get("run_exit_code")
        run_exit_code = (
            raw_run_code
            if isinstance(raw_run_code, int) and not isinstance(raw_run_code, bool)
            else None
        )
        build_log_path = entry.get("build_log_path")
        run_output_path = entry.get("run_output_path")
    else:
        return None

    build_log = load_bounded_text(
        build_log_path,
        source_origin="build_log",
        max_bytes=limits.max_build_log_bytes,
        max_chars=limits.max_build_log_chars,
    )
    run_output: LoadedText | None = None
    if run_output_path is not None:
        run_output = load_bounded_text(
            run_output_path,
            source_origin="run_output",
            max_bytes=limits.max_build_log_bytes,
            max_chars=limits.max_build_log_chars,
        )

    return BuildLogLoaded(
        repo=repo,
        build_status=status,
        build_exit_code=build_exit_code,
        run_exit_code=run_exit_code,
        build_log=build_log,
        run_output=run_output,
    )


def load_start_inputs(
    *,
    resume_text_path: object,
    resume_pdf_path: object = None,
    job_description_path: object = None,
    build_results: Sequence[BuildResultInput | Mapping[str, Any]] = (),
    limits: IngestLimits | None = None,
) -> IngestLoadResult:
    """Load resume, optional PDF fallback check, JD, and build logs read-only (L0)."""
    active_limits = limits or IngestLimits()

    resume_loaded = load_bounded_text(
        resume_text_path,
        source_origin="resume",
        max_bytes=active_limits.max_resume_bytes,
        max_chars=active_limits.max_resume_chars,
    )
    pdf_info = check_pdf_fallback(
        resume_pdf_path,
        resume_text_is_empty=resume_loaded.empty,
    )
    jd_loaded = load_bounded_text(
        job_description_path,
        source_origin="job_description",
        max_bytes=active_limits.max_jd_bytes,
        max_chars=active_limits.max_jd_chars,
    )

    loaded_builds: list[BuildLogLoaded] = []
    for entry in build_results:
        parsed = _load_single_build_result(entry, active_limits)
        if parsed is not None:
            loaded_builds.append(parsed)

    # Sort build results deterministically by repo name if multiple exist?
    # Preserve input order? Wait: input order is deterministic from start_params,
    # and sorting or preserving order is deterministic if input is identical.
    # Let's preserve input order so it matches start_params.build_results order.
    return IngestLoadResult(
        resume=resume_loaded,
        resume_pdf_fallback=pdf_info,
        job_description=jd_loaded,
        build_results=tuple(loaded_builds),
        limits_applied=active_limits,
    )


def load_from_start_params(
    params: Mapping[str, Any],
    *,
    limits: IngestLimits | None = None,
) -> IngestLoadResult:
    """Convenience loader accepting raw ``start()`` parameter mappings."""
    resume_obj = params.get("resume") if isinstance(params.get("resume"), Mapping) else {}
    jd_obj = (
        params.get("job_description")
        if isinstance(params.get("job_description"), Mapping)
        else {}
    )
    raw_builds = params.get("build_results")
    builds: Sequence[Any] = (
        raw_builds
        if isinstance(raw_builds, Sequence) and not isinstance(raw_builds, (str, bytes))
        else ()
    )
    return load_start_inputs(
        resume_text_path=resume_obj.get("text_path"),
        resume_pdf_path=resume_obj.get("pdf_path"),
        job_description_path=jd_obj.get("path"),
        build_results=builds,
        limits=limits,
    )


__all__ = [
    "DEFAULT_MAX_BUILD_LOG_BYTES",
    "DEFAULT_MAX_BUILD_LOG_CHARS",
    "DEFAULT_MAX_JD_BYTES",
    "DEFAULT_MAX_JD_CHARS",
    "DEFAULT_MAX_RESUME_BYTES",
    "DEFAULT_MAX_RESUME_CHARS",
    "INVISIBLE_FORMAT_CHARS",
    "BuildLogLoaded",
    "IngestLimits",
    "IngestLoadResult",
    "LoadStatus",
    "LoadedText",
    "PdfFallbackInfo",
    "PdfFallbackStatus",
    "SourceOrigin",
    "TrustZone",
    "check_pdf_fallback",
    "load_bounded_text",
    "load_from_start_params",
    "load_start_inputs",
    "strip_invisible_format_chars",
    "strip_prohibited_controls",
]
