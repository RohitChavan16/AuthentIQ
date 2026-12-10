"""Read-only input ingestion, L0 hygiene, resume segmentation, and L1 identity scrubbing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai_interviewer.ingest.loader import (
    DEFAULT_MAX_BUILD_LOG_BYTES,
    DEFAULT_MAX_BUILD_LOG_CHARS,
    DEFAULT_MAX_JD_BYTES,
    DEFAULT_MAX_JD_CHARS,
    DEFAULT_MAX_RESUME_BYTES,
    DEFAULT_MAX_RESUME_CHARS,
    BuildLogLoaded,
    IngestLimits,
    IngestLoadResult,
    LoadedText,
    LoadStatus,
    PdfFallbackInfo,
    PdfFallbackStatus,
    SourceOrigin,
    TrustZone,
    _IngestModel,
    check_pdf_fallback,
    load_bounded_text,
    load_from_start_params,
    load_start_inputs,
    strip_prohibited_controls,
)
from ai_interviewer.ingest.resume_segmenter import (
    ResumeSection,
    SectionType,
    SegmentedResume,
    segment_resume,
)
from ai_interviewer.ingest.scrubber import (
    DROPPED_MODEL_SECTIONS,
    PROTECTED_TECH_TERMS,
    IdentityTokens,
    ScrubbedResume,
    detect_injection_signals,
    extract_identity,
    scrub_resume,
)
from ai_interviewer.models import BuildResultInput, InterviewInput, InterviewMode, RepoInput


class IngestionResult(_IngestModel):
    """Complete deterministic output of the Phase 2 T-2.1 ``ingest`` pipeline."""

    loaded: IngestLoadResult
    segmented_resume: SegmentedResume
    identity: IdentityTokens
    scrubbed_resume: ScrubbedResume

    @property
    def raw_resume_text(self) -> str:
        """Return bounded UTF-8-replaced resume text matching ``reference.py`` decoding."""
        return self.loaded.resume.raw_text

    @property
    def clean_resume_text(self) -> str:
        """Return L0-hygienic (control-stripped, bounded) resume text."""
        return self.loaded.resume.clean_text

    @property
    def model_bound_resume_text(self) -> str:
        """Return L1-scrubbed untrusted resume text safe for quarantined model calls."""
        return self.scrubbed_resume.scrubbed_text

    @property
    def clean_jd_text(self) -> str:
        """Return L0-hygienic (control-stripped, bounded) job description text."""
        return self.loaded.job_description.clean_text

    @property
    def raw_jd_text(self) -> str:
        """Return bounded UTF-8-replaced JD text matching ``reference.py`` decoding."""
        return self.loaded.job_description.raw_text

    def to_interview_input(
        self,
        *,
        mode: InterviewMode,
        resume_pdf_path: str,
        repos: Sequence[RepoInput | Mapping[str, Any]] = (),
        build_results: Sequence[BuildResultInput | Mapping[str, Any]] = (),
        use_raw_texts: bool = True,
    ) -> InterviewInput:
        """Construct a validated internal ``InterviewInput`` for downstream modules."""
        parsed_repos = [
            repo if isinstance(repo, RepoInput) else RepoInput.model_validate(dict(repo))
            for repo in repos
        ]
        parsed_builds = [
            br if isinstance(br, BuildResultInput) else BuildResultInput.model_validate(dict(br))
            for br in build_results
        ]
        return InterviewInput(
            mode=mode,
            resume_text=self.raw_resume_text if use_raw_texts else self.clean_resume_text,
            resume_pdf_path=resume_pdf_path,
            jd_text=self.raw_jd_text if use_raw_texts else self.clean_jd_text,
            repos=parsed_repos,
            build_results=parsed_builds,
        )


def ingest_resume_text(resume_text: str) -> tuple[SegmentedResume, IdentityTokens, ScrubbedResume]:
    """Run deterministic segmentation, identity extraction, and L1 scrubbing on text."""
    clean_text, _ = strip_prohibited_controls(resume_text)
    segmented = segment_resume(clean_text)
    identity = extract_identity(segmented)
    scrubbed = scrub_resume(segmented, identity)
    return segmented, identity, scrubbed


def ingest_inputs(
    *,
    resume_text_path: object,
    resume_pdf_path: object = None,
    job_description_path: object = None,
    build_results: Sequence[BuildResultInput | Mapping[str, Any]] = (),
    limits: IngestLimits | None = None,
) -> IngestionResult:
    """Execute the full T-2.1 read-only ingestion pipeline (L0 + segmentation + L1)."""
    loaded = load_start_inputs(
        resume_text_path=resume_text_path,
        resume_pdf_path=resume_pdf_path,
        job_description_path=job_description_path,
        build_results=build_results,
        limits=limits,
    )
    segmented = segment_resume(loaded.resume.clean_text)
    identity = extract_identity(segmented)
    scrubbed = scrub_resume(segmented, identity)
    return IngestionResult(
        loaded=loaded,
        segmented_resume=segmented,
        identity=identity,
        scrubbed_resume=scrubbed,
    )


def ingest_from_start_params(
    params: Mapping[str, Any],
    *,
    limits: IngestLimits | None = None,
) -> IngestionResult:
    """Run the full T-2.1 ingestion pipeline directly from ``start()`` params."""
    loaded = load_from_start_params(params, limits=limits)
    segmented = segment_resume(loaded.resume.clean_text)
    identity = extract_identity(segmented)
    scrubbed = scrub_resume(segmented, identity)
    return IngestionResult(
        loaded=loaded,
        segmented_resume=segmented,
        identity=identity,
        scrubbed_resume=scrubbed,
    )


__all__ = [
    "DEFAULT_MAX_BUILD_LOG_BYTES",
    "DEFAULT_MAX_BUILD_LOG_CHARS",
    "DEFAULT_MAX_JD_BYTES",
    "DEFAULT_MAX_JD_CHARS",
    "DEFAULT_MAX_RESUME_BYTES",
    "DEFAULT_MAX_RESUME_CHARS",
    "DROPPED_MODEL_SECTIONS",
    "PROTECTED_TECH_TERMS",
    "BuildLogLoaded",
    "IdentityTokens",
    "IngestLimits",
    "IngestLoadResult",
    "IngestionResult",
    "LoadStatus",
    "LoadedText",
    "PdfFallbackInfo",
    "PdfFallbackStatus",
    "ResumeSection",
    "ScrubbedResume",
    "SectionType",
    "SegmentedResume",
    "SourceOrigin",
    "TrustZone",
    "check_pdf_fallback",
    "detect_injection_signals",
    "extract_identity",
    "ingest_from_start_params",
    "ingest_inputs",
    "ingest_resume_text",
    "load_bounded_text",
    "load_from_start_params",
    "load_start_inputs",
    "scrub_resume",
    "segment_resume",
    "strip_prohibited_controls",
]
