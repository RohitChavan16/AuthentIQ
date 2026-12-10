"""Deterministic resume section segmentation (``ingest.resume_segmenter``).

Separates resume text into logical sections (``header``, ``education``,
``skills``, ``projects``, ``experience``, and fallback ``unclassified``)
while preserving exact source text, line numbers, and character offsets.
Unfamiliar headings and headingless content are never discarded.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, model_validator

from ai_interviewer.ingest.loader import _IngestModel

SectionType = Literal[
    "header",
    "education",
    "skills",
    "projects",
    "experience",
    "unclassified",
]

_CANONICAL_HEADINGS: dict[str, SectionType] = {
    # Header / identity / contact
    "contact": "header",
    "contact information": "header",
    "contact details": "header",
    "personal information": "header",
    "personal details": "header",
    "header": "header",
    # Education
    "education": "education",
    "academic background": "education",
    "academics": "education",
    "academic qualifications": "education",
    "qualifications": "education",
    "schooling": "education",
    "education and training": "education",
    # Skills
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "technologies": "skills",
    "tech stack": "skills",
    "tools": "skills",
    "tools and technologies": "skills",
    "core competencies": "skills",
    "competencies": "skills",
    "coursework": "skills",
    # Projects
    "projects": "projects",
    "key projects": "projects",
    "selected projects": "projects",
    "personal projects": "projects",
    "academic projects": "projects",
    "technical projects": "projects",
    "software projects": "projects",
    "open source": "projects",
    "open source projects": "projects",
    "side projects": "projects",
    "relevant projects": "projects",
    # Experience
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "relevant experience": "experience",
    "internship experience": "experience",
    "internships": "experience",
    "employment": "experience",
    "employment history": "experience",
    "career history": "experience",
    "work history": "experience",
    # Known auxiliary sections -> preserved in unclassified fallback with raw_heading
    "activities": "unclassified",
    "extracurricular activities": "unclassified",
    "achievements": "unclassified",
    "awards": "unclassified",
    "honors": "unclassified",
    "awards and achievements": "unclassified",
    "awards and honors": "unclassified",
    "certifications": "unclassified",
    "certificates": "unclassified",
    "publications": "unclassified",
    "summary": "unclassified",
    "professional summary": "unclassified",
    "objective": "unclassified",
    "career objective": "unclassified",
    "about": "unclassified",
    "about me": "unclassified",
    "profile": "unclassified",
    "interests": "unclassified",
    "hobbies": "unclassified",
    "volunteer": "unclassified",
    "volunteering": "unclassified",
    "leadership": "unclassified",
    "references": "unclassified",
}

_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_DECORATED_HEADING_RE = re.compile(r"^\s*(?:\*\*|__|===+|---+)\s*(.+?)\s*(?:\*\*|__|===+|---+)\s*:?\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(?:={3,}|-{3,})\s*$")
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 &/+._-]{2,48}:?$")
_COLON_HEADING_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 &/+._-]{2,48}:$")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+\S")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_REPO_URL_RE = re.compile(r"(?:https?://)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}/[^/\s]+/[^/\s]+")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

_MAX_IMPLICIT_HEADER_NONEMPTY_LINES = 5


class ResumeSection(_IngestModel):
    """One segmented section of a resume with traceable offsets and original text."""

    section_type: SectionType
    raw_heading: str | None = None
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def _validate_bounds(self) -> ResumeSection:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        if self.end_char < self.start_char:
            raise ValueError("end_char must be >= start_char")
        return self


class SegmentedResume(_IngestModel):
    """Complete deterministic resume segmentation preserving original source text."""

    original_text: str
    sections: tuple[ResumeSection, ...] = ()
    has_recognized_headings: bool = False
    unclassified_headings: tuple[str, ...] = ()

    def sections_of_type(self, *types: SectionType) -> tuple[ResumeSection, ...]:
        """Return sections matching any of *types* in original document order."""
        wanted = set(types)
        return tuple(sec for sec in self.sections if sec.section_type in wanted)

    def combined_text(self, *types: SectionType) -> str:
        """Join exact section text for matching *types* in original order."""
        if not types:
            return self.original_text
        return "".join(sec.text for sec in self.sections_of_type(*types))


def _normalize_heading_key(candidate: str) -> str:
    cleaned = candidate.strip()
    cleaned = re.sub(r"^[#*_=\-\s]+", "", cleaned)
    cleaned = re.sub(r"[#*_=\-:\s]+$", "", cleaned)
    cleaned = cleaned.replace("&", "and")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def _detect_heading(
    line: str,
    next_line: str | None,
) -> tuple[SectionType, str] | None:
    """Detect a resume section heading on *line*, returning ``(section_type, raw_heading)``."""
    stripped = line.strip()
    if not stripped:
        return None
    if _SETEXT_UNDERLINE_RE.match(stripped):
        return None
    if _BULLET_LINE_RE.match(line):
        return None
    if _EMAIL_RE.search(stripped) or _URL_RE.search(stripped) or "|" in stripped:
        return None

    # 1. Explicit Markdown heading (# Heading)
    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        raw_title = md_match.group(2).strip()
        key = _normalize_heading_key(raw_title)
        if key in _CANONICAL_HEADINGS:
            return _CANONICAL_HEADINGS[key], raw_title
        if len(raw_title) <= 60 and any(ch.isalpha() for ch in raw_title):
            return "unclassified", raw_title
        return None

    # 2. Decorated heading (**HEADING**, --- Heading ---, === Heading ===)
    dec_match = _DECORATED_HEADING_RE.match(stripped)
    if dec_match:
        raw_title = dec_match.group(1).strip()
        if any(ch.isalpha() for ch in raw_title):
            key = _normalize_heading_key(raw_title)
            if key in _CANONICAL_HEADINGS:
                return _CANONICAL_HEADINGS[key], raw_title
            if len(raw_title) <= 60:
                return "unclassified", raw_title
        return None

    # 3. Setext heading (Title followed by === or ---)
    if next_line is not None and _SETEXT_UNDERLINE_RE.match(next_line.strip()) and len(stripped) <= 60:
        key = _normalize_heading_key(stripped)
        return _CANONICAL_HEADINGS.get(key, "unclassified"), stripped

    # 4. Canonical plain-text heading (e.g., EDUCATION, Work Experience:)
    if len(stripped) <= 60:
        key = _normalize_heading_key(stripped)
        if key in _CANONICAL_HEADINGS:
            return _CANONICAL_HEADINGS[key], stripped.rstrip(":").strip()

    # 5. Unfamiliar ALL-CAPS or trailing-colon standalone heading
    if _ALL_CAPS_HEADING_RE.match(stripped) and any(ch.isalpha() for ch in stripped):
        raw_title = stripped.rstrip(":").strip()
        # Avoid classifying single short uppercase tech acronyms like "SQL" or "HTML"
        if len(raw_title) >= 4:
            return "unclassified", raw_title

    if _COLON_HEADING_RE.match(stripped):
        raw_title = stripped[:-1].strip()
        if len(raw_title) >= 4 and "," not in raw_title:
            return "unclassified", raw_title

    return None


def _looks_like_non_header_content(line: str, nonempty_seen: int) -> bool:
    """Detect when a headingless preamble has moved from identity/contact into body content."""
    stripped = line.strip()
    if not stripped:
        return False
    if _BULLET_LINE_RE.match(line):
        return True
    if _REPO_URL_RE.search(stripped):
        return True
    if re.search(r"\s+[-–—]\s+", stripped):
        return True
    if nonempty_seen >= _MAX_IMPLICIT_HEADER_NONEMPTY_LINES:
        return True
    return False


def segment_resume(resume_text: str) -> SegmentedResume:
    """Segment *resume_text* deterministically while preserving all original text."""
    if not resume_text:
        return SegmentedResume(original_text="")

    lines_with_ends = resume_text.splitlines(keepends=True)
    if not lines_with_ends:
        return SegmentedResume(original_text=resume_text)

    # Precompute byte/char spans for each line.
    line_spans: list[tuple[int, int, str]] = []
    cursor = 0
    for raw_line in lines_with_ends:
        end = cursor + len(raw_line)
        line_spans.append((cursor, end, raw_line))
        cursor = end

    # Walk lines, assigning section boundaries without losing any characters.
    sections: list[ResumeSection] = []
    current_type: SectionType = "header"
    current_heading: str | None = None
    block_start_line_idx = 0
    seen_explicit_heading = False
    has_recognized_headings = False
    unclassified_headings: list[str] = []
    implicit_header_nonempty = 0

    def _emit_section(end_line_idx_exclusive: int) -> None:
        if end_line_idx_exclusive <= block_start_line_idx:
            return
        start_char = line_spans[block_start_line_idx][0]
        end_char = line_spans[end_line_idx_exclusive - 1][1]
        sections.append(
            ResumeSection(
                section_type=current_type,
                raw_heading=current_heading,
                start_line=block_start_line_idx + 1,
                end_line=end_line_idx_exclusive,
                start_char=start_char,
                end_char=end_char,
                text=resume_text[start_char:end_char],
            )
        )

    for idx, (_start_char, _end_char, raw_line) in enumerate(line_spans):
        next_line = line_spans[idx + 1][2] if idx + 1 < len(line_spans) else None
        heading = _detect_heading(raw_line, next_line)
        if heading is not None:
            new_type, raw_heading = heading
            if idx > block_start_line_idx:
                _emit_section(idx)
            block_start_line_idx = idx
            current_type = new_type
            current_heading = raw_heading
            seen_explicit_heading = True
            if new_type != "unclassified":
                has_recognized_headings = True
            elif raw_heading not in unclassified_headings:
                unclassified_headings.append(raw_heading)
            continue

        if not seen_explicit_heading and current_type == "header":
            stripped = raw_line.strip()
            if _looks_like_non_header_content(raw_line, implicit_header_nonempty):
                if idx > block_start_line_idx:
                    _emit_section(idx)
                block_start_line_idx = idx
                current_type = "unclassified"
                current_heading = None
            elif stripped:
                implicit_header_nonempty += 1

    _emit_section(len(line_spans))

    return SegmentedResume(
        original_text=resume_text,
        sections=tuple(sections),
        has_recognized_headings=has_recognized_headings,
        unclassified_headings=tuple(unclassified_headings),
    )


__all__ = [
    "ResumeSection",
    "SectionType",
    "SegmentedResume",
    "segment_resume",
]
