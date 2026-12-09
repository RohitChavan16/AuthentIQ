"""Organiser seven-method copilot entry point for ClassSystem and stdio modes."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from ai_interviewer.harness_adapter.adapter import AuthentIQAdapter
except ModuleNotFoundError:  # pragma: no cover - supports direct --class file loading
    _src_root = str(Path(__file__).resolve().parents[1])
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)
    from ai_interviewer.harness_adapter.adapter import AuthentIQAdapter

from ai_interviewer.models import InterviewMode


class AuthentIQCopilot:
    """Seven-method AuthentIQ system compatible with ``starter-kit/harness``."""

    def __init__(self) -> None:
        self._adapter = AuthentIQAdapter()

    def start(
        self,
        resume: Mapping[str, Any],
        repos: Sequence[Mapping[str, Any]],
        job_description: Mapping[str, Any],
        build_results: Sequence[Mapping[str, Any]],
        mode: InterviewMode,
    ) -> dict[str, Any]:
        """Prepare the interview and return a validated ``Brief`` dict."""
        return self._adapter.start(
            resume=resume,
            repos=repos,
            job_description=job_description,
            build_results=build_results,
            mode=mode,
        )

    def suggest(self) -> dict[str, Any]:
        """Return the next single-line ``Suggestion`` dict (or ``question: None``)."""
        return self._adapter.suggest()

    def asked(self, question: str) -> dict[str, Any]:
        """Record the question actually asked and return ``{}``."""
        return self._adapter.asked(question=question)

    def record(self, candidate_answer: str) -> dict[str, Any]:
        """Record the candidate's answer and return a validated ``Feedback`` dict."""
        return self._adapter.record(candidate_answer=candidate_answer)

    def notes(self) -> dict[str, Any]:
        """Return live ``Notes`` (``verified``, ``contradicted``, ``unclear``)."""
        return self._adapter.notes()

    def report(self) -> dict[str, Any]:
        """Return the final validated ``Report`` dict."""
        return self._adapter.report()

    def rank(
        self,
        job_description: Mapping[str, Any],
        reports: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Rank candidates standalone without a prior ``start()`` call."""
        return self._adapter.rank(job_description=job_description, reports=reports)


__all__ = ["AuthentIQCopilot"]
