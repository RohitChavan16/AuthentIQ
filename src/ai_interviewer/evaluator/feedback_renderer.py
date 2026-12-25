"""Safe template renderer for the official ``record()`` Feedback contract."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ai_interviewer.models import AreaName, ExpectedFact, FactResult, FeedbackContent, SkillLevel
from ai_interviewer.utils.text import sanitize_single_line

_ANCHORED_OR_LINE_PAREN_RE = re.compile(
    r"\s*\((?:anchored\s+at|lines?)\b[^)]*\)",
    re.IGNORECASE,
)
_STANDALONE_LINE_RANGE_RE = re.compile(
    r"\b(?:at\s+)?lines?\s+\d+(?:\s*-\s*\d+)?\b",
    re.IGNORECASE,
)
_NESTED_PATH_RE = re.compile(
    r"(?:\s+\b(?:in|at|from|of|within|on)\s+)?(?:[A-Za-z0-9_.-]+[\\/])+[A-Za-z0-9_.-]+",
    re.IGNORECASE,
)
_EXT_OR_BUILD_FILE_RE = re.compile(
    r"(?:\s+\b(?:in|at|from|of|within|on)\s+)?\b(?:"
    r"Dockerfile|Makefile|Jenkinsfile|Procfile|BUILD|WORKSPACE|CMakeLists\.txt|"
    r"[A-Za-z0-9_.-]+\.(?:py|js|ts|tsx|jsx|java|go|rs|c|cc|cpp|h|hpp|cs|rb|php|sh|"
    r"yaml|yml|json|toml|md|txt|sql|html|css|xml)"
    r")\b",
    re.IGNORECASE,
)


def _strip_repo_locations(text: str, *, repo_names: Sequence[str] = ()) -> str:
    """Remove anchored-at notes, line ranges, file paths, and internal repo names."""
    cleaned = _ANCHORED_OR_LINE_PAREN_RE.sub("", text)
    cleaned = _STANDALONE_LINE_RANGE_RE.sub("", cleaned)
    cleaned = _NESTED_PATH_RE.sub("", cleaned)
    cleaned = _EXT_OR_BUILD_FILE_RE.sub("", cleaned)
    for repo in sorted((r for r in repo_names if r and r.strip()), key=len, reverse=True):
        cleaned = re.sub(
            rf"\b(?:in|within|of|on|for)\s+{re.escape(repo)}\b",
            "in the project",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            rf"(?<![A-Za-z0-9_.-]){re.escape(repo)}(?![A-Za-z0-9_.-])",
            "the project",
            cleaned,
            flags=re.IGNORECASE,
        )
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return sanitize_single_line(cleaned).strip(" .,:;")


def _unresolved_fact_topic(
    fact_results: Sequence[FactResult],
    expected_facts: Sequence[ExpectedFact],
    *,
    repo_names: Sequence[str] = (),
) -> str | None:
    """Extract a concise, safe topic phrase for the first partial or absent expected fact."""
    if not expected_facts:
        return None
    by_id = {fact.fact_id: fact for fact in expected_facts}
    # Prioritize required partial/absent facts, then any partial/absent fact.
    ordered_statuses = ("partial", "absent")
    for required_only in (True, False):
        for status in ordered_statuses:
            for res in fact_results:
                if res.status != status:
                    continue
                fact = by_id.get(res.fact_id)
                if fact is None:
                    continue
                if required_only and not fact.required:
                    continue
                cleaned = _strip_repo_locations(fact.text, repo_names=repo_names)
                if cleaned:
                    return cleaned[:160]
    return None


def _grounded_followup(
    *,
    topic: str | None,
    mapped_area: AreaName | None,
    mapped_level: SkillLevel | None,
    default_followup: str,
) -> str:
    """Build a single-line follow-up targeting the unresolved technical point."""
    if not topic:
        return default_followup
    lowered = topic.lower()
    if lowered.startswith(("explain ", "describe ", "identify ", "reconcile ")):
        body = topic[0].lower() + topic[1:]
        return sanitize_single_line(f"Could you {body}?")
    if mapped_area == "design_reasoning" and (mapped_level is None or mapped_level >= 3):
        return sanitize_single_line(f"Could you explain the trade-offs or reasoning behind {topic}?")
    if mapped_area == "ownership":
        return sanitize_single_line(f"Could you walk through your implementation details for: {topic}?")
    if mapped_area == "job_fit":
        return sanitize_single_line(f"Could you explain how your project addresses: {topic}?")
    return sanitize_single_line(f"Could you clarify the technical details regarding: {topic}?")


def render_feedback(
    *,
    candidate_answer: str,
    fact_results: Sequence[FactResult],
    specificity: str,
    checklist_available: bool,
    evaluation_available: bool = True,
    contradiction_supported_by_repository: bool = False,
    deterministic_contradiction_detected: bool = False,
    expected_facts: Sequence[ExpectedFact] = (),
    mapped_area: AreaName | None = None,
    mapped_level: SkillLevel | None = None,
    repo_names: Sequence[str] = (),
) -> dict[str, object]:
    """Render concise feedback without using candidate or repository text as prose."""
    unresolved_topic = _unresolved_fact_topic(
        fact_results,
        expected_facts,
        repo_names=repo_names,
    )

    if not candidate_answer.strip():
        content = FeedbackContent(
            assessment="No answer was provided, so this turn does not demonstrate the requested knowledge.",
            follow_up="Could you explain the relevant implementation or reasoning in your own words?",
        )
    elif not evaluation_available:
        content = FeedbackContent(
            assessment="I could not assess this answer because the grading service did not return a usable result.",
            follow_up="Could you briefly restate the key implementation detail relevant to the question?",
        )
    elif not checklist_available:
        content = FeedbackContent(
            assessment="I could not assess this answer because the asked question has insufficient validated checklist evidence.",
            follow_up="Could you describe the relevant implementation and the reasoning behind it?",
        )
    elif contradiction_supported_by_repository or deterministic_contradiction_detected:
        content = FeedbackContent(
            assessment="One factual detail in the answer conflicts with validated repository evidence. The remaining technical content was assessed independently.",
            follow_up=_grounded_followup(
                topic=unresolved_topic,
                mapped_area=mapped_area,
                mapped_level=mapped_level,
                default_followup="Could you clarify how that detail relates to the implementation?",
            ),
        )
    elif fact_results and all(item.status == "covered" for item in fact_results):
        content = FeedbackContent(
            assessment="Your answer covered the requested technical points.",
            follow_up=None,
        )
    elif any(item.status == "partial" for item in fact_results):
        content = FeedbackContent(
            assessment="Your answer addressed part of the requested technical points; one or more details remain unclear.",
            follow_up=_grounded_followup(
                topic=unresolved_topic,
                mapped_area=mapped_area,
                mapped_level=mapped_level,
                default_followup="Could you add the missing implementation detail or explain the relevant trade-off?",
            ),
        )
    elif all(item.status == "absent" for item in fact_results) or specificity == "no_answer":
        content = FeedbackContent(
            assessment="The answer did not demonstrate the technical points this question was checking.",
            follow_up=_grounded_followup(
                topic=unresolved_topic,
                mapped_area=mapped_area,
                mapped_level=mapped_level,
                default_followup="Could you walk through the relevant implementation step by step?",
            ),
        )
    else:
        # Generic/vague specificity is not a fluency or length judgment.
        content = FeedbackContent(
            assessment="The answer did not establish enough of the requested technical details to assess them confidently.",
            follow_up=_grounded_followup(
                topic=unresolved_topic,
                mapped_area=mapped_area,
                mapped_level=mapped_level,
                default_followup="Could you explain one concrete implementation detail relevant to the question?",
            ),
        )

    return content.model_dump(mode="json")


__all__ = ["render_feedback"]
