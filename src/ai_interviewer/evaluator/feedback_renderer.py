"""Safe template renderer for the official ``record()`` Feedback contract."""

from __future__ import annotations

from collections.abc import Sequence

from ai_interviewer.models import FeedbackContent, FactResult


def render_feedback(
    *,
    candidate_answer: str,
    fact_results: Sequence[FactResult],
    specificity: str,
    checklist_available: bool,
    evaluation_available: bool = True,
    contradiction_supported_by_repository: bool = False,
) -> dict[str, object]:
    """Render concise feedback without using candidate or repository text as prose."""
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
    elif contradiction_supported_by_repository:
        content = FeedbackContent(
            assessment="One factual detail in the answer conflicts with validated repository evidence. The remaining technical content was assessed independently.",
            follow_up="Could you clarify how that detail relates to the implementation?",
        )
    elif fact_results and all(item.status == "covered" for item in fact_results):
        content = FeedbackContent(
            assessment="Your answer covered the requested technical points.",
            follow_up=None,
        )
    elif any(item.status == "partial" for item in fact_results):
        content = FeedbackContent(
            assessment="Your answer addressed part of the requested technical points; one or more details remain unclear.",
            follow_up="Could you add the missing implementation detail or explain the relevant trade-off?",
        )
    elif all(item.status == "absent" for item in fact_results) or specificity == "no_answer":
        content = FeedbackContent(
            assessment="The answer did not demonstrate the technical points this question was checking.",
            follow_up="Could you walk through the relevant implementation step by step?",
        )
    else:
        # Generic/vague specificity is not a fluency or length judgment.
        content = FeedbackContent(
            assessment="The answer did not establish enough of the requested technical details to assess them confidently.",
            follow_up="Could you explain one concrete implementation detail relevant to the question?",
        )

    return content.model_dump(mode="json")


__all__ = ["render_feedback"]
