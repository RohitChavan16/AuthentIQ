"""Conservative [OPEN] verdict & aggregation boundaries (Stage 2).

All candidate-level aggregation (B-05 / D5), external ``skills.ownership.level``
derivation (B-01 / B-12), ``Author`` promotion criteria (UQ-5 / D-005), ``Not Author``
emission (D6 / B-15), and D-005 heuristic thresholds (H-04..H-07) remain strictly
isolated and inactive.
"""

from __future__ import annotations

from collections.abc import Sequence

from ai_interviewer.models import HeuristicRecord, Verdict
from ai_interviewer.registry import REGISTRY, HeuristicRegistry

from ai_interviewer.judgment.models import (
    AttributionConfidenceAssessment,
    ContradictionValidationRecord,
    ContributionProcessAssessment,
    JobFitRequirementAssessment,
    OwnershipAggregationResult,
    ProjectAssessmentContext,
)


class UnresolvedOwnershipAggregator:
    """Explicitly unresolved D5/B-01 boundary keeping candidate aggregation inactive."""

    def aggregate(
        self,
        *,
        contexts: Sequence[ProjectAssessmentContext],
        contribution_assessments: Sequence[ContributionProcessAssessment],
        attribution_assessments: Sequence[AttributionConfidenceAssessment],
        job_fit_assessments: Sequence[JobFitRequirementAssessment],
    ) -> OwnershipAggregationResult:
        """Preserve per-project & per-scope assessments without deriving a candidate level."""
        _ = (contexts, attribution_assessments, job_fit_assessments)
        return OwnershipAggregationResult(
            aggregation_status="unresolved_open_policy",
            external_ownership_level=None,
            per_project_scope_count=len(contribution_assessments),
            rationale=(
                "Candidate-level D5 project/scope aggregation and external skills.ownership.level "
                "derivation (B-01/B-12/UQ-9/UQ-11) remain [OPEN]; no max/average/weakest/primary "
                "formula is applied."
            ),
        )


class NotAuthorVerdictGate:
    """Hard gate keeping external ``Not Author`` disabled while D6/UQ-2/UQ-5 remain [OPEN]."""

    def __init__(self, *, allow_not_author: bool = False) -> None:
        if allow_not_author:
            raise ValueError(
                "NotAuthorVerdictGate cannot be enabled while D6 operational validation, "
                "UQ-2, and UQ-5 remain [OPEN]."
            )
        self.allow_not_author: bool = False

    def evaluate(
        self,
        contradiction_records: Sequence[ContradictionValidationRecord],
    ) -> tuple[bool, str]:
        """Never authorize ``Not Author`` in Stage 2 even if candidate records exist."""
        _ = contradiction_records
        return (
            False,
            "Not Author remains disabled (allow_not_author=False pending D6 policy closure).",
        )


class CandidateVerdictEvaluator:
    """Conservative verdict evaluator defaulting strictly to ``Inconclusive``."""

    def evaluate(
        self,
        *,
        contexts: Sequence[ProjectAssessmentContext],
        contribution_assessments: Sequence[ContributionProcessAssessment],
        attribution_assessments: Sequence[AttributionConfidenceAssessment],
        contradiction_records: Sequence[ContradictionValidationRecord],
        not_author_gate: NotAuthorVerdictGate | None = None,
    ) -> tuple[Verdict, list[Verdict]]:
        """Return conservative ``Inconclusive`` overall and per-project verdicts."""
        gate = not_author_gate or NotAuthorVerdictGate(allow_not_author=False)
        can_not_author, gate_reason = gate.evaluate(contradiction_records)
        assert can_not_author is False

        _ = (contribution_assessments, attribution_assessments)
        overall = Verdict(
            verdict="Inconclusive",
            project_id=None,
            evidence_ids=[],
            reason=(
                "Candidate verdict defaults to Inconclusive: Author promotion (UQ-5/D5/D-005) "
                f"and Not Author ({gate_reason}) remain [OPEN]/disabled."
            ),
        )
        per_project = [
            Verdict(
                verdict="Inconclusive",
                project_id=ctx.project_id,
                evidence_ids=[],
                reason=(
                    f"Project {ctx.project_id} ({ctx.relevance_state}) remains Inconclusive while "
                    "attribution sufficiency and D6 contradiction rules remain [OPEN]."
                ),
            )
            for ctx in sorted(contexts, key=lambda item: item.project_id)
        ]
        return overall, per_project


def export_judgment_heuristics(
    registry: HeuristicRegistry | None = None,
) -> list[HeuristicRecord]:
    """Export registered heuristics strictly as ``unmeasured`` placeholders (no D-005 scores)."""
    active = REGISTRY if registry is None else registry
    records: list[HeuristicRecord] = []
    for entry in active.all():
        records.append(
            HeuristicRecord(
                heuristic_id=entry.heuristic_id,
                name=entry.name,
                raw_value="unmeasured",
                threshold=entry.threshold,
                verdict_text=f"not evaluated ({entry.verdict_effect})",
                source=entry.source,
            )
        )
    return records


__all__ = [
    "CandidateVerdictEvaluator",
    "NotAuthorVerdictGate",
    "UnresolvedOwnershipAggregator",
    "export_judgment_heuristics",
]
