"""Centralized heuristics registry (D-015) and ``report.heuristics[]`` exporter.

All heuristic definitions and thresholds are stored here as the single source of
truth derived from ``docs/08_TRUST_FAIRNESS_AND_EVIDENCE_POLICY.md`` §5.
Per approved decision ``D-019`` (and ``D-014``), ``H-10`` (retired tier weights)
is excluded from the active registry.

All active thresholds remain provisional (``calibrated=False``, ``"TBD..."``)
until calibrated in ``T-6.4`` on the synthetic development set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import ConfigDict, model_validator

from ai_interviewer.models import (
    FiniteScalar,
    HeuristicRecord,
    NonEmptyText,
    _StrictModel,
)

_FORBIDDEN_VERDICT_LABELS = frozenset({"Author", "Not Author", "Inconclusive"})

# Explicitly retired per D-014 / D-019 (no invented requirement tier weights).
RETIRED_HEURISTIC_IDS: frozenset[str] = frozenset({"H-10"})

# Explicit sentinel values used only when exporting unmeasured registry placeholders.
UNMEASURED_RAW_VALUE = "unmeasured"
UNMEASURED_VERDICT_PREFIX = "not evaluated ("


def is_measured_record(record: HeuristicRecord | Mapping[str, object]) -> bool:
    """Return True if *record* holds a measured signal rather than an unmeasured placeholder."""
    if isinstance(record, HeuristicRecord):
        raw_value: object = record.raw_value
        verdict: object = record.verdict_text
    else:
        raw_value = record.get("raw_value")
        verdict = record.get("verdict")
    if raw_value == UNMEASURED_RAW_VALUE:
        return False
    if isinstance(verdict, str) and verdict.startswith(UNMEASURED_VERDICT_PREFIX):
        return False
    return True


class HeuristicDefinition(_StrictModel):
    """Typed central definition for one active registered heuristic."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
        frozen=True,
    )

    heuristic_id: NonEmptyText
    name: NonEmptyText
    raw_signal: NonEmptyText
    threshold: FiniteScalar
    verdict_effect: NonEmptyText
    source: NonEmptyText
    calibrated: bool = False
    optional: bool = False

    @model_validator(mode="after")
    def _validate_descriptive_verdict(self) -> HeuristicDefinition:
        if self.verdict_effect in _FORBIDDEN_VERDICT_LABELS:
            raise ValueError(
                "Heuristic verdict_effect must be free text, never an authorship "
                f"verdict label ({self.verdict_effect!r})"
            )
        return self


_ACTIVE_HEURISTICS: tuple[HeuristicDefinition, ...] = (
    HeuristicDefinition(
        heuristic_id="H-01",
        name="Repository match score",
        raw_signal="Name + URL + tech + README overlap",
        threshold="TBD",
        verdict_effect="Below: unmatched (repo: null); tie: ambiguous",
        source="Provisional — calibrate on synthetic/sample pairs",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-02",
        name="Asked-vs-suggested similarity",
        raw_signal="Normalised token-set similarity",
        threshold="TBD",
        verdict_effect="Exact -> verbatim; >= theta -> modified; < theta -> own",
        source="Provisional — calibrate on paraphrase pairs",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-03",
        name="Bulk commit file share",
        raw_signal="Largest commit file share on main",
        threshold="TBD",
        verdict_effect='Above: "bulk-commit anomaly" (moderate signal only)',
        source="Provisional — check against genuine repos",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-04",
        name="Evidence strength weights",
        raw_signal="Rule-assigned {strong, moderate, weak}",
        threshold="TBD (w_s > w_m > w_w)",
        verdict_effect="Feeds level & verdict sums",
        source="Provisional",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-05",
        name="THETA_LEVEL",
        raw_signal="Summed support weight at level L",
        threshold="TBD",
        verdict_effect=">= THETA_LEVEL -> level L demonstrated",
        source="Provisional — calibrate via simulation",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-06",
        name="THETA_A, THETA_NA",
        raw_signal="Ownership support & contradiction sums",
        threshold="TBD (THETA_NA > THETA_A)",
        verdict_effect="Gates Author / Not Author (D-005)",
        source="Provisional — constrained by 0 false accusations",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-07",
        name="Q_OWN_MIN",
        raw_signal="Count of ownership-targeted turns",
        threshold="TBD",
        verdict_effect="Below: blocks Not Author",
        source="Provisional",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-08",
        name="MIN_Q",
        raw_signal="Turns before ai_only early stop allowed",
        threshold="TBD (<= 10)",
        verdict_effect="Blocks premature question: null",
        source="Provisional",
        calibrated=False,
        optional=False,
    ),
    HeuristicDefinition(
        heuristic_id="H-09",
        name="Label log-prob margin",
        raw_signal="Top-2 label log-prob gap",
        threshold="TBD",
        verdict_effect='Below: falls back to "unclear"',
        source="Provisional — keep only if E-03/E-05 prove value",
        calibrated=False,
        optional=True,
    ),
    HeuristicDefinition(
        heuristic_id="H-11",
        name="Resource caps",
        raw_signal="Max files, bytes, parse seconds",
        threshold="TBD (E-11/E-12)",
        verdict_effect="Truncation with caveat",
        source="Engineering resource cap",
        calibrated=False,
        optional=False,
    ),
)


class HeuristicRegistry:
    """Immutable deterministic registry of active AuthentIQ heuristics."""

    def __init__(
        self,
        definitions: Sequence[HeuristicDefinition] = _ACTIVE_HEURISTICS,
    ) -> None:
        ordered_entries: list[HeuristicDefinition] = []
        by_id: dict[str, HeuristicDefinition] = {}
        for item in sorted(definitions, key=lambda d: d.heuristic_id):
            if item.heuristic_id in RETIRED_HEURISTIC_IDS:
                raise ValueError(
                    f"Heuristic {item.heuristic_id!r} is retired per D-019 and "
                    "cannot be registered"
                )
            if item.heuristic_id in by_id:
                raise ValueError(f"Duplicate heuristic ID: {item.heuristic_id!r}")
            by_id[item.heuristic_id] = item
            ordered_entries.append(item)

        self._entries: tuple[HeuristicDefinition, ...] = tuple(ordered_entries)
        self._by_id: dict[str, HeuristicDefinition] = by_id

    def ids(self) -> tuple[str, ...]:
        """Return registered active heuristic IDs in sorted deterministic order."""
        return tuple(item.heuristic_id for item in self._entries)

    def all(self) -> tuple[HeuristicDefinition, ...]:
        """Return all active heuristic definitions in sorted deterministic order."""
        return self._entries

    def get(self, heuristic_id: str) -> HeuristicDefinition:
        """Retrieve an active heuristic definition by ID.

        Raises ``KeyError`` for unknown or retired (e.g. ``H-10``) IDs so
        missing/retired heuristic references fail explicitly.
        """
        if heuristic_id in RETIRED_HEURISTIC_IDS:
            raise KeyError(
                f"Heuristic {heuristic_id!r} is retired per D-019 and excluded "
                "from the active registry"
            )
        if heuristic_id not in self._by_id:
            raise KeyError(f"Unknown heuristic ID: {heuristic_id!r}")
        return self._by_id[heuristic_id]

    def _placeholder_record(self, entry: HeuristicDefinition) -> HeuristicRecord:
        """Build an explicit unmeasured placeholder record for schema export."""
        return HeuristicRecord(
            heuristic_id=entry.heuristic_id,
            name=entry.name,
            raw_value=UNMEASURED_RAW_VALUE,
            threshold=entry.threshold,
            verdict_text=f"{UNMEASURED_VERDICT_PREFIX}{entry.verdict_effect})",
            source=entry.source,
        )

    def build_record(
        self,
        heuristic_id: str,
        raw_value: int | float | str,
        verdict_text: str,
    ) -> HeuristicRecord:
        """Build a validated measured ``HeuristicRecord`` using centralized metadata."""
        if raw_value == UNMEASURED_RAW_VALUE:
            raise ValueError(
                f"{UNMEASURED_RAW_VALUE!r} is reserved for unmeasured registry "
                "placeholders and cannot be used as a measured raw_value"
            )
        if isinstance(verdict_text, str) and verdict_text.startswith(UNMEASURED_VERDICT_PREFIX):
            raise ValueError(
                f"Verdict prefix {UNMEASURED_VERDICT_PREFIX!r} is reserved for "
                "unmeasured registry placeholders"
            )
        definition = self.get(heuristic_id)
        return HeuristicRecord(
            heuristic_id=definition.heuristic_id,
            name=definition.name,
            raw_value=raw_value,
            threshold=definition.threshold,
            verdict_text=verdict_text,
            source=definition.source,
        )

    def export_for_report(
        self,
        records: Sequence[HeuristicRecord] | None = None,
    ) -> list[dict[str, int | float | str]]:
        """Map registry definitions or measured records to ``report.heuristics[]``.

        When ``records`` is ``None``, exports all active registered heuristics
        with ``raw_value="unmeasured"`` and descriptive provisional verdict text
        in sorted ``heuristic_id`` order.
        When ``records`` is supplied, validates every record ID against the
        active registry, rejects duplicate ``heuristic_id`` values, sorts
        deterministically by ``heuristic_id``, and maps fields to the exact
        ``report.schema.json`` shape.
        """
        source_records: list[HeuristicRecord]
        if records is None:
            source_records = [
                self._placeholder_record(entry) for entry in self._entries
            ]
        else:
            seen_ids: set[str] = set()
            source_records = []
            for record in records:
                # Enforce active registry membership (blocks unknown / retired H-10).
                self.get(record.heuristic_id)
                if record.heuristic_id in seen_ids:
                    raise ValueError(
                        f"Duplicate heuristic ID in export records: {record.heuristic_id!r}"
                    )
                seen_ids.add(record.heuristic_id)
                source_records.append(record)
            source_records.sort(key=lambda item: item.heuristic_id)

        return [
            {
                "name": record.name,
                "raw_value": record.raw_value,
                "threshold": record.threshold,
                "verdict": record.verdict_text,
                "source": record.source,
            }
            for record in source_records
        ]


REGISTRY = HeuristicRegistry()


def get(heuristic_id: str) -> HeuristicDefinition:
    """Retrieve an active heuristic definition from the central ``REGISTRY``."""
    return REGISTRY.get(heuristic_id)


def export_for_report(
    records: Sequence[HeuristicRecord] | None = None,
) -> list[dict[str, int | float | str]]:
    """Export active heuristics or measured records for ``report.heuristics[]``."""
    return REGISTRY.export_for_report(records=records)


__all__ = [
    "REGISTRY",
    "RETIRED_HEURISTIC_IDS",
    "UNMEASURED_RAW_VALUE",
    "UNMEASURED_VERDICT_PREFIX",
    "HeuristicDefinition",
    "HeuristicRegistry",
    "export_for_report",
    "get",
    "is_measured_record",
]
