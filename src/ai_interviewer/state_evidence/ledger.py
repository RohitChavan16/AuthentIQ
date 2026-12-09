"""Append-only validated evidence ledger (D-004)."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator

from ai_interviewer.models import AreaName, EvidenceItem
from ai_interviewer.state_evidence.validators import (
    ValidationContext,
    validate_evidence_item,
)


class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always emits to the current ``sys.stderr``."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, _value: object) -> None:
        return


def _get_ledger_logger() -> logging.Logger:
    logger = logging.getLogger("ai_interviewer.state_evidence.ledger")
    if not any(isinstance(h, _DynamicStderrHandler) for h in logger.handlers):
        handler = _DynamicStderrHandler()
        handler.setFormatter(
            logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


class EvidenceLedger:
    """Append-only store of anchor-verified ``EvidenceItem`` records.

    Invalid, unresolvable, or duplicate-ID items are dropped with a diagnostic
    logged to ``stderr`` and never raise or alter previously accepted items.
    """

    def __init__(self) -> None:
        self._items: list[EvidenceItem] = []
        self._by_id: dict[str, EvidenceItem] = {}
        self._logger = _get_ledger_logger()

    def append(
        self,
        item: EvidenceItem,
        context: ValidationContext,
        *,
        in_brief: bool = False,
    ) -> bool:
        """Validate *item* against *context* and append it if valid.

        Returns ``True`` when accepted into the ledger, ``False`` when dropped.
        Never mutates existing ledger entries or raises on validation failure.
        """
        try:
            if not isinstance(item, EvidenceItem):
                self._logger.warning(
                    "Dropped invalid evidence payload of type %s",
                    type(item).__name__,
                )
                return False

            if item.evidence_id in self._by_id:
                self._logger.warning(
                    "Dropped duplicate evidence_id=%r", item.evidence_id
                )
                return False

            result = validate_evidence_item(item, context, in_brief=in_brief)
            if not result.valid:
                self._logger.warning(
                    "Dropped unresolvable evidence_id=%r: %s",
                    item.evidence_id,
                    result.reason,
                )
                return False

            stored = item.model_copy(deep=True)
            self._items.append(stored)
            self._by_id[stored.evidence_id] = stored
            return True
        except Exception as exc:  # noqa: BLE001 - fail closed; never raise or partially insert
            self._logger.error(
                "Dropped evidence due to unexpected validation error: %s", exc
            )
            return False

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[EvidenceItem]:
        for item in self._items:
            yield item.model_copy(deep=True)

    def items(self) -> tuple[EvidenceItem, ...]:
        """Return defensive copies of all accepted items in insertion order."""
        return tuple(item.model_copy(deep=True) for item in self._items)

    def get(self, evidence_id: str) -> EvidenceItem | None:
        """Return a defensive copy of the accepted item with *evidence_id*, or None."""
        found = self._by_id.get(evidence_id)
        return found.model_copy(deep=True) if found is not None else None

    def by_area(self, area: AreaName) -> tuple[EvidenceItem, ...]:
        """Return defensive copies of accepted items for *area* in insertion order."""
        return tuple(
            item.model_copy(deep=True) for item in self._items if item.area == area
        )

    def by_target(self, kind: str, target_id: str) -> tuple[EvidenceItem, ...]:
        """Return defensive copies of accepted items matching ``(kind, target_id)``."""
        target = (kind, target_id)
        return tuple(
            item.model_copy(deep=True) for item in self._items if item.target == target
        )


__all__ = ["EvidenceLedger"]
