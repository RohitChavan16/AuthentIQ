"""T-5.2: Deterministic template-driven Notes rendering from T-5.1 JudgmentSnapshot (D-012).

Consumes ``JudgmentSnapshot`` (and ``SnapshotNoteEntry``) without duplicating any
judgment logic, validates every cited anchor against ``ValidationContext``, and enforces
``starter-kit/harness/validate.py`` pairing rules:
- ``verified`` and ``contradicted`` items require >= 1 repository anchor (``code``/``commit``/
  ``build``) and, once any non-empty candidate answer has been recorded, >= 1 ``answer``
  anchor (preventing pair warnings without fabricating evidence).
- Unpaired or unresolved items are routed cleanly to ``unclear`` (where empty or single-side
  evidence is valid).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ai_interviewer.utils.wire_contracts import (
    map_anchor_to_external,
    validate_notes_payload,
)
from ai_interviewer.judgment.models import JudgmentSnapshot, SnapshotNoteEntry
from ai_interviewer.state_evidence.ledger import EvidenceLedger
from ai_interviewer.state_evidence.validators import ValidationContext, validate_anchor

NOTES_PRODUCER_ID = "T-5.2/notes_renderer"
_REPO_EVIDENCE_TYPES = frozenset({"code", "commit", "build"})


@dataclass(frozen=True)
class NotesRenderResult:
    """Validated Notes payload paired with rendering diagnostics."""

    notes: dict[str, Any]
    verified_count: int
    contradicted_count: int
    unclear_count: int
    demoted_unpaired_count: int


def _resolve_and_check_scoped_evidence(
    entry: SnapshotNoteEntry,
    *,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    repo_by_project: dict[str, str | None],
    has_answered_turn: bool,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Resolve evidence enforcing same-project repo match & co-bound repo+answer pairing."""
    constrain_repo = entry.project_id is not None and entry.project_id in repo_by_project
    expected_repo = repo_by_project.get(entry.project_id) if constrain_repo and entry.project_id else None

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    has_scoped_pair = False
    has_matching_repo = False

    for ev_id in sorted(set(entry.evidence_ids)):
        item = ledger.get(ev_id)
        if item is None:
            continue
        item_repo_matched = False
        item_answer_matched = False
        for anchor in item.anchors:
            if validation_context is not None:
                vr = validate_anchor(anchor, validation_context, in_brief=False)
                if not vr.valid:
                    continue
            ext = map_anchor_to_external(anchor)
            ev_type = ext.get("type")
            if ev_type in _REPO_EVIDENCE_TYPES:
                if constrain_repo and (expected_repo is None or ext.get("repo") != expected_repo):
                    # Cross-project or unmatched-project repo evidence cannot pair for this entry.
                    continue
                item_repo_matched = True
                has_matching_repo = True
            elif ev_type == "answer":
                item_answer_matched = True

            key = json.dumps(ext, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                out.append(ext)

        if item_repo_matched and (not has_answered_turn or item_answer_matched):
            has_scoped_pair = True

    return out, has_scoped_pair, has_matching_repo


def _clean_text(text: str) -> str:
    cleaned = " ".join(text.split())
    return cleaned if cleaned else "Note recorded."


def render_notes(
    *,
    snapshot: JudgmentSnapshot,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    has_answered_turn: bool,
) -> NotesRenderResult:
    """Render deterministic ``Notes`` strictly conforming to ``notes.schema.json``."""
    verified: list[dict[str, Any]] = []
    contradicted: list[dict[str, Any]] = []
    unclear: list[dict[str, Any]] = []
    seen_entries: set[tuple[str, str]] = set()
    demoted_unpaired = 0
    repo_by_project: dict[str, str | None] = {
        ctx.project_id: ctx.repo_name for ctx in snapshot.project_contexts
    }

    def _append_unique(
        bucket: str,
        target_list: list[dict[str, Any]],
        text: str,
        evidence: list[dict[str, Any]],
    ) -> None:
        norm_text = _clean_text(text)
        key = (bucket, norm_text)
        if key in seen_entries:
            return
        seen_entries.add(key)
        target_list.append({"text": norm_text, "evidence": evidence})

    entries: list[SnapshotNoteEntry] = list(snapshot.note_entries)
    if not entries:
        for txt in snapshot.verified_entries:
            entries.append(
                SnapshotNoteEntry(
                    bucket="verified",
                    text=txt,
                    dimension="claim_verification",
                    project_id=None,
                    evidence_ids=[],
                )
            )
        for txt in snapshot.unclear_entries:
            entries.append(
                SnapshotNoteEntry(
                    bucket="unclear",
                    text=txt,
                    dimension="attribution_confidence",
                    project_id=None,
                    evidence_ids=[],
                )
            )

    for entry in entries:
        ext_evs, is_scoped_pair, has_matching_repo = _resolve_and_check_scoped_evidence(
            entry,
            ledger=ledger,
            validation_context=validation_context,
            repo_by_project=repo_by_project,
            has_answered_turn=has_answered_turn,
        )
        if entry.bucket == "contradicted":
            # D6 gate stays inactive in Stage 1–2; even if ever supplied, pair-check first.
            if is_scoped_pair:
                _append_unique("contradicted", contradicted, entry.text, ext_evs)
            else:
                demoted_unpaired += 1
                _append_unique(
                    "unclear",
                    unclear,
                    f"{_clean_text(entry.text)} (unconfirmed; lacks paired repository/conversation evidence)",
                    ext_evs,
                )
        elif entry.bucket == "verified":
            if is_scoped_pair:
                _append_unique("verified", verified, entry.text, ext_evs)
            else:
                demoted_unpaired += 1
                suffix = (
                    " (awaiting paired conversation corroboration)"
                    if has_answered_turn and has_matching_repo
                    else " (awaiting scoped repository/conversation pairing)"
                )
                _append_unique("unclear", unclear, f"{_clean_text(entry.text)}{suffix}", ext_evs)
        else:
            _append_unique("unclear", unclear, entry.text, ext_evs)

    payload = validate_notes_payload(
        {
            "verified": verified,
            "contradicted": contradicted,
            "unclear": unclear,
        }
    )
    return NotesRenderResult(
        notes=payload,
        verified_count=len(payload["verified"]),
        contradicted_count=len(payload["contradicted"]),
        unclear_count=len(payload["unclear"]),
        demoted_unpaired_count=demoted_unpaired,
    )


__all__ = [
    "NOTES_PRODUCER_ID",
    "NotesRenderResult",
    "render_notes",
]
