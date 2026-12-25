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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ai_interviewer.utils.wire_contracts import (
    map_anchor_to_external,
    validate_notes_payload,
)
from ai_interviewer.judgment.models import (
    EvidenceClaimLink,
    JudgmentSnapshot,
    SnapshotNoteEntry,
)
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


def _link_compatible_with_note_entry(
    link: EvidenceClaimLink,
    entry: SnapshotNoteEntry,
    *,
    allowed_evidence_ids: set[str],
) -> bool:
    if not link.structural_valid or link.evidence_id is None:
        return False
    if link.evidence_id not in allowed_evidence_ids:
        return False
    if link.semantic_relevance == "unrelated" or link.semantic_relation == "unrelated":
        return False
    if link.contradiction_status == "unresolved_conflict":
        return False
    if entry.project_id is not None and link.project_id != entry.project_id:
        return False
    if entry.contribution_scope is not None and link.contribution_scope != entry.contribution_scope:
        return False
    if entry.dimension in (
        "contribution_process",
        "attribution_confidence",
        "project_understanding",
        "design_reasoning",
        "job_fit",
    ):
        if link.dimension != entry.dimension:
            return False
    return True


def _resolve_and_check_scoped_evidence(
    entry: SnapshotNoteEntry,
    *,
    ledger: EvidenceLedger,
    validation_context: ValidationContext | None,
    repo_by_project: dict[str, str | None],
    has_answered_turn: bool,
    links_by_id: dict[str, EvidenceClaimLink] | None = None,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Resolve evidence enforcing same-project repo match & co-bound repo+answer pairing."""
    constrain_repo = entry.project_id is not None and entry.project_id in repo_by_project
    expected_repo = repo_by_project.get(entry.project_id) if constrain_repo and entry.project_id else None

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    has_scoped_pair = False
    has_matching_repo = False
    item_flags: dict[str, tuple[bool, bool]] = {}

    entry_ev_ids = sorted(set(entry.evidence_ids))
    entry_ev_set = set(entry_ev_ids)

    for ev_id in entry_ev_ids:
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

        item_flags[ev_id] = (item_repo_matched, item_answer_matched)
        if item_repo_matched and (not has_answered_turn or item_answer_matched):
            has_scoped_pair = True

    # Cross-item pairing: allowed ONLY via explicit EvidenceClaimLinks on entry.link_ids
    # sharing compatible project identity and contribution/claim scope.
    if not has_scoped_pair and has_answered_turn and entry.link_ids and links_by_id:
        scope_flags: dict[tuple[str, str, str, str, str], tuple[bool, bool]] = {}
        for lid in sorted(set(entry.link_ids)):
            link = links_by_id.get(lid)
            if link is None or not _link_compatible_with_note_entry(
                link, entry, allowed_evidence_ids=entry_ev_set
            ):
                continue
            assert link.evidence_id is not None
            ev_repo, ev_ans = item_flags.get(link.evidence_id, (False, False))
            if not ev_repo and not ev_ans:
                continue
            s_key = (
                link.project_id or "",
                link.contribution_scope or "",
                link.claim_id or "",
                link.proposition_id or "",
                link.req_id or "",
            )
            prev_repo, prev_ans = scope_flags.get(s_key, (False, False))
            new_repo = prev_repo or ev_repo
            new_ans = prev_ans or ev_ans
            scope_flags[s_key] = (new_repo, new_ans)
            if new_repo and new_ans:
                has_scoped_pair = True
                break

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
    links_by_id: dict[str, EvidenceClaimLink] = {
        link.link_id: link for link in snapshot.evidence_links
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
            links_by_id=links_by_id,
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
