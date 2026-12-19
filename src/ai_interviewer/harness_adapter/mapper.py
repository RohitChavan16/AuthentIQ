"""External starter-kit schema mapping and strict outgoing validation (D-003).

External starter-kit wire shapes live strictly in ``harness_adapter`` and are
validated against the exact constraints of ``starter-kit/schemas/*.json`` and
``starter-kit/docs/REPORT_FORMAT.md`` before leaving the adapter boundary.
"""

from __future__ import annotations

from ai_interviewer.utils.wire_contracts import (
    MAX_JSON_NESTING,
    ExternalBrief,
    ExternalFeedback,
    ExternalNotes,
    ExternalRanking,
    ExternalReport,
    ExternalSuggestion,
    ensure_json_safe,
    map_anchor_to_external,
    map_area_assessment_to_external,
    map_claim_state,
    map_evidence_items_to_external,
    map_heuristic_record_to_external,
    map_internal_level,
    map_job_fit_to_external,
    map_ranking_entry_to_external,
    parse_rank_params,
    parse_start_input,
    read_text_utf8_replace,
    sanitize_single_line,
    validate_brief_payload,
    validate_feedback_payload,
    validate_notes_payload,
    validate_ranking_payload,
    validate_report_payload,
    validate_suggestion_payload,
)

__all__ = [
    "MAX_JSON_NESTING",
    "ExternalBrief",
    "ExternalFeedback",
    "ExternalNotes",
    "ExternalRanking",
    "ExternalReport",
    "ExternalSuggestion",
    "ensure_json_safe",
    "map_anchor_to_external",
    "map_area_assessment_to_external",
    "map_claim_state",
    "map_evidence_items_to_external",
    "map_heuristic_record_to_external",
    "map_internal_level",
    "map_job_fit_to_external",
    "map_ranking_entry_to_external",
    "parse_rank_params",
    "parse_start_input",
    "read_text_utf8_replace",
    "sanitize_single_line",
    "validate_brief_payload",
    "validate_feedback_payload",
    "validate_notes_payload",
    "validate_ranking_payload",
    "validate_report_payload",
    "validate_suggestion_payload",
]
