"""T-5.3: Standalone model-free deterministic candidate ranking engine (D-013, D-014, D-019).

Implements the approved ``RNK-P1`` through ``RNK-P4`` ranking policy specification:
- ``RNK-P1``: Strict Pareto comparison over identical non-empty verified ``job_fit`` sets.
- ``RNK-P2``: Pairwise dominance cascade (``Not Author`` isolation, strict Pareto ``R-3``,
  joint primary ``Author`` vs. ``Author`` over ``ownership`` + ``job_fit``) condensed via
  Tarjan SCCs and deterministic Kahn topological sort keyed by ``(canonical_digest, id)``.
- ``RNK-P3``: Complete-vector Pareto comparison of demonstrated understanding and
  design-reasoning levels; missing levels do not establish a preference.
- ``RNK-P4``: Normalized ranking-relevant SHA-256 projection (``rnk_p4_v2``) excluding
  prose ``summary``, raw quotes/counts, ``projects[]``, all ``heuristics[]``, and extra keys.

This module consumes finalized reports read-only without LLMs, candidate code execution,
network calls, session state, numeric weights, bands, thresholds, or ``cmp_to_key``.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ai_interviewer.utils.wire_contracts import (
    ensure_json_safe,
    parse_rank_params,
    read_text_utf8_replace,
    sanitize_single_line,
    validate_ranking_payload,
)
from ai_interviewer.job.extractor import extract_jd_requirements
from ai_interviewer.state_evidence.validators import normalize

RANKER_PRODUCER_ID = "T-5.3/ranker"
PROJECTION_VERSION = "rnk_p4_v2"

_VALID_VERDICTS = frozenset({"Author", "Not Author", "Inconclusive"})
_VALID_EVIDENCE_TYPES = frozenset({"code", "commit", "build", "answer", "resume", "job_description"})
_SKILL_AREAS = ("ownership", "understanding", "design_reasoning")
_COMMIT_HASH_RE = re.compile(r"\A[0-9a-f]{7,40}\Z")

VerdictState = Literal["Author", "Not Author", "Inconclusive"]
JobFitCompareResult = Literal[
    "a_dominates",
    "b_dominates",
    "tied",
    "incomparable_coverage",
    "incomparable_mixed",
]
SkillCompareResult = Literal["a", "b", "tied", "incomparable"]


@dataclass(frozen=True)
class CandidateProjection:
    """Normalized, verified ranking profile extracted read-only from one report."""

    candidate_id: str
    raw_verdict: VerdictState
    verdict: VerdictState
    verdict_evidence_valid: bool
    ownership_level: int | None
    ownership_evidence_valid: bool
    understanding_level: int | None
    understanding_evidence_valid: bool
    design_reasoning_level: int | None
    design_reasoning_evidence_valid: bool
    job_fit_map: dict[str, int | None]
    job_fit_projection: tuple[dict[str, Any], ...]
    canonical_digest: str
    unbacked_flags: tuple[str, ...]


@dataclass(frozen=True)
class RankedCandidateRecord:
    """Single ordered candidate output alongside exact comparison/SCC diagnostics."""

    position: int
    candidate_id: str
    reason: str
    canonical_digest: str
    scc_id: int
    scc_size: int
    in_cycle: bool
    tie_broken: bool
    projection: CandidateProjection


@dataclass(frozen=True)
class RankResult:
    """Validated ``ranking.json`` payload paired with deterministic graph diagnostics."""

    ranking_payload: dict[str, Any]
    entries: tuple[RankedCandidateRecord, ...]
    edge_count: int
    edges: tuple[tuple[str, str, str], ...]
    scc_count: int
    cyclic_scc_count: int
    jd_requirement_count: int


def _validate_strict_level(value: Any, *, field_path: str) -> int | None:
    """Validate skill/job-fit level as ``None`` or strict int in ``1..4``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field_path} must be an integer 1..4 or null, got {type(value).__name__} ({value!r})"
        )
    if value < 1 or value > 4:
        raise ValueError(f"{field_path} out of valid range 1..4: {value!r}")
    return value


def _require_non_empty_text(value: Any, *, field_path: str) -> str:
    """Validate required text matching ``report.schema.json`` ``$defs/text`` (``\\S``)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_path} must be non-whitespace text")
    return value


def _require_positive_int(value: Any, *, field_path: str) -> int:
    """Validate required integer ``>= 1``, rejecting booleans, floats, and ``None``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"{field_path} must be integer >= 1, got {type(value).__name__} ({value!r})"
        )
    return value


def _validate_evidence_array(raw: Any, *, field_path: str) -> list[dict[str, Any]]:
    """Validate structural evidence array against ``report.schema.json`` while allowing extras."""
    if raw is None:
        raise ValueError(f"{field_path} must be a list of evidence objects, not null")
    if not isinstance(raw, list):
        raise TypeError(f"{field_path} must be a list, got {type(raw).__name__}")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise TypeError(f"{field_path}[{idx}] must be an object/mapping")
        ev_type = item.get("type")
        if not isinstance(ev_type, str) or ev_type not in _VALID_EVIDENCE_TYPES:
            raise ValueError(
                f"{field_path}[{idx}].type must be one of {sorted(_VALID_EVIDENCE_TYPES)}, got {ev_type!r}"
            )

        item_path = f"{field_path}[{idx}]"
        if ev_type == "code":
            _require_non_empty_text(item.get("repo"), field_path=f"{item_path}.repo")
            _require_non_empty_text(item.get("path"), field_path=f"{item_path}.path")
            start_ln = _require_positive_int(
                item.get("start_line"), field_path=f"{item_path}.start_line"
            )
            end_ln = _require_positive_int(
                item.get("end_line"), field_path=f"{item_path}.end_line"
            )
            if end_ln < start_ln:
                raise ValueError(f"{item_path}.end_line must be >= start_line")
        elif ev_type == "commit":
            _require_non_empty_text(item.get("repo"), field_path=f"{item_path}.repo")
            commit_id = item.get("commit")
            if not isinstance(commit_id, str) or _COMMIT_HASH_RE.fullmatch(commit_id) is None:
                raise ValueError(
                    f"{item_path}.commit must be 7-40 lowercase hexadecimal characters, got {commit_id!r}"
                )
        elif ev_type == "build":
            _require_non_empty_text(item.get("repo"), field_path=f"{item_path}.repo")
            if "quote" in item:
                _require_non_empty_text(item["quote"], field_path=f"{item_path}.quote")
        elif ev_type == "answer":
            _require_positive_int(item.get("turn"), field_path=f"{item_path}.turn")
            _require_non_empty_text(item.get("quote"), field_path=f"{item_path}.quote")
        elif ev_type in ("resume", "job_description"):
            _require_non_empty_text(item.get("quote"), field_path=f"{item_path}.quote")

        out.append(dict(item))
    return out


def _extract_requirement_key(req_text: str, evidence_items: Sequence[Mapping[str, Any]]) -> str:
    """Derive exact normalized key per RNK-P1 (unique ``job_description`` quote or req text)."""
    jd_quotes: set[str] = set()
    for ev in evidence_items:
        if ev.get("type") == "job_description":
            raw_quote = ev.get("quote")
            if isinstance(raw_quote, str):
                norm_q = normalize(raw_quote)
                if norm_q:
                    jd_quotes.add(norm_q)
    if len(jd_quotes) == 1:
        return next(iter(jd_quotes))
    return normalize(req_text)


def _validate_report_job_description_quotes(
    candidate_id: str,
    report: Mapping[str, Any],
    job_description_text: str,
) -> None:
    """Reject job-fit evidence quotes absent from the supplied JD.

    Reports have no JD path or digest. Exact JD quotations are the only
    available report-level identity signal; reports without them cannot be
    checked here.
    """
    report_job_fit = report.get("job_fit")
    if not isinstance(report_job_fit, list):
        return
    normalized_jd = normalize(job_description_text)
    for item in report_job_fit:
        if not isinstance(item, Mapping):
            continue
        evidence = item.get("evidence")
        if not isinstance(evidence, list):
            continue
        for evidence_item in evidence:
            if not isinstance(evidence_item, Mapping):
                continue
            quote = evidence_item.get("quote")
            if evidence_item.get("type") != "job_description" or not isinstance(quote, str):
                continue
            normalized_quote = normalize(quote)
            if normalized_quote and normalized_quote not in normalized_jd:
                raise ValueError(
                    f"Candidate {candidate_id!r} report job_fit cites job-description "
                    "evidence absent from the supplied job_description.path"
                )


def ranking_projection(report: Mapping[str, Any], *, candidate_label: str = "report") -> dict[str, Any]:
    """Return the normalized ``RNK-P4`` canonical whitelist dictionary for *report*."""
    return extract_candidate_projection(candidate_label, report)._as_projection_dict()  # type: ignore[attr-defined]


def _projection_dict_from_parts(
    *,
    verdict: VerdictState,
    verdict_evidence_valid: bool,
    ownership_level: int | None,
    ownership_evidence_valid: bool,
    understanding_level: int | None,
    understanding_evidence_valid: bool,
    design_reasoning_level: int | None,
    design_reasoning_evidence_valid: bool,
    job_fit_projection: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_projection_version": PROJECTION_VERSION,
        "verdict": verdict,
        "verdict_evidence_valid": verdict_evidence_valid,
        "skills": {
            "ownership": {
                "level": ownership_level,
                "evidence_valid": ownership_evidence_valid,
            },
            "understanding": {
                "level": understanding_level,
                "evidence_valid": understanding_evidence_valid,
            },
            "design_reasoning": {
                "level": design_reasoning_level,
                "evidence_valid": design_reasoning_evidence_valid,
            },
        },
        "job_fit": [dict(item) for item in job_fit_projection],
    }


def canonical_report_digest(report: Mapping[str, Any], *, candidate_label: str = "report") -> str:
    """Return full 64-char lowercase SHA-256 hex digest over ``RNK-P4`` projection."""
    proj = extract_candidate_projection(candidate_label, report)
    return proj.canonical_digest


def extract_candidate_projection(candidate_id: str, report: Mapping[str, Any]) -> CandidateProjection:
    """Validate *report* conservatively and project ranking-relevant fields (``RNK-P4``)."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must be non-whitespace text")
    if not isinstance(report, Mapping):
        raise TypeError(f"Report for {candidate_id!r} must be a mapping, got {type(report).__name__}")

    safe_report = ensure_json_safe(dict(report))
    prefix = f"report[{candidate_id}]"

    raw_verdict_obj = safe_report.get("verdict")
    if not isinstance(raw_verdict_obj, str) or raw_verdict_obj not in _VALID_VERDICTS:
        raise ValueError(
            f"{prefix}.verdict must be one of {sorted(_VALID_VERDICTS)}, got {raw_verdict_obj!r}"
        )
    raw_verdict: VerdictState = raw_verdict_obj  # type: ignore[assignment]

    if "summary" in safe_report:
        summary_val = safe_report["summary"]
        if not isinstance(summary_val, str) or not summary_val.strip():
            raise ValueError(f"{prefix}.summary must be non-whitespace text when present")

    raw_evidence = (
        _validate_evidence_array(safe_report["evidence"], field_path=f"{prefix}.evidence")
        if "evidence" in safe_report
        else []
    )

    if "projects" in safe_report:
        raw_projects = safe_report["projects"]
        if not isinstance(raw_projects, list):
            raise TypeError(f"{prefix}.projects must be a list, got {type(raw_projects).__name__}")
        for idx, proj_item in enumerate(raw_projects):
            if not isinstance(proj_item, Mapping):
                raise TypeError(f"{prefix}.projects[{idx}] must be an object/mapping")
            pname = proj_item.get("name")
            if not isinstance(pname, str) or not pname.strip():
                raise ValueError(f"{prefix}.projects[{idx}].name must be non-whitespace text")
            if "verdict" in proj_item:
                p_verdict = proj_item["verdict"]
                if not isinstance(p_verdict, str) or p_verdict not in _VALID_VERDICTS:
                    raise ValueError(
                        f"{prefix}.projects[{idx}].verdict invalid: {p_verdict!r}"
                    )
            if "evidence" in proj_item:
                _validate_evidence_array(
                    proj_item["evidence"], field_path=f"{prefix}.projects[{idx}].evidence"
                )

    if "heuristics" in safe_report:
        raw_heuristics = safe_report["heuristics"]
        if not isinstance(raw_heuristics, list):
            raise TypeError(
                f"{prefix}.heuristics must be a list, got {type(raw_heuristics).__name__}"
            )
        for idx, h_item in enumerate(raw_heuristics):
            if not isinstance(h_item, Mapping):
                raise TypeError(f"{prefix}.heuristics[{idx}] must be an object/mapping")

    unbacked_flags: list[str] = []
    if raw_verdict in ("Author", "Not Author") and not raw_evidence:
        effective_verdict: VerdictState = "Inconclusive"
        verdict_evidence_valid = False
        unbacked_flags.append(f"verdict:{raw_verdict}->Inconclusive")
    elif raw_verdict in ("Author", "Not Author"):
        effective_verdict = raw_verdict
        verdict_evidence_valid = True
    else:
        effective_verdict = "Inconclusive"
        verdict_evidence_valid = False

    # Skills (R-7: omitted skills dict or omitted area defaults conservatively to unassessed)
    raw_skills = safe_report.get("skills", {})
    if raw_skills is None or not isinstance(raw_skills, Mapping):
        raise ValueError(f"{prefix}.skills must be an object/mapping when present")

    skill_levels: dict[str, int | None] = {}
    skill_valid: dict[str, bool] = {}
    for area in _SKILL_AREAS:
        if area not in raw_skills:
            skill_levels[area] = None
            skill_valid[area] = False
            continue
        area_obj = raw_skills[area]
        if not isinstance(area_obj, Mapping):
            raise TypeError(f"{prefix}.skills.{area} must be an object/mapping")
        raw_lvl = _validate_strict_level(
            area_obj.get("level"), field_path=f"{prefix}.skills.{area}.level"
        )
        area_ev = (
            _validate_evidence_array(area_obj["evidence"], field_path=f"{prefix}.skills.{area}.evidence")
            if "evidence" in area_obj
            else []
        )
        if raw_lvl is not None and not area_ev:
            skill_levels[area] = None
            skill_valid[area] = False
            unbacked_flags.append(f"skills.{area}:{raw_lvl}->null")
        elif raw_lvl is not None:
            skill_levels[area] = raw_lvl
            skill_valid[area] = True
        else:
            skill_levels[area] = None
            skill_valid[area] = False

    # Job fit (R-7: omitted defaults to empty list; Option A validates duplicate keys)
    raw_job_fit = safe_report.get("job_fit", [])
    if raw_job_fit is None or not isinstance(raw_job_fit, list):
        raise ValueError(f"{prefix}.job_fit must be a list when present")

    grouped_jf: dict[str, tuple[int | None, bool]] = {}

    for idx, jf_item in enumerate(raw_job_fit):
        if not isinstance(jf_item, Mapping):
            raise TypeError(f"{prefix}.job_fit[{idx}] must be an object/mapping")
        req_text = jf_item.get("requirement")
        if not isinstance(req_text, str) or not req_text.strip():
            raise ValueError(f"{prefix}.job_fit[{idx}].requirement must be non-whitespace text")
        raw_jf_lvl = _validate_strict_level(
            jf_item.get("level"), field_path=f"{prefix}.job_fit[{idx}].level"
        )
        jf_ev = (
            _validate_evidence_array(jf_item["evidence"], field_path=f"{prefix}.job_fit[{idx}].evidence")
            if "evidence" in jf_item
            else []
        )
        key = _extract_requirement_key(req_text, jf_ev)
        if raw_jf_lvl is not None and not jf_ev:
            eff_jf_lvl: int | None = None
            jf_valid = False
            unbacked_flags.append(f"job_fit[{key[:32]}]:{raw_jf_lvl}->null")
        elif raw_jf_lvl is not None:
            eff_jf_lvl = raw_jf_lvl
            jf_valid = True
        else:
            eff_jf_lvl = None
            jf_valid = False

        effective_pair = (eff_jf_lvl, jf_valid)
        existing_pair = grouped_jf.get(key)
        if existing_pair is not None:
            if existing_pair != effective_pair:
                raise ValueError(
                    f"{prefix}.job_fit contains conflicting duplicate entries for requirement {key!r}"
                )
            continue
        grouped_jf[key] = effective_pair

    jf_proj_items: list[dict[str, Any]] = [
        {
            "requirement": key,
            "level": eff_lvl,
            "evidence_valid": jf_valid,
        }
        for key, (eff_lvl, jf_valid) in sorted(
            grouped_jf.items(),
            key=lambda item: (
                item[0],
                -1 if item[1][0] is None else int(item[1][0]),
                bool(item[1][1]),
            ),
        )
    ]
    job_fit_map: dict[str, int | None] = {
        key: eff_lvl for key, (eff_lvl, _jf_valid) in sorted(grouped_jf.items())
    }

    proj_dict = _projection_dict_from_parts(
        verdict=effective_verdict,
        verdict_evidence_valid=verdict_evidence_valid,
        ownership_level=skill_levels["ownership"],
        ownership_evidence_valid=skill_valid["ownership"],
        understanding_level=skill_levels["understanding"],
        understanding_evidence_valid=skill_valid["understanding"],
        design_reasoning_level=skill_levels["design_reasoning"],
        design_reasoning_evidence_valid=skill_valid["design_reasoning"],
        job_fit_projection=jf_proj_items,
    )
    canonical_bytes = json.dumps(
        proj_dict,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()

    return CandidateProjection(
        candidate_id=candidate_id,
        raw_verdict=raw_verdict,
        verdict=effective_verdict,
        verdict_evidence_valid=verdict_evidence_valid,
        ownership_level=skill_levels["ownership"],
        ownership_evidence_valid=skill_valid["ownership"],
        understanding_level=skill_levels["understanding"],
        understanding_evidence_valid=skill_valid["understanding"],
        design_reasoning_level=skill_levels["design_reasoning"],
        design_reasoning_evidence_valid=skill_valid["design_reasoning"],
        job_fit_map=job_fit_map,
        job_fit_projection=tuple(jf_proj_items),
        canonical_digest=digest,
        unbacked_flags=tuple(sorted(unbacked_flags)),
    )


def _attach_projection_helper() -> None:
    def _as_projection_dict(self: CandidateProjection) -> dict[str, Any]:
        return _projection_dict_from_parts(
            verdict=self.verdict,
            verdict_evidence_valid=self.verdict_evidence_valid,
            ownership_level=self.ownership_level,
            ownership_evidence_valid=self.ownership_evidence_valid,
            understanding_level=self.understanding_level,
            understanding_evidence_valid=self.understanding_evidence_valid,
            design_reasoning_level=self.design_reasoning_level,
            design_reasoning_evidence_valid=self.design_reasoning_evidence_valid,
            job_fit_projection=self.job_fit_projection,
        )

    CandidateProjection._as_projection_dict = _as_projection_dict  # type: ignore[attr-defined]


_attach_projection_helper()


# ---------------------------------------------------------------------------
# RNK-P1, RNK-P2, RNK-P3 Pairwise Comparison
# ---------------------------------------------------------------------------


def compare_job_fit_pareto(
    map_a: Mapping[str, int | None],
    map_b: Mapping[str, int | None],
) -> JobFitCompareResult:
    """Compare verified ``job_fit`` maps strictly under ``RNK-P1``.

    Comparable iff verified (non-null) requirement subsets are non-empty and identical
    (``S_A == S_B != empty``). Returns strict Pareto dominance without means/weights/null->0.
    """
    verified_a = {k: v for k, v in map_a.items() if v is not None}
    verified_b = {k: v for k, v in map_b.items() if v is not None}

    keys_a = frozenset(verified_a.keys())
    keys_b = frozenset(verified_b.keys())
    if not keys_a or keys_a != keys_b:
        return "incomparable_coverage"

    a_strictly_better = False
    b_strictly_better = False
    for req_key in keys_a:
        va = verified_a[req_key]
        vb = verified_b[req_key]
        if va > vb:
            a_strictly_better = True
        elif vb > va:
            b_strictly_better = True

    if a_strictly_better and b_strictly_better:
        return "incomparable_mixed"
    if a_strictly_better:
        return "a_dominates"
    if b_strictly_better:
        return "b_dominates"
    return "tied"


def compare_optional_skill(level_a: int | None, level_b: int | None) -> SkillCompareResult:
    """Compare two optional verified skill levels (used by the RNK-P2 primary rule)."""
    if level_a is None or level_b is None:
        return "incomparable"
    if level_a > level_b:
        return "a"
    if level_b > level_a:
        return "b"
    return "tied"


def compare_secondary_skill_vector(
    understanding_a: int | None,
    design_reasoning_a: int | None,
    understanding_b: int | None,
    design_reasoning_b: int | None,
) -> SkillCompareResult:
    """Compare the complete RNK-P3 vector by strict Pareto dominance.

    Both candidates must have demonstrated levels in both dimensions. A missing
    level makes the pair incomparable; crossed advantages are also incomparable.
    """
    vector_a = (understanding_a, design_reasoning_a)
    vector_b = (understanding_b, design_reasoning_b)
    if any(level is None for level in (*vector_a, *vector_b)):
        return "incomparable"

    assert all(level is not None for level in (*vector_a, *vector_b))
    a_values = (understanding_a, design_reasoning_a)
    b_values = (understanding_b, design_reasoning_b)
    # The guard above ensures these are integers; local assertions narrow types.
    au, ad = a_values
    bu, bd = b_values
    assert au is not None and ad is not None and bu is not None and bd is not None
    a_better = au > bu or ad > bd
    b_better = bu > au or bd > ad
    if a_better and b_better:
        return "incomparable"
    if a_better:
        return "a"
    if b_better:
        return "b"
    return "tied"


@dataclass
class _PairwiseDiagnostics:
    r3_wins_against: dict[str, set[str]]
    r3_losses_to: dict[str, set[str]]
    primary_conflicts: dict[str, set[str]]
    incomparable_jf_coverage: dict[str, set[str]]
    mixed_jf_tradeoffs: dict[str, set[str]]
    ownership_incomparable: dict[str, set[str]]
    secondary_incomparable: dict[str, set[str]]
    secondary_incomplete: dict[str, set[str]]
    secondary_crossed: dict[str, set[str]]
    secondary_tied: dict[str, set[str]]
    decisive_outcomes: dict[str, set[str]]


def _record_decisive_outcome(
    winner: CandidateProjection,
    loser: CandidateProjection,
    *,
    policy: str,
    detail: str,
    diag: _PairwiseDiagnostics,
) -> None:
    """Retain the actual directed edge outcome for explanation rendering."""
    diag.decisive_outcomes[winner.candidate_id].add(
        f"Preferred over {loser.candidate_id} under {policy}: {detail}"
    )
    diag.decisive_outcomes[loser.candidate_id].add(
        f"Placed below {winner.candidate_id} under {policy}: {detail}"
    )


def _job_fit_dominance_detail(
    winner: CandidateProjection,
    loser: CandidateProjection,
) -> str:
    """Describe only the common, verified requirement vector used by RNK-P1/R-3."""
    common = sorted(
        key
        for key, level in winner.job_fit_map.items()
        if level is not None and loser.job_fit_map.get(key) is not None
    )
    comparisons = [
        f"{key[:56]} {winner.job_fit_map[key]}>{loser.job_fit_map[key]}"
        if winner.job_fit_map[key] != loser.job_fit_map[key]
        else f"{key[:56]} tied at {winner.job_fit_map[key]}"
        for key in common[:3]
    ]
    omitted = len(common) - len(comparisons)
    suffix = f" (+{omitted} common requirement(s))" if omitted else ""
    return "verified job-fit Pareto comparison on common requirements: " + ", ".join(comparisons) + suffix


def _secondary_pareto_detail(
    winner: CandidateProjection,
    loser: CandidateProjection,
) -> str:
    """Describe the complete RNK-P3 vector that actually established an edge."""
    winner_values = {
        "understanding": winner.understanding_level,
        "design_reasoning": winner.design_reasoning_level,
    }
    loser_values = {
        "understanding": loser.understanding_level,
        "design_reasoning": loser.design_reasoning_level,
    }
    comparisons = [
        f"{dimension} {winner_values[dimension]}>{loser_values[dimension]}"
        if winner_values[dimension] != loser_values[dimension]
        else f"{dimension} tied at {winner_values[dimension]}"
        for dimension in ("understanding", "design_reasoning")
    ]
    strictly_better = [
        dimension
        for dimension in ("understanding", "design_reasoning")
        if winner_values[dimension] > loser_values[dimension]
    ]
    return (
        "both skill dimensions are demonstrated; winner is at least as strong in both "
        f"and strictly stronger in {', '.join(strictly_better)} ({'; '.join(comparisons)})"
    )


def _joint_primary_detail(
    a: CandidateProjection,
    b: CandidateProjection,
    own_cmp: SkillCompareResult,
    jf_cmp: JobFitCompareResult,
    winner_side: Literal["a", "b"],
) -> str:
    winner, loser = (a, b) if winner_side == "a" else (b, a)
    parts: list[str] = []
    if own_cmp == winner_side:
        parts.append(
            f"ownership {winner.ownership_level}>{loser.ownership_level}"
        )
    elif own_cmp == "tied":
        parts.append(f"ownership tied at {winner.ownership_level}")
    else:
        parts.append("ownership was incomparable because one or both levels were unassessed")

    jf_winner = "a_dominates" if winner_side == "a" else "b_dominates"
    jf_loser = "b_dominates" if winner_side == "a" else "a_dominates"
    if jf_cmp == jf_winner:
        parts.append("RNK-P1 " + _job_fit_dominance_detail(winner, loser))
    elif jf_cmp == "tied":
        parts.append("verified job-fit levels tied on common requirements")
    elif jf_cmp == jf_loser:
        parts.append("job fit opposed the ownership preference")
    elif jf_cmp == "incomparable_coverage":
        parts.append("job-fit evidence coverage was incomparable and non-distinguishing")
    else:
        parts.append("verified job-fit vectors had crossed advantages and were incomparable")
    return "; ".join(parts)


def _compare_pair(
    a: CandidateProjection,
    b: CandidateProjection,
    diag: _PairwiseDiagnostics,
) -> tuple[str, str, str] | None:
    """Return ``(winner_id, loser_id, rule_tag)`` or ``None`` when no preference edge exists."""
    # Step 2.1: Not Author Partition (R-2)
    if a.verdict == "Not Author" and b.verdict != "Not Author":
        _record_decisive_outcome(
            b,
            a,
            policy="RNK-P2 Not Author partition",
            detail=(
                "the Not Author candidate is separated below candidates labeled Author or "
                "Inconclusive; this does not establish authorship"
            ),
            diag=diag,
        )
        return (b.candidate_id, a.candidate_id, "step2.1_not_author_partition")
    if b.verdict == "Not Author" and a.verdict != "Not Author":
        _record_decisive_outcome(
            a,
            b,
            policy="RNK-P2 Not Author partition",
            detail=(
                "the Not Author candidate is separated below candidates labeled Author or "
                "Inconclusive; this does not establish authorship"
            ),
            diag=diag,
        )
        return (a.candidate_id, b.candidate_id, "step2.1_not_author_partition")

    # Step 2.2: Author vs Inconclusive (strict Pareto R-3)
    if a.verdict == "Inconclusive" and b.verdict == "Author":
        jf_cmp = compare_job_fit_pareto(a.job_fit_map, b.job_fit_map)
        if jf_cmp == "a_dominates":
            diag.r3_wins_against[a.candidate_id].add(b.candidate_id)
            diag.r3_losses_to[b.candidate_id].add(a.candidate_id)
            _record_decisive_outcome(
                a,
                b,
                policy="R-3 strict job-fit Pareto precedence",
                detail=_job_fit_dominance_detail(a, b),
                diag=diag,
            )
            return (a.candidate_id, b.candidate_id, "step2.2_r3_strict_pareto")
        if jf_cmp == "incomparable_mixed":
            diag.mixed_jf_tradeoffs[a.candidate_id].add(b.candidate_id)
            diag.mixed_jf_tradeoffs[b.candidate_id].add(a.candidate_id)
        elif jf_cmp == "incomparable_coverage":
            diag.incomparable_jf_coverage[a.candidate_id].add(b.candidate_id)
            diag.incomparable_jf_coverage[b.candidate_id].add(a.candidate_id)
        _record_decisive_outcome(
            b,
            a,
            policy="R-3 Author-over-Inconclusive precedence",
            detail=(
                "Inconclusive did not strictly dominate on verified job fit "
                f"({jf_cmp}); Author precedence applies and does not label Inconclusive "
                "as Not Author"
            ),
            diag=diag,
        )
        return (b.candidate_id, a.candidate_id, "step2.2_author_over_inconclusive")

    if b.verdict == "Inconclusive" and a.verdict == "Author":
        jf_cmp = compare_job_fit_pareto(b.job_fit_map, a.job_fit_map)
        if jf_cmp == "a_dominates":
            diag.r3_wins_against[b.candidate_id].add(a.candidate_id)
            diag.r3_losses_to[a.candidate_id].add(b.candidate_id)
            _record_decisive_outcome(
                b,
                a,
                policy="R-3 strict job-fit Pareto precedence",
                detail=_job_fit_dominance_detail(b, a),
                diag=diag,
            )
            return (b.candidate_id, a.candidate_id, "step2.2_r3_strict_pareto")
        if jf_cmp == "incomparable_mixed":
            diag.mixed_jf_tradeoffs[a.candidate_id].add(b.candidate_id)
            diag.mixed_jf_tradeoffs[b.candidate_id].add(a.candidate_id)
        elif jf_cmp == "incomparable_coverage":
            diag.incomparable_jf_coverage[a.candidate_id].add(b.candidate_id)
            diag.incomparable_jf_coverage[b.candidate_id].add(a.candidate_id)
        _record_decisive_outcome(
            a,
            b,
            policy="R-3 Author-over-Inconclusive precedence",
            detail=(
                "Inconclusive did not strictly dominate on verified job fit "
                f"({jf_cmp}); Author precedence applies and does not label Inconclusive "
                "as Not Author"
            ),
            diag=diag,
        )
        return (a.candidate_id, b.candidate_id, "step2.2_author_over_inconclusive")

    # Step 2.3: Same-Verdict Joint Primary (ownership + comparable job_fit)
    own_cmp = compare_optional_skill(a.ownership_level, b.ownership_level)
    jf_cmp = compare_job_fit_pareto(a.job_fit_map, b.job_fit_map)

    if own_cmp == "incomparable":
        diag.ownership_incomparable[a.candidate_id].add(b.candidate_id)
        diag.ownership_incomparable[b.candidate_id].add(a.candidate_id)
    if jf_cmp == "incomparable_coverage":
        diag.incomparable_jf_coverage[a.candidate_id].add(b.candidate_id)
        diag.incomparable_jf_coverage[b.candidate_id].add(a.candidate_id)
    elif jf_cmp == "incomparable_mixed":
        diag.mixed_jf_tradeoffs[a.candidate_id].add(b.candidate_id)
        diag.mixed_jf_tradeoffs[b.candidate_id].add(a.candidate_id)

    if jf_cmp != "incomparable_mixed":
        comparable_winners: list[str] = []
        if own_cmp != "incomparable":
            comparable_winners.append(own_cmp)
        if jf_cmp == "a_dominates":
            comparable_winners.append("a")
        elif jf_cmp == "b_dominates":
            comparable_winners.append("b")
        elif jf_cmp == "tied":
            comparable_winners.append("tied")

        has_a = "a" in comparable_winners
        has_b = "b" in comparable_winners
        if has_a and not has_b:
            _record_decisive_outcome(
                a,
                b,
                policy="RNK-P2 joint primary",
                detail=_joint_primary_detail(a, b, own_cmp, jf_cmp, "a"),
                diag=diag,
            )
            return (a.candidate_id, b.candidate_id, "step2.3_joint_primary")
        if has_b and not has_a:
            _record_decisive_outcome(
                b,
                a,
                policy="RNK-P2 joint primary",
                detail=_joint_primary_detail(a, b, own_cmp, jf_cmp, "b"),
                diag=diag,
            )
            return (b.candidate_id, a.candidate_id, "step2.3_joint_primary")
        if has_a and has_b:
            diag.primary_conflicts[a.candidate_id].add(b.candidate_id)
            diag.primary_conflicts[b.candidate_id].add(a.candidate_id)
    elif own_cmp in ("a", "b"):
        # Stronger ownership vs opposing requirement inside mixed job_fit -> conflict
        diag.primary_conflicts[a.candidate_id].add(b.candidate_id)
        diag.primary_conflicts[b.candidate_id].add(a.candidate_id)

    # Step 2.4: RNK-P3 complete-vector strict Pareto comparison. Earlier policies
    # have already had precedence; null in either vector dimension is non-distinguishing.
    secondary_cmp = compare_secondary_skill_vector(
        a.understanding_level,
        a.design_reasoning_level,
        b.understanding_level,
        b.design_reasoning_level,
    )
    if secondary_cmp == "a":
        _record_decisive_outcome(
            a,
            b,
            policy="RNK-P3 complete-vector Pareto",
            detail=_secondary_pareto_detail(a, b),
            diag=diag,
        )
        return (a.candidate_id, b.candidate_id, "step2.4_secondary_pareto")
    if secondary_cmp == "b":
        _record_decisive_outcome(
            b,
            a,
            policy="RNK-P3 complete-vector Pareto",
            detail=_secondary_pareto_detail(b, a),
            diag=diag,
        )
        return (b.candidate_id, a.candidate_id, "step2.4_secondary_pareto")
    if secondary_cmp == "incomparable":
        diag.secondary_incomparable[a.candidate_id].add(b.candidate_id)
        diag.secondary_incomparable[b.candidate_id].add(a.candidate_id)
        has_incomplete_vector = any(
            value is None
            for value in (
                a.understanding_level,
                a.design_reasoning_level,
                b.understanding_level,
                b.design_reasoning_level,
            )
        )
        target = diag.secondary_incomplete if has_incomplete_vector else diag.secondary_crossed
        target[a.candidate_id].add(b.candidate_id)
        target[b.candidate_id].add(a.candidate_id)
    elif secondary_cmp == "tied":
        diag.secondary_tied[a.candidate_id].add(b.candidate_id)
        diag.secondary_tied[b.candidate_id].add(a.candidate_id)

    return None


# ---------------------------------------------------------------------------
# Tarjan SCC + Condensation DAG + Deterministic Kahn Sort (RNK-P2 Steps 3-6)
# ---------------------------------------------------------------------------


def _tarjan_sccs(nodes: Sequence[str], adj: Mapping[str, Sequence[str]]) -> list[list[str]]:
    """Iterative Tarjan strongly connected components over sorted *nodes*."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, neighbor_idx = call_stack[-1]
            neighbors = adj[v]
            if neighbor_idx < len(neighbors):
                call_stack[-1] = (v, neighbor_idx + 1)
                w = neighbors[neighbor_idx]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        component.append(member)
                        if member == v:
                            break
                    component.sort()
                    sccs.append(component)

    return sccs


def _build_reason(
    proj: CandidateProjection,
    *,
    in_cycle: bool,
    tie_broken: bool,
    digest_peer_count: int,
    diag: _PairwiseDiagnostics,
) -> str:
    """Build single-line factual RNK-4 reason citing report state and uncertainty."""
    cid = proj.candidate_id
    verdict_desc = (
        "verdict=Inconclusive (attribution unresolved; not Not Author)"
        if proj.verdict == "Inconclusive"
        else f"verdict={proj.verdict}"
    )

    skills_parts = [
        f"ownership={proj.ownership_level if proj.ownership_level is not None else 'null'}",
        f"understanding={proj.understanding_level if proj.understanding_level is not None else 'null'}",
        f"design_reasoning={proj.design_reasoning_level if proj.design_reasoning_level is not None else 'null'}",
    ]
    verified_jf = sum(1 for item in proj.job_fit_projection if item["evidence_valid"])
    total_jf = len(proj.job_fit_projection)
    jf_desc = f"job_fit={verified_jf}/{total_jf} verified"

    notes: list[str] = []
    outcomes = sorted(diag.decisive_outcomes[cid])
    if outcomes:
        shown = outcomes[:2]
        if len(outcomes) > len(shown):
            shown.append(f"plus {len(outcomes) - len(shown)} other pairwise policy outcome(s)")
        notes.append("decisive pairwise comparison(s): " + " | ".join(shown))
    if proj.unbacked_flags:
        notes.append(
            "unbacked claim(s) without evidence downgraded conservatively ("
            + ", ".join(proj.unbacked_flags)
            + ")"
        )
    if diag.r3_wins_against[cid]:
        notes.append(
            "ranked above Author via R-3 strict Pareto dominance across comparable verified job_fit"
        )
    if diag.r3_losses_to[cid]:
        notes.append(
            "outranked by Inconclusive via R-3 strict Pareto dominance across comparable verified job_fit"
        )
    if diag.primary_conflicts[cid]:
        notes.append("ownership vs job_fit primary conflict unresolved (deferred to secondary/tie-break)")
    if diag.mixed_jf_tradeoffs[cid]:
        notes.append("mixed job_fit Pareto trade-off incomparable")
    if diag.incomparable_jf_coverage[cid]:
        notes.append("incomparable job_fit requirement coverage (null not penalized)")
    if diag.ownership_incomparable[cid]:
        notes.append("unassessed/null ownership comparison non-distinguishing")
    if diag.secondary_incomparable[cid]:
        if diag.secondary_incomplete[cid]:
            notes.append(
                "RNK-P3 established no preference for incomplete skill vectors; both "
                "understanding and design_reasoning must be demonstrated"
            )
        if diag.secondary_crossed[cid]:
            notes.append(
                "RNK-P3 established no preference for crossed skill advantages"
            )
    if diag.secondary_tied[cid]:
        notes.append("RNK-P3 complete skill vectors tied; no P3 preference was established")
    if in_cycle:
        notes.append(
            "non-transitive preference cycle could not consistently separate cyclic peers; "
            f"deterministic fallback ordered by digest {proj.canonical_digest[:12]} and candidate id "
            "(fallback is not evidence of superiority or quality)"
        )
    elif tie_broken:
        if digest_peer_count > 1:
            notes.append(
                f"identical ranking projection digest ({proj.canonical_digest[:12]}); "
                "deterministic fallback ordered by candidate id (not evidence of quality or superiority)"
            )
        else:
            notes.append(
                "incomparable/tied on approved criteria; deterministic fallback ordered by "
                f"digest {proj.canonical_digest[:12]} and candidate id "
                "(not evidence of quality or candidate superiority)"
            )

    summary = f"{verdict_desc}; {', '.join(skills_parts)}; {jf_desc}."
    if notes:
        summary = f"{summary} Uncertainty/notes: {'; '.join(notes)}."
    return sanitize_single_line(summary)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def rank_candidates_from_reports(
    job_description: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
) -> RankResult:
    """Rank candidates deterministically from finalized reports without LLM calls."""
    jd_path_str, parsed_reports = parse_rank_params(job_description, reports)

    jd_req_count = 0
    jd_path = Path(jd_path_str)
    jd_text: str | None = None
    if jd_path.is_file():
        jd_text = read_text_utf8_replace(jd_path)
        if jd_text.strip():
            jd_req_count = len(extract_jd_requirements(jd_text, gateway=None).requirements)

    if not parsed_reports:
        return RankResult(
            ranking_payload=validate_ranking_payload({"ranking": []}),
            entries=(),
            edge_count=0,
            edges=(),
            scc_count=0,
            cyclic_scc_count=0,
            jd_requirement_count=jd_req_count,
        )

    projections_by_id: dict[str, CandidateProjection] = {}
    for cid, report_obj in parsed_reports:
        if jd_text is not None and jd_text.strip():
            _validate_report_job_description_quotes(cid, report_obj, jd_text)
        projections_by_id[cid] = extract_candidate_projection(cid, report_obj)

    ordered_ids = sorted(projections_by_id.keys())
    diag = _PairwiseDiagnostics(
        r3_wins_against={cid: set() for cid in ordered_ids},
        r3_losses_to={cid: set() for cid in ordered_ids},
        primary_conflicts={cid: set() for cid in ordered_ids},
        incomparable_jf_coverage={cid: set() for cid in ordered_ids},
        mixed_jf_tradeoffs={cid: set() for cid in ordered_ids},
        ownership_incomparable={cid: set() for cid in ordered_ids},
        secondary_incomparable={cid: set() for cid in ordered_ids},
        secondary_incomplete={cid: set() for cid in ordered_ids},
        secondary_crossed={cid: set() for cid in ordered_ids},
        secondary_tied={cid: set() for cid in ordered_ids},
        decisive_outcomes={cid: set() for cid in ordered_ids},
    )

    adj: dict[str, list[str]] = {cid: [] for cid in ordered_ids}
    edge_records: list[tuple[str, str, str]] = []
    for i, cid_a in enumerate(ordered_ids):
        for cid_b in ordered_ids[i + 1 :]:
            edge = _compare_pair(projections_by_id[cid_a], projections_by_id[cid_b], diag)
            if edge is not None:
                winner, loser, rule_tag = edge
                adj[winner].append(loser)
                edge_records.append((winner, loser, rule_tag))

    for cid in ordered_ids:
        adj[cid].sort()
    edge_records.sort()

    # Step 3: Strongly Connected Components (Tarjan)
    raw_sccs = _tarjan_sccs(ordered_ids, adj)
    scc_members: list[list[CandidateProjection]] = []
    comp_of: dict[str, int] = {}
    for comp_members in raw_sccs:
        sorted_members = sorted(
            (projections_by_id[cid] for cid in comp_members),
            key=lambda proj: (proj.canonical_digest, proj.candidate_id),
        )
        scc_idx = len(scc_members)
        scc_members.append(sorted_members)
        for proj in sorted_members:
            comp_of[proj.candidate_id] = scc_idx

    # Step 4: Condense SCCs into DAG
    m = len(scc_members)
    dag_adj: dict[int, set[int]] = {k: set() for k in range(m)}
    in_deg: dict[int, int] = {k: 0 for k in range(m)}
    for winner, loser, _tag in edge_records:
        cw = comp_of[winner]
        cl = comp_of[loser]
        if cw != cl and cl not in dag_adj[cw]:
            dag_adj[cw].add(cl)
            in_deg[cl] += 1

    # Step 5: Order-invariant SCC keys: min((canonical_digest, candidate_id))
    scc_key: dict[int, tuple[str, str]] = {
        k: (scc_members[k][0].canonical_digest, scc_members[k][0].candidate_id)
        for k in range(m)
    }

    # Exact DAG comparability check per SCC (order-independent partial order check)
    dag_rev: dict[int, set[int]] = {k: set() for k in range(m)}
    for u in range(m):
        for v in dag_adj[u]:
            dag_rev[v].add(u)

    def _reachable(start: int, graph: Mapping[int, set[int]]) -> set[int]:
        visited: set[int] = set()
        stack_nodes = list(graph[start])
        while stack_nodes:
            node = stack_nodes.pop()
            if node not in visited:
                visited.add(node)
                stack_nodes.extend(graph[node])
        return visited

    incomparable_scc: dict[int, bool] = {
        k: (len(_reachable(k, dag_adj)) + len(_reachable(k, dag_rev))) < (m - 1)
        for k in range(m)
    }

    # Step 6: Deterministic Kahn Topological Sort with min-heap on scc_key
    ready_heap: list[tuple[tuple[str, str], int]] = []
    for k in range(m):
        if in_deg[k] == 0:
            heapq.heappush(ready_heap, (scc_key[k], k))

    digest_counts: dict[str, int] = {}
    for proj in projections_by_id.values():
        digest_counts[proj.canonical_digest] = digest_counts.get(proj.canonical_digest, 0) + 1

    ordered_records: list[RankedCandidateRecord] = []
    external_entries: list[dict[str, str]] = []
    position = 1

    while ready_heap:
        _key, scc_idx = heapq.heappop(ready_heap)
        members = scc_members[scc_idx]
        scc_size = len(members)
        in_cycle = scc_size > 1
        frontier_tie = incomparable_scc[scc_idx]
        for proj in members:
            digest_count = digest_counts[proj.canonical_digest]
            tie_broken = in_cycle or frontier_tie or (digest_count > 1)
            reason = _build_reason(
                proj,
                in_cycle=in_cycle,
                tie_broken=tie_broken,
                digest_peer_count=digest_count,
                diag=diag,
            )
            record = RankedCandidateRecord(
                position=position,
                candidate_id=proj.candidate_id,
                reason=reason,
                canonical_digest=proj.canonical_digest,
                scc_id=scc_idx,
                scc_size=scc_size,
                in_cycle=in_cycle,
                tie_broken=tie_broken,
                projection=proj,
            )
            ordered_records.append(record)
            external_entries.append({"candidate": proj.candidate_id, "reason": reason})
            position += 1

        for nxt in sorted(dag_adj[scc_idx]):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(ready_heap, (scc_key[nxt], nxt))

    cyclic_sccs = sum(1 for members in scc_members if len(members) > 1)
    payload = validate_ranking_payload({"ranking": external_entries})

    return RankResult(
        ranking_payload=payload,
        entries=tuple(ordered_records),
        edge_count=len(edge_records),
        edges=tuple(edge_records),
        scc_count=m,
        cyclic_scc_count=cyclic_sccs,
        jd_requirement_count=jd_req_count,
    )


def rank_candidates(
    job_description: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return validated ``ranking.json`` payload from deterministic candidate ranking."""
    return rank_candidates_from_reports(job_description, reports).ranking_payload


__all__ = [
    "PROJECTION_VERSION",
    "RANKER_PRODUCER_ID",
    "CandidateProjection",
    "JobFitCompareResult",
    "RankResult",
    "RankedCandidateRecord",
    "SkillCompareResult",
    "canonical_report_digest",
    "compare_job_fit_pareto",
    "compare_optional_skill",
    "extract_candidate_projection",
    "rank_candidates",
    "rank_candidates_from_reports",
    "ranking_projection",
]
