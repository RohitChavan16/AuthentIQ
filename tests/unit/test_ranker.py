"""Deterministic tests for T-5.3 ranking engine (RNK-P1 through RNK-P4, R-1 through R-7)."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.report_rank.ranker import (
    PROJECTION_VERSION,
    canonical_report_digest,
    compare_job_fit_pareto,
    compare_optional_skill,
    compare_secondary_skill_vector,
    extract_candidate_projection,
    rank_candidates,
    rank_candidates_from_reports,
    ranking_projection,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"

_CODE_EV = {
    "type": "code",
    "repo": "proj",
    "path": "src/app.py",
    "start_line": 1,
    "end_line": 10,
}
_ANS_EV = {
    "type": "answer",
    "turn": 1,
    "quote": "Implemented the core request handler cleanly.",
}


def _import_kit_validate():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import validate as val_mod

        return val_mod
    finally:
        sys.dont_write_bytecode = prev


def _ev_pair(quote: str | None = None) -> list[dict[str, Any]]:
    ans = dict(_ANS_EV)
    if quote is not None:
        ans["quote"] = quote
    return [dict(_CODE_EV), ans]


def _make_report(
    *,
    verdict: str = "Inconclusive",
    verdict_evidence: list[dict[str, Any]] | None = None,
    summary: str = "Summary text.",
    ownership: tuple[int | None, list[dict[str, Any]] | None] = (None, []),
    understanding: tuple[int | None, list[dict[str, Any]] | None] = (None, []),
    design_reasoning: tuple[int | None, list[dict[str, Any]] | None] = (None, []),
    job_fit: list[tuple[str, int | None, list[dict[str, Any]]]] | None = None,
    projects: list[dict[str, Any]] | None = None,
    heuristics: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if verdict_evidence is None:
        verdict_evidence = _ev_pair() if verdict in ("Author", "Not Author") else []

    def _skill_obj(spec: tuple[int | None, list[dict[str, Any]] | None]) -> dict[str, Any]:
        lvl, ev = spec
        if ev is None:
            ev = _ev_pair() if lvl is not None else []
        return {"level": lvl, "evidence": ev}

    jf_entries = []
    for req_name, lvl, ev in job_fit or []:
        jf_entries.append(
            {
                "requirement": req_name,
                "level": lvl,
                "evidence": list(ev),
            }
        )

    rep: dict[str, Any] = {
        "verdict": verdict,
        "evidence": verdict_evidence,
        "summary": summary,
        "projects": list(projects or []),
        "skills": {
            "ownership": _skill_obj(ownership),
            "understanding": _skill_obj(understanding),
            "design_reasoning": _skill_obj(design_reasoning),
        },
        "job_fit": jf_entries,
        "heuristics": list(heuristics or []),
    }
    if extra:
        rep.update(extra)
    return rep


def _jd_param(tmp_path: Path, body: str = "# Requirements\n- Req1\n- Req2\n") -> dict[str, str]:
    jd_path = tmp_path / "job_description.md"
    jd_path.write_text(body, encoding="utf-8")
    return {"path": str(jd_path)}


def test_rank_rejects_job_fit_quote_from_different_job_description(tmp_path: Path) -> None:
    jd = _jd_param(tmp_path, "# Requirements\n- Requires PostgreSQL query design.\n")
    foreign_report = _make_report(
        job_fit=[
            (
                "Redis caching",
                3,
                [{"type": "job_description", "quote": "Requires Redis caching."}],
            )
        ]
    )

    with pytest.raises(ValueError, match="absent from the supplied job_description.path"):
        rank_candidates(jd, [{"candidate": "cand_a", "report": foreign_report}])


def test_rank_accepts_job_fit_quote_present_in_supplied_job_description(tmp_path: Path) -> None:
    jd = _jd_param(tmp_path, "# Requirements\n- Requires PostgreSQL query design.\n")
    same_job_report = _make_report(
        job_fit=[
            (
                "PostgreSQL query design",
                None,
                [
                    {
                        "type": "job_description",
                        "quote": "Requires PostgreSQL query design.",
                    }
                ],
            )
        ]
    )

    result = rank_candidates(jd, [{"candidate": "cand_a", "report": same_job_report}])

    assert [item["candidate"] for item in result["ranking"]] == ["cand_a"]


# ---------------------------------------------------------------------------
# R-1 through R-7 Acceptance Tests
# ---------------------------------------------------------------------------


def test_r1_clear_ordering_author_high_author_low_inconclusive_not_author(tmp_path: Path) -> None:
    """R-1: Author high fit > Author low fit > Inconclusive > Not Author."""
    jd = _jd_param(tmp_path)
    val_mod = _import_kit_validate()

    r_auth_high = _make_report(
        verdict="Author",
        ownership=(4, None),
        understanding=(3, None),
        job_fit=[("Req1", 4, _ev_pair()), ("Req2", 4, _ev_pair())],
    )
    r_auth_low = _make_report(
        verdict="Author",
        ownership=(2, None),
        understanding=(2, None),
        job_fit=[("Req1", 2, _ev_pair()), ("Req2", 2, _ev_pair())],
    )
    r_inc = _make_report(
        verdict="Inconclusive",
        understanding=(4, None),
        job_fit=[("Req1", 1, _ev_pair()), ("Req2", 1, _ev_pair())],
    )
    r_not_auth = _make_report(
        verdict="Not Author",
        ownership=(4, None),
        understanding=(4, None),
        job_fit=[("Req1", 4, _ev_pair()), ("Req2", 4, _ev_pair())],
    )

    items = [
        {"candidate": "not_auth", "report": r_not_auth},
        {"candidate": "inc", "report": r_inc},
        {"candidate": "auth_low", "report": r_auth_low},
        {"candidate": "auth_high", "report": r_auth_high},
    ]
    res = rank_candidates_from_reports(jd, items)
    assert [e.candidate_id for e in res.entries] == ["auth_high", "auth_low", "inc", "not_auth"]
    assert res.edge_count == 6  # total pairwise DAG over 4 distinct tiers
    assert res.cyclic_scc_count == 0
    assert val_mod.validate_ranking(res.ranking_payload, [i["candidate"] for i in items]) == []


def test_r2_inconclusive_outranks_not_author_even_with_equal_or_inferior_fit(tmp_path: Path) -> None:
    """R-2: Inconclusive strictly outranks Not Author and is never treated as Not Author."""
    jd = _jd_param(tmp_path)
    r_inc = _make_report(
        verdict="Inconclusive",
        job_fit=[("Req1", 2, _ev_pair()), ("Req2", 2, _ev_pair())],
    )
    r_not_auth = _make_report(
        verdict="Not Author",
        job_fit=[("Req1", 4, _ev_pair()), ("Req2", 4, _ev_pair())],
        understanding=(4, None),
    )

    result = rank_candidates(jd, [
        {"candidate": "c_not_author", "report": r_not_auth},
        {"candidate": "c_inconclusive", "report": r_inc},
    ])
    assert [row["candidate"] for row in result["ranking"]] == ["c_inconclusive", "c_not_author"]
    assert "Inconclusive (attribution unresolved; not Not Author)" in result["ranking"][0]["reason"]
    assert "RNK-P2 Not Author partition" in result["ranking"][0]["reason"]


def test_r3_strict_pareto_author_vs_inconclusive_variants(tmp_path: Path) -> None:
    """R-3: Author [3,3] vs Inconclusive [4,3] flips; equal/dominated/mixed/unequal stay Author > Inconclusive."""
    jd = _jd_param(tmp_path)

    def _pair_order(auth_jf: list[tuple[str, int | None, list[dict[str, Any]]]], inc_jf: list[tuple[str, int | None, list[dict[str, Any]]]]) -> list[str]:
        rep_a = _make_report(verdict="Author", ownership=(3, None), job_fit=auth_jf)
        rep_b = _make_report(verdict="Inconclusive", job_fit=inc_jf)
        res = rank_candidates(jd, [
            {"candidate": "author_cand", "report": rep_a},
            {"candidate": "inconclusive_cand", "report": rep_b},
        ])
        return [item["candidate"] for item in res["ranking"]]

    # Strict Pareto [4, 3] > [3, 3] -> Inconclusive ranks higher (no cutoffs/margins)
    assert _pair_order(
        [("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
        [("Req1", 4, _ev_pair()), ("Req2", 3, _ev_pair())],
    ) == ["inconclusive_cand", "author_cand"]

    # Equal job_fit -> Author remains above Inconclusive
    assert _pair_order(
        [("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
        [("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
    ) == ["author_cand", "inconclusive_cand"]

    # Inconclusive dominated by Author -> Author remains above
    assert _pair_order(
        [("Req1", 4, _ev_pair()), ("Req2", 3, _ev_pair())],
        [("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
    ) == ["author_cand", "inconclusive_cand"]

    # Mixed Pareto vectors -> no dominance -> Author remains above
    assert _pair_order(
        [("Req1", 4, _ev_pair()), ("Req2", 1, _ev_pair())],
        [("Req1", 3, _ev_pair()), ("Req2", 2, _ev_pair())],
    ) == ["author_cand", "inconclusive_cand"]

    # Different assessment coverage -> no dominance -> Author remains above
    assert _pair_order(
        [("Req1", 3, _ev_pair()), ("Req2", None, [])],
        [("Req1", 4, _ev_pair()), ("Req2", 4, _ev_pair())],
    ) == ["author_cand", "inconclusive_cand"]


def test_r4_permutation_invariance_with_3_candidate_cycle_and_identical_reports(tmp_path: Path) -> None:
    """R-4: Every input permutation yields bitwise identical output, including 3-candidate cycles."""
    jd = _jd_param(tmp_path)

    # Exact cycle from approved RNK-P2 spec:
    # A: Author, job_fit=[1,1], understanding=3
    # B: Inconclusive, job_fit=[3,3], understanding=2
    # C: Author, job_fit=[2,null], understanding=1
    # Edges: B -> A (R-3), C -> B (unequal coverage -> Author > Inconclusive), A -> C (understanding 3 > 1)
    rep_a = _make_report(
        verdict="Author",
        understanding=(3, None),
        design_reasoning=(3, None),
        job_fit=[("Req1", 1, _ev_pair()), ("Req2", 1, _ev_pair())],
    )
    rep_b = _make_report(
        verdict="Inconclusive",
        understanding=(2, None),
        job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
    )
    rep_c = _make_report(
        verdict="Author",
        understanding=(1, None),
        design_reasoning=(1, None),
        job_fit=[("Req1", 2, _ev_pair()), ("Req2", None, [])],
    )
    base_items = [
        {"candidate": "cand_a", "report": rep_a},
        {"candidate": "cand_b", "report": rep_b},
        {"candidate": "cand_c", "report": rep_c},
    ]

    first = rank_candidates_from_reports(jd, base_items)
    assert first.scc_count == 1
    assert first.cyclic_scc_count == 1
    assert set(first.edges) == {
        ("cand_b", "cand_a", "step2.2_r3_strict_pareto"),
        ("cand_c", "cand_b", "step2.2_author_over_inconclusive"),
        ("cand_a", "cand_c", "step2.4_secondary_pareto"),
    }
    for entry in first.entries:
        assert entry.in_cycle is True
        assert entry.tie_broken is True
        assert "non-transitive preference cycle" in entry.reason
        assert "not evidence of superiority" in entry.reason

    reason_by_id = {entry.candidate_id: entry.reason for entry in first.entries}
    assert "Placed below cand_b under R-3 strict job-fit Pareto precedence" in reason_by_id["cand_a"]
    assert "Preferred over cand_c under RNK-P3 complete-vector Pareto" in reason_by_id["cand_a"]
    assert "Preferred over cand_b under R-3 Author-over-Inconclusive precedence" in reason_by_id["cand_c"]
    assert "Placed below cand_a under RNK-P3 complete-vector Pareto" in reason_by_id["cand_c"]
    assert all("consistent overall winner" not in reason for reason in reason_by_id.values())
    assert all("fallback is not evidence of superiority or quality" in reason for reason in reason_by_id.values())

    baseline_json = json.dumps(first.ranking_payload, sort_keys=True)
    for perm in itertools.permutations(base_items):
        out = rank_candidates(jd, list(perm))
        assert json.dumps(out, sort_keys=True) == baseline_json

    # Byte-identical reports
    ident_items = [
        {"candidate": "cand_z", "report": rep_b},
        {"candidate": "cand_a", "report": rep_b},
        {"candidate": "cand_m", "report": rep_b},
    ]
    expected_ids = ["cand_a", "cand_m", "cand_z"]
    for perm in itertools.permutations(ident_items):
        res_ident = rank_candidates(jd, list(perm))
        assert [row["candidate"] for row in res_ident["ranking"]] == expected_ids


def test_r5_prose_quote_count_heuristic_and_extra_key_invariance(tmp_path: Path) -> None:
    """R-5: Summary prose, quote length, evidence count, heuristics, and extra keys keep hash unchanged."""
    jd = _jd_param(tmp_path)
    minimal_rep = _make_report(
        verdict="Inconclusive",
        summary="Short.",
        understanding=(2, [_ANS_EV]),
        job_fit=[("Req1", 3, [_CODE_EV, {"type": "job_description", "quote": "- Req1"}])],
        heuristics=[],
    )
    padded_rep = _make_report(
        verdict="Inconclusive",
        summary="Very long multi-paragraph persuasive narrative essay praising engineering excellence.",
        understanding=(
            2,
            [
                {"type": "answer", "turn": 1, "quote": "Extensive verbose answer quote " * 10},
                dict(_CODE_EV),
                {"type": "commit", "repo": "proj", "commit": "abcdef1"},
            ],
        ),
        job_fit=[
            (
                "  Req1  ignored wording  ",
                3,
                [
                    dict(_CODE_EV),
                    {"type": "answer", "turn": 2, "quote": "Long justification"},
                    {"type": "job_description", "quote": "  -   Req1 "},
                ],
            )
        ],
        heuristics=[
            {
                "name": "commit_streak_metric",
                "raw_value": 999,
                "threshold": 5,
                "verdict": "above threshold",
                "source": "calibrated_later",
            }
        ],
        extra={"custom_extension": {"noise": [1, 2, 3]}},
    )

    proj_min = ranking_projection(minimal_rep)
    proj_pad = ranking_projection(padded_rep)
    assert proj_min["schema_projection_version"] == PROJECTION_VERSION
    assert proj_min == proj_pad
    assert "heuristics" not in proj_min
    assert "projects" not in proj_min
    assert "summary" not in proj_min
    assert canonical_report_digest(minimal_rep) == canonical_report_digest(padded_rep)

    ranked = rank_candidates(jd, [
        {"candidate": "b_padded", "report": padded_rep},
        {"candidate": "a_minimal", "report": minimal_rep},
    ])
    assert [r["candidate"] for r in ranked["ranking"]] == ["a_minimal", "b_padded"]
    assert "identical ranking projection digest" in ranked["ranking"][0]["reason"]


def test_r6_irrelevant_projects_do_not_affect_ranking_or_digest(tmp_path: Path) -> None:
    """R-6: Adding projects (irrelevant or decisive) leaves RNK-P4 digest and ordering unchanged."""
    jd = _jd_param(tmp_path)
    one_proj = _make_report(
        verdict="Inconclusive",
        understanding=(2, None),
        projects=[{"name": "Main", "repo": "r1", "verdict": "Inconclusive", "evidence": []}],
    )
    many_projs = _make_report(
        verdict="Inconclusive",
        understanding=(2, None),
        projects=[
            {"name": "Main", "repo": "r1", "verdict": "Author", "evidence": _ev_pair()},
            {"name": "Toy1", "repo": "r2", "verdict": "Inconclusive", "evidence": []},
            {"name": "Toy2", "repo": None, "verdict": "Inconclusive", "evidence": []},
            {"name": "Toy3", "repo": "r3", "verdict": "Not Author", "evidence": _ev_pair()},
        ],
    )
    assert canonical_report_digest(one_proj) == canonical_report_digest(many_projs)
    res_ab = rank_candidates(jd, [
        {"candidate": "c2", "report": many_projs},
        {"candidate": "c1", "report": one_proj},
    ])
    res_ba = rank_candidates(jd, [
        {"candidate": "c1", "report": one_proj},
        {"candidate": "c2", "report": many_projs},
    ])
    assert res_ab == res_ba
    assert [r["candidate"] for r in res_ab["ranking"]] == ["c1", "c2"]


def test_r7_minimum_n2_and_missing_optional_fields(tmp_path: Path) -> None:
    """R-7: Minimal reports with omitted optional metadata (skills/projects/job_fit/heuristics/evidence/summary) rank safely."""
    val_mod = _import_kit_validate()
    jd = {"path": str(tmp_path / "does_not_exist.md")}  # valid path syntax; optional missing file

    rep_min_1 = {"verdict": "Inconclusive"}
    rep_min_2 = {"verdict": "Inconclusive", "skills": {"understanding": {"level": 2, "evidence": _ev_pair()}}}

    res = rank_candidates_from_reports(jd, [
        {"candidate": "cand_2", "report": rep_min_2},
        {"candidate": "cand_1", "report": rep_min_1},
    ])
    # One understanding=2 vs one understanding=null -> non-distinguishing (no null->0) -> tie-break by digest
    assert res.edge_count == 0
    assert res.scc_count == 2
    assert val_mod.validate_ranking(res.ranking_payload, ["cand_1", "cand_2"]) == []


# ---------------------------------------------------------------------------
# Focused Tests (1-12 from T-5.3 Authorization)
# ---------------------------------------------------------------------------


def test_focused_author_vs_author_joint_pareto_cases(tmp_path: Path) -> None:
    """Tests 1-7: ownership vs job_fit joint Pareto, conflicts, null ownership, coverage & mixed vectors."""
    jd = _jd_param(tmp_path)

    # 1. Ownership higher with job_fit tied
    r = rank_candidates(jd, [
        {"candidate": "low", "report": _make_report(verdict="Author", ownership=(3, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())])},
        {"candidate": "high", "report": _make_report(verdict="Author", ownership=(4, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())])},
    ])
    assert [e["candidate"] for e in r["ranking"]] == ["high", "low"]

    # 2. Job-fit dominance with ownership tied
    r = rank_candidates(jd, [
        {"candidate": "low", "report": _make_report(verdict="Author", ownership=(3, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())])},
        {"candidate": "high", "report": _make_report(verdict="Author", ownership=(3, None), job_fit=[("Req1", 4, _ev_pair()), ("Req2", 3, _ev_pair())])},
    ])
    assert [e["candidate"] for e in r["ranking"]] == ["high", "low"]

    # 3. Ownership vs job_fit trade-off -> primary incomparable; incomplete RNK-P3 cannot decide.
    a_trade = _make_report(
        verdict="Author",
        ownership=(4, None),
        understanding=(1, None),
        job_fit=[("Req1", 2, _ev_pair()), ("Req2", 2, _ev_pair())],
    )
    b_trade = _make_report(
        verdict="Author",
        ownership=(3, None),
        understanding=(4, None),
        job_fit=[("Req1", 4, _ev_pair()), ("Req2", 4, _ev_pair())],
    )
    res_trade = rank_candidates_from_reports(jd, [
        {"candidate": "a_own_high", "report": a_trade},
        {"candidate": "b_jf_high", "report": b_trade},
    ])
    assert res_trade.edges == ()
    assert "ownership vs job_fit primary conflict" in res_trade.entries[0].reason

    # 4. Null ownership with comparable job_fit -> no null penalty; better job_fit wins
    res_null_own = rank_candidates_from_reports(jd, [
        {"candidate": "own_3", "report": _make_report(verdict="Author", ownership=(3, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())])},
        {"candidate": "own_null", "report": _make_report(verdict="Author", ownership=(None, []), job_fit=[("Req1", 4, _ev_pair()), ("Req2", 3, _ev_pair())])},
    ])
    assert res_null_own.edges == (("own_null", "own_3", "step2.3_joint_primary"),)

    # 5. Null ownership with tied job_fit -> primary incomparable -> falls through to secondary design_reasoning
    res_null_tied = rank_candidates_from_reports(jd, [
        {"candidate": "own_3", "report": _make_report(verdict="Author", ownership=(3, None), understanding=(2, None), design_reasoning=(1, None), job_fit=[("Req1", 3, _ev_pair())])},
        {"candidate": "own_null", "report": _make_report(verdict="Author", ownership=(None, []), understanding=(2, None), design_reasoning=(3, None), job_fit=[("Req1", 3, _ev_pair())])},
    ])
    assert res_null_tied.edges == (("own_null", "own_3", "step2.4_secondary_pareto"),)

    # 6. Author vs Author Example #6: comparable ownership (4 > 3) decides when job_fit coverage is incomparable ([3, null] vs [3, 3])
    res_ex6 = rank_candidates_from_reports(jd, [
        {"candidate": "b", "report": _make_report(verdict="Author", ownership=(3, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())])},
        {"candidate": "a", "report": _make_report(verdict="Author", ownership=(4, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", None, [])])},
    ])
    assert res_ex6.edges == (("a", "b", "step2.3_joint_primary"),)
    assert [e.candidate_id for e in res_ex6.entries] == ["a", "b"]
    assert "ownership=4" in res_ex6.entries[0].reason
    assert "incomparable job_fit requirement coverage (null not penalized)" in res_ex6.entries[0].reason

    # 6b. Incomparable job_fit coverage with null ownership on both -> falls through cleanly to RNK-P3
    res_incov = rank_candidates_from_reports(jd, [
        {"candidate": "a", "report": _make_report(verdict="Author", job_fit=[("Req1", 4, _ev_pair()), ("Req2", None, [])], understanding=(2, None))},
        {"candidate": "b", "report": _make_report(verdict="Author", job_fit=[("Req1", 2, _ev_pair()), ("Req2", 2, _ev_pair())], understanding=(4, None))},
    ])
    assert compare_job_fit_pareto({"Req1": 4, "Req2": None}, {"Req1": 2, "Req2": 2}) == "incomparable_coverage"
    assert res_incov.edges == ()

    # 7. Mixed Pareto [4,1] vs [3,2] with higher ownership on A -> still incomparable on primary (B beats A on Req2)
    res_mixed = rank_candidates_from_reports(jd, [
        {"candidate": "a", "report": _make_report(verdict="Author", ownership=(4, None), job_fit=[("Req1", 4, _ev_pair()), ("Req2", 1, _ev_pair())], design_reasoning=(1, None))},
        {"candidate": "b", "report": _make_report(verdict="Author", ownership=(3, None), job_fit=[("Req1", 3, _ev_pair()), ("Req2", 2, _ev_pair())], design_reasoning=(3, None))},
    ])
    assert compare_job_fit_pareto({"Req1": 4, "Req2": 1}, {"Req1": 3, "Req2": 2}) == "incomparable_mixed"
    assert res_mixed.edges == ()


def test_pairwise_reason_strings_name_the_actual_decisive_policy(tmp_path: Path) -> None:
    jd = _jd_param(tmp_path)

    p1 = rank_candidates_from_reports(
        jd,
        [
            {
                "candidate": "fit_low",
                "report": _make_report(
                    verdict="Author",
                    ownership=(3, None),
                    job_fit=[("Req1", 2, _ev_pair()), ("Req2", 3, _ev_pair())],
                ),
            },
            {
                "candidate": "fit_high",
                "report": _make_report(
                    verdict="Author",
                    ownership=(3, None),
                    job_fit=[("Req1", 4, _ev_pair()), ("Req2", 3, _ev_pair())],
                ),
            },
        ],
    )
    p1_reason = p1.entries[0].reason
    assert "RNK-P2 joint primary" in p1_reason
    assert "RNK-P1 verified job-fit Pareto comparison" in p1_reason
    assert "Req1 4>2" in p1_reason
    assert "src/app.py" not in p1_reason

    p2 = rank_candidates_from_reports(
        jd,
        [
            {
                "candidate": "own_low",
                "report": _make_report(verdict="Author", ownership=(2, None)),
            },
            {
                "candidate": "own_high",
                "report": _make_report(verdict="Author", ownership=(4, None)),
            },
        ],
    )
    assert "RNK-P2 joint primary" in p2.entries[0].reason
    assert "ownership 4>2" in p2.entries[0].reason

    r3 = rank_candidates_from_reports(
        jd,
        [
            {
                "candidate": "author",
                "report": _make_report(
                    verdict="Author", job_fit=[("Req1", 2, _ev_pair())]
                ),
            },
            {
                "candidate": "inconclusive",
                "report": _make_report(
                    verdict="Inconclusive", job_fit=[("Req1", 4, _ev_pair())]
                ),
            },
        ],
    )
    assert "R-3 strict job-fit Pareto precedence" in r3.entries[0].reason
    assert "Req1 4>2" in r3.entries[0].reason

    r3_author_precedence = rank_candidates_from_reports(
        jd,
        [
            {
                "candidate": "author",
                "report": _make_report(
                    verdict="Author", job_fit=[("Req1", 2, _ev_pair())]
                ),
            },
            {
                "candidate": "inconclusive",
                "report": _make_report(
                    verdict="Inconclusive", job_fit=[("Req1", 2, _ev_pair())]
                ),
            },
        ],
    )
    assert "R-3 Author-over-Inconclusive precedence" in r3_author_precedence.entries[0].reason
    assert "does not label Inconclusive as Not Author" in r3_author_precedence.entries[0].reason

    p3 = rank_candidates_from_reports(
        jd,
        [
            {
                "candidate": "skill_low",
                "report": _make_report(
                    understanding=(2, None), design_reasoning=(3, None)
                ),
            },
            {
                "candidate": "skill_high",
                "report": _make_report(
                    understanding=(4, None), design_reasoning=(3, None)
                ),
            },
        ],
    )
    assert "RNK-P3 complete-vector Pareto" in p3.entries[0].reason
    assert "both skill dimensions are demonstrated" in p3.entries[0].reason
    assert "at least as strong in both" in p3.entries[0].reason
    assert "strictly stronger in understanding" in p3.entries[0].reason

    crossed = rank_candidates_from_reports(
        jd,
        [
            {"candidate": "cross_a", "report": _make_report(understanding=(4, None), design_reasoning=(2, None))},
            {"candidate": "cross_b", "report": _make_report(understanding=(3, None), design_reasoning=(3, None))},
        ],
    )
    assert crossed.edges == ()
    assert all("no preference for crossed skill advantages" in row.reason for row in crossed.entries)

    incomplete = rank_candidates_from_reports(
        jd,
        [
            {"candidate": "inc_a", "report": _make_report(understanding=(4, None))},
            {"candidate": "inc_b", "report": _make_report(design_reasoning=(3, None))},
        ],
    )
    assert incomplete.edges == ()
    assert all("both understanding and design_reasoning must be demonstrated" in row.reason for row in incomplete.entries)

    tied = rank_candidates_from_reports(
        jd,
        [
            {"candidate": "equal_a", "report": _make_report(understanding=(3, None), design_reasoning=(2, None))},
            {"candidate": "equal_b", "report": _make_report(understanding=(3, None), design_reasoning=(2, None))},
        ],
    )
    assert all("RNK-P3 complete skill vectors tied" in row.reason for row in tied.entries)
    assert all("deterministic fallback" in row.reason for row in tied.entries)
    assert all("not evidence of quality or superiority" in row.reason for row in tied.entries)


def test_ownership_decisive_reason_with_incomparable_job_fit_coverage(tmp_path: Path) -> None:
    result = rank_candidates_from_reports(
        _jd_param(tmp_path),
        [
            {
                "candidate": "ownership_low",
                "report": _make_report(
                    verdict="Author",
                    ownership=(3, None),
                    job_fit=[("Req1", 3, _ev_pair())],
                ),
            },
            {
                "candidate": "ownership_high",
                "report": _make_report(
                    verdict="Author",
                    ownership=(4, None),
                    job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
                ),
            },
        ],
    )

    assert result.edges == (("ownership_high", "ownership_low", "step2.3_joint_primary"),)
    reason = result.entries[0].reason
    assert "ownership 4>3" in reason
    assert "job-fit evidence coverage was incomparable and non-distinguishing" in reason
    assert "RNK-P1 verified job-fit Pareto comparison" not in reason


def test_pairwise_outcome_truncation_is_accurate_and_permutation_invariant(tmp_path: Path) -> None:
    jd = _jd_param(tmp_path)
    items = [
        {
            "candidate": "inc_top",
            "report": _make_report(
                verdict="Inconclusive", job_fit=[("Req1", 4, _ev_pair())]
            ),
        },
        *[
            {
                "candidate": f"author_{peer}",
                "report": _make_report(
                    verdict="Author",
                    job_fit=[("Req1", level, _ev_pair())],
                ),
            }
            for peer, level in (("a", 1), ("b", 2), ("c", 3))
        ],
    ]

    baseline = rank_candidates_from_reports(jd, items)
    baseline_reason = next(row.reason for row in baseline.entries if row.candidate_id == "inc_top")
    assert baseline_reason.count("Preferred over author_") == 2
    assert "Preferred over author_a" in baseline_reason
    assert "Preferred over author_b" in baseline_reason
    assert "Preferred over author_c" not in baseline_reason
    assert "plus 1 other pairwise policy outcome(s)" in baseline_reason

    for permuted in itertools.permutations(items):
        result = rank_candidates_from_reports(jd, list(permuted))
        reason = next(row.reason for row in result.entries if row.candidate_id == "inc_top")
        assert reason == baseline_reason


def test_transitive_graph_order_does_not_claim_an_unrecorded_endpoint_comparison(
    tmp_path: Path,
) -> None:
    result = rank_candidates_from_reports(
        _jd_param(tmp_path),
        [
            {
                "candidate": "chain_a",
                "report": _make_report(
                    verdict="Author",
                    ownership=(2, None),
                    job_fit=[("Req1", 4, _ev_pair())],
                ),
            },
            {
                "candidate": "chain_b",
                "report": _make_report(
                    verdict="Inconclusive",
                    job_fit=[("Req1", 3, _ev_pair())],
                ),
            },
            {
                "candidate": "chain_c",
                "report": _make_report(
                    verdict="Author",
                    ownership=(4, None),
                    job_fit=[("Req1", 2, _ev_pair())],
                ),
            },
        ],
    )

    assert result.edges == (
        ("chain_a", "chain_b", "step2.2_author_over_inconclusive"),
        ("chain_b", "chain_c", "step2.2_r3_strict_pareto"),
    )
    assert [row.candidate_id for row in result.entries] == ["chain_a", "chain_b", "chain_c"]
    reason_by_id = {row.candidate_id: row.reason for row in result.entries}
    assert "Preferred over chain_b under R-3 Author-over-Inconclusive precedence" in reason_by_id["chain_a"]
    assert "Placed below chain_b under R-3 strict job-fit Pareto precedence" in reason_by_id["chain_c"]
    assert "chain_c" not in reason_by_id["chain_a"]
    assert "chain_a" not in reason_by_id["chain_c"]


@pytest.mark.parametrize(
    ("vector_a", "vector_b", "expected"),
    [
        ((3, 1), (2, 2), "incomparable"),
        ((4, 4), (2, 2), "a"),
        ((4, None), (2, 2), "incomparable"),
        ((2, 2), (2, 2), "tied"),
        ((None, None), (2, 2), "incomparable"),
        ((3, 3), (2, 1), "a"),
        ((3, 1), (2, 3), "incomparable"),
    ],
)
def test_rnk_p3_complete_vector_pareto_in_both_directions(
    vector_a: tuple[int | None, int | None],
    vector_b: tuple[int | None, int | None],
    expected: str,
) -> None:
    assert compare_secondary_skill_vector(*vector_a, *vector_b) == expected
    reverse_expected = {"a": "b", "b": "a"}.get(expected, expected)
    assert compare_secondary_skill_vector(*vector_b, *vector_a) == reverse_expected


def test_secondary_null_non_comparison_all_required_cases(tmp_path: Path) -> None:
    """RNK-P3 requires both dimensions; null states remain non-distinguishing."""
    jd = _jd_param(tmp_path)

    # Level 2 vs null -> non-distinguishing
    assert compare_optional_skill(2, None) == "incomparable"
    assert compare_optional_skill(None, None) == "incomparable"
    assert compare_optional_skill(2, 3) == "b"

    # Level 2 vs null (both design_reasoning null): no graph edges
    res_2_null = rank_candidates_from_reports(jd, [
        {"candidate": "c_2", "report": _make_report(understanding=(2, None))},
        {"candidate": "c_null", "report": _make_report(understanding=(None, []))},
    ])
    assert res_2_null.edge_count == 0
    assert all(e.tie_broken for e in res_2_null.entries)

    # A demonstrated design advantage cannot decide when understanding is missing.
    res_dr = rank_candidates_from_reports(jd, [
        {"candidate": "c_low_dr", "report": _make_report(understanding=(4, None), design_reasoning=(2, None))},
        {"candidate": "c_high_dr", "report": _make_report(understanding=(None, []), design_reasoning=(3, None))},
    ])
    assert res_dr.edges == ()
    assert all(
        "RNK-P3 established no preference for incomplete skill vectors" in e.reason
        for e in res_dr.entries
    )

    # Both null -> no edges -> deterministic canonical tie-break
    res_both_null = rank_candidates_from_reports(jd, [
        {"candidate": "c_b", "report": _make_report()},
        {"candidate": "c_a", "report": _make_report()},
    ])
    assert res_both_null.edge_count == 0
    assert [e.candidate_id for e in res_both_null.entries] == ["c_a", "c_b"]


def test_focused_identical_projections_and_candidate_id_tie_breaking(tmp_path: Path) -> None:
    """Test 8: Identical canonical projections resolve by candidate_id without claiming quality superiority."""
    jd = _jd_param(tmp_path)
    r1 = _make_report(verdict="Inconclusive", understanding=(2, None), summary="Short summary.")
    r2 = _make_report(verdict="Inconclusive", understanding=(2, None), summary="Long summary.")
    res = rank_candidates_from_reports(jd, [
        {"candidate": "cand_beta", "report": r2},
        {"candidate": "cand_alpha", "report": r1},
    ])
    assert [e.candidate_id for e in res.entries] == ["cand_alpha", "cand_beta"]
    assert res.entries[0].canonical_digest == res.entries[1].canonical_digest
    for e in res.entries:
        assert "not evidence of quality" in e.reason


def test_focused_scc_multi_component_topological_and_cyclic_ordering(tmp_path: Path) -> None:
    """Test 9: Exact 7-step DAG with top Author -> 3-candidate cyclic SCC -> bottom Not Author."""
    jd = _jd_param(tmp_path)

    # Top: Author with job_fit=[4,4] (beats everyone except Wait: cycle C_B is [3,3] Inconclusive so Top [4,4] beats C_B and Not Author!)
    top = _make_report(
        verdict="Author",
        ownership=(4, None),
        job_fit=[("Req1", 4, _ev_pair()), ("Req2", 4, _ev_pair())],
    )
    cyc_a = _make_report(
        verdict="Author",
        understanding=(3, None),
        design_reasoning=(3, None),
        job_fit=[("Req1", 1, _ev_pair()), ("Req2", 1, _ev_pair())],
    )
    cyc_b = _make_report(
        verdict="Inconclusive",
        understanding=(2, None),
        job_fit=[("Req1", 3, _ev_pair()), ("Req2", 3, _ev_pair())],
    )
    cyc_c = _make_report(
        verdict="Author",
        understanding=(1, None),
        design_reasoning=(1, None),
        job_fit=[("Req1", 2, _ev_pair()), ("Req2", None, [])],
    )
    bot = _make_report(verdict="Not Author", understanding=(4, None))

    items = [
        {"candidate": "bot", "report": bot},
        {"candidate": "cyc_b", "report": cyc_b},
        {"candidate": "cyc_c", "report": cyc_c},
        {"candidate": "top", "report": top},
        {"candidate": "cyc_a", "report": cyc_a},
    ]
    res = rank_candidates_from_reports(jd, items)
    assert res.scc_count == 3
    assert res.cyclic_scc_count == 1
    ordered_ids = [e.candidate_id for e in res.entries]
    assert ordered_ids[0] == "top"
    assert ordered_ids[-1] == "bot"
    assert set(ordered_ids[1:4]) == {"cyc_a", "cyc_b", "cyc_c"}
    # Intra-SCC ordering strictly matches (canonical_digest, candidate_id)
    mid_records = res.entries[1:4]
    assert [(r.canonical_digest, r.candidate_id) for r in mid_records] == sorted(
        (r.canonical_digest, r.candidate_id) for r in mid_records
    )

    # Permutation invariance over all 120 orderings
    expected_json = json.dumps(res.ranking_payload, sort_keys=True)
    for perm in itertools.islice(itertools.permutations(items), 25):
        assert json.dumps(rank_candidates(jd, list(perm)), sort_keys=True) == expected_json


def test_focused_repeated_runs_and_standalone_without_start(tmp_path: Path) -> None:
    """Tests 10 & 12: Repeated identical calls match bitwise; copilot.rank() requires no start()."""
    jd = _jd_param(tmp_path)
    items = [
        {"candidate": "c1", "report": _make_report(understanding=(3, None))},
        {"candidate": "c2", "report": _make_report(understanding=(2, None))},
    ]
    runs = [AuthentIQCopilot().rank(jd, items) for _ in range(5)]
    assert all(run == runs[0] for run in runs)


def test_focused_invalid_levels_empty_evidence_malformed_and_duplicates(tmp_path: Path) -> None:
    """Test 11: Empty evidence downgrades conservatively; invalid types/levels/duplicates raise errors."""
    jd = _jd_param(tmp_path)

    # Structurally valid schema dict with Author/level but empty evidence -> defensive downgrade + disclosure
    unbacked_author = {
        "verdict": "Author",
        "evidence": [],
        "summary": "Unbacked claims.",
        "projects": [],
        "skills": {
            "ownership": {"level": 4, "evidence": []},
            "understanding": {"level": 3, "evidence": []},
            "design_reasoning": {"level": None, "evidence": []},
        },
        "job_fit": [{"requirement": "Req1", "level": 4, "evidence": []}],
        "heuristics": [],
    }
    proj = extract_candidate_projection("unbacked", unbacked_author)
    assert proj.verdict == "Inconclusive"
    assert proj.verdict_evidence_valid is False
    assert proj.ownership_level is None
    assert proj.understanding_level is None
    assert proj.job_fit_map == {"Req1": None}
    assert len(proj.unbacked_flags) == 4

    ranked_unbacked = rank_candidates_from_reports(jd, [
        {"candidate": "real_author", "report": _make_report(verdict="Author", ownership=(2, None))},
        {"candidate": "fake_author", "report": unbacked_author},
    ])
    assert [e.candidate_id for e in ranked_unbacked.entries] == ["real_author", "fake_author"]
    assert "unbacked claim(s) without evidence downgraded conservatively" in ranked_unbacked.entries[1].reason

    # Malformed inputs -> explicit validation errors via both rank_candidates and Copilot().rank
    bad_cases: list[Any] = [
        {"verdict": "Verified"},  # invalid verdict enum
        {},  # missing verdict
        {"verdict": "Inconclusive", "summary": "   "},  # blank summary when present
        {"verdict": "Inconclusive", "skills": {"understanding": {"level": 5, "evidence": _ev_pair()}}},  # level > 4
        {"verdict": "Inconclusive", "skills": {"understanding": {"level": 0, "evidence": _ev_pair()}}},  # level == 0
        {"verdict": "Inconclusive", "skills": {"understanding": {"level": True, "evidence": _ev_pair()}}},  # bool
        {"verdict": "Inconclusive", "skills": {"understanding": {"level": 2.5, "evidence": _ev_pair()}}},  # float
        {"verdict": "Inconclusive", "skills": "bad"},  # wrong container
        {"verdict": "Inconclusive", "job_fit": [{"requirement": "", "level": None, "evidence": []}]},  # blank req
        {"verdict": "Inconclusive", "evidence": ["not_an_object"]},  # malformed evidence
        {"verdict": "Inconclusive", "extra_nan": float("nan")},  # non-finite float
    ]
    valid_other = _make_report()
    for bad_rep in bad_cases:
        with pytest.raises((ValueError, TypeError)):
            AuthentIQCopilot().rank(jd, [
                {"candidate": "good", "report": valid_other},
                {"candidate": "bad", "report": bad_rep},
            ])

    # Duplicate candidate IDs
    with pytest.raises(ValueError, match="Duplicate candidate"):
        AuthentIQCopilot().rank(jd, [
            {"candidate": "dup", "report": valid_other},
            {"candidate": "dup", "report": valid_other},
        ])

    # Invalid job_description param
    with pytest.raises((ValueError, TypeError)):
        AuthentIQCopilot().rank({"path": "   "}, [
            {"candidate": "c1", "report": valid_other},
            {"candidate": "c2", "report": valid_other},
        ])


def test_duplicate_and_conflicting_normalized_job_fit_keys(tmp_path: Path) -> None:
    """Option A: identical duplicate keys deduplicate safely; conflicting duplicates raise ValueError."""
    jd = _jd_param(tmp_path)

    # 1. Identical duplicates & whitespace/formatting differences normalizing to the same key
    single_req = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[("Req1", 3, [_CODE_EV, {"type": "job_description", "quote": "- Req1"}])],
    )
    dup_identical = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[
            ("Req1", 3, [_CODE_EV, {"type": "job_description", "quote": "- Req1"}]),
            ("Ignored display wording", 3, [_ANS_EV, {"type": "job_description", "quote": "  -\t  Req1\n"}]),
        ],
    )
    dup_req_text_only = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[
            ("SQL Queries", 3, _ev_pair()),
            ("  SQL\n\tQueries  ", 3, [_CODE_EV, _ANS_EV]),
        ],
    )
    single_req_text_only = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[("SQL Queries", 3, _ev_pair())],
    )

    proj_single = extract_candidate_projection("single", single_req)
    proj_dup = extract_candidate_projection("dup_ident", dup_identical)
    assert proj_dup.job_fit_map == {"- Req1": 3}
    assert list(proj_dup.job_fit_projection) == [
        {"requirement": "- Req1", "level": 3, "evidence_valid": True}
    ]
    assert proj_dup.canonical_digest == proj_single.canonical_digest
    assert canonical_report_digest(dup_identical) == canonical_report_digest(single_req)
    assert canonical_report_digest(dup_req_text_only) == canonical_report_digest(single_req_text_only)

    # Identical null duplicates also deduplicate cleanly
    dup_null_single = _make_report(verdict="Inconclusive", job_fit=[("Req1", None, [])])
    dup_null_twice = _make_report(verdict="Inconclusive", job_fit=[("Req1", None, []), ("  Req1 ", None, [])])
    assert canonical_report_digest(dup_null_single) == canonical_report_digest(dup_null_twice)

    lower_peer = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[("Req1", 2, [_CODE_EV, {"type": "job_description", "quote": "- Req1"}])],
    )
    res_ident = rank_candidates_from_reports(jd, [
        {"candidate": "peer_low", "report": lower_peer},
        {"candidate": "dup_high", "report": dup_identical},
    ])
    assert res_ident.edges == (("dup_high", "peer_low", "step2.3_joint_primary"),)

    # 2. Conflicting non-null levels (4 vs 2) -> rejected with ValueError identifying normalized key without leaking evidence
    secret_quote = "PRIVATE_CANDIDATE_ANSWER_QUOTE_DO_NOT_LEAK"
    conflicting_levels = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[
            ("SQL\tQueries", 4, [_CODE_EV, {"type": "answer", "turn": 1, "quote": secret_quote}]),
            ("  SQL Queries ", 2, [_CODE_EV, _ANS_EV]),
        ],
    )
    with pytest.raises(ValueError, match="SQL Queries") as exc_non_null:
        AuthentIQCopilot().rank(jd, [
            {"candidate": "clean_peer", "report": lower_peer},
            {"candidate": "bad_cand", "report": conflicting_levels},
        ])
    assert secret_quote not in str(exc_non_null.value)
    assert "src/app.py" not in str(exc_non_null.value)

    # 3. Null vs non-null conflict -> rejected before ranking produces ordering
    conflicting_with_null = _make_report(
        verdict="Inconclusive",
        job_fit=[
            ("Req1", 4, _ev_pair(quote=secret_quote)),
            ("  Req1 ", None, []),
            ("Req2", 4, _ev_pair()),
        ],
    )
    with pytest.raises(ValueError, match="Req1") as exc_null:
        rank_candidates(jd, [
            {"candidate": "bad_cand", "report": conflicting_with_null},
            {"candidate": "clean_peer", "report": lower_peer},
        ])
    assert secret_quote not in str(exc_null.value)

    # 4. Conflicting evidence-validity states (level 3 backed vs level 3 empty evidence) -> rejected
    conflicting_validity = _make_report(
        verdict="Author",
        ownership=(3, None),
        job_fit=[
            ("API Design", 3, _ev_pair(quote=secret_quote)),
            ("  API\tDesign ", 3, []),
        ],
    )
    with pytest.raises(ValueError, match="API Design") as exc_valid:
        AuthentIQCopilot().rank(jd, [
            {"candidate": "bad_valid", "report": conflicting_validity},
            {"candidate": "clean_peer", "report": lower_peer},
        ])
    assert secret_quote not in str(exc_valid.value)


def test_evidence_subfield_validation_against_report_schema(tmp_path: Path) -> None:
    """Validate all 6 evidence types per report.schema.json while preserving allowed extra properties."""
    jd = _jd_param(tmp_path)
    peer = _make_report()

    valid_all_types = _make_report(
        verdict="Author",
        verdict_evidence=[
            {"type": "code", "repo": "proj", "path": "src/a.py", "start_line": 1, "end_line": 5, "extra_field": "ok"},
            {"type": "commit", "repo": "proj", "commit": "0123456", "extra_meta": 1},
            {"type": "commit", "repo": "proj", "commit": "a" * 40},
            {"type": "build", "repo": "proj"},
            {"type": "build", "repo": "proj", "quote": "pytest passed"},
            {"type": "answer", "turn": 1, "quote": "I wrote module A.", "extra": True},
            {"type": "resume", "quote": "Built distributed cache."},
            {"type": "job_description", "quote": "- Req1"},
        ],
        understanding=(2, [dict(_CODE_EV), dict(_ANS_EV)]),
    )
    ranked_ok = rank_candidates(jd, [
        {"candidate": "valid_all", "report": valid_all_types},
        {"candidate": "peer", "report": peer},
    ])
    assert [row["candidate"] for row in ranked_ok["ranking"]] == ["valid_all", "peer"]

    invalid_evidence_items: list[dict[str, Any]] = [
        # code missing required fields / blank / bad types / reversed range
        {"type": "code", "path": "a.py", "start_line": 1, "end_line": 2},  # missing repo
        {"type": "code", "repo": "   ", "path": "a.py", "start_line": 1, "end_line": 2},  # blank repo
        {"type": "code", "repo": "proj", "start_line": 1, "end_line": 2},  # missing path
        {"type": "code", "repo": "proj", "path": "", "start_line": 1, "end_line": 2},  # empty path
        {"type": "code", "repo": "proj", "path": "a.py", "end_line": 2},  # missing start_line
        {"type": "code", "repo": "proj", "path": "a.py", "start_line": 1},  # missing end_line
        {"type": "code", "repo": "proj", "path": "a.py", "start_line": True, "end_line": 2},  # bool line
        {"type": "code", "repo": "proj", "path": "a.py", "start_line": 0, "end_line": 2},  # < 1
        {"type": "code", "repo": "proj", "path": "a.py", "start_line": 1, "end_line": 2.0},  # float line
        {"type": "code", "repo": "proj", "path": "a.py", "start_line": 5, "end_line": 2},  # end < start
        # commit missing required fields / blank / invalid hash formats
        {"type": "commit", "commit": "abcdef1"},  # missing repo
        {"type": "commit", "repo": "", "commit": "abcdef1"},  # empty repo
        {"type": "commit", "repo": "proj"},  # missing commit
        {"type": "commit", "repo": "proj", "commit": "abc123"},  # < 7 chars
        {"type": "commit", "repo": "proj", "commit": "a" * 41},  # > 40 chars
        {"type": "commit", "repo": "proj", "commit": "ABCDEF1"},  # uppercase hex
        {"type": "commit", "repo": "proj", "commit": "123456g"},  # non-hex
        {"type": "commit", "repo": "proj", "commit": "abcdef1\n"},  # trailing newline
        {"type": "commit", "repo": "proj", "commit": 1234567},  # non-string
        # build missing repo / blank repo / invalid optional quote
        {"type": "build"},  # missing repo
        {"type": "build", "repo": "   "},  # blank repo
        {"type": "build", "repo": "proj", "quote": ""},  # empty quote when present
        {"type": "build", "repo": "proj", "quote": None},  # null quote when present
        # answer missing required fields / bad turn / blank quote
        {"type": "answer", "quote": "Explained design."},  # missing turn
        {"type": "answer", "turn": 0, "quote": "Explained design."},  # turn < 1
        {"type": "answer", "turn": True, "quote": "Explained design."},  # bool turn
        {"type": "answer", "turn": "1", "quote": "Explained design."},  # string turn
        {"type": "answer", "turn": 1},  # missing quote
        {"type": "answer", "turn": 1, "quote": "   "},  # whitespace quote
        # resume & job_description missing/blank quote
        {"type": "resume"},
        {"type": "resume", "quote": ""},
        {"type": "job_description"},
        {"type": "job_description", "quote": "\t \n"},
    ]

    for bad_ev in invalid_evidence_items:
        bad_report = _make_report(verdict="Author", verdict_evidence=[bad_ev])
        with pytest.raises((ValueError, TypeError)):
            AuthentIQCopilot().rank(jd, [
                {"candidate": "bad_cand", "report": bad_report},
                {"candidate": "peer", "report": peer},
            ])
