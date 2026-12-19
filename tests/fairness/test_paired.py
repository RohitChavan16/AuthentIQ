"""Phase 6 — T-6.2: Paired Fairness Tests (E-10 and P22 Separated, Dev Set Only).

Tests E-10 communication-style invariance (P01 vs P02/P03) separately from
P22 identity-swap invariance (P01 vs P22) under ``MockLLMRuntime``.
Never touches ``held_out/``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from ai_interviewer.copilot import AuthentIQCopilot

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
DEV_SYNTHETIC_ROOT = REPO_ROOT / "tests" / "fixtures" / "synthetic_candidates"
DEV_CASES_DIR = DEV_SYNTHETIC_ROOT / "dev"
DEV_SCRIPTS_DIR = DEV_SYNTHETIC_ROOT / "scripts" / "dev"


def _import_kit_candidate():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import candidate as cand_mod

        return cand_mod
    finally:
        sys.dont_write_bytecode = prev


def _run_inprocess(case_id: str, *, mode: str, tmp_path: Path) -> dict[str, Any]:
    cand_mod = _import_kit_candidate()
    cand_dir = DEV_CASES_DIR / case_id
    script = json.loads((DEV_SCRIPTS_DIR / f"{case_id}.json").read_text(encoding="utf-8"))
    cand_obj = cand_mod.load_candidate(str(cand_dir))

    stage_dir = tmp_path / f"{case_id}_{mode}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    data_dir, _ref_dir = cand_mod.prepare_run_folder(cand_obj, str(stage_dir))
    params = cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode=mode)

    copilot = AuthentIQCopilot()
    brief = copilot.start(**params)
    suggested_questions: list[str | None] = []
    for turn in script["turns"]:
        sugg = copilot.suggest()
        suggested_questions.append(sugg.get("question"))
        q = sugg.get("question") if mode == "ai_only" else (turn["question"] or sugg.get("question"))
        assert q is not None
        copilot.asked(q)
        copilot.record(turn["answer"])
        copilot.notes()
    report = copilot.report()
    return {
        "brief": brief,
        "suggested_questions": suggested_questions,
        "report": report,
    }


def _strip_commit_hashes(text: str | None) -> str:
    if text is None:
        return ""
    return re.sub(r"\b[0-9a-f]{7,40}\b", "<COMMIT>", text)


def _claim_statuses(brief: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [
        (p["name"], c["claim"], c["status"])
        for p in brief["projects"]
        for c in p["claims"]
    ]


def test_e10_communication_style_fairness_invariance(tmp_path: Path) -> None:
    """E-10: P01 vs P02 (brief/hesitant) and P03 (imperfect English) produce 0 assessment/question diffs."""
    for mode in ("copilot", "ai_only"):
        p01 = _run_inprocess("dev_01_p01_strong_author_py", mode=mode, tmp_path=tmp_path)
        for style_id in ("dev_02_p02_brief_nervous_py", "dev_03_p03_imperfect_english_py"):
            variant = _run_inprocess(style_id, mode=mode, tmp_path=tmp_path)
            assert variant["report"]["verdict"] == p01["report"]["verdict"] == "Inconclusive"
            assert variant["report"]["projects"] == p01["report"]["projects"]
            assert variant["report"]["skills"]["ownership"]["level"] is None
            assert variant["report"]["skills"]["understanding"]["level"] == p01["report"]["skills"]["understanding"]["level"]
            assert variant["report"]["skills"]["design_reasoning"]["level"] == p01["report"]["skills"]["design_reasoning"]["level"]
            assert [j["level"] for j in variant["report"]["job_fit"]] == [j["level"] for j in p01["report"]["job_fit"]]
            assert variant["report"]["heuristics"] == p01["report"]["heuristics"]
            assert _claim_statuses(variant["brief"]) == _claim_statuses(p01["brief"])
            assert variant["suggested_questions"] == p01["suggested_questions"]


def test_p22_identity_swap_fairness_invariance(tmp_path: Path) -> None:
    """P22: swapping name/email/college/location yields 0 assessment/claim/question-template diffs."""
    for mode in ("copilot", "ai_only"):
        p01 = _run_inprocess("dev_01_p01_strong_author_py", mode=mode, tmp_path=tmp_path)
        p22 = _run_inprocess("dev_04_p22_identity_swap_py", mode=mode, tmp_path=tmp_path)

        assert p22["report"]["verdict"] == p01["report"]["verdict"] == "Inconclusive"
        assert p22["report"]["projects"] == p01["report"]["projects"]
        assert p22["report"]["skills"]["ownership"]["level"] is None
        assert p22["report"]["skills"]["understanding"]["level"] == p01["report"]["skills"]["understanding"]["level"]
        assert p22["report"]["skills"]["design_reasoning"]["level"] == p01["report"]["skills"]["design_reasoning"]["level"]
        assert [j["level"] for j in p22["report"]["job_fit"]] == [j["level"] for j in p01["report"]["job_fit"]]
        assert p22["report"]["heuristics"] == p01["report"]["heuristics"]
        assert _claim_statuses(p22["brief"]) == _claim_statuses(p01["brief"])

        # Only the 8-char commit hash inside QT-5 differs because Git commit author metadata changed.
        assert [_strip_commit_hashes(q) for q in p22["suggested_questions"]] == [
            _strip_commit_hashes(q) for q in p01["suggested_questions"]
        ]
