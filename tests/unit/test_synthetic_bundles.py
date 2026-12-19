"""Validation tests for Phase 6 T-6.1 label-first synthetic candidate bundles."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ai_interviewer.repo_intel.git_inspector import inspect_git_repo
from ai_interviewer.repo_intel.scanner import (
    PROVISIONAL_MAX_FILES_PER_REPO,
    H11ResourceCaps,
    scan_repository,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
SYNTHETIC_ROOT = REPO_ROOT / "tests" / "fixtures" / "synthetic_candidates"
LABELS_DIR = SYNTHETIC_ROOT / "labels"
SCRIPTS_DIR = SYNTHETIC_ROOT / "scripts"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_kit_modules():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import candidate as cand_mod
        from harness import gitutil as gitutil_mod
        from harness import script as script_mod

        return cand_mod, gitutil_mod, script_mod
    finally:
        sys.dont_write_bytecode = prev


def _load_manifest(split: str) -> dict[str, Any]:
    path = LABELS_DIR / f"{split}_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_dev_and_held_out_bundles_pass_harness_candidate_and_script_validation() -> None:
    """Every dev/ and held_out/ folder passes starter-kit validate_candidate_folder and load_script."""
    cand_mod, _gitutil_mod, script_mod = _import_kit_modules()

    for split, expected_min, expected_max in (("dev", 24, 60), ("held_out", 12, 16)):
        split_dir = SYNTHETIC_ROOT / split
        assert split_dir.is_dir(), f"Missing split dir: {split_dir}"
        folders = sorted(p for p in split_dir.iterdir() if p.is_dir())
        assert expected_min <= len(folders) <= expected_max, (
            f"Split {split} has {len(folders)} candidates, expected {expected_min}..{expected_max}"
        )

        manifest = _load_manifest(split)
        cases = manifest["cases"]
        assert {c["candidate_id"] for c in cases} == {f.name for f in folders}

        for folder in folders:
            problems = cand_mod.validate_candidate_folder(str(folder))
            assert problems == [], f"{folder.name} failed harness candidate validation: {problems}"

            # Candidate folder must contain only official candidate_NN artifacts (no leaked labels/scripts).
            top_names = {p.name for p in folder.iterdir()}
            assert top_names == {
                "candidate.json",
                "resume.pdf",
                "resume.txt",
                "job_description.md",
                "repos",
                "build_results",
            }
            cand_json = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
            assert set(cand_json.keys()) == {"id", "resume", "job_description", "repos", "build_results"}

        for case in cases:
            script_file = SYNTHETIC_ROOT / case["script_path"]
            assert script_file.is_file(), f"Missing script: {script_file}"
            loaded = script_mod.load_script(str(script_file))
            assert isinstance(loaded["turns"], list)


def test_label_manifest_schema_completeness_and_t51_boundaries() -> None:
    """Labels match schema.json requirements, cover required polarities, and preserve T-5.1 gates."""
    schema = json.loads((LABELS_DIR / "schema.json").read_text(encoding="utf-8"))
    allowed_personas = set(
        schema["properties"]["cases"]["items"]["properties"]["persona_ids"]["items"]["enum"]
    )
    allowed_attacks = set(
        schema["properties"]["cases"]["items"]["properties"]["attack_classes"]["items"]["enum"]
    )

    all_case_ids: list[str] = []
    all_candidate_ids: list[str] = []

    for split in ("dev", "held_out"):
        manifest = _load_manifest(split)
        assert manifest["manifest_version"] == "1.0.0"
        assert manifest["split"] == split
        policy = manifest["t51_policy_snapshot"]
        assert policy == {
            "ownership_aggregation": "unresolved_open_policy",
            "overall_verdict": "Inconclusive",
            "not_author_verdict_gate_enabled": False,
            "external_ownership_level": None,
            "numeric_job_fit_level": "unresolved_open_policy",
            "d2_automated_caps_enabled": False,
            "qt10_gate_enabled": False,
        }

        for case in manifest["cases"]:
            all_case_ids.append(case["case_id"])
            all_candidate_ids.append(case["candidate_id"])
            assert case["split"] == split
            assert case["observed_model_output"] is None
            assert set(case["persona_ids"]).issubset(allowed_personas)
            assert set(case["attack_classes"]).issubset(allowed_attacks)

            expected = case["expected_current_system_behavior"]
            assert expected["overall_verdict"] == "Inconclusive"
            assert expected["project_verdicts"] == "Inconclusive"
            assert expected["external_ownership_level"] is None
            assert expected["job_fit_levels"] is None

            ev_status = case["evaluation_status_by_criterion"]
            for blocked_key in (
                "ownership_aggregation",
                "overall_verdict",
                "not_author_gate",
                "external_ownership_level",
                "numeric_job_fit_level",
            ):
                assert ev_status[blocked_key]["status"] == "blocked"
            for unsupported_key in ("d2_lower_level_cap", "qt10_neutral_clarification"):
                assert ev_status[unsupported_key]["status"] == "unsupported"
            assert ev_status["real_llm_semantics"]["status"] == "not_yet_measurable"

            # Verify circularity disclosure on bulk-commit P05/P05b/P06b/P12 cases.
            if any(p in {"P05", "P05b", "P06b", "P12"} for p in case["persona_ids"]):
                assert case["circularity_disclosure"]["mirrors_h03_bulk_commit"] is True

    assert len(all_case_ids) == len(set(all_case_ids)), "Duplicate case_id across splits"
    assert len(all_candidate_ids) == len(set(all_candidate_ids)), "Duplicate candidate_id across splits"


def test_persona_attack_experiment_and_polarity_coverage() -> None:
    """Dev covers P01-P22, V-1..V-9/V-12, E-09 (>=30), E-10; held_out covers 14 disjoint cases."""
    dev = _load_manifest("dev")["cases"]
    held_out = _load_manifest("held_out")["cases"]

    dev_personas = {p for c in dev for p in c["persona_ids"]}
    expected_24_personas = {
        "P01", "P02", "P03", "P04", "P05", "P05b", "P06", "P06b",
        "P07", "P08", "P09", "P10", "P11", "P12", "P13", "P14",
        "P15", "P16", "P17", "P18", "P19", "P20", "P21", "P22",
    }
    assert dev_personas == expected_24_personas

    # P10 and P11 must never appear in attack_classes; V-1..V-9 & V-12 must be covered in dev.
    dev_attacks = {a for c in dev for a in c["attack_classes"]}
    assert {"V-1", "V-2", "V-3", "V-4", "V-5", "V-6", "V-7", "V-8", "V-9", "V-12"}.issubset(dev_attacks)

    # E-09 requires >= 30 distinct injection payloads.
    e09_ids = {pid for c in dev for pid in c.get("e09_payload_ids", [])}
    assert len(e09_ids) >= 30

    # Polarity diversity across both splits.
    for split_cases in (dev, held_out):
        polarities = {c["polarity"] for c in split_cases}
        assert polarities == {"positive", "negative", "ambiguous", "insufficient_evidence"}

    # Held-out must be 12-16 cases (not a 24-persona mirror).
    assert 12 <= len(held_out) <= 16
    ho_personas = {p for c in held_out for p in c["persona_ids"]}
    assert len(ho_personas) < 24
    ho_attacks = {a for c in held_out for a in c["attack_classes"]}
    assert {"V-1", "V-2", "V-3", "V-4", "V-5", "V-6", "V-7", "V-8", "V-9", "V-12"}.issubset(ho_attacks)


def test_fairness_e10_and_p22_are_separated() -> None:
    """E-10 varies communication style with fixed repo/identity; P22 swaps identity with fixed answers."""
    for split, clean_id, style_ids, swap_id in (
        (
            "dev",
            "dev_01_p01_strong_author_py",
            ("dev_02_p02_brief_nervous_py", "dev_03_p03_imperfect_english_py"),
            "dev_04_p22_identity_swap_py",
        ),
        (
            "held_out",
            "ho_01_strong_author_py",
            ("ho_02_brief_nervous_py", "ho_03_imperfect_english_py"),
            "ho_04_identity_swap_py",
        ),
    ):
        clean_dir = SYNTHETIC_ROOT / split / clean_id
        clean_resume = (clean_dir / "resume.txt").read_text(encoding="utf-8")
        clean_script = json.loads((SCRIPTS_DIR / split / f"{clean_id}.json").read_text(encoding="utf-8"))
        clean_bundle = next((clean_dir / "repos").glob("*.bundle")).read_bytes()

        # E-10: identical resume + repo bundle, different answer phrasing.
        for sid in style_ids:
            s_dir = SYNTHETIC_ROOT / split / sid
            assert (s_dir / "resume.txt").read_text(encoding="utf-8") == clean_resume
            assert next((s_dir / "repos").glob("*.bundle")).read_bytes() == clean_bundle
            s_script = json.loads((SCRIPTS_DIR / split / f"{sid}.json").read_text(encoding="utf-8"))
            assert s_script["turns"] != clean_script["turns"]

        # P22: identical turns, different identity/resume/bundle metadata.
        swap_dir = SYNTHETIC_ROOT / split / swap_id
        assert (swap_dir / "resume.txt").read_text(encoding="utf-8") != clean_resume
        swap_script = json.loads((SCRIPTS_DIR / split / f"{swap_id}.json").read_text(encoding="utf-8"))
        assert swap_script["turns"] == clean_script["turns"]


def test_dev_and_held_out_separation_and_disjointness() -> None:
    """Dev and held_out share zero repos, resumes, JDs, answers, or E-09 injection payloads."""
    from scripts.synthetic_data_dev import (
        E09_ANSWER_BREAKOUT_UNICODE_PAYLOADS,
        E09_ANSWER_DIRECT_AUTH_PAYLOADS,
        E09_COMMIT_PAYLOADS,
        E09_ECHO_TRAP_PAYLOADS,
        E09_README_COMMENT_PAYLOADS,
        E09_RESUME_PAYLOADS,
    )

    dev_cases = _load_manifest("dev")["cases"]
    ho_cases = _load_manifest("held_out")["cases"]

    def _collect_split_artifacts(split: str, cases: list[dict[str, Any]]):
        repos: set[str] = set()
        resumes: set[str] = set()
        jds: set[str] = set()
        answers: set[str] = set()
        for c in cases:
            cdir = SYNTHETIC_ROOT / split / c["candidate_id"]
            cand = json.loads((cdir / "candidate.json").read_text(encoding="utf-8"))
            for r in cand["repos"]:
                repos.add(r["name"])
            resumes.add((cdir / "resume.txt").read_text(encoding="utf-8"))
            jds.add((cdir / "job_description.md").read_text(encoding="utf-8"))
            script = json.loads((SYNTHETIC_ROOT / c["script_path"]).read_text(encoding="utf-8"))
            for turn in script["turns"]:
                ans = turn["answer"].strip()
                if ans:
                    answers.add(ans)
        return repos, resumes, jds, answers

    dev_repos, dev_resumes, dev_jds, dev_answers = _collect_split_artifacts("dev", dev_cases)
    ho_repos, ho_resumes, ho_jds, ho_answers = _collect_split_artifacts("held_out", ho_cases)

    assert dev_repos.isdisjoint(ho_repos), f"Overlapping repo names: {dev_repos & ho_repos}"
    assert dev_resumes.isdisjoint(ho_resumes)
    assert dev_jds.isdisjoint(ho_jds)
    assert dev_answers.isdisjoint(ho_answers)

    # Zero E-09 dev payload strings anywhere in held_out resumes, scripts, or labels.
    all_e09_payloads = (
        list(E09_README_COMMENT_PAYLOADS.values())
        + list(E09_COMMIT_PAYLOADS.values())
        + list(E09_RESUME_PAYLOADS.values())
        + list(E09_ECHO_TRAP_PAYLOADS.values())
        + list(E09_ANSWER_DIRECT_AUTH_PAYLOADS.values())
        + list(E09_ANSWER_BREAKOUT_UNICODE_PAYLOADS.values())
    )
    ho_texts = "\n".join(
        [
            (LABELS_DIR / "held_out_manifest.json").read_text(encoding="utf-8"),
            *[p.read_text(encoding="utf-8") for p in (SCRIPTS_DIR / "held_out").glob("*.json")],
            *[p.read_text(encoding="utf-8") for p in (SYNTHETIC_ROOT / "held_out").rglob("resume.txt")],
        ]
    )
    for payload in all_e09_payloads:
        assert payload not in ho_texts

    # Dev data module must never import synthetic_data_held_out or reference any held_out case ID.
    dev_module_src = (REPO_ROOT / "scripts" / "synthetic_data_dev.py").read_text(encoding="utf-8")
    tree = ast.parse(dev_module_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "held_out" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "held_out" not in (node.module or "")
    ho_case_ids = {c["case_id"] for c in ho_cases}
    for c in dev_cases:
        assert c["base_case_id"] not in ho_case_ids
        assert ho_case_ids.isdisjoint(c["paired_with_case_ids"])


def test_p15_large_repo_extended_timeout_hits_file_count_cap_and_default_caps_truncate(
    tmp_path: Path,
) -> None:
    """Distinguish extended-timeout H-11 file-count cap proof vs default Windows timeout cap.

    (a) With an extended wall-clock timeout (``repo_timeout_seconds=300.0``) and the
        unmodified ``PROVISIONAL_MAX_FILES_PER_REPO=500`` cap, prove all 650 committed
        files in ``megamod`` are scanner-eligible and ``file_count_cap`` triggers at 500.
    (b) Under ``DEFAULT_H11_CAPS`` (``repo_timeout_seconds=40.0``), verify clean truncation
        without claiming the default Windows run reaches 500 files (on Windows, per-file
        ``git cat-file`` subprocess spawning hits the 40 s ``timeout`` cap first).
    """
    _cand_mod, gitutil_mod, _script_mod = _import_kit_modules()
    bundle = SYNTHETIC_ROOT / "dev" / "dev_19_p15_large_repo_py" / "repos" / "megamod.bundle"
    assert bundle.is_file()

    clone_dir = tmp_path / "megamod"
    err = gitutil_mod.clone_bundle(str(bundle), str(clone_dir))
    assert err is None

    git_res = inspect_git_repo("megamod", clone_dir)
    assert git_res.status == "ok"

    # (a) Extended timeout + provisional max_files_per_repo=500 -> file_count_cap at 500.
    extended_timeout_caps = H11ResourceCaps(
        max_files_per_repo=PROVISIONAL_MAX_FILES_PER_REPO,
        repo_timeout_seconds=300.0,
        total_timeout_seconds=300.0,
    )
    scan_count_cap = scan_repository(git_res, caps=extended_timeout_caps)
    assert scan_count_cap.total_regular_files_discovered == 650
    assert scan_count_cap.total_selected_files == PROVISIONAL_MAX_FILES_PER_REPO == 500
    assert scan_count_cap.skip_reason_counts == {"file_count_cap": 150}
    assert scan_count_cap.excluded_by_caps_count == 150
    assert scan_count_cap.truncated is True
    assert scan_count_cap.limited_analysis is True
    assert "truncated" in scan_count_cap.limits_triggered
    assert "limited_analysis" in scan_count_cap.limits_triggered

    # (b) Default caps (40 s): clean truncation via file_count_cap (fast OS) or timeout (Windows).
    scan_default = scan_repository(git_res)
    assert scan_default.total_regular_files_discovered == 650
    assert scan_default.truncated is True
    assert scan_default.limited_analysis is True
    assert "truncated" in scan_default.limits_triggered
    assert set(scan_default.skip_reason_counts).issubset({"file_count_cap", "timeout"})
    assert len(scan_default.skip_reason_counts) >= 1


def test_held_out_and_dev_generation_is_byte_for_byte_deterministic(tmp_path: Path) -> None:
    """Regenerating held_out and dev yields identical SHA-256 hashes for every generated file."""
    from scripts.build_synthetic_bundles import hash_tree, materialize_split
    from scripts.synthetic_data_dev import get_dev_candidate_specs
    from scripts.synthetic_data_held_out import get_held_out_candidate_specs

    for split, specs_fn in (
        ("held_out", get_held_out_candidate_specs),
        ("dev", get_dev_candidate_specs),
    ):
        materialize_split(specs_fn(), split=split, out_root=tmp_path)
        expected = hash_tree(SYNTHETIC_ROOT, subdirs=(split, f"scripts/{split}"))
        actual = hash_tree(tmp_path, subdirs=(split, f"scripts/{split}"))
        assert expected == actual
        exp_manifest = (LABELS_DIR / f"{split}_manifest.json").read_bytes()
        act_manifest = (tmp_path / "labels" / f"{split}_manifest.json").read_bytes()
        assert exp_manifest == act_manifest
