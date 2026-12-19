"""Deterministic builder for T-6.1 synthetic candidate bundles and label manifests.

Usage (from repository root):
    python scripts/build_synthetic_bundles.py --split all
    python scripts/build_synthetic_bundles.py --split dev --verify-determinism

Important separation safeguard:
    When invoked with ``--split dev``, this script imports ONLY
    ``scripts.synthetic_data_dev`` and never touches ``held_out`` data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.synthetic_spec_types import (  # noqa: E402
    T51_POLICY_SNAPSHOT,
    SyntheticCandidateSpec,
    create_deterministic_bundle,
    render_minimal_pdf,
)

DEFAULT_OUT_ROOT = REPO_ROOT / "tests" / "fixtures" / "synthetic_candidates"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _build_candidate_json(spec: SyntheticCandidateSpec) -> dict[str, Any]:
    build_results: list[dict[str, Any]] = []
    for repo in spec.repos:
        if repo.build_status == "failure":
            build_results.append(
                {
                    "repo": repo.name,
                    "status": "failure",
                    "environment": repo.environment,
                    "build_command": repo.build_command,
                    "build_exit_code": repo.build_exit_code,
                    "build_log": f"build_results/{repo.name}/build.log",
                    "run_command": None,
                    "run_exit_code": None,
                    "run_output": None,
                }
            )
        else:
            build_results.append(
                {
                    "repo": repo.name,
                    "status": "success",
                    "environment": repo.environment,
                    "build_command": repo.build_command,
                    "build_exit_code": repo.build_exit_code,
                    "build_log": f"build_results/{repo.name}/build.log",
                    "run_command": repo.run_command,
                    "run_exit_code": repo.run_exit_code,
                    "run_output": f"build_results/{repo.name}/run_output.txt",
                }
            )

    return {
        "id": spec.candidate_id,
        "resume": {"pdf": "resume.pdf", "text": "resume.txt"},
        "job_description": "job_description.md",
        "repos": [
            {
                "name": repo.name,
                "url": repo.url,
                "bundle": f"repos/{repo.name}.bundle",
            }
            for repo in spec.repos
        ],
        "build_results": build_results,
    }


def _build_script_json(spec: SyntheticCandidateSpec) -> dict[str, Any]:
    return {
        "notes_after_each_turn": spec.notes_after_each_turn,
        "turns": [dict(t) for t in spec.script_turns],
    }


def materialize_split(
    specs: list[SyntheticCandidateSpec],
    *,
    split: str,
    out_root: Path,
) -> Path:
    """Write candidate folders, interview scripts, and label-first manifest for one split."""
    if not specs:
        raise ValueError(f"No specs provided for split {split!r}")

    manifest_entries: list[dict[str, Any]] = []
    for spec in specs:
        if spec.split != split:
            raise ValueError(f"Spec {spec.case_id!r} split={spec.split!r} != {split!r}")

        # 1. Commit label-first specification entry before materializing inputs.
        manifest_entries.append(spec.to_manifest_entry())

        # 2. Materialize official candidate_NN/ folder (zero labels or expected answers).
        cand_dir = out_root / split / spec.candidate_id
        _write_json(cand_dir / "candidate.json", _build_candidate_json(spec))
        _write_text(cand_dir / "resume.txt", spec.resume_text)
        (cand_dir / "resume.pdf").write_bytes(render_minimal_pdf(spec.resume_text))
        _write_text(cand_dir / "job_description.md", spec.job_description_md)

        for repo in spec.repos:
            bundle_path = cand_dir / "repos" / f"{repo.name}.bundle"
            create_deterministic_bundle(repo, bundle_path)

            build_dir = cand_dir / "build_results" / repo.name
            _write_text(build_dir / "build.log", repo.build_log)
            run_out_path = build_dir / "run_output.txt"
            if repo.build_status == "success":
                _write_text(run_out_path, repo.run_output or "")
            elif run_out_path.exists():
                run_out_path.unlink()

        # 3. Materialize script outside candidate folder.
        script_path = out_root / "scripts" / split / f"{spec.case_id}.json"
        _write_json(script_path, _build_script_json(spec))

    manifest_payload = {
        "manifest_version": "1.0.0",
        "split": split,
        "generated_by": "scripts/build_synthetic_bundles.py",
        "authority_note": (
            "AI_Interviewer_Problem_Statement.pdf is absent from disk; PDF-derived requirements "
            "are reconciled via docs/01_PROBLEM_ANALYSIS.md and docs/02_REQUIREMENTS_AND_CONSTRAINTS.md."
        ),
        "t51_policy_snapshot": dict(T51_POLICY_SNAPSHOT),
        "cases": manifest_entries,
    }
    manifest_path = out_root / "labels" / f"{split}_manifest.json"
    _write_json(manifest_path, manifest_payload)
    return manifest_path


def hash_tree(root: Path, *, subdirs: tuple[str, ...]) -> dict[str, str]:
    """Compute sorted relative-path SHA-256 hashes under *subdirs* of *root*."""
    hashes: dict[str, str] = {}
    for sub in subdirs:
        target = root / sub
        if not target.exists():
            continue
        for file_path in sorted(p for p in target.rglob("*") if p.is_file()):
            rel = file_path.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return hashes


def _load_split_specs(split: str) -> list[SyntheticCandidateSpec]:
    if split == "dev":
        from scripts.synthetic_data_dev import get_dev_candidate_specs

        return get_dev_candidate_specs()
    if split == "held_out":
        from scripts.synthetic_data_held_out import get_held_out_candidate_specs

        return get_held_out_candidate_specs()
    raise ValueError(f"Unsupported split: {split!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic T-6.1 synthetic bundles.")
    parser.add_argument("--split", choices=["dev", "held_out", "all"], default="all")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--verify-determinism",
        action="store_true",
        help="Regenerate into a temp directory and assert byte-for-byte SHA-256 parity.",
    )
    args = parser.parse_args(argv)

    splits = ["dev", "held_out"] if args.split == "all" else [args.split]
    for sp in splits:
        specs = _load_split_specs(sp)
        manifest_path = materialize_split(specs, split=sp, out_root=args.out_root)
        print(f"Generated split={sp}: {len(specs)} cases -> {manifest_path}")

    if args.verify_determinism:
        with tempfile.TemporaryDirectory(prefix="syn-determinism-") as tmp:
            tmp_root = Path(tmp)
            for sp in splits:
                specs = _load_split_specs(sp)
                materialize_split(specs, split=sp, out_root=tmp_root)
                expected = hash_tree(args.out_root, subdirs=(sp, f"scripts/{sp}", "labels"))
                actual = hash_tree(tmp_root, subdirs=(sp, f"scripts/{sp}", "labels"))
                expected_sp = {k: v for k, v in expected.items() if sp in k}
                actual_sp = {k: v for k, v in actual.items() if sp in k}
                if expected_sp != actual_sp:
                    diffs = [
                        k for k in sorted(set(expected_sp) | set(actual_sp))
                        if expected_sp.get(k) != actual_sp.get(k)
                    ]
                    raise RuntimeError(f"Determinism mismatch in {sp}: {diffs[:10]}")
                print(f"Determinism verified for split={sp}: {len(expected_sp)} files identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
