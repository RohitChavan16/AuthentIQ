"""Shared deterministic types and packaging helpers for T-6.1 synthetic bundles.

This module intentionally holds ZERO dev or held-out candidate data, keeping
label definitions and split payloads strictly separated in their respective
modules.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

T51_POLICY_SNAPSHOT: dict[str, Any] = {
    "ownership_aggregation": "unresolved_open_policy",
    "overall_verdict": "Inconclusive",
    "not_author_verdict_gate_enabled": False,
    "external_ownership_level": None,
    "numeric_job_fit_level": "unresolved_open_policy",
    "d2_automated_caps_enabled": False,
    "qt10_gate_enabled": False,
}

DEFAULT_EVALUATION_STATUS_TEMPLATE: dict[str, dict[str, str]] = {
    "bundle_and_schema_validity": {
        "status": "measurable_now",
        "reason": "Validated directly via starter-kit/harness/candidate.py and schemas/*.json.",
    },
    "repo_intel_and_limits": {
        "status": "measurable_now",
        "reason": "Deterministic git_inspector, scanner, parser, and H-11 caps run offline.",
    },
    "claim_verification": {
        "status": "not_yet_measurable",
        "reason": "MockLLMRuntime active; real local GGUF semantic verification pending T-0.5.",
    },
    "ownership_aggregation": {
        "status": "blocked",
        "reason": "Candidate-level D5/B-01 ownership aggregation remains unresolved_open_policy.",
    },
    "overall_verdict": {
        "status": "blocked",
        "reason": "Overall and per-project verdicts remain Inconclusive under T-5.1 Stage 2.",
    },
    "not_author_gate": {
        "status": "blocked",
        "reason": "NotAuthorVerdictGate remains disabled (allow_not_author=False, D6/UQ-2/UQ-5 open).",
    },
    "external_ownership_level": {
        "status": "blocked",
        "reason": "External skills.ownership.level remains null pending B-01/D5 derivation policy.",
    },
    "numeric_job_fit_level": {
        "status": "blocked",
        "reason": "Numeric 1..4 job_fit[].level remains unresolved_open_policy under D7/D-019.",
    },
    "d2_lower_level_cap": {
        "status": "unsupported",
        "reason": "Automated D2 lower-level caps remain inactive while UQ-1 linkage is open.",
    },
    "qt10_neutral_clarification": {
        "status": "unsupported",
        "reason": "QT-10 remains disabled (QT10_GATE_ENABLED=False) pending neutral revision.",
    },
    "real_llm_semantics": {
        "status": "not_yet_measurable",
        "reason": "Real T4 GGUF model evaluation pending T-0.5; only deterministic/mock behavior is measurable.",
    },
}


def build_evaluation_status(
    overrides: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, str]]:
    """Return a copy of the T-5.1 evaluation capability status map with optional overrides."""
    result = {k: dict(v) for k, v in DEFAULT_EVALUATION_STATUS_TEMPLATE.items()}
    if overrides:
        for key, val in overrides.items():
            result[key] = dict(val)
    return result


@dataclass(frozen=True)
class CommitStep:
    """One deterministic commit applied sequentially to branch ``main``."""

    message: str
    files: dict[str, str]
    author_name: str
    author_email: str
    timestamp_iso: str
    delete_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepoSpec:
    """Specification of a repository packaged as ``repos/<name>.bundle``."""

    name: str
    url: str
    commits: tuple[CommitStep, ...]
    build_status: Literal["success", "failure"]
    environment: str
    build_command: str
    build_exit_code: int
    build_log: str
    run_command: str | None = None
    run_exit_code: int | None = None
    run_output: str | None = None


@dataclass(frozen=True)
class SyntheticCandidateSpec:
    """Complete label-first candidate specification + input builder parameters."""

    case_id: str
    candidate_id: str
    split: Literal["dev", "held_out"]
    interview_mode: Literal["copilot", "ai_only"]
    base_case_id: str | None
    paired_with_case_ids: tuple[str, ...]
    persona_ids: tuple[str, ...]
    attack_classes: tuple[str, ...]
    experiment_ids: tuple[str, ...]
    e09_payload_ids: tuple[str, ...]
    polarity: Literal["positive", "negative", "ambiguous", "insufficient_evidence"]
    languages: tuple[str, ...]
    circularity_disclosure: dict[str, Any]
    authority_status: Literal[
        "verified_starter_kit",
        "approved_policy",
        "reconciled_from_docs_pdf_absent",
    ]
    ground_truth: dict[str, Any]
    expected_current_system_behavior: dict[str, Any]
    evaluation_status_by_criterion: dict[str, dict[str, str]]
    resume_text: str
    job_description_md: str
    repos: tuple[RepoSpec, ...]
    script_turns: tuple[dict[str, str | None], ...]
    notes_after_each_turn: bool = True

    def to_manifest_entry(self) -> dict[str, Any]:
        """Serialize the label-first manifest entry (with observed_model_output=None)."""
        entry: dict[str, Any] = {
            "case_id": self.case_id,
            "candidate_id": self.candidate_id,
            "split": self.split,
            "candidate_dir": f"{self.split}/{self.candidate_id}",
            "script_path": f"scripts/{self.split}/{self.case_id}.json",
            "interview_mode": self.interview_mode,
            "base_case_id": self.base_case_id,
            "paired_with_case_ids": list(self.paired_with_case_ids),
            "persona_ids": list(self.persona_ids),
            "attack_classes": list(self.attack_classes),
            "experiment_ids": list(self.experiment_ids),
            "polarity": self.polarity,
            "languages": list(self.languages),
            "circularity_disclosure": dict(self.circularity_disclosure),
            "authority_status": self.authority_status,
            "ground_truth": self.ground_truth,
            "expected_current_system_behavior": self.expected_current_system_behavior,
            "evaluation_status_by_criterion": self.evaluation_status_by_criterion,
            "observed_model_output": None,
        }
        if self.e09_payload_ids:
            entry["e09_payload_ids"] = list(self.e09_payload_ids)
        return entry


def render_minimal_pdf(text: str) -> bytes:
    """Create a deterministic, valid minimal PDF-1.3 byte payload from plain text."""
    lines = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in text.splitlines()[:45]
    ]
    escaped_lines = [line.encode("latin-1", "replace").decode("latin-1") for line in lines]
    stream_cmds = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(escaped_lines):
        if idx == 0:
            stream_cmds.append(f"({line}) Tj")
        else:
            stream_cmds.append(f"T* ({line}) Tj")
    stream_cmds.append("ET")
    stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    header = b"%PDF-1.3\n%\xe2\xe3\xcf\xd3\n"
    body = bytearray(header)
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(body)


def _deterministic_git_env(
    *,
    author_name: str = "Synthetic Builder",
    author_email: str = "builder@example.invalid",
    timestamp_iso: str = "2026-09-01T10:00:00+00:00",
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    env["GIT_AUTHOR_NAME"] = author_name
    env["GIT_AUTHOR_EMAIL"] = author_email
    env["GIT_COMMITTER_NAME"] = author_name
    env["GIT_COMMITTER_EMAIL"] = author_email
    env["GIT_AUTHOR_DATE"] = timestamp_iso
    env["GIT_COMMITTER_DATE"] = timestamp_iso
    return env


def _run_git(args: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    proc = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({proc.returncode}): "
            f"{proc.stderr.decode('utf-8', 'replace')}"
        )


def create_deterministic_bundle(repo_spec: RepoSpec, bundle_path: Path) -> None:
    """Create a deterministic git bundle with exact HEAD + refs/heads/main."""
    if not repo_spec.commits:
        raise ValueError(f"RepoSpec {repo_spec.name!r} has no commits")

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"syn-git-{repo_spec.name}-") as tmpdir:
        repo_dir = Path(tmpdir) / repo_spec.name
        repo_dir.mkdir(parents=True, exist_ok=True)
        init_env = _deterministic_git_env()
        _run_git(["init", "--template=", "-b", "main"], cwd=repo_dir, env=init_env)
        _run_git(["config", "core.autocrlf", "false"], cwd=repo_dir, env=init_env)
        _run_git(["config", "core.filemode", "false"], cwd=repo_dir, env=init_env)
        _run_git(["config", "pack.threads", "1"], cwd=repo_dir, env=init_env)

        for step in repo_spec.commits:
            for rel_del in step.delete_paths:
                target_del = repo_dir / rel_del
                if target_del.exists():
                    target_del.unlink()
            for rel_path, content in sorted(step.files.items()):
                file_path = repo_dir / rel_path
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text(content, encoding="utf-8", newline="\n")

            step_env = _deterministic_git_env(
                author_name=step.author_name,
                author_email=step.author_email,
                timestamp_iso=step.timestamp_iso,
            )
            _run_git(["add", "-A"], cwd=repo_dir, env=step_env)
            _run_git(["commit", "-m", step.message], cwd=repo_dir, env=step_env)

        # Garbage-collect into a single deterministic pack before bundling.
        _run_git(["gc", "--prune=now", "--quiet"], cwd=repo_dir, env=init_env)
        tmp_bundle = Path(tmpdir) / f"{repo_spec.name}.bundle"
        _run_git(["bundle", "create", str(tmp_bundle), "HEAD", "main"], cwd=repo_dir, env=init_env)
        shutil.copyfile(tmp_bundle, bundle_path)
