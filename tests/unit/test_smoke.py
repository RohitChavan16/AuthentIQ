"""Smoke tests for T-0.2 package scaffold and local development entry point."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import ai_interviewer
from ai_interviewer import cli

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

DOCUMENTED_SUBPACKAGES = (
    "harness_adapter",
    "ingest",
    "repo_intel",
    "claims",
    "job",
    "planner",
    "evaluator",
    "state_evidence",
    "judgment",
    "report_rank",
    "llm_gateway",
    "registry",
    "data",
)


def test_package_and_subpackages_import() -> None:
    """Verify root package and all documented subpackages import cleanly."""
    assert ai_interviewer.__version__
    for name in DOCUMENTED_SUBPACKAGES:
        module = importlib.import_module(f"ai_interviewer.{name}")
        assert module.__name__ == f"ai_interviewer.{name}"


def test_local_cli_reports_under_development_status(capsys) -> None:
    """Verify local entry point identifies AuthentIQ and reports dev status."""
    exit_code = cli.main([])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "AuthentIQ" in captured.out
    assert "under development" in captured.out.lower()
    assert "not implemented" in captured.out.lower()


def test_module_entrypoint_runs_with_pythonpath() -> None:
    """Verify ``python -m ai_interviewer`` runs cleanly with PYTHONPATH=src."""
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(SRC_DIR)
    )

    result = subprocess.run(
        [sys.executable, "-m", "ai_interviewer"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "AuthentIQ" in result.stdout
    assert "under development" in result.stdout.lower()


def test_f01_standalone_and_varied_order_imports_have_no_cycles() -> None:
    """F-01: Importing evaluator, planner, judgment, report_rank, and harness_adapter in any order succeeds."""
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(SRC_DIR)
    )

    single_targets = (
        "ai_interviewer.evaluator",
        "ai_interviewer.evaluator.asked_handler",
        "ai_interviewer.evaluator.grader",
        "ai_interviewer.planner",
        "ai_interviewer.planner.selector",
        "ai_interviewer.judgment",
        "ai_interviewer.judgment.engine",
        "ai_interviewer.report_rank",
        "ai_interviewer.report_rank.ranker",
        "ai_interviewer.harness_adapter",
        "ai_interviewer.harness_adapter.mapper",
        "ai_interviewer.copilot",
    )
    for mod in single_targets:
        res = subprocess.run(
            [sys.executable, "-c", f"import importlib; importlib.import_module({mod!r})"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Import {mod} failed: {res.stderr}"

    import_orders = (
        "import ai_interviewer.evaluator, ai_interviewer.harness_adapter, ai_interviewer.judgment",
        "import ai_interviewer.judgment, ai_interviewer.planner, ai_interviewer.evaluator",
        "import ai_interviewer.report_rank, ai_interviewer.planner, ai_interviewer.copilot",
        "import ai_interviewer.harness_adapter, ai_interviewer.report_rank, ai_interviewer.evaluator",
    )
    for stmt in import_orders:
        res = subprocess.run(
            [sys.executable, "-c", stmt],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Import order {stmt!r} failed: {res.stderr}"
