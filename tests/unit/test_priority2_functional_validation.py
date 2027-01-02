"""Focused Priority 2 functional validation tests for AI-only lifecycle and 10-question max."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.llm_gateway.runtime import MockLLMRuntime


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)


def _init_rich_repo(repo: Path, *, num_modules: int = 12) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "author@example.com")
    _git(repo, "config", "user.name", "Author")
    for idx in range(1, num_modules + 1):
        mod = repo / "src" / f"module_{idx:02d}.py"
        mod.parent.mkdir(parents=True, exist_ok=True)
        mod.write_text(
            f"def process_item_{idx:02d}(value: int) -> int:\n"
            f"    \"\"\"Handle step {idx:02d} transformation.\"\"\"\n"
            f"    return value + {idx}\n",
            encoding="utf-8",
        )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit with multi-module pipeline")


def test_ai_only_complete_lifecycle_and_automatic_termination(tmp_path: Path) -> None:
    """Verify full ai_only lifecycle: start -> suggest -> asked -> record -> notes -> auto-stop -> report."""
    repo_dir = tmp_path / "alpha_repo"
    _init_rich_repo(repo_dir, num_modules=4)

    resume_txt = tmp_path / "resume.txt"
    resume_pdf = tmp_path / "resume.pdf"
    jd_path = tmp_path / "job_description.md"
    resume_txt.write_text(
        "PROJECTS\n"
        "alpha_repo\n"
        "- Built Python data transformation modules in src/module_01.py and src/module_02.py.\n",
        encoding="utf-8",
    )
    resume_pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    jd_path.write_text("Python backend engineer with modular pipeline experience.\n", encoding="utf-8")

    copilot = AuthentIQCopilot(runtime=MockLLMRuntime())
    brief = copilot.start(
        resume={"pdf_path": str(resume_pdf), "text_path": str(resume_txt)},
        repos=[{"name": "alpha_repo", "url": str(repo_dir), "path": str(repo_dir)}],
        job_description={"path": str(jd_path)},
        build_results=[],
        mode="ai_only",
    )
    assert isinstance(brief, dict) and "projects" in brief

    turns_executed = 0
    asked_questions: list[str] = []
    while True:
        suggestion = copilot.suggest()
        question = suggestion.get("question")
        if question is None:
            break
        assert isinstance(question, str) and question.strip()
        asked_questions.append(question)
        asked_res = copilot.asked(question)
        assert isinstance(asked_res, dict)
        feedback = copilot.record(
            "In src/module_01.py, process_item_01 transforms the input integer by adding 1."
        )
        assert isinstance(feedback, dict)
        notes = copilot.notes()
        assert isinstance(notes, dict)
        turns_executed += 1
        assert turns_executed <= 10, "ai_only interview exceeded 10-question maximum"

    assert 1 <= turns_executed <= 10
    assert len(asked_questions) == turns_executed
    report = copilot.report()
    assert report["verdict"] in {"Author", "Not Author", "Inconclusive"}
    assert isinstance(report["summary"], str) and report["summary"].strip()


def test_ten_question_maximum_never_exceeded(tmp_path: Path) -> None:
    """Verify protocol enforces hard 10-question cap even when >10 modules/questions exist."""
    repo_dir = tmp_path / "large_alpha"
    _init_rich_repo(repo_dir, num_modules=14)

    resume_txt = tmp_path / "resume.txt"
    resume_pdf = tmp_path / "resume.pdf"
    jd_path = tmp_path / "job_description.md"
    bullets = "\n".join(
        f"- Implemented Python module_{i:02d} in src/module_{i:02d}.py with unit logic."
        for i in range(1, 13)
    )
    resume_txt.write_text(f"PROJECTS\nlarge_alpha\n{bullets}\n", encoding="utf-8")
    resume_pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    jd_path.write_text("Python software engineer building modular data pipelines.\n", encoding="utf-8")

    copilot = AuthentIQCopilot(runtime=MockLLMRuntime())
    copilot.start(
        resume={"pdf_path": str(resume_pdf), "text_path": str(resume_txt)},
        repos=[{"name": "large_alpha", "url": str(repo_dir), "path": str(repo_dir)}],
        job_description={"path": str(jd_path)},
        build_results=[],
        mode="copilot",
    )

    turns_completed = 0
    for _ in range(10):
        suggestion = copilot.suggest()
        q = suggestion.get("question")
        if q is None:
            break
        assert isinstance(q, str) and q.strip()
        copilot.asked(q)
        copilot.record("process_item handles the module transformation step.")
        turns_completed += 1

    # 11th suggest() must NEVER return a question or exceed 10 questions.
    eleventh = copilot.suggest()
    assert eleventh.get("question") is None
    assert turns_completed <= 10
    report = copilot.report()
    assert isinstance(report, dict)
