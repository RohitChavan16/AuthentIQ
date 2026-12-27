"""Integration tests for Priority 3 atomic checklists across planned & ad-hoc paths."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.llm_gateway import (
    BuiltPrompt,
    GenerationConfig,
    MockLLMRuntime,
    RawGeneration,
)


def _init_repo(repo_dir: Path, files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Author"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "author@example.com"], cwd=repo_dir, check=True, capture_output=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def _extract_ids(prompt: BuiltPrompt, prefix: str) -> list[str]:
    out: list[str] = []
    for line in prompt.user_content.splitlines():
        if line.startswith(f'[UNTRUSTED_DATA label="{prefix}'):
            seg = line.split('label="', 1)[1].split('"', 1)[0]
            if ":" in seg:
                out.append(seg.split(":", 1)[1])
    return out


def test_planned_qt4_atomic_facts_and_adhoc_atomic_pipeline(tmp_path: Path) -> None:
    repo_dir = tmp_path / "svc"
    _init_repo(
        repo_dir,
        {
            "svc/auth.py": (
                "def verify_token(token):\n"
                "    if not token:\n"
                "        return False\n"
                "    return token.startswith('tok_')\n"
            ),
            "svc/api.py": (
                "from svc.auth import verify_token\n\n"
                "def handle_request(token):\n"
                "    if not verify_token(token):\n"
                "        raise PermissionError('unauthorized')\n"
                "    return {'ok': True}\n"
            ),
        },
    )
    resume_pdf = tmp_path / "resume.pdf"
    resume_pdf.write_text("pdf", encoding="utf-8")
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text(
        "PROJECTS\n"
        "svc - Auth API (Python)\n"
        "https://gitforge.example/cand/svc\n"
        "- Built handle_request and verify_token in Python.\n",
        encoding="utf-8",
    )
    jd_path = tmp_path / "jd.md"
    jd_path.write_text("# Backend\n- Python APIs.\n", encoding="utf-8")

    class AtomicRuntime(MockLLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "test-declared-runtime"

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
            if prompt.task_id == "MT-06":
                return RawGeneration(
                    text=json.dumps({"area": "understanding", "level": 2, "identifiers": ["handle_request"]}),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            if prompt.task_id == "MT-07":
                eids = _extract_ids(prompt, "excerpt[")
                return RawGeneration(
                    text=json.dumps(
                        {
                            "facts": [
                                {
                                    "text": "handle_request calls verify_token with the token.",
                                    "excerpt_ids": eids[:1],
                                    "required": True,
                                    "category": "control_flow",
                                },
                                {
                                    "text": "handle_request raises PermissionError when verify_token returns False.",
                                    "excerpt_ids": eids[:1],
                                    "required": True,
                                    "category": "error_handling",
                                },
                            ]
                        }
                    ),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            if prompt.task_id == "EV-01":
                eids = _extract_ids(prompt, "excerpt[")
                return RawGeneration(
                    text=json.dumps(
                        {
                            "status": "supported",
                            "supporting_excerpt_ids": eids[:1],
                            "contradicting_excerpt_ids": [],
                            "supporting_span": "verify_token(token)",
                            "explanation": "Directly visible in handle_request.",
                        }
                    ),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            if prompt.task_id == "MT-08":
                fids = _extract_ids(prompt, "checklist[")
                return RawGeneration(
                    text=json.dumps(
                        {
                            "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fids],
                            "specificity": "specific_correct",
                            "manipulation_flags": [],
                        }
                    ),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            return super().generate(prompt, config)

    copilot = AuthentIQCopilot(runtime=AtomicRuntime())
    copilot.start(
        resume={"text_path": str(resume_txt), "pdf_path": str(resume_pdf)},
        repos=[{"name": "svc", "url": "https://gitforge.example/cand/svc", "path": str(repo_dir)}],
        job_description={"path": str(jd_path)},
        build_results=[],
        mode="copilot",
    )
    pool = copilot.preparation_state.question_pool  # type: ignore[union-attr]
    qt4_qs = [q for q in pool.all_candidates if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-4"]
    assert qt4_qs and len(qt4_qs[0].expected_facts) == 3
    assert all(f.parent_pq_id == qt4_qs[0].pq_id for f in qt4_qs[0].expected_facts)

    copilot.suggest()
    copilot.asked("In svc, how does handle_request validate tokens?")
    copilot.record("handle_request calls verify_token and raises PermissionError if it returns False.")
    turn = copilot.turn_evaluation_history[-1]
    assert len(turn.asked_record.expected_facts) == 2
    assert len(turn.evidence_ids) == 2
