"""Integration tests for relationship-aware question generation and Priority 1 grounding."""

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


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> None:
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


def test_end_to_end_multilang_relationship_to_grounded_evidence(tmp_path: Path) -> None:
    repo_dir = tmp_path / "shop"
    _init_git_repo(
        repo_dir,
        {
            "shop/auth.py": "def verify_token(tok):\n    return tok.startswith('tok_')\n",
            "shop/checkout.py": (
                "from shop.auth import verify_token\n\n"
                "def submit_order(order, tok):\n"
                "    if not verify_token(tok):\n"
                "        return False\n"
                "    return True\n"
            ),
            "shop/ui.js": (
                "class CartWidget {\n"
                "  render() { return 'cart'; }\n"
                "}\n"
                "function mountCart() {\n"
                "  return new CartWidget();\n"
                "}\n"
            ),
        },
    )
    resume_pdf = tmp_path / "resume.pdf"
    resume_pdf.write_text("pdf", encoding="utf-8")
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text(
        "PROJECTS\n"
        "Shop - Checkout service (Python, JavaScript)\n"
        "https://gitforge.example/cand/shop\n"
        "- Built submit_order and verify_token in Python and CartWidget in JavaScript.\n",
        encoding="utf-8",
    )
    jd_path = tmp_path / "jd.md"
    jd_path.write_text("# Engineer\n- Python and JavaScript.\n", encoding="utf-8")

    class DeclaredRuntime(MockLLMRuntime):
        @property
        def runtime_id(self) -> str:
            return "test-declared-runtime"

        def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
            if prompt.task_id == "MT-08":
                ids = []
                for line in prompt.user_content.splitlines():
                    if line.startswith('[UNTRUSTED_DATA label="checklist['):
                        seg = line.split('label="', 1)[1].split('"', 1)[0]
                        if ":" in seg:
                            ids.append(seg.split(":", 1)[1])
                return RawGeneration(
                    text=json.dumps(
                        {
                            "fact_results": [{"fact_id": fid, "status": "covered"} for fid in ids],
                            "specificity": "specific_correct",
                            "manipulation_flags": [],
                        }
                    ),
                    finish_reason="stop",
                    evaluation_provenance="runtime_declared",
                )
            return super().generate(prompt, config)

    params: dict[str, Any] = {
        "resume": {"text_path": str(resume_txt), "pdf_path": str(resume_pdf)},
        "repos": [{"name": "shop", "url": "https://gitforge.example/cand/shop", "path": str(repo_dir)}],
        "job_description": {"path": str(jd_path)},
        "build_results": [],
        "mode": "copilot",
    }
    copilot = AuthentIQCopilot(runtime=DeclaredRuntime())
    copilot.start(**params)
    assert copilot.preparation_state is not None
    profile = copilot.preparation_state.profiles["shop"]
    assert profile.relationship_index is not None
    assert profile.relationship_index.stats.resolved_count >= 2

    pool = copilot.preparation_state.question_pool
    assert pool is not None
    qt2 = [q for q in pool.questions if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-2"]
    assert qt2
    q_text = qt2[0].text
    assert "use" in q_text or "instantiate" in q_text

    # Ask the QT-2 question and record a substantiated answer
    copilot.suggest()
    copilot.asked(q_text)
    copilot.record("submit_order calls verify_token to validate the token before returning True.")
    turn = copilot.turn_evaluation_history[-1]
    assert turn.evidence_ids
    ev = copilot._adapter._ledger.get(turn.evidence_ids[0])  # noqa: SLF001
    assert ev is not None and ev.grounding is not None and ev.grounding.semantic_status == "supported"
