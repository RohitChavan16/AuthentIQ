"""Real-model Priority 3 checklist generation & grounding test suite.

Uses ``LlamaCppRuntime`` when ``llama_cpp`` and ``AUTHENTIQ_MODEL_PATH`` are available.
Skips cleanly when unavailable.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from ai_interviewer.evaluator.asked_handler import PendingChecklistSpec, resolve_adhoc_checklist
from ai_interviewer.llm_gateway import (
    LLMGateway,
    LlamaCppRuntime,
    RankedExcerpt,
    RuntimeConfig,
    probe_llama_cpp_environment,
)
from ai_interviewer.models import CodeAnchor
from ai_interviewer.state_evidence import ValidationContext


@dataclass(frozen=True)
class ChecklistCase:
    case_id: str
    question: str
    code: str


_CASES: tuple[ChecklistCase, ...] = (
    ChecklistCase("simple_understanding", "What does add_numbers do?", "def add_numbers(a, b):\n    return a + b\n"),
    ChecklistCase(
        "multi_step_impl",
        "How does save_user work?",
        "def save_user(db, user):\n    validate_email(user.email)\n    db.insert(user)\n    db.commit()\n",
    ),
    ChecklistCase(
        "security_middleware",
        "How does auth_middleware validate tokens?",
        "def auth_middleware(req):\n    tok = req.headers.get('Authorization')\n    return verify_sig(tok)\n",
    ),
    ChecklistCase(
        "design_reasoning",
        "Why might this cache use a dict?",
        "CACHE = {}\ndef get_item(k):\n    return CACHE.get(k)\n",
    ),
    ChecklistCase(
        "ambiguous_evidence",
        "How does worker_step handle retries?",
        "def worker_step(x):\n    return process(x)\n",
    ),
)


@pytest.mark.parametrize("case", _CASES, ids=[c.case_id for c in _CASES])
def test_real_model_mt07_atomic_checklist_and_ev01(tmp_path: Path, case: ChecklistCase) -> None:
    model_path = os.environ.get("AUTHENTIQ_MODEL_PATH", "").strip()
    probe = probe_llama_cpp_environment()
    runtime_usable = bool(
        probe.get("installed")
        and probe.get("version_matches_pinned")
        and probe.get("supports_gpu_offload")
    )
    if not runtime_usable or not model_path or not Path(model_path).is_file():
        pytest.skip(
            "Real local GGUF/llama_cpp runtime unavailable "
            f"(installed={probe.get('installed')}, "
            f"version_matches_pinned={probe.get('version_matches_pinned')}, "
            f"supports_gpu_offload={probe.get('supports_gpu_offload')}, "
            f"AUTHENTIQ_MODEL_PATH={model_path!r})."
        )

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Author"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "author@example.com"], cwd=repo_dir, check=True, capture_output=True)
    (repo_dir / "mod.py").write_text(case.code, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    ctx = ValidationContext(repo_paths={"repo": repo_dir})
    line_count = len(case.code.splitlines())
    anc = CodeAnchor(repo="repo", path="mod.py", start_line=1, end_line=line_count)
    pending = PendingChecklistSpec(
        question_text=case.question,
        project_id="proj_1",
        repo_name="repo",
        excerpts=[RankedExcerpt(excerpt_id="ex_1", source_type="code", content=case.code)],
        anchors_by_excerpt_id={"ex_1": anc},
        reasons_by_excerpt_id={"ex_1": "symbol_match"},
    )
    gw = LLMGateway(
        runtime=LlamaCppRuntime(RuntimeConfig(backend="llama_cpp", model_path=model_path)),
        owns_runtime=True,
    )
    try:
        gw.initialize()
        t0 = time.monotonic()
        facts, mode, _, _ = resolve_adhoc_checklist(pending, gateway=gw, validation_context=ctx)
        elapsed = time.monotonic() - t0
    finally:
        gw.close()

    assert elapsed < 20.0
    assert mode in ("adhoc_mt07", "adhoc_lexical_fallback", "insufficient_evidence")
    for f in facts:
        assert f.grounding is not None
