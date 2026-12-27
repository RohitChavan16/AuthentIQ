"""Unit & edge-case tests for repository relationship extraction and QT-2 eligibility."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ai_interviewer.claims.matcher import extract_and_match_projects
from ai_interviewer.models import RepoInput
from ai_interviewer.planner.pool_builder import build_question_pool
from ai_interviewer.repo_intel import (
    build_relationship_index,
    inspect_git_repo,
    parse_repository,
    profile_repository,
    scan_repository,
)
from ai_interviewer.state_evidence import ValidationContext


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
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
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def _parse_and_index(tmp_path: Path, name: str, files: dict[str, str]):
    repo_dir = tmp_path / name
    _init_git_repo(repo_dir, files)
    git_res = inspect_git_repo(name, repo_dir)
    scan = scan_repository(git_res)
    parse_res = parse_repository(scan)
    ctx = ValidationContext(repo_paths={name: repo_dir})
    idx = build_relationship_index(parse_res, validation_context=ctx)
    return repo_dir, parse_res, idx, ctx


def test_same_file_cross_file_method_inheritance_and_external_resolution(tmp_path: Path) -> None:
    _, _, idx, _ = _parse_and_index(
        tmp_path,
        "svc",
        {
            "auth.py": (
                "def validate_signature(token):\n"
                "    return bool(token)\n\n"
                "def verify_user(token):\n"
                "    return validate_signature(token)\n"
            ),
            "api.py": (
                "import requests\n"
                "from auth import verify_user\n\n"
                "class BaseHandler:\n"
                "    def log(self):\n"
                "        pass\n\n"
                "class RequestHandler(BaseHandler):\n"
                "    def validate(self):\n"
                "        return True\n\n"
                "    def handle_request(self, token, unknown_obj):\n"
                "        self.validate()\n"
                "        unknown_obj.dynamic_call()\n"
                "        requests.get('/api')\n"
                "        return verify_user(token)\n"
            ),
        },
    )

    interactions = idx.resolved_interactions()
    pairs = {
        (r.source_symbol_name, r.target_symbol_name, r.relationship_type, r.target_path)
        for r in interactions
    }
    # Same-file direct call
    assert ("verify_user", "validate_signature", "direct_function_call", "auth.py") in pairs
    # Cross-file imported direct call
    assert ("RequestHandler.handle_request", "verify_user", "direct_function_call", "auth.py") in pairs
    # Method call through self
    assert ("RequestHandler.handle_request", "RequestHandler.validate", "method_call", "api.py") in pairs
    # Inheritance
    assert ("RequestHandler", "BaseHandler", "inheritance", "api.py") in pairs

    # External and dynamic calls must NOT be resolved as internal interactions
    external_or_unresolved = [
        r for r in idx.relationships if r.target_symbol_name in ("get", "dynamic_call")
    ]
    assert external_or_unresolved
    assert all(r.resolution_status in ("external", "unresolved") for r in external_or_unresolved)


def test_ambiguous_symbols_and_recursion_handled_safely(tmp_path: Path) -> None:
    _, _, idx, _ = _parse_and_index(
        tmp_path,
        "ambig",
        {
            "auth.py": "def validate():\n    return True\n",
            "payment.py": "def validate():\n    return False\n",
            "caller.py": (
                "from auth import validate\n"
                "from payment import validate\n\n"
                "def ping(n):\n"
                "    if n <= 0:\n"
                "        return pong(n)\n"
                "    return ping(n - 1)\n\n"
                "def pong(n):\n"
                "    if n < 0:\n"
                "        return ping(n + 1)\n"
                "    return validate()\n"
            ),
        },
    )

    ambiguous = [
        r for r in idx.relationships if r.target_symbol_name == "validate" and r.source_path == "caller.py"
    ]
    assert ambiguous and ambiguous[0].resolution_status == "ambiguous"

    # Mutual recursion preserves both directed edges; self-recursion does not loop infinitely
    resolved_pairs = {
        (r.source_symbol_name, r.target_symbol_name) for r in idx.resolved_interactions()
    }
    assert ("ping", "pong") in resolved_pairs
    assert ("pong", "ping") in resolved_pairs
    assert ("ping", "ping") in resolved_pairs


def test_qt2_blocks_unrelated_symbols_and_import_only_edges(tmp_path: Path) -> None:
    # Unrelated symbols + file import without function call -> NO QT-2!
    repo_dir = tmp_path / "unrelated_repo"
    _init_git_repo(
        repo_dir,
        {
            "auth.py": "def verify_token(token):\n    return len(token) > 3\n",
            "payment.py": (
                "from auth import verify_token\n\n"
                "def charge_customer(order):\n"
                "    return order\n\n"
                "def process_payment(order):\n"
                "    return order\n"
            ),
            "logger.py": "def log_event(event):\n    print(event)\n",
        },
    )
    ctx = ValidationContext(repo_paths={"unrelated_repo": repo_dir})
    profile = profile_repository(("unrelated_repo", repo_dir), validation_context=ctx)
    assert profile.relationship_index is not None
    # File import exists as import_dependency, NOT as symbol interaction
    assert any(
        r.relationship_type == "import_dependency"
        for r in profile.relationship_index.relationships
    )
    assert not any(
        r.source_symbol_name == "process_payment" and r.target_symbol_name == "verify_token"
        for r in profile.relationship_index.resolved_interactions()
    )

    matched_res = extract_and_match_projects(
        resume_input=(
            "PROJECTS\n"
            "unrelated_repo - Unrelated modules (Python)\n"
            "https://gitforge.example/cand/unrelated_repo\n"
            "- Built verify_token and process_payment.\n"
        ),
        repos=[RepoInput(name="unrelated_repo", url="https://gitforge.example/cand/unrelated_repo", path=str(repo_dir))],
        profiles=[profile],
        validation_context=ctx,
    )
    pool = build_question_pool(
        matched=matched_res,
        profiles={"unrelated_repo": profile},
        validation_context=ctx,
    )
    qt2_questions = [
        q for q in pool.all_candidates if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-2"
    ]
    assert qt2_questions == []
    assert any(
        sk.template_id == "QT-2" and sk.reason == "no_resolved_symbol_relationship"
        for sk in pool.skipped_candidates
    )
    # Safe single-symbol QT-1 fallback still populates questions
    assert any(pool.template_ids_by_pq_id.get(q.pq_id) == "QT-1" for q in pool.questions)


def test_qt2_generates_relationship_specific_wording_when_resolved(tmp_path: Path) -> None:
    repo_dir = tmp_path / "linked_repo"
    _init_git_repo(
        repo_dir,
        {
            "auth.py": "def verify_token(token):\n    return token.startswith('tok_')\n",
            "payment.py": (
                "from auth import verify_token\n\n"
                "def process_payment(order, token):\n"
                "    if not verify_token(token):\n"
                "        raise ValueError('bad token')\n"
                "    return order\n"
            ),
        },
    )
    ctx = ValidationContext(repo_paths={"linked_repo": repo_dir})
    profile = profile_repository(("linked_repo", repo_dir), validation_context=ctx)
    matched_res = extract_and_match_projects(
        resume_input=(
            "PROJECTS\n"
            "linked_repo - Payment auth (Python)\n"
            "https://gitforge.example/cand/linked_repo\n"
            "- Built process_payment and verify_token.\n"
        ),
        repos=[RepoInput(name="linked_repo", url="https://gitforge.example/cand/linked_repo", path=str(repo_dir))],
        profiles=[profile],
        validation_context=ctx,
    )
    pool = build_question_pool(
        matched=matched_res,
        profiles={"linked_repo": profile},
        validation_context=ctx,
    )
    qt2_questions = [
        q for q in pool.questions if pool.template_ids_by_pq_id.get(q.pq_id) == "QT-2"
    ]
    assert len(qt2_questions) == 1
    q = qt2_questions[0]
    assert "how does process_payment use verify_token?" in q.text
    assert all(
        f.grounding is not None and f.grounding.structural_valid and f.grounding.assessable
        for f in q.expected_facts
    )
